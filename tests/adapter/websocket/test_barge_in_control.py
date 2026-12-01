"""Block barge-in on the server for clients that declare barge_in_control "server".

While barge-in is disabled or the response blocks it, the server ignores the user's audio until the
response finishes playing. In-memory fakes only; no providers, models, network, or files.
"""

import base64
import io
import json
import wave

import pytest

from aiavatar.adapter.models import AIAvatarResponse
from aiavatar.adapter.websocket import server as server_module
from aiavatar.adapter.websocket.server import AIAvatarWebSocketServer, WebSocketSessionData
from aiavatar.sts.models import STSRequest, STSResponse


SESSION_ID = "session-1"
VOICE = b"\x10\x20" * 4


class FakeVAD:
    def __init__(self):
        self.data = {}
        self.samples = []

    def on_voiced(self, func):
        return func

    def get_session_data(self, session_id, key):
        return self.data.get(session_id, {}).get(key)

    def set_session_data(self, session_id, key, value, create_session=False):
        self.data.setdefault(session_id, {})[key] = value

    async def process_samples(self, samples, session_id):
        self.samples.append(samples)
        return False


class FakePipeline:
    def __init__(self, vad):
        self.vad = vad
        self.accepted_handlers = []

    def add_response_handler(self, handler):
        pass

    def on_accepted(self, func=None, *, channels=None):
        def register(callback):
            self.accepted_handlers.append(callback)
            return callback

        return register if func is None else register(func)


class FakeWebSocket:
    def __init__(self):
        self.requests = []
        self.sent_messages = []

    async def receive_text(self):
        return self.requests.pop(0)

    async def send_text(self, message):
        self.sent_messages.append(AIAvatarResponse.model_validate_json(message))


@pytest.fixture
def connection():
    def create(barge_in_enabled=False, barge_in_control="server", **kwargs):
        vad = FakeVAD()
        pipeline = FakePipeline(vad)
        server = AIAvatarWebSocketServer(sts=pipeline, **kwargs)
        session_data = WebSocketSessionData()
        session_data.id = SESSION_ID
        websocket = FakeWebSocket()
        server.sessions[SESSION_ID] = session_data
        server.websockets[SESSION_ID] = websocket
        vad.set_session_data(SESSION_ID, "barge_in_enabled", barge_in_enabled)
        vad.set_session_data(SESSION_ID, "barge_in_control", barge_in_control)
        return server, pipeline, session_data, websocket

    return create


async def receive(server, session_data, websocket, **request):
    websocket.requests.append(json.dumps({"session_id": SESSION_ID, **request}))
    await server.process_websocket(websocket, session_data)


async def is_silenced(server, session_data, websocket):
    await receive(server, session_data, websocket, type="data", audio_data=base64.b64encode(VOICE).decode())
    return server.sts.vad.samples[-1] == bytes(len(VOICE))


async def accept(server, pipeline, transaction_id, block_barge_in=False):
    for handler in pipeline.accepted_handlers:
        await handler(STSRequest(session_id=SESSION_ID, transaction_id=transaction_id, block_barge_in=block_barge_in))
    await server.handle_response(STSResponse(
        type="accepted", session_id=SESSION_ID, transaction_id=transaction_id,
        metadata={"block_barge_in": block_barge_in},
    ))


def wav(seconds, sample_rate=100):
    data = io.BytesIO()
    with wave.open(data, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(bytes(2 * round(seconds * sample_rate)))
    return data.getvalue()


async def send_clip(server, websocket, transaction_id, text, metadata=None, audio_data=None):
    await server.handle_response(STSResponse(
        type="chunk", session_id=SESSION_ID, transaction_id=transaction_id,
        text=text, voice_text=text, audio_data=audio_data or b"audio:" + text.encode(), metadata=metadata or {},
    ))
    return websocket.sent_messages[-1].metadata["audio_id"]


async def finish(server, transaction_id, response_type="final"):
    await server.handle_response(STSResponse(type=response_type, session_id=SESSION_ID, transaction_id=transaction_id))


@pytest.mark.asyncio
async def test_input_is_silenced_until_every_clip_of_the_response_ends(connection):
    server, pipeline, session_data, websocket = connection()
    assert not await is_silenced(server, session_data, websocket)

    await accept(server, pipeline, "t1")
    assert await is_silenced(server, session_data, websocket)
    first = await send_clip(server, websocket, "t1", "First.")
    second = await send_clip(server, websocket, "t1", "Second.")
    await finish(server, "t1")
    assert await is_silenced(server, session_data, websocket)

    # Between clips, the second clip has been sent but has not ended yet.
    await receive(server, session_data, websocket, type="playback",
                  metadata={"event": "end", "playback_id": first, "completed": True})
    assert await is_silenced(server, session_data, websocket)

    await receive(server, session_data, websocket, type="playback",
                  metadata={"event": "discarded", "playback_id": second})
    assert not await is_silenced(server, session_data, websocket)


@pytest.mark.asyncio
@pytest.mark.parametrize("response_type", ["final", "canceled", "error"])
async def test_response_without_audio_releases_input_when_it_finishes(connection, response_type):
    server, pipeline, session_data, websocket = connection()
    await accept(server, pipeline, "t1")
    assert await is_silenced(server, session_data, websocket)

    await finish(server, "t1", response_type)
    assert not await is_silenced(server, session_data, websocket)


@pytest.mark.asyncio
async def test_force_stop_releases_clips_that_the_browser_drops_without_reports(connection):
    server, pipeline, session_data, websocket = connection()
    await accept(server, pipeline, "t1")
    await send_clip(server, websocket, "t1", "Dropped.")
    # A guardrail force-stops the browser before sending its own clip.
    guardrail = await send_clip(server, websocket, "t1", "Guardrail.", metadata={"is_guardrail_triggered": True})
    assert websocket.sent_messages[-2].type == "stop"
    await finish(server, "t1")
    assert await is_silenced(server, session_data, websocket)

    await receive(server, session_data, websocket, type="playback",
                  metadata={"event": "end", "playback_id": guardrail, "completed": True})
    assert not await is_silenced(server, session_data, websocket)


@pytest.mark.asyncio
@pytest.mark.parametrize("chunk_size", [0, 100])
@pytest.mark.parametrize("second_sent_at, released_at", [
    (101.0, 106.0),  # Queued behind the first clip: 100 + 2 + 3, plus the margin
    (110.0, 114.0),  # Sent after the first clip ended: 110 + 3, plus the margin
])
async def test_missing_playback_report_releases_input_after_estimated_playback_end(
    connection, monkeypatch, chunk_size, second_sent_at, released_at
):
    now = [100.0]
    monkeypatch.setattr(server_module, "monotonic", lambda: now[0])
    server, pipeline, session_data, websocket = connection(
        barge_in_block_margin=1.0, response_audio_chunk_size=chunk_size
    )
    await accept(server, pipeline, "t1")
    await send_clip(server, websocket, "t1", "First.", audio_data=wav(2.0))
    now[0] = second_sent_at
    await send_clip(server, websocket, "t1", "Second.", audio_data=wav(3.0))
    await finish(server, "t1")

    now[0] = released_at - 0.1
    assert await is_silenced(server, session_data, websocket)
    now[0] = released_at
    assert not await is_silenced(server, session_data, websocket)


def test_audio_that_is_not_wav_counts_as_zero_seconds():
    assert server_module.wav_duration(wav(2.0)) == 2.0
    assert server_module.wav_duration(b"audio:not wav") == 0.0


@pytest.mark.asyncio
@pytest.mark.parametrize("barge_in_enabled", [True, None])
async def test_response_that_blocks_barge_in_silences_input_until_it_ends(connection, barge_in_enabled):
    server, pipeline, session_data, websocket = connection(barge_in_enabled=barge_in_enabled)
    await accept(server, pipeline, "t1", block_barge_in=True)
    clip = await send_clip(server, websocket, "t1", "Protected.")
    await finish(server, "t1")
    assert await is_silenced(server, session_data, websocket)

    await receive(server, session_data, websocket, type="playback",
                  metadata={"event": "end", "playback_id": clip, "completed": True})
    assert not await is_silenced(server, session_data, websocket)

    # The next response leaves barge-in to the session setting again.
    await accept(server, pipeline, "t2")
    await send_clip(server, websocket, "t2", "Open.")
    assert not await is_silenced(server, session_data, websocket)


@pytest.mark.asyncio
@pytest.mark.parametrize("barge_in_enabled", [True, None])
async def test_input_passes_unless_barge_in_is_disabled(connection, barge_in_enabled):
    server, pipeline, session_data, websocket = connection(barge_in_enabled=barge_in_enabled)
    await accept(server, pipeline, "t1")
    await send_clip(server, websocket, "t1", "Speaking.")
    assert not await is_silenced(server, session_data, websocket)


@pytest.mark.asyncio
@pytest.mark.parametrize("barge_in_control", [None, "client"])
async def test_input_passes_for_clients_that_do_not_declare_server_control(connection, barge_in_control):
    # Released browsers disable barge-in without reporting playback by the server's audio_id.
    server, pipeline, session_data, websocket = connection(barge_in_control=barge_in_control)
    await accept(server, pipeline, "t1", block_barge_in=True)
    await send_clip(server, websocket, "t1", "Speaking.")
    assert not await is_silenced(server, session_data, websocket)


@pytest.mark.asyncio
@pytest.mark.parametrize("message_type", ["start", "config"])
async def test_start_and_config_metadata_declare_server_control(connection, message_type):
    server, pipeline, session_data, websocket = connection(barge_in_enabled=None, barge_in_control=None)
    await receive(server, session_data, websocket, type=message_type,
                  metadata={"barge_in_enabled": False, "barge_in_control": "server"})
    await accept(server, pipeline, "t1")
    assert await is_silenced(server, session_data, websocket)
