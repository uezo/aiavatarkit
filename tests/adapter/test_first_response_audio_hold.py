import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from aiavatar.adapter.barge_in import FirstResponseAudioHold
from aiavatar.adapter.models import AIAvatarResponse
from aiavatar.sts.deferred_answer import _Resume
from aiavatar.sts.models import STSRequest, STSResponse


CHANNEL = "websocket"
SESSION = "session"


class FakePipeline:
    def __init__(self):
        self.barge_in_enabled = True
        self.vad = SimpleNamespace(
            recording_sessions={}, on_recording_started_min_duration=1.5,
            get_session_data=lambda _session_id, key: self.barge_in_enabled if key == "barge_in_enabled" else None,
        )

    def on_accepted(self, callback=None, *, channels=None):
        def register(handler):
            self.accepted = handler
            self.channels = channels
            return handler

        return register if callback is None else register(callback)

    def on_response(self, handler, *, channels):
        self.pipeline_response = handler
        return handler

    def on_finalize(self, handler):
        self.finalize = handler
        return handler

    def on_shutdown(self, handler):
        self.shutdown = handler
        return handler

    def start_recording(self, session_id=SESSION, *, duration=0.3, silence=0.0):
        recording = SimpleNamespace(
            recording_id=f"recording-{session_id}", record_duration=duration, silence_duration=silence,
            is_recording=True, on_recording_started_triggered=False, pending_speech_tasks={},
        )
        self.vad.recording_sessions[session_id] = recording
        return recording


class FakeAdapter:
    def __init__(self, sts):
        self.sts = sts
        self.channel = CHANNEL

    def on_response(self, handler):
        self.prepare_response = handler
        return handler

    async def observe(self, event, request):
        fields = dict(type=event, session_id=request.session_id, transaction_id=request.transaction_id)
        await self.prepare_response(AIAvatarResponse(**fields), STSResponse(**fields))

    async def accept(self, **fields):
        request = STSRequest(session_id=SESSION, channel=CHANNEL, **fields)
        await self.sts.accepted(request)
        await self.observe("accepted", request)
        return request

    async def prepare_audio(self, request, *, tag="answer", audio=b"wave", guardrail=False):
        fields = dict(
            type="chunk", session_id=request.session_id, transaction_id=request.transaction_id,
            voice_text="Hello.", voice_text_tag=tag, audio_data=audio,
            metadata={"is_guardrail_triggered": guardrail},
        )
        await self.prepare_response(AIAvatarResponse(**fields), STSResponse(**fields))


@pytest.fixture
def hold():
    sts = FakePipeline()
    adapter = FakeAdapter(sts)
    FirstResponseAudioHold().bind(adapter)
    return sts, adapter


@asynccontextmanager
async def running(coroutine):
    task = asyncio.create_task(coroutine)
    try:
        await asyncio.sleep(0)
        yield task
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_ack_and_later_audio_pass_through_first_answer_hold(hold):
    sts, adapter = hold
    request = await adapter.accept(audio_duration=0.3)
    recording = sts.start_recording()

    async with asyncio.timeout(0.5):
        assert sts.channels == CHANNEL
        await adapter.prepare_audio(request, tag="ack")
        await adapter.prepare_audio(request, audio=None)
        await adapter.prepare_audio(request, guardrail=True)

        async with running(adapter.prepare_audio(request)) as first_answer:
            assert not first_answer.done()
            recording.is_recording = False
            await first_answer

        sts.start_recording()
        await adapter.prepare_audio(request)
        await sts.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("unsettled", ["pause", "vad-catching-up", "custom-trigger-pending"])
async def test_hold_waits_until_the_vad_settles_the_speech(hold, unsettled):
    sts, adapter = hold
    request = STSRequest(session_id=SESSION, channel=CHANNEL, audio_duration=0.3)
    # A slower upstream pipeline hook lets the WebSocket observe acceptance first.
    await adapter.observe("accepted", request)
    await sts.accepted(request)
    recording = sts.start_recording(duration=1.49)
    async with asyncio.timeout(1), running(adapter.prepare_audio(request)) as first_answer:
        assert not first_answer.done()
        if unsettled == "pause":
            recording.record_duration += 2.0
            recording.silence_duration += 2.0
        elif unsettled == "custom-trigger-pending":
            recording.record_duration += 2.0
        # The hold must outlast the 0.01-second gap to the nominal speech threshold.
        await asyncio.sleep(0.05)
        assert not first_answer.done()
        recording.on_recording_started_triggered = True
        await first_answer


@pytest.mark.asyncio
async def test_a_confirmed_barge_in_mutes_before_the_audio_goes(hold):
    sts, adapter = hold
    request = await adapter.accept(audio_duration=0.3)
    recording = sts.start_recording()
    events, mute_tasks = [], []
    confirm = False

    async def mute():
        events.append("muted")

    def get_session_data(_session_id, key):
        if confirm and not recording.on_recording_started_triggered:
            # Like the VAD, set the flag and schedule the mute callback in one step,
            # right before the hold checks the flag.
            recording.on_recording_started_triggered = True
            mute_tasks.append(asyncio.get_running_loop().create_task(mute()))
        return True if key == "barge_in_enabled" else None

    sts.vad.get_session_data = get_session_data

    async def deliver():
        await adapter.prepare_audio(request)
        events.append("delivered")

    async with asyncio.timeout(0.5), running(deliver()) as first_answer:
        assert not first_answer.done()
        confirm = True
        await first_answer
        await asyncio.gather(*mute_tasks)
    assert events == ["muted", "delivered"]


@pytest.mark.asyncio
@pytest.mark.parametrize("release", [
    "confirmed-voice", "recording-ends", "barge-in-disabled",
    "canceled", "final", "finalize", "shutdown",
])
async def test_an_early_boundary_releases_held_audio(hold, release):
    sts, adapter = hold
    request = await adapter.accept(audio_duration=0.3)
    recording = sts.start_recording()
    async with asyncio.timeout(0.5), running(adapter.prepare_audio(request)) as first_answer:
        assert not first_answer.done()
        if release == "confirmed-voice":
            recording.on_recording_started_triggered = True
        elif release == "recording-ends":
            recording.is_recording = False
        elif release == "barge-in-disabled":
            sts.barge_in_enabled = False
        elif release in ("canceled", "final"):
            await adapter.observe(release, request)
        elif release == "finalize":
            await sts.finalize(SESSION)
        else:
            await sts.shutdown()
        await first_answer


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["discarded", "accepted"])
@pytest.mark.parametrize("timing", ["during-recording", "after-recording", "overlapping-recordings"])
async def test_short_recording_can_still_supersede_held_audio_after_reset(hold, outcome, timing):
    sts, adapter = hold
    request = await adapter.accept(audio_duration=0.3)
    recording = sts.start_recording()
    recording_id = recording.recording_id
    finish_dispatch = asyncio.Event()

    def dispatch_and_reset(dispatch):
        recording.pending_speech_tasks[recording_id] = dispatch
        recording.recording_id = None
        recording.is_recording = False

    async with asyncio.timeout(1), running(finish_dispatch.wait()) as dispatch:
        if timing == "after-recording":
            dispatch_and_reset(dispatch)
        async with running(adapter.prepare_audio(request)) as first_answer:
            assert not first_answer.done()
            if timing == "overlapping-recordings":
                previous_decision = asyncio.get_running_loop().create_future()
                dispatch_and_reset(previous_decision)
                # The user speaks again before the gate discards their first utterance.
                recording.is_recording = True
                recording.recording_id = "next-recording"
                previous_decision.set_result(None)
                recording.pending_speech_tasks.pop(recording_id)
                recording_id = recording.recording_id
                await asyncio.sleep(0.05)
                assert not first_answer.done()
            if timing != "after-recording":
                dispatch_and_reset(dispatch)
            await asyncio.sleep(0.05)
            assert not first_answer.done()

            if outcome == "accepted":
                next_request = STSRequest(
                    session_id=SESSION, channel=CHANNEL, audio_duration=0.2,
                    metadata={"recording_id": recording_id},
                )
                await sts.accepted(next_request)
            if outcome == "discarded" or timing == "after-recording":
                finish_dispatch.set()
                await dispatch
                recording.pending_speech_tasks.pop(recording_id, None)
            if outcome == "accepted":
                # The WebSocket can still deliver the old transaction until it handles accepted.
                await asyncio.sleep(0.05)
                assert not first_answer.done()
                await adapter.observe("accepted", next_request)
            await first_answer


@pytest.mark.asyncio
async def test_answer_does_not_wait_for_its_own_recording_dispatch(hold):
    sts, adapter = hold
    recording = sts.start_recording()
    recording_id = recording.recording_id
    async with asyncio.timeout(0.5), running(asyncio.Event().wait()) as dispatch:
        recording.pending_speech_tasks[recording_id] = dispatch
        recording.is_recording = False
        recording.recording_id = None
        request = await adapter.accept(audio_duration=0.3, metadata={"recording_id": recording_id})
        await adapter.prepare_audio(request)


@pytest.mark.asyncio
@pytest.mark.parametrize("audio_after_pipeline_accept", [False, True], ids=["already-held", "arriving"])
async def test_text_invoke_supersedes_held_audio_when_the_adapter_accepts_it(hold, audio_after_pipeline_accept):
    sts, adapter = hold
    request = await adapter.accept(audio_duration=0.3)
    sts.start_recording()
    typed = STSRequest(type="invoke", session_id=SESSION, channel=CHANNEL, text="Follow-up")
    if audio_after_pipeline_accept:
        await sts.accepted(typed)
    async with asyncio.timeout(0.5), running(adapter.prepare_audio(request)) as first_answer:
        if not audio_after_pipeline_accept:
            await sts.accepted(typed)
        await asyncio.sleep(0.05)
        assert not first_answer.done()
        await adapter.observe("accepted", typed)
        await first_answer
        await adapter.prepare_audio(typed)


@pytest.mark.asyncio
async def test_late_pipeline_acceptance_of_superseded_request_does_not_strand_current_audio(hold):
    sts, adapter = hold
    previous = STSRequest(session_id=SESSION, channel=CHANNEL, audio_duration=0.3)
    await adapter.observe("accepted", previous)
    current = await adapter.accept(audio_duration=0.3)
    recording = sts.start_recording()
    async with asyncio.timeout(0.5), running(adapter.prepare_audio(current)) as answer:
        assert not answer.done()
        # The first request's slow on_accepted hook completes after the second request's.
        await sts.accepted(previous)
        recording.is_recording = False
        await answer


@pytest.mark.asyncio
async def test_start_before_adapter_accepted_preserves_first_audio_hold(hold):
    sts, adapter = hold
    request = STSRequest(session_id=SESSION, channel=CHANNEL, audio_duration=0.3)
    await sts.accepted(request)
    await adapter.observe("start", request)
    await adapter.observe("accepted", request)
    recording = sts.start_recording()
    async with asyncio.timeout(0.5), running(adapter.prepare_audio(request)) as answer:
        assert not answer.done()
        recording.is_recording = False
        await answer


@pytest.mark.asyncio
async def test_filtered_terminal_response_clears_an_unfinished_handoff(hold):
    sts, adapter = hold
    current = await adapter.accept(audio_duration=0.3)
    recording = sts.start_recording()
    later = STSRequest(session_id=SESSION, channel=CHANNEL, audio_duration=0.2)
    async with asyncio.timeout(0.5), running(adapter.prepare_audio(current)) as first_answer:
        await sts.accepted(later)
        recording.is_recording = False
        await asyncio.sleep(0.05)
        assert not first_answer.done()
        await sts.pipeline_response(later, STSResponse(
            type="canceled", session_id=SESSION, transaction_id=later.transaction_id,
        ))
        await first_answer


@pytest.mark.asyncio
@pytest.mark.parametrize("barge_in_enabled", [False, None], ids=["disabled", "unset"])
async def test_vad_request_passes_immediately_without_barge_in(hold, barge_in_enabled):
    sts, adapter = hold
    sts.barge_in_enabled = barge_in_enabled
    request = await adapter.accept(audio_duration=0.3)
    sts.start_recording()
    async with asyncio.timeout(0.5):
        await adapter.prepare_audio(request)


@pytest.mark.asyncio
@pytest.mark.parametrize(("fields", "held"), [
    pytest.param({"text": "Recognized speech", "audio_duration": 0.3}, True, id="vad-transcript"),
    pytest.param({"type": "invoke", "text": "Typed input"}, False, id="typed-invoke"),
    pytest.param({"type": "invoke", "audio_data": b"wave"}, False, id="audio-invoke"),
    pytest.param({"type": "invoke", "metadata": {"deferred_answer": True}}, False, id="client-metadata"),
    pytest.param({"type": "invoke", "metadata": {"deferred_answer": _Resume("source", 0.0)}}, True, id="resume"),
])
async def test_default_request_selection(hold, fields, held):
    sts, adapter = hold
    request = await adapter.accept(**fields)
    recording = sts.start_recording()
    async with asyncio.timeout(0.5), running(adapter.prepare_audio(request)) as first_answer:
        assert first_answer.done() is not held
        recording.is_recording = False
        await first_answer


@pytest.mark.asyncio
@pytest.mark.parametrize(("fields", "held"), [
    pytest.param({"type": "invoke", "text": "Scheduled", "metadata": {"scheduled": True}}, True, id="opt-in"),
    pytest.param({"audio_duration": 0.3}, False, id="excluded-vad"),
])
async def test_applies_to_replaces_the_default_selection(fields, held):
    sts = FakePipeline()
    adapter = FakeAdapter(sts)
    FirstResponseAudioHold(applies_to=lambda request: (request.metadata or {}).get("scheduled")).bind(adapter)
    request = await adapter.accept(**fields)
    recording = sts.start_recording()
    async with asyncio.timeout(0.5), running(adapter.prepare_audio(request)) as first_answer:
        assert first_answer.done() is not held
        recording.is_recording = False
        await first_answer


@pytest.mark.asyncio
async def test_falsy_applies_to_is_still_used():
    class NoRequests:
        """A condition that is falsy, like an empty allowlist."""

        def __call__(self, _request):
            return False

        def __len__(self):
            return 0

    sts = FakePipeline()
    adapter = FakeAdapter(sts)
    FirstResponseAudioHold(applies_to=NoRequests()).bind(adapter)
    request = await adapter.accept(audio_duration=0.3)
    sts.start_recording()
    async with running(adapter.prepare_audio(request)) as first_answer:
        assert first_answer.done()
        await first_answer


def test_hold_registers_hooks_only_when_bound_once():
    sts = FakePipeline()
    audio_hold = FirstResponseAudioHold()
    assert not hasattr(sts, "accepted")

    audio_hold.bind(FakeAdapter(sts))
    assert sts.channels == CHANNEL
    with pytest.raises(RuntimeError, match="already bound"):
        audio_hold.bind(FakeAdapter(FakePipeline()))
