"""Azure and Amazon Transcribe recognition streams with fake SDK objects.

The engines take their SDK through methods that these tests replace, so the SDKs do not
need to be installed. No network, providers, files or credentials are used.
"""

import asyncio
import threading
from types import SimpleNamespace

import pytest

from aiavatar.sts.vad.stream_recognition import amazon_transcribe as amazon_module
from aiavatar.sts.vad.stream_recognition import azure as azure_module
from aiavatar.sts.vad.stream_recognition.amazon_transcribe import AmazonTranscribeStreamRecognitionEngine
from aiavatar.sts.vad.stream_recognition.azure import AzureStreamRecognitionEngine


ONE_SECOND = b"\x00\x00" * 16000  # 16 kHz, mono PCM16
HALF_SECOND = b"\x00\x00" * 8000


async def until(condition, timeout=2.0):
    async def poll():
        while not condition():
            await asyncio.sleep(0.001)
    await asyncio.wait_for(poll(), timeout=timeout)


def fields(result):
    return (result.phrase_id, result.text, result.is_final, result.start, result.end)


class Receiver:
    """The handlers a detector gives to a stream."""

    def __init__(self):
        self.results = []
        self.errors = []

    async def on_result(self, result):
        self.results.append(result)

    async def on_error(self, error):
        self.errors.append(error)


# Azure

AZURE_SDK = SimpleNamespace(
    ResultReason=SimpleNamespace(RecognizedSpeech="RecognizedSpeech", NoMatch="NoMatch"),
    CancellationReason=SimpleNamespace(Error="Error", EndOfStream="EndOfStream"),
)


class Signal:
    def __init__(self):
        self.handlers = []

    def connect(self, handler):
        self.handlers.append(handler)

    def fire(self, evt):
        for handler in self.handlers:
            handler(evt)


class FakeRecognizer:
    def __init__(self):
        self.recognizing = Signal()
        self.recognized = Signal()
        self.canceled = Signal()
        self.started = threading.Event()
        self.stopped = threading.Event()

    def start_continuous_recognition(self):
        self.started.set()

    def stop_continuous_recognition(self):
        self.stopped.set()


class FakePushStream:
    def __init__(self):
        self.audio = bytearray()
        self.closed = False

    def write(self, audio):
        self.audio.extend(audio)

    def close(self):
        self.closed = True


class FakeAzureEngine(AzureStreamRecognitionEngine):
    def __init__(self):
        super().__init__(azure_subscription_key="key", azure_region="region")
        self.created = []

    def _import_sdk(self):
        return AZURE_SDK

    def create_recognizer(self, sample_rate, channels):
        recognizer, push_stream = FakeRecognizer(), FakePushStream()
        self.created.append((recognizer, push_stream))
        return recognizer, push_stream


def azure_event(text, start, duration, reason="RecognizedSpeech"):
    return SimpleNamespace(result=SimpleNamespace(
        reason=reason, text=text, offset=int(start * 10_000_000), duration=int(duration * 10_000_000),
    ))


async def fire(signal, evt):
    """Fire the SDK event on another thread, as the SDK does."""
    await asyncio.to_thread(signal.fire, evt)


@pytest.mark.asyncio
async def test_azure_results_carry_phrases_and_times():
    engine = FakeAzureEngine()
    receiver = Receiver()
    stream = engine.open_stream("s", sample_rate=16000, channels=1, on_result=receiver.on_result, on_error=receiver.on_error)
    recognizer, push_stream = engine.created[0]
    stream.send(ONE_SECOND)
    assert bytes(push_stream.audio) == ONE_SECOND
    await until(recognizer.started.is_set)

    await fire(recognizer.recognizing, azure_event("こん", 0.5, 0.2))
    await fire(recognizer.recognized, azure_event("こんにちは", 0.5, 0.4))
    await fire(recognizer.recognizing, azure_event("次", 1.2, 0.1))
    await fire(recognizer.recognized, azure_event("", 1.2, 0.3, reason="NoMatch"))
    await until(lambda: len(receiver.results) == 4)
    assert [fields(result) for result in receiver.results] == [
        ("1-0", "こん", False, pytest.approx(0.5), pytest.approx(0.7)),
        ("1-0", "こんにちは", True, pytest.approx(0.5), pytest.approx(0.9)),
        ("1-1", "次", False, pytest.approx(1.2), pytest.approx(1.3)),
        ("1-1", "", True, pytest.approx(1.2), pytest.approx(1.5)),
    ]

    await stream.close()
    assert push_stream.closed is True
    assert recognizer.stopped.is_set()
    await fire(recognizer.recognizing, azure_event("遅い", 2.0, 0.1))
    await asyncio.sleep(0.01)
    assert len(receiver.results) == 4


@pytest.mark.asyncio
async def test_azure_replaces_a_failed_recognizer_and_keeps_the_times(monkeypatch):
    monkeypatch.setattr(azure_module, "RETRY_DELAY_MIN", 0.0)
    engine = FakeAzureEngine()
    receiver = Receiver()
    stream = engine.open_stream("s", sample_rate=16000, channels=1, on_result=receiver.on_result, on_error=receiver.on_error)
    first, first_push = engine.created[0]
    stream.send(ONE_SECOND)

    canceled = SimpleNamespace(cancellation_details=SimpleNamespace(reason="Error", error_details="denied"))
    await fire(first.canceled, canceled)
    await until(lambda: receiver.errors)
    assert "denied" in str(receiver.errors[0])
    await until(first.stopped.is_set)
    assert first_push.closed is True

    # The next audio goes to a new recognizer, whose times start where that audio does.
    stream.send(HALF_SECOND)
    second, second_push = engine.created[1]
    assert bytes(second_push.audio) == HALF_SECOND
    await fire(second.recognized, azure_event("再開", 0.1, 0.2))
    await fire(first.recognizing, azure_event("古い", 0.0, 0.1))  # The old one is ignored.
    await until(lambda: receiver.results)
    await asyncio.sleep(0.01)
    assert [fields(result) for result in receiver.results] == [
        ("2-0", "再開", True, pytest.approx(1.1), pytest.approx(1.3)),
    ]
    await stream.close()


# Amazon Transcribe

class FakeOutputStream:
    def __init__(self):
        self.events = asyncio.Queue()

    def __aiter__(self):
        return self

    async def __anext__(self):
        event = await self.events.get()
        if event is None:
            raise StopAsyncIteration
        if isinstance(event, Exception):
            raise event
        return event


class FakeInputStream:
    def __init__(self, output_stream):
        self.output_stream = output_stream
        self.audio = bytearray()
        self.ended = False

    async def send_audio_event(self, audio_chunk):
        self.audio.extend(audio_chunk)

    async def end_stream(self):
        self.ended = True
        self.output_stream.events.put_nowait(None)


class FakeTranscription:
    def __init__(self):
        self.output_stream = FakeOutputStream()
        self.input_stream = FakeInputStream(self.output_stream)

    def give(self, result_id, text, start, end, partial=True):
        self.output_stream.events.put_nowait(SimpleNamespace(transcript=SimpleNamespace(results=[
            SimpleNamespace(
                result_id=result_id, start_time=start, end_time=end, is_partial=partial,
                alternatives=[SimpleNamespace(transcript=text)],
            ),
        ])))


class FakeAmazonEngine(AmazonTranscribeStreamRecognitionEngine):
    def __init__(self):
        super().__init__()
        self.transcriptions = []

    def _import_sdk(self):
        return object

    async def start_transcription(self, sample_rate):
        transcription = FakeTranscription()
        self.transcriptions.append(transcription)
        return transcription


def open_amazon_stream(engine, receiver):
    return engine.open_stream("s", sample_rate=16000, channels=1, on_result=receiver.on_result, on_error=receiver.on_error)


@pytest.mark.asyncio
async def test_amazon_results_carry_phrases_and_times():
    engine = FakeAmazonEngine()
    receiver = Receiver()
    stream = open_amazon_stream(engine, receiver)
    stream.send(ONE_SECOND)
    stream.send(HALF_SECOND)
    await until(lambda: engine.transcriptions and len(engine.transcriptions[0].input_stream.audio) == len(ONE_SECOND + HALF_SECOND))

    transcription = engine.transcriptions[0]
    transcription.give("r1", "こん", 0.2, 0.5)
    transcription.give("r1", "こんにちは", 0.2, 0.9, partial=False)
    await until(lambda: len(receiver.results) == 2)
    assert [fields(result) for result in receiver.results] == [
        ("1-r1", "こん", False, pytest.approx(0.2), pytest.approx(0.5)),
        ("1-r1", "こんにちは", True, pytest.approx(0.2), pytest.approx(0.9)),
    ]

    await stream.close()
    assert transcription.input_stream.ended is True
    assert stream.task.done()


@pytest.mark.asyncio
async def test_amazon_connects_again_when_the_service_ends_the_transcription():
    engine = FakeAmazonEngine()
    receiver = Receiver()
    stream = open_amazon_stream(engine, receiver)
    stream.send(ONE_SECOND)
    await until(lambda: engine.transcriptions and engine.transcriptions[0].input_stream.audio)
    engine.transcriptions[0].output_stream.events.put_nowait(None)  # The service ends it.
    await asyncio.sleep(0.01)

    stream.send(HALF_SECOND)  # Opens the next one, whose times start at 1.0.
    await until(lambda: len(engine.transcriptions) == 2)
    second = engine.transcriptions[1]
    second.give("r1", "再開", 0.1, 0.3, partial=False)
    await until(lambda: receiver.results)
    assert [fields(result) for result in receiver.results] == [
        ("2-r1", "再開", True, pytest.approx(1.1), pytest.approx(1.3)),
    ]
    assert receiver.errors == []
    await stream.close()


@pytest.mark.asyncio
async def test_amazon_reports_a_failure_and_drops_the_audio_while_it_waits(monkeypatch):
    monkeypatch.setattr(amazon_module, "RETRY_DELAY_MIN", 0.05)
    engine = FakeAmazonEngine()
    receiver = Receiver()
    stream = open_amazon_stream(engine, receiver)
    stream.send(ONE_SECOND)
    await until(lambda: engine.transcriptions and engine.transcriptions[0].input_stream.audio)

    engine.transcriptions[0].output_stream.events.put_nowait(RuntimeError("throttled"))
    await until(lambda: receiver.errors)
    assert str(receiver.errors[0]) == "throttled"
    stream.send(HALF_SECOND)  # Comes while the stream waits to connect again: dropped.
    await asyncio.sleep(0.1)
    assert len(engine.transcriptions) == 1

    stream.send(HALF_SECOND)  # Starts at 1.5 seconds.
    await until(lambda: len(engine.transcriptions) == 2)
    second = engine.transcriptions[1]
    second.give("r1", "戻った", 0.0, 0.2, partial=False)
    await until(lambda: receiver.results)
    assert fields(receiver.results[0]) == ("2-r1", "戻った", True, pytest.approx(1.5), pytest.approx(1.7))
    await stream.close()


@pytest.mark.asyncio
async def test_amazon_closes_at_once_while_it_waits_to_connect_again(monkeypatch):
    monkeypatch.setattr(amazon_module, "RETRY_DELAY_MIN", 60.0)
    engine = FakeAmazonEngine()
    receiver = Receiver()
    stream = open_amazon_stream(engine, receiver)
    stream.send(ONE_SECOND)
    await until(lambda: engine.transcriptions and engine.transcriptions[0].input_stream.audio)

    engine.transcriptions[0].output_stream.events.put_nowait(RuntimeError("throttled"))
    await until(lambda: receiver.errors)
    stream.send(HALF_SECOND)  # Dropped while it waits.
    # Shorter than both the delay and the time close() gives the stream to end.
    await asyncio.wait_for(stream.close(), timeout=0.5)
    assert stream.task.done()
    assert len(engine.transcriptions) == 1


@pytest.mark.asyncio
async def test_amazon_takes_mono_audio_only():
    engine = FakeAmazonEngine()
    receiver = Receiver()
    with pytest.raises(ValueError):
        engine.open_stream("s", sample_rate=16000, channels=2, on_result=receiver.on_result, on_error=receiver.on_error)
