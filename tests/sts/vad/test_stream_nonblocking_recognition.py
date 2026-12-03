"""Stream VAD turn ends that wait for a recognition without blocking process_samples.

While the turn end waits, later chunks pass the filters and the mute check, and wait in
the session. The turn then ends on the audio up to that point, and the chunks follow in order.
No audio models, providers, files or credentials are used.
"""

import asyncio
import struct
from types import SimpleNamespace

import pytest
import pytest_asyncio

from aiavatar.sts.vad.stream import SileroStreamSpeechDetector
from aiavatar.sts.vad.turn_end_gates import TurnEndDecision, TurnEndGate


VOICE = b"\x01\x00" * 1600  # 0.1 seconds at 16 kHz, mono PCM16
OTHER_VOICE = b"\x02\x00" * 1600
SILENCE = b"\x00\x00" * 1600


class Recognizer:
    """Answer the texts in order. While held, each recognition waits for release()."""

    def __init__(self, *texts, held=False):
        self.texts = texts
        self.inputs = []
        self.tasks = []  # The tasks that run the recognitions, to wait for them to end.
        self.released = asyncio.Event()
        if not held:
            self.released.set()

    def hold(self):
        self.released.clear()

    def release(self):
        self.released.set()

    async def recognize(self, session_id, data):
        self.inputs.append(data)
        self.tasks.append(asyncio.current_task())
        text = self.texts[len(self.inputs) - 1]
        await self.released.wait()
        return SimpleNamespace(text=text)


class FailingRecognizer(Recognizer):
    """Fail each recognition once it is released, as a provider error does."""

    async def recognize(self, session_id, data):
        await super().recognize(session_id, data)
        raise OSError("recognition failed")


class OneByOneRecognizer(Recognizer):
    """Hold each recognition until finish() is called for it, so they can end in any order."""

    def __init__(self, *texts):
        super().__init__(*texts)
        self.finished = [asyncio.Event() for _ in texts]

    async def recognize(self, session_id, data):
        finished = self.finished[len(self.inputs)]
        result = await super().recognize(session_id, data)
        await finished.wait()
        return result

    async def finish(self, index):
        """End the recognition of the call at the index, and wait until it is handled."""
        self.finished[index].set()
        await asyncio.wait_for(self.tasks[index], timeout=1)

    def release(self):
        super().release()
        for finished in self.finished:
            finished.set()


class TextRecordingGate(TurnEndGate):
    def __init__(self):
        self.texts = []

    async def should_end_turn(self, *, text=None, **kwargs):
        self.texts.append(text)
        return TurnEndDecision(should_end=True)


class EndingGate(TurnEndGate):
    """End the turn at once, in the background or not."""

    def __init__(self, run_in_background):
        self.run_in_background = run_in_background
        self.timeout = 1.0  # How long the turn holds while a background answer is pending.

    async def should_end_turn(self, **kwargs):
        return TurnEndDecision(should_end=True)


@pytest_asyncio.fixture
async def make_detector(monkeypatch):
    monkeypatch.setattr(SileroStreamSpeechDetector, "_init_silero_model", lambda *args: None)
    monkeypatch.setattr(SileroStreamSpeechDetector, "_create_vad_iterator", lambda *args: None)
    monkeypatch.setattr(
        SileroStreamSpeechDetector, "_detect_speech_silero",
        lambda self, data, session: any(data),
    )
    made = []

    def make(recognizer, **options):
        config = dict(segment_silence_threshold=0.1, silence_duration_threshold=0.2, min_duration=0.1)
        config.update(options)
        detector = SileroStreamSpeechDetector(speech_recognizer=recognizer, **config)
        detector.final = []

        @detector.on_speech_detected
        async def on_final(audio, text, metadata, duration, session_id):
            detector.final.append((text, duration))

        made.append((detector, recognizer))
        return detector

    yield make

    for detector, recognizer in made:
        recognizer.release()
        for session_id, session in list(detector.recording_sessions.items()):
            tasks = [
                session.pending_recognition_task, session.final_recognition,
                *session.pending_speech_tasks.values(),
            ]
            await asyncio.gather(*[task for task in tasks if task is not None], return_exceptions=True)
            await detector.finalize_session(session_id)


async def feed(detector, chunk):
    """Feed a chunk. It fails instead of hanging if the chunk waits for a recognition."""
    return await asyncio.wait_for(detector.process_samples(chunk, "s"), timeout=1)


async def until(condition):
    async def poll():
        while not condition():
            await asyncio.sleep(0)
    await asyncio.wait_for(poll(), timeout=1)


@pytest.mark.asyncio
async def test_chunks_wait_while_the_turn_end_waits_for_a_recognition(make_detector):
    recognizer = Recognizer("こんにちは", "続き", held=True)
    detector = make_detector(recognizer)
    voiced = []

    @detector.on_voiced
    async def on_voiced(session_id):
        voiced.append(session_id)

    await feed(detector, VOICE)
    await feed(detector, SILENCE)  # A segment starts the held recognition.
    await until(lambda: recognizer.inputs)
    assert await feed(detector, SILENCE) is True  # The turn end waits for it.
    session = detector.get_session("s")
    for chunk in (VOICE, SILENCE):  # The user goes on. These chunks wait.
        assert await feed(detector, chunk) is True
    assert session.record_duration == pytest.approx(0.3)
    assert voiced == ["s"]
    assert detector.final == []

    recognizer.release()
    await asyncio.wait_for(session.pending_recognition_task, timeout=1)
    # The turn ends on the audio up to the threshold.
    assert await feed(detector, SILENCE) is False
    await asyncio.sleep(0)
    assert detector.final == [("こんにちは", pytest.approx(0.1))]

    # The chunks that waited follow in order and start the next recording.
    assert await feed(detector, SILENCE) is True
    assert voiced == ["s", "s"]
    await asyncio.wait_for(session.pending_recognition_task, timeout=1)
    assert await feed(detector, SILENCE) is False
    await asyncio.sleep(0)
    assert detector.final == [("こんにちは", pytest.approx(0.1)), ("続き", pytest.approx(0.1))]


@pytest.mark.asyncio
@pytest.mark.parametrize("run_in_background", [True, False])
async def test_speech_kept_while_waiting_goes_on_with_the_turn_for_a_background_gate(
    make_detector, run_in_background
):
    recognizer = Recognizer("前半", "続き", held=True)
    detector = make_detector(recognizer, turn_end_gates=[EndingGate(run_in_background)])
    await feed(detector, VOICE)
    await feed(detector, SILENCE)  # A segment starts the held recognition.
    await until(lambda: recognizer.inputs)
    await feed(detector, SILENCE)  # The turn end waits for it.
    for chunk in (SILENCE, OTHER_VOICE):  # The user goes on before it finishes.
        assert await feed(detector, chunk) is True

    recognizer.release()
    await asyncio.wait_for(detector.get_session("s").pending_recognition_task, timeout=1)
    for _ in range(4):
        await feed(detector, SILENCE)
        await asyncio.sleep(0)  # Let a gate or a recognition in the background finish.

    if run_in_background:
        # The gate cannot answer before the kept chunks run, so the speech in them goes on
        # with the turn, as when the user resumes while the gate's answer is pending.
        assert detector.final == [("続き", pytest.approx(0.5))]
        assert VOICE in recognizer.inputs[1] and OTHER_VOICE in recognizer.inputs[1]
    else:
        assert detector.final == [("前半", pytest.approx(0.1)), ("続き", pytest.approx(0.1))]


@pytest.mark.asyncio
async def test_audio_that_arrives_while_muted_starts_no_turn_after_the_wait(make_detector):
    recognizer = Recognizer("前半", "続き", held=True)
    detector = make_detector(recognizer)
    await feed(detector, VOICE)
    await feed(detector, SILENCE)  # A segment starts the held recognition.
    await until(lambda: recognizer.inputs)
    await feed(detector, SILENCE)  # The turn end waits for it.
    detector.should_mute = lambda: True
    for chunk in (VOICE, SILENCE, SILENCE):  # These arrive while muted, and wait.
        assert await feed(detector, chunk) is True
    detector.should_mute = lambda: False

    recognizer.release()
    await asyncio.wait_for(detector.get_session("s").pending_recognition_task, timeout=1)
    for _ in range(4):
        await feed(detector, SILENCE)
        await asyncio.sleep(0)

    # The turn that waited ends, and the audio that arrived while muted starts no turn.
    assert detector.final == [("前半", pytest.approx(0.1))]
    assert len(recognizer.inputs) == 1


@pytest.mark.asyncio
async def test_volume_threshold_applies_to_the_kept_chunks(make_detector):
    loud = struct.pack("<h", 14000) * 1600
    quiet = struct.pack("<h", 100) * 1600  # Under -20 dB, though the model takes it as speech
    recognizer = Recognizer("前半", "後半", held=True)
    detector = make_detector(recognizer, volume_db_threshold=-20)
    voiced = []

    @detector.on_voiced
    async def on_voiced(session_id):
        voiced.append(session_id)

    await feed(detector, loud)
    await feed(detector, SILENCE)  # A segment starts the held recognition.
    await until(lambda: recognizer.inputs)
    await feed(detector, SILENCE)  # The turn end waits for it.
    for chunk in (loud, quiet, quiet):  # A recording starts, then quiet chunks follow.
        await feed(detector, chunk)

    recognizer.release()
    await asyncio.wait_for(detector.get_session("s").pending_recognition_task, timeout=1)
    assert await feed(detector, SILENCE) is False  # The first turn ends.
    await feed(detector, SILENCE)  # The kept chunks follow.

    assert len(voiced) == 2  # Only the loud chunks


@pytest.mark.asyncio
async def test_chunk_that_a_filter_holds_back_still_decides_the_turn_end(make_detector):
    held_back = b"\x03\x00" * 1600

    class HoldBack:
        """Hold back one kind of chunk, as a filter that buffers audio does."""

        def process(self, samples, session_id):
            return b"" if samples == held_back else samples

        def reset_session(self, session_id):
            pass

    recognizer = Recognizer("はい", held=True)
    detector = make_detector(recognizer, audio_filters=[HoldBack()])
    await feed(detector, VOICE)
    await feed(detector, SILENCE)  # A segment starts the held recognition.
    await until(lambda: recognizer.inputs)
    await feed(detector, SILENCE)  # The turn end waits for it.

    recognizer.release()
    await asyncio.wait_for(detector.get_session("s").pending_recognition_task, timeout=1)
    assert await feed(detector, held_back) is False
    await asyncio.sleep(0)
    assert detector.final == [("はい", pytest.approx(0.1))]


@pytest.mark.asyncio
async def test_silence_while_waiting_does_not_reach_max_duration(make_detector):
    recognizer = Recognizer("あ", held=True)
    gate = TextRecordingGate()
    detector = make_detector(
        recognizer, min_duration=0.3, min_text_length=2, max_duration=0.5, turn_end_gates=[gate],
    )
    await feed(detector, VOICE)
    await feed(detector, SILENCE)  # A segment starts the held recognition.
    await until(lambda: recognizer.inputs)
    for _ in range(4):  # The threshold, then silence past max duration.
        assert await feed(detector, SILENCE) is True

    recognizer.release()
    await asyncio.wait_for(detector.get_session("s").pending_recognition_task, timeout=1)
    assert await feed(detector, SILENCE) is False
    await asyncio.sleep(0)
    # Too short, as at the threshold: neither the gate nor max duration ends it.
    assert detector.final == []
    assert gate.texts == []


@pytest.mark.asyncio
async def test_recording_at_max_duration_ends_before_the_chunks_after_it(make_detector):
    recognizer = Recognizer("一つ目", "二つ目", held=True)
    detector = make_detector(recognizer, max_duration=0.5)
    partial = []

    @detector.on_speech_detecting
    async def on_partial(text, session):
        partial.append((text, session.recording_id))

    await feed(detector, VOICE)
    await feed(detector, SILENCE)  # A segment starts the held recognition.
    await until(lambda: recognizer.inputs)
    for _ in range(3):  # Max duration is reached and waits for the recognition.
        assert await feed(detector, VOICE) is True
    session = detector.get_session("s")
    first_id = session.recording_id
    for chunk in (VOICE, SILENCE, SILENCE):  # The next utterance waits.
        assert await feed(detector, chunk) is True
    # Still recording, so that DeferredAnswerScheduler does not resume meanwhile.
    assert session.is_recording
    assert session.recording_id == first_id

    recognizer.release()
    await asyncio.wait_for(session.pending_recognition_task, timeout=1)
    assert await feed(detector, SILENCE) is False
    assert await feed(detector, SILENCE) is True  # The next utterance waits for its recognition.
    second_id = session.recording_id
    await asyncio.wait_for(session.pending_recognition_task, timeout=1)
    assert await feed(detector, SILENCE) is False
    await asyncio.sleep(0)

    assert detector.final == [("一つ目", pytest.approx(0.5)), ("二つ目", pytest.approx(0.1))]
    assert partial == [("一つ目", first_id), ("二つ目", second_id)]
    assert first_id != second_id


@pytest.mark.asyncio
async def test_cancelled_recognition_ends_the_turn_with_the_last_text(make_detector):
    recognizer = Recognizer("最初", "続き")
    detector = make_detector(recognizer, max_duration=0.5)
    session = detector.get_session("s")
    await feed(detector, VOICE)
    await feed(detector, SILENCE)  # A segment is recognized.
    await asyncio.wait_for(session.pending_recognition_task, timeout=1)
    recognizer.hold()
    await feed(detector, VOICE)
    await feed(detector, SILENCE)  # Another segment starts the held recognition.
    await until(lambda: len(recognizer.inputs) == 2)
    assert await feed(detector, VOICE) is True  # Max duration waits for it.

    recognition = session.pending_recognition_task
    recognition.cancel()
    await asyncio.gather(recognition, return_exceptions=True)
    assert await feed(detector, SILENCE) is False
    await asyncio.sleep(0)
    assert detector.final == [("最初", pytest.approx(0.5))]


@pytest.mark.asyncio
async def test_whole_recording_recognition_that_ends_cancelled_closes_the_turn(make_detector):
    class CancelledFirst(Recognizer):
        """End the first recognition with CancelledError, as a provider's own task can."""

        async def recognize(self, session_id, data):
            result = await super().recognize(session_id, data)
            if len(self.inputs) == 1:
                raise asyncio.CancelledError
            return result

    recognizer = CancelledFirst("消えた発話", "次の発話")
    detector = make_detector(recognizer, segment_silence_threshold=10.0)
    for chunk in (VOICE, SILENCE, SILENCE):  # The turn end recognizes the whole recording.
        await feed(detector, chunk)
    recognition = detector.get_session("s").final_recognition
    await asyncio.wait_for(asyncio.gather(recognition, return_exceptions=True), timeout=1)
    # The turn closes without a text, as when the recognition fails, and nothing raises.
    assert await feed(detector, SILENCE) is False

    for chunk in (VOICE, SILENCE, SILENCE):  # The next utterance goes through.
        await feed(detector, chunk)
    await asyncio.wait_for(detector.get_session("s").final_recognition, timeout=1)
    assert await feed(detector, SILENCE) is False
    await asyncio.sleep(0)
    assert detector.final == [("次の発話", pytest.approx(0.1))]


@pytest.mark.asyncio
async def test_recording_started_handlers_run_before_the_turn_end(make_detector):
    recognizer = Recognizer("はい", held=True)
    detector = make_detector(recognizer, on_recording_started_min_duration=10.0)
    events = []

    @detector.on_recording_started
    async def on_recording_started(session_id):
        events.append("recording_started")

    async def feed_and_log(chunk):
        # Not through feed(): wait_for() would add a task step of its own on Python 3.11.
        events.append(("returned", await detector.process_samples(chunk, "s")))

    await feed(detector, VOICE)
    await feed(detector, SILENCE)  # A segment starts the held recognition.
    await until(lambda: recognizer.inputs)
    assert await feed(detector, SILENCE) is True  # The turn end waits for it.

    # The recognition, which fires on_recording_started with its text, and the
    # next chunk run in the same loop iteration.
    recognizer.release()
    await asyncio.wait_for(asyncio.create_task(feed_and_log(SILENCE)), timeout=1)
    await asyncio.sleep(0)

    # Adapters act on False, as the WebSocket adapter ends its barge-in mute, so
    # the handlers come first, as when the turn end awaited the recognition.
    assert events == ["recording_started", ("returned", False)]
    assert detector.final == [("はい", pytest.approx(0.1))]


@pytest.mark.asyncio
async def test_whole_recording_text_is_used_only_for_the_turn_end(make_detector):
    recognizer = Recognizer("こんにちは", held=True)
    gate = TextRecordingGate()
    detector = make_detector(
        recognizer, segment_silence_threshold=10.0, turn_end_gates=[gate],
        on_recording_started_min_duration=10.0,
    )
    started = []

    @detector.on_recording_started
    async def on_recording_started(session_id):
        started.append(session_id)

    # The gate passes at the threshold, and then the whole recording is recognized.
    for chunk in (VOICE, SILENCE, SILENCE):
        assert await feed(detector, chunk) is True
    assert gate.texts == [None]
    await until(lambda: recognizer.inputs)
    assert await feed(detector, SILENCE) is True  # The turn end waits for it.

    recognizer.release()
    await asyncio.wait_for(detector.get_session("s").final_recognition, timeout=1)
    assert await feed(detector, SILENCE) is False
    await asyncio.sleep(0)

    assert detector.final == [("こんにちは", pytest.approx(0.1))]
    # The gate is not asked again, and the text does not fire on_recording_started.
    assert gate.texts == [None]
    assert started == []
    assert len(recognizer.inputs) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["reset_session_audio_state", "delete_session", "finalize_session"])
async def test_session_end_drops_the_turn_end_that_waits(make_detector, boundary):
    recognizer = Recognizer("古い発話", held=True)
    detector = make_detector(recognizer, max_duration=0.4)
    await feed(detector, VOICE)
    await feed(detector, SILENCE)  # A segment starts the held recognition.
    await until(lambda: recognizer.inputs)
    for chunk in (VOICE, VOICE, SILENCE):  # Max duration waits for it, and so does the next chunk.
        assert await feed(detector, chunk) is True
    recognition = detector.get_session("s").pending_recognition_task

    ended = getattr(detector, boundary)("s")
    if boundary == "finalize_session":
        await ended
    recognizer.release()
    await asyncio.gather(recognition, return_exceptions=True)
    for _ in range(3):  # The same session ID goes on, as a reconnecting client does.
        assert await feed(detector, SILENCE) is False
    await asyncio.sleep(0)

    assert detector.final == []


@pytest.mark.asyncio
async def test_session_end_stops_a_call_that_takes_the_kept_chunks(make_detector):
    recognizer = Recognizer("前半", "古い続き", held=True)
    detector = make_detector(recognizer, max_duration=0.4)
    paused, resume = asyncio.Event(), asyncio.Event()

    await feed(detector, VOICE)
    await feed(detector, SILENCE)  # A segment starts the held recognition.
    await until(lambda: recognizer.inputs)
    await feed(detector, SILENCE)  # The turn end waits for it.
    for chunk in (VOICE, SILENCE, VOICE, VOICE):  # The next utterance, up to max duration, waits.
        await feed(detector, chunk)
    old = detector.get_session("s")
    recognizer.release()
    await asyncio.wait_for(old.pending_recognition_task, timeout=1)
    assert await feed(detector, SILENCE) is False  # The first turn ends.

    @detector.on_voiced
    async def on_voiced(session_id):
        if not paused.is_set():
            paused.set()
            await resume.wait()  # The client disconnects here.
        await asyncio.sleep(0)  # As a socket write does, which lets a recognition finish.

    taking = asyncio.create_task(detector.process_samples(SILENCE, "s"))
    await asyncio.wait_for(paused.wait(), timeout=1)
    await detector.finalize_session("s")
    assert detector.get_session("s") is not old  # The client reconnects with the same ID.
    resume.set()
    await asyncio.wait_for(taking, timeout=1)
    await asyncio.sleep(0)

    # The old call stops after the chunk it was on, so the new connection gets nothing of it.
    assert detector.final == [("前半", pytest.approx(0.1))]


async def start_failing_recognitions(make_detector, recognition):
    """Start held recognitions that fail once released, as a provider error does."""
    recognizer = FailingRecognizer("古い発話", "続きの発話", held=True)
    if recognition == "whole recording":
        detector = make_detector(recognizer, segment_silence_threshold=10.0)
        chunks = (VOICE, SILENCE, SILENCE)  # The turn end recognizes the whole recording.
    else:
        detector = make_detector(recognizer)
        chunks = (VOICE, SILENCE)  # A segment starts the held recognition.
    if recognition == "overlapping segments":
        chunks *= 2  # The next segment starts another before the first ends.
    for chunk in chunks:
        await feed(detector, chunk)
    await until(lambda: len(recognizer.inputs) == chunks.count(VOICE))
    return detector, recognizer


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["delete_session", "finalize_session"])
@pytest.mark.parametrize("recognition", ["segment", "overlapping segments", "whole recording"])
async def test_recognitions_of_an_ended_session_report_no_error(make_detector, recognition, boundary):
    detector, recognizer = await start_failing_recognitions(make_detector, recognition)
    errors = []

    @detector.on_speech_recognition_error
    async def on_error(error, session_id):
        errors.append(error)

    ended = getattr(detector, boundary)("s")
    if boundary == "finalize_session":
        await ended
    detector.get_session("s")  # A client reconnects with the same session ID.
    recognizer.release()  # The old recognitions fail now.
    await asyncio.wait_for(asyncio.gather(*recognizer.tasks, return_exceptions=True), timeout=1)
    # Their errors belong to the session that ended, so the new client gets none of them.
    assert errors == []


@pytest.mark.asyncio
@pytest.mark.parametrize("recognition", ["segment", "whole recording"])
async def test_error_hook_that_ends_the_session_runs_to_the_end(make_detector, recognition):
    detector, recognizer = await start_failing_recognitions(make_detector, recognition)
    steps = []

    @detector.on_speech_recognition_error
    async def end_session(error, session_id):
        # It runs in the task of the recognition that failed.
        await detector.finalize_session(session_id)
        await asyncio.sleep(0)  # As closing the connection does after it.
        steps.append("closed")

    recognizer.release()
    await asyncio.wait_for(asyncio.gather(*recognizer.tasks, return_exceptions=True), timeout=1)
    assert steps == ["closed"]


@pytest.mark.asyncio
async def test_error_hook_that_resets_the_audio_state_runs_to_the_end(make_detector):
    # Only the whole recording: reset cancels segment recognition, and so a hook that runs in it.
    detector, recognizer = await start_failing_recognitions(make_detector, "whole recording")
    steps = []

    @detector.on_speech_recognition_error
    async def reset_audio(error, session_id):
        # It runs in the task of the recognition that failed.
        detector.reset_session_audio_state(session_id)
        await asyncio.sleep(0)  # As cleanup after it does.
        steps.append("reset")

    recognizer.release()
    await asyncio.wait_for(asyncio.gather(*recognizer.tasks, return_exceptions=True), timeout=1)
    assert steps == ["reset"]


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["reset_session_audio_state", "delete_session", "finalize_session"])
async def test_whole_recording_recognition_left_running_is_not_used(make_detector, boundary):
    recognizer = Recognizer("古い発話", "次の発話", held=True)
    detector = make_detector(recognizer, segment_silence_threshold=10.0)
    for chunk in (VOICE, SILENCE, SILENCE):  # The turn end recognizes the whole recording.
        await feed(detector, chunk)
    await until(lambda: recognizer.inputs)

    ended = getattr(detector, boundary)("s")  # It drops the turn end, and the recognition goes on.
    if boundary == "finalize_session":
        await ended
    for chunk in (VOICE, SILENCE, SILENCE):  # The next turn on the same session ID waits for its own.
        await feed(detector, chunk)
    await until(lambda: len(recognizer.inputs) == 2)
    recognizer.release()  # Both recognitions finish, the old one first.
    await asyncio.wait_for(asyncio.gather(*recognizer.tasks, return_exceptions=True), timeout=1)
    assert await feed(detector, SILENCE) is False
    await asyncio.sleep(0)

    assert detector.final == [("次の発話", pytest.approx(0.1))]


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", [
    "turn end", "reset_session", "reset_session_audio_state", "mute", "delete_session", "finalize_session",
])
async def test_segment_recognition_left_running_is_not_used_by_the_next_recording(make_detector, ending):
    recognizer = OneByOneRecognizer("古い発話", "古い発話の続き", "次の発話")
    detector = make_detector(recognizer)
    partial = []

    @detector.on_speech_detecting
    async def on_partial(text, session):
        partial.append(text)

    for chunk in (VOICE, SILENCE, VOICE, SILENCE):  # Two segments start two recognitions.
        await feed(detector, chunk)
    await until(lambda: len(recognizer.inputs) == 2)
    await recognizer.finish(1)  # The turn end waits only for the later one, which ends first.
    if ending == "turn end":
        assert await feed(detector, SILENCE) is False
    elif ending == "mute":
        detector.should_mute = lambda: True
        await feed(detector, SILENCE)
        detector.should_mute = lambda: False
    else:
        ended = getattr(detector, ending)("s")
        if ending == "finalize_session":
            await ended

    for chunk in (VOICE, SILENCE):  # The next recording on the same session ID starts its own.
        await feed(detector, chunk)
    await until(lambda: len(recognizer.inputs) == 3)
    await recognizer.finish(2)
    await recognizer.finish(0)  # The earlier one of the recording that ended finishes last.
    assert await feed(detector, SILENCE) is False
    await asyncio.sleep(0)

    assert partial == ["古い発話の続き", "次の発話"]
    ended_turn = [("古い発話の続き", pytest.approx(0.3))] if ending == "turn end" else []
    assert detector.final == ended_turn + [("次の発話", pytest.approx(0.1))]
