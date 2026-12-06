"""UnifiedStreamSpeechDetector with a fake recognition engine.

Silero VAD is replaced by "any nonzero byte is speech", and the engine by a stream that
records the audio and lets each test give the results. No audio models, providers, files
or credentials are used. Each chunk is 0.1 seconds, so chunk k covers [0.1k, 0.1(k+1)).
"""

import asyncio
import time

import pytest
import pytest_asyncio

from aiavatar.sts.vad.stream import SileroStreamSpeechDetector
from aiavatar.sts.vad.stream_recognition import (
    StreamRecognitionEngine,
    StreamRecognitionResult,
    StreamRecognitionStream,
)
from aiavatar.sts.vad.turn_end_gates import TurnEndDecision, TurnEndGate
from aiavatar.sts.vad.turn_taking_gates import TurnTakingDecision, TurnTakingGate
from aiavatar.sts.vad.unified_stream import UnifiedStreamSpeechDetector


VOICE = b"\x01\x00" * 1600  # 0.1 seconds at 16 kHz, mono PCM16
SILENCE = b"\x00\x00" * 1600


class FakeStream(StreamRecognitionStream):
    def __init__(self, session_id, on_result, on_error):
        self.session_id = session_id
        self.on_result = on_result
        self.on_error = on_error
        self.audio = bytearray()
        self.closed = False

    def send(self, audio):
        self.audio.extend(audio)

    async def close(self):
        self.closed = True

    async def result(self, phrase_id, text, start, end, final=False):
        """Deliver a result, as the engine does."""
        await self.on_result(StreamRecognitionResult(
            phrase_id=phrase_id, text=text, is_final=final, start=start, end=end,
        ))


class FakeEngine(StreamRecognitionEngine):
    def __init__(self, language="ja-JP"):
        super().__init__(language=language)
        self.streams = []

    def open_stream(self, session_id, *, sample_rate, channels, on_result, on_error):
        stream = FakeStream(session_id, on_result, on_error)
        self.streams.append(stream)
        return stream


class TextRecordingGate(TurnEndGate):
    def __init__(self):
        self.texts = []

    async def should_end_turn(self, *, text=None, **kwargs):
        self.texts.append(text)
        return TurnEndDecision(should_end=True)


class TextRecordingTurnTakingGate(TurnTakingGate):
    def __init__(self, take_turn):
        super().__init__(bypass_enabled=False)
        self.take_turn = take_turn
        self.texts = []

    async def should_take_turn(self, user_text, assistant_spoken_text, **kwargs):
        self.texts.append(user_text)
        return TurnTakingDecision(self.take_turn, None, "test")


@pytest_asyncio.fixture
async def make_detector(monkeypatch):
    monkeypatch.setattr(UnifiedStreamSpeechDetector, "_init_silero_model", lambda *args: None)
    monkeypatch.setattr(UnifiedStreamSpeechDetector, "_create_vad_iterator", lambda *args: None)
    monkeypatch.setattr(
        UnifiedStreamSpeechDetector, "_detect_speech_silero",
        lambda self, data, session: any(data),
    )
    made = []

    def make(engine=None, **options):
        config = dict(silence_duration_threshold=0.2, min_duration=0.05, final_wait_timeout=0.35)
        config.update(options)
        detector = UnifiedStreamSpeechDetector(engine=engine or FakeEngine(), **config)
        detector.final = []
        detector.metadata = []

        @detector.on_speech_detected
        async def on_final(audio, text, metadata, duration, session_id):
            detector.final.append((text, duration))
            detector.metadata.append(metadata)

        made.append(detector)
        return detector

    yield make

    for detector in made:
        for session_id, session in list(detector.recording_sessions.items()):
            tasks = [session.final_recognition, *session.pending_speech_tasks.values()]
            await asyncio.gather(*[task for task in tasks if task is not None], return_exceptions=True)
            await detector.finalize_session(session_id)
        await asyncio.gather(*detector._closing_streams, return_exceptions=True)


async def feed(detector, *chunks, session_id="s"):
    """Feed the chunks in order, and return what the last call returns."""
    for chunk in chunks:
        is_recording = await asyncio.wait_for(detector.process_samples(chunk, session_id), timeout=1)
    return is_recording


async def settle():
    """Let the tasks that a turn end starts, such as on_speech_detected, run."""
    for _ in range(3):
        await asyncio.sleep(0)


def stream_of(detector, session_id="s"):
    return detector.get_session(session_id).recognition_stream


@pytest.mark.asyncio
async def test_detector_is_a_silero_stream_detector(make_detector):
    detector = make_detector()
    assert isinstance(detector, SileroStreamSpeechDetector)
    assert detector.get_config()["final_wait_timeout"] == 0.35
    with pytest.raises(NotImplementedError):
        detector.set_speech_recognizer("s", object())


@pytest.mark.asyncio
async def test_turn_ends_at_the_silence_threshold_when_the_results_are_final(make_detector):
    detector = make_detector()
    await feed(detector, VOICE)
    stream = stream_of(detector)
    await stream.result("1", "こんにちは", 0.0, 0.1)
    await feed(detector, SILENCE)
    await stream.result("1", "こんにちは。", 0.0, 0.1, final=True)

    assert await feed(detector, SILENCE) is False
    await settle()
    assert detector.final == [("こんにちは。", pytest.approx(0.1))]


@pytest.mark.asyncio
async def test_turn_waits_for_the_final_results_after_the_silence_threshold(make_detector):
    detector = make_detector()
    await feed(detector, VOICE)
    stream = stream_of(detector)
    await stream.result("1", "こんにちは", 0.0, 0.1)

    # The silence reaches the threshold while the phrase is partial: the recording stays open.
    assert await feed(detector, SILENCE, SILENCE) is True
    assert await feed(detector, SILENCE) is True
    await settle()
    assert detector.final == []

    await stream.result("1", "こんにちは。", 0.0, 0.1, final=True)
    assert await feed(detector, SILENCE) is False
    await settle()
    assert detector.final == [("こんにちは。", pytest.approx(0.1))]


@pytest.mark.asyncio
async def test_turn_ends_with_the_partial_text_after_the_wait_times_out(make_detector):
    detector = make_detector(final_wait_timeout=0.15)
    await feed(detector, VOICE)
    await stream_of(detector).result("1", "こんにちは", 0.0, 0.1)

    assert await feed(detector, SILENCE, SILENCE, SILENCE) is True  # Waited 0.1 seconds.
    assert await feed(detector, SILENCE) is False  # Waited 0.2 seconds.
    await settle()
    assert detector.final == [("こんにちは", pytest.approx(0.1))]


@pytest.mark.asyncio
async def test_speech_during_the_wait_continues_the_turn(make_detector):
    detector = make_detector()
    await feed(detector, VOICE)
    stream = stream_of(detector)
    await stream.result("1", "今日は", 0.0, 0.1)
    assert await feed(detector, SILENCE, SILENCE) is True  # Waits for the final result.

    assert await feed(detector, VOICE) is True  # Chunk 3: the user goes on.
    await stream.result("1", "今日は", 0.0, 0.1, final=True)
    await stream.result("2", "いい天気", 0.3, 0.4)
    assert await feed(detector, SILENCE, SILENCE) is True  # The new phrase is partial.
    await settle()
    assert detector.final == []

    await stream.result("2", "いい天気", 0.3, 0.4, final=True)
    assert await feed(detector, SILENCE) is False
    await settle()
    assert [text for text, _ in detector.final] == ["今日はいい天気"]


@pytest.mark.asyncio
async def test_turn_waits_for_a_phrase_that_vad_heard_and_the_service_has_not_given(make_detector):
    # The user adds a phrase after a pause. The silence after it reaches the threshold before
    # the service gives the phrase, while the phrase before it is already final.
    detector = make_detector()
    await feed(detector, VOICE)  # Chunk 0.
    stream = stream_of(detector)
    await stream.result("1", "はい", 0.0, 0.1, final=True)
    await feed(detector, SILENCE, VOICE, VOICE, VOICE)  # Chunks 1-4: a pause, then the new phrase.
    assert await feed(detector, SILENCE, SILENCE) is True  # The threshold: it waits.
    await settle()
    assert detector.final == []

    await stream.result("2", "お願いします", 0.2, 0.5, final=True)
    assert await feed(detector, SILENCE) is False
    await settle()
    assert [text for text, _ in detector.final] == ["はいお願いします"]


@pytest.mark.asyncio
async def test_speech_that_vad_hears_just_past_the_final_phrase_does_not_hold_the_turn(make_detector):
    # VAD judges whole chunks, so it can hear speech a little past where the service ends the phrase.
    detector = make_detector()
    await feed(detector, VOICE, VOICE)  # Chunks 0-1: VAD hears speech until 0.2.
    await stream_of(detector).result("1", "はい", 0.0, 0.05, final=True)
    assert await feed(detector, SILENCE, SILENCE) is False  # The threshold ends the turn.
    await settle()
    assert [text for text, _ in detector.final] == ["はい"]


@pytest.mark.asyncio
async def test_speech_exactly_the_tolerance_past_the_final_phrase_does_not_hold_the_turn(make_detector):
    # 0.35 + 0.25 is below 0.8 - 0.2 in floats: the detector compares bytes of the clock instead.
    detector = make_detector()
    await feed(detector, *[VOICE] * 6)  # Chunks 0-5: VAD hears speech until 0.6.
    await stream_of(detector).result("1", "こんにちは", 0.0, 0.35, final=True)
    assert await feed(detector, SILENCE, SILENCE) is False  # The threshold ends the turn.
    await settle()
    assert [text for text, _ in detector.final] == ["こんにちは"]


@pytest.mark.asyncio
async def test_results_given_before_vad_starts_the_recording_are_in_its_text(make_detector):
    detector = make_detector()
    detecting = []

    @detector.on_speech_detecting
    async def on_speech_detecting(text, session):
        detecting.append(text)

    await feed(detector, SILENCE)  # Chunk 0. Not recording.
    await stream_of(detector).result("1", "あの", 0.05, 0.1)
    assert detecting == []

    await feed(detector, VOICE)  # Chunk 1 starts the recording, with chunk 0 as pre-roll.
    assert detector.get_session("s").last_recognized_text == "あの"
    assert detecting == ["あの"]


@pytest.mark.asyncio
async def test_phrases_that_end_before_the_recording_are_not_in_its_text(make_detector):
    detector = make_detector(preroll_buffer_count=2)
    await feed(detector, SILENCE, SILENCE, SILENCE)  # Chunks 0-2. Not recording.
    await stream_of(detector).result("1", "テレビ", 0.0, 0.1, final=True)

    await feed(detector, VOICE)  # Chunk 3. The pre-roll starts at chunk 2.
    assert detector.get_session("s").last_recognized_text is None


@pytest.mark.asyncio
async def test_late_results_of_an_ended_recording_are_not_used(make_detector):
    detector = make_detector(final_wait_timeout=0.15)
    detecting = []

    @detector.on_speech_detecting
    async def on_speech_detecting(text, session):
        detecting.append(text)

    await feed(detector, VOICE)
    stream = stream_of(detector)
    await stream.result("1", "前の", 0.0, 0.1)
    assert await feed(detector, SILENCE, SILENCE, SILENCE, SILENCE) is False  # Chunk 4 ends the turn.

    await stream.result("1", "前の発話", 0.0, 0.1, final=True)  # Too late.
    await feed(detector, VOICE)  # Chunk 5 starts the next recording.
    await stream.result("2", "次", 0.5, 0.6, final=True)
    assert await feed(detector, SILENCE, SILENCE) is False
    await settle()
    assert [text for text, _ in detector.final] == ["前の", "次"]
    assert detecting == ["前の", "次"]


@pytest.mark.asyncio
async def test_a_used_phrase_is_not_used_again_when_its_final_result_moves_it(make_detector):
    # The service can change the times of a phrase in its later results.
    detector = make_detector(final_wait_timeout=0.0)
    await feed(detector, VOICE)  # Chunk 0.
    stream = stream_of(detector)
    await stream.result("1", "こんにち", 0.03, 0.1)
    assert await feed(detector, SILENCE, SILENCE) is False  # Chunk 2 ends the turn with the partial text.

    await feed(detector, VOICE)  # Chunk 3 starts the next recording. The pre-roll includes chunk 0.
    await stream.result("1", "こんにちは", 0.11, 0.2, final=True)  # Starts after the partial result.
    await stream.result("2", "元気ですか", 0.3, 0.4, final=True)
    assert await feed(detector, SILENCE, SILENCE) is False
    await settle()
    assert [text for text, _ in detector.final] == ["こんにち", "元気ですか"]


@pytest.mark.asyncio
async def test_a_used_phrase_without_length_is_not_used_again(make_detector):
    detector = make_detector()
    await feed(detector, VOICE)  # Chunk 0.
    stream = stream_of(detector)
    await stream.result("1", "こんにちは", 0.05, 0.05, final=True)  # Starts and ends at 0.05.
    assert await feed(detector, SILENCE, SILENCE) is False  # Chunk 2 ends the turn.

    await feed(detector, VOICE)  # Chunk 3 starts the next recording. The pre-roll includes chunk 0.
    await stream.result("2", "元気ですか", 0.3, 0.4, final=True)
    assert await feed(detector, SILENCE, SILENCE) is False
    await settle()
    assert [text for text, _ in detector.final] == ["こんにちは", "元気ですか"]


@pytest.mark.asyncio
async def test_late_results_of_a_recording_dropped_as_too_short_are_not_used(make_detector):
    detector = make_detector(min_duration=0.2, final_wait_timeout=0.0)
    assert await feed(detector, VOICE, SILENCE, SILENCE) is False  # Chunk 2 drops it as too short.

    await feed(detector, VOICE)  # Chunk 3 starts the next recording. The pre-roll includes chunk 0.
    stream = stream_of(detector)
    await stream.result("1", "えっ", 0.0, 0.1, final=True)  # The dropped recording's.
    await stream.result("2", "元気ですか", 0.3, 0.4, final=True)
    assert await feed(detector, SILENCE, SILENCE) is False
    await settle()
    assert [text for text, _ in detector.final] == ["元気ですか"]


@pytest.mark.asyncio
async def test_a_result_that_moves_its_phrase_into_dropped_speech_takes_back_its_text(make_detector):
    detector = make_detector(min_duration=0.25, final_wait_timeout=0.0)
    assert await feed(detector, VOICE, VOICE, SILENCE, SILENCE) is False  # Chunk 3 drops it as too short.

    await feed(detector, VOICE, VOICE, VOICE)  # Chunks 4-6: the next recording.
    stream = stream_of(detector)
    await stream.result("1", "元気で", 0.21, 0.65)
    assert detector.get_session("s").last_recognized_text == "元気で"
    await stream.result("1", "", 0.19, 0.65, final=True)  # It starts in the dropped speech after all.
    assert detector.get_session("s").last_recognized_text is None

    assert await feed(detector, SILENCE, SILENCE) is True  # No text: the parent looks once more.
    await settle()
    assert await feed(detector, SILENCE) is False
    await settle()
    assert detector.final == []
    assert "1" not in detector.get_session("s").phrases


@pytest.mark.asyncio
async def test_a_phrase_that_starts_where_the_speech_of_a_dropped_recording_ends_is_used(make_detector):
    # 0.8 - 0.2 is 0.6000000000000001 in floats: the detector compares bytes of the clock instead.
    detector = make_detector(final_wait_timeout=0.0)
    await feed(detector, *[VOICE] * 6, SILENCE, SILENCE)  # Chunks 0-7: speech until 0.6, no text.
    await settle()
    assert await detector.process_samples(b"", "s") is False  # Dropped without text.

    await feed(detector, VOICE)  # Chunk 8 starts the next recording.
    await stream_of(detector).result("1", "元気ですか", 0.6, 0.9, final=True)
    assert await feed(detector, SILENCE, SILENCE) is False
    await settle()
    assert [text for text, _ in detector.final] == ["元気ですか"]


@pytest.mark.asyncio
async def test_a_phrase_given_after_a_turn_end_goes_to_the_next_recording(make_detector):
    # The service hears the next utterance start a little before VAD does, and the turn ends
    # in between. The phrase starts before the turn end, but the ended turn did not use it.
    detector = make_detector(preroll_buffer_count=2)
    await feed(detector, VOICE)  # Chunk 0.
    stream = stream_of(detector)
    await stream.result("1", "はい", 0.0, 0.1, final=True)
    assert await feed(detector, SILENCE, SILENCE) is False  # Chunks 1-2: the turn ends at 0.3.

    await feed(detector, VOICE)  # Chunk 3: VAD hears the next utterance. The pre-roll starts at 0.2.
    await stream.result("2", "もしもし", 0.25, 0.4, final=True)
    assert await feed(detector, SILENCE, SILENCE) is False
    await settle()
    assert [text for text, _ in detector.final] == ["はい", "もしもし"]


@pytest.mark.asyncio
async def test_a_late_phrase_in_the_speech_of_a_dispatched_turn_goes_to_the_next_recording(make_detector):
    # The service gives a short phrase that the user adds as a phrase of its own, and only after
    # the turn has ended without it: VAD heard it within SPEECH_END_TOLERANCE of the phrase before.
    detector = make_detector()
    await feed(detector, VOICE)  # Chunk 0.
    stream = stream_of(detector)
    await stream.result("1", "こんにちは", 0.0, 0.1, final=True)
    assert await feed(detector, SILENCE, VOICE, SILENCE, SILENCE) is False  # Chunk 4 ends the turn.

    await feed(detector, VOICE)  # Chunk 5 starts the next recording. The pre-roll includes chunk 2.
    await stream.result("2", "えっと", 0.2, 0.3, final=True)  # In the speech of the ended turn.
    await stream.result("3", "元気ですか", 0.5, 0.6, final=True)
    assert await feed(detector, SILENCE, SILENCE) is False
    await settle()
    assert [text for text, _ in detector.final] == ["こんにちは", "えっと元気ですか"]


@pytest.mark.asyncio
async def test_a_recording_without_text_is_dropped_after_the_wait(make_detector):
    detector = make_detector(final_wait_timeout=0.15)
    assert await feed(detector, VOICE, SILENCE, SILENCE, SILENCE) is True  # Waits for any result.

    # After the wait, the recording has no text. The parent looks for it once more.
    assert await feed(detector, SILENCE) is True
    await settle()
    assert await feed(detector, SILENCE) is False
    await settle()
    assert detector.final == []


@pytest.mark.asyncio
async def test_text_given_while_the_turn_end_looks_once_more_is_dispatched(make_detector):
    detector = make_detector(final_wait_timeout=0.0)
    # Chunk 2 ends the turn without text, and the parent looks for its text once more.
    for chunk in [VOICE, SILENCE, SILENCE]:
        assert await detector.process_samples(chunk, "s") is True
    await stream_of(detector).result("1", "こんにちは", 0.03, 0.1, final=True)
    await settle()
    assert await detector.process_samples(b"", "s") is False
    await settle()
    assert [text for text, _ in detector.final] == ["こんにちは"]


@pytest.mark.asyncio
async def test_text_taken_back_while_the_turn_end_looks_once_more_is_not_dispatched(make_detector):
    detector = make_detector(final_wait_timeout=0.0)
    # Chunk 2 ends the turn without text, and the parent looks for its text once more.
    for chunk in [VOICE, SILENCE, SILENCE]:
        assert await detector.process_samples(chunk, "s") is True
    stream = stream_of(detector)
    await stream.result("1", "こんにち", 0.03, 0.1)  # Arrives before the parent looks.
    await settle()
    await stream.result("1", "", 0.03, 0.1, final=True)  # The service takes it back.
    assert await detector.process_samples(b"", "s") is False  # The turn ends without text.
    await settle()
    assert detector.final == []


@pytest.mark.asyncio
async def test_a_phrase_in_audio_that_waits_for_a_turn_end_goes_to_the_next_recording(make_detector):
    detector = make_detector(final_wait_timeout=0.0)
    # Chunk 2 ends the turn without text, and the parent looks for its text once more. Chunk 3
    # waits until then.
    for chunk in [VOICE, SILENCE, SILENCE, VOICE]:
        assert await detector.process_samples(chunk, "s") is True
    await stream_of(detector).result("1", "元気ですか", 0.31, 0.39, final=True)  # In chunk 3.
    await settle()
    assert await detector.process_samples(b"", "s") is False  # The turn ends without text.
    await settle()
    assert detector.final == []

    assert await detector.process_samples(b"", "s") is True  # Chunk 3 starts the next recording.
    assert await feed(detector, SILENCE, SILENCE) is False
    await settle()
    assert [text for text, _ in detector.final] == ["元気ですか"]


@pytest.mark.asyncio
async def test_phrases_given_for_audio_that_waits_are_in_the_text_once_vad_takes_it(make_detector):
    detector = make_detector(final_wait_timeout=0.0)
    # Chunk 2 ends the turn without text, and the parent looks for its text once more. Chunks 3
    # and 4 wait until then.
    for chunk in [VOICE, SILENCE, SILENCE, VOICE, VOICE]:
        assert await detector.process_samples(chunk, "s") is True
    stream = stream_of(detector)
    await stream.result("1", "こんにちは", 0.31, 0.39, final=True)  # In chunk 3.
    await stream.result("2", "元気ですか", 0.41, 0.49, final=True)  # In chunk 4.
    await settle()
    assert await detector.process_samples(b"", "s") is False  # The turn ends without text.

    # Chunk 3 starts the next recording, and chunk 4 follows it in the same call.
    assert await detector.process_samples(b"", "s") is True
    assert await feed(detector, SILENCE, SILENCE) is False
    await settle()
    assert [text for text, _ in detector.final] == ["こんにちは元気ですか"]


@pytest.mark.asyncio
async def test_turn_end_gates_see_the_final_text(make_detector):
    gate = TextRecordingGate()
    detector = make_detector(turn_end_gates=[gate])
    await feed(detector, VOICE)
    stream = stream_of(detector)
    await stream.result("1", "こんにち", 0.0, 0.1)
    assert await feed(detector, SILENCE, SILENCE) is True
    assert gate.texts == []  # The gates wait for the final results.

    await stream.result("1", "こんにちは。", 0.0, 0.1, final=True)
    assert await feed(detector, SILENCE) is False
    await settle()
    assert gate.texts == ["こんにちは。"]
    assert [text for text, _ in detector.final] == ["こんにちは。"]


@pytest.mark.asyncio
@pytest.mark.parametrize("take_turn", [True, False])
async def test_turn_taking_gate_decides_on_the_recognized_text(make_detector, take_turn):
    gate = TextRecordingTurnTakingGate(take_turn)
    detector = make_detector(turn_taking_gate=gate)
    await feed(detector, VOICE)
    await stream_of(detector).result("1", "うん", 0.0, 0.1, final=True)
    assert await feed(detector, SILENCE, SILENCE) is False
    await settle()
    assert gate.texts == ["うん"]
    assert [text for text, _ in detector.final] == (["うん"] if take_turn else [])


@pytest.mark.asyncio
async def test_recognized_text_can_start_the_recording_callbacks(make_detector):
    detector = make_detector()
    started = []
    speech_started = []

    @detector.on_recording_started
    async def on_recording_started(session_id):
        started.append(session_id)

    @detector.on_speech_started
    def on_speech_started(session_id, metadata):
        speech_started.append(session_id)

    await feed(detector, VOICE)
    await settle()
    assert speech_started == ["s"]
    assert started == []  # 0.1 seconds of speech and no text yet.

    await stream_of(detector).result("1", "はい", 0.0, 0.1)
    await settle()
    assert started == ["s"]


@pytest.mark.asyncio
async def test_max_duration_ends_the_turn_without_waiting(make_detector):
    detector = make_detector(max_duration=0.3)
    await feed(detector, VOICE)
    await stream_of(detector).result("1", "長い話", 0.0, 0.1)
    assert await feed(detector, VOICE, VOICE) is False  # Chunk 2 reaches max_duration.
    await settle()
    # Without a speech end, the duration is the whole recording.
    assert detector.final == [("長い話", pytest.approx(0.3))]


@pytest.mark.asyncio
async def test_max_duration_during_the_wait_ends_the_duration_at_the_speech_end(make_detector):
    # The speech end and the duration give the speech start, so the duration leaves out
    # the silence after the speech end, as at a silence-based turn end.
    detector = make_detector(max_duration=0.5)
    await feed(detector, VOICE)
    await stream_of(detector).result("1", "こんにちは", 0.0, 0.1)

    assert await feed(detector, SILENCE, SILENCE, SILENCE) is True  # Waits from chunk 2.
    assert await feed(detector, SILENCE) is False  # Chunk 4 reaches max_duration.
    await settle()
    assert detector.final == [("こんにちは", pytest.approx(0.1))]
    assert detector.metadata[0]["vad_performance"]["speech_end_at"] is not None


@pytest.mark.asyncio
async def test_a_phrase_used_at_max_duration_is_not_used_again(make_detector):
    detector = make_detector(max_duration=0.2)
    await feed(detector, VOICE)  # Chunk 0.
    stream = stream_of(detector)
    await stream.result("1", "こんにち", 0.0, 0.1)
    assert await feed(detector, VOICE) is False  # Chunk 1 reaches max_duration.

    await stream.result("1", "こんにちは", 0.1, 0.2, final=True)  # Starts after the partial result.
    assert await feed(detector, VOICE) is True  # Chunk 2 starts the next recording.
    await stream.result("2", "元気ですか", 0.2, 0.3, final=True)
    assert await feed(detector, SILENCE, SILENCE) is False
    await settle()
    assert [text for text, _ in detector.final] == ["こんにち", "元気ですか"]


@pytest.mark.asyncio
async def test_a_phrase_given_after_a_max_duration_cut_goes_to_the_next_recording(make_detector):
    # The user goes on speaking past max_duration. The service gives a phrase that started
    # before the cut only after it, and the next recording takes it.
    detector = make_detector(max_duration=0.3)
    await feed(detector, VOICE)  # Chunk 0.
    stream = stream_of(detector)
    await stream.result("1", "こんにちは", 0.0, 0.1, final=True)
    assert await feed(detector, VOICE, VOICE) is False  # Chunk 2 reaches max_duration.

    await feed(detector, VOICE)  # Chunk 3 starts the next recording.
    await stream.result("2", "元気ですか", 0.2, 0.4, final=True)  # Started before the cut.
    assert await feed(detector, SILENCE, SILENCE) is False
    await settle()
    assert [text for text, _ in detector.final] == ["こんにちは", "元気ですか"]


@pytest.mark.asyncio
async def test_a_phrase_right_after_a_used_phrase_is_used(make_detector):
    # Azure gives the end of a phrase as its start plus its length, which can come out a little
    # past the start of the next phrase.
    detector = make_detector(max_duration=0.3)
    await feed(detector, VOICE, VOICE)  # Chunks 0-1.
    stream = stream_of(detector)
    await stream.result("1", "こんにちは", 0.1, 0.1 + 0.2, final=True)  # Ends at 0.30000000000000004.
    assert await feed(detector, VOICE) is False  # Chunk 2 reaches max_duration.

    await feed(detector, VOICE)  # Chunk 3 starts the next recording.
    await stream.result("2", "元気ですか", 0.3, 0.4, final=True)
    assert await feed(detector, SILENCE, SILENCE) is False
    await settle()
    assert [text for text, _ in detector.final] == ["こんにちは", "元気ですか"]


@pytest.mark.asyncio
async def test_muted_audio_is_sent_as_silence_of_the_same_length(make_detector):
    detector = make_detector()
    detector.should_mute = lambda: True
    assert await feed(detector, VOICE) is False
    stream = stream_of(detector)
    assert bytes(stream.audio) == bytes(len(VOICE))

    detector.should_mute = lambda: False
    assert await feed(detector, VOICE) is True
    assert bytes(stream.audio) == bytes(len(VOICE)) + VOICE
    assert detector.get_session("s").sent_bytes == 2 * len(VOICE)


@pytest.mark.asyncio
async def test_phrases_that_start_before_a_mute_are_not_used(make_detector):
    # Muting drops the recording and the pre-roll, as reset_session_audio_state() does.
    detector = make_detector()
    await feed(detector, VOICE)  # Chunk 0 starts a recording.
    detector.should_mute = lambda: True
    assert await feed(detector, VOICE) is False  # Chunk 1, muted.
    detector.should_mute = lambda: False
    assert await feed(detector, VOICE) is True  # Chunk 2 starts a new recording.
    stream = stream_of(detector)
    await stream.result("1", "こんにちは", 0.05, 0.3, final=True)  # Starts before the mute.
    assert detector.get_session("s").last_recognized_text is None
    await stream.result("2", "元気ですか", 0.25, 0.3, final=True)
    assert detector.get_session("s").last_recognized_text == "元気ですか"


@pytest.mark.asyncio
async def test_results_of_audio_dropped_by_an_audio_state_reset_are_not_used(make_detector):
    detector = make_detector()
    await feed(detector, VOICE)  # Chunk 0.
    stream = stream_of(detector)
    await stream.result("1", "エコー", 0.0, 0.1)
    detector.reset_session_audio_state("s")

    await stream.result("1", "エコー", 0.0, 0.1, final=True)
    await feed(detector, VOICE)  # Chunk 1 starts a new recording.
    assert detector.get_session("s").last_recognized_text is None
    await stream.result("2", "本題", 0.1, 0.2, final=True)
    assert detector.get_session("s").last_recognized_text == "本題"


@pytest.mark.asyncio
async def test_the_wait_counts_as_recognition_time(make_detector, monkeypatch):
    now = [100.0]
    monkeypatch.setattr(time, "perf_counter", lambda: now[0])
    detector = make_detector()
    await feed(detector, VOICE)
    stream = stream_of(detector)
    await stream.result("1", "こんにちは", 0.0, 0.1)
    assert await feed(detector, SILENCE, SILENCE) is True  # The threshold at 100.0.

    now[0] = 100.25
    await stream.result("1", "こんにちは。", 0.0, 0.1, final=True)
    assert await feed(detector, SILENCE) is False
    await settle()
    timing = detector.metadata[0]["vad_performance"]
    assert timing["stt_after_threshold_time"] == pytest.approx(0.25)


@pytest.mark.asyncio
async def test_phrases_are_joined_with_the_separator_of_the_language(make_detector):
    detector = make_detector(engine=FakeEngine(language="en-US"))
    await feed(detector, VOICE)
    stream = stream_of(detector)
    await stream.result("1", "Hello.", 0.0, 0.1, final=True)
    await stream.result("2", "How are you?", 0.05, 0.1, final=True)
    assert detector.get_session("s").last_recognized_text == "Hello. How are you?"


@pytest.mark.asyncio
async def test_errors_reach_the_error_callbacks_of_the_current_session(make_detector):
    detector = make_detector()
    errors = []

    @detector.on_speech_recognition_error
    async def on_error(error, session_id):
        errors.append((str(error), session_id))

    await feed(detector, VOICE)
    stream = stream_of(detector)
    await stream.on_error(RuntimeError("failed"))
    assert errors == [("failed", "s")]

    await detector.finalize_session("s")
    await stream.on_error(RuntimeError("after the end"))
    await stream.result("1", "遅い", 0.0, 0.1, final=True)
    assert errors == [("failed", "s")]


@pytest.mark.asyncio
async def test_one_stream_stays_open_for_a_session_and_closes_with_it(make_detector):
    detector = make_detector()
    engine = detector.engine
    for phrase_id, start in (("1", 0.0), ("2", 0.3)):
        await feed(detector, VOICE)
        await stream_of(detector).result(phrase_id, "はい", start, start + 0.1, final=True)
        assert await feed(detector, SILENCE, SILENCE) is False
    assert len(engine.streams) == 1
    assert engine.streams[0].closed is False

    await detector.finalize_session("s")
    assert engine.streams[0].closed is True

    await feed(detector, VOICE)  # A new session gets a new stream.
    assert len(engine.streams) == 2
    detector.delete_session("s")
    await settle()
    assert engine.streams[1].closed is True
