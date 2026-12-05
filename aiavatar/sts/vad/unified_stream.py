"""Silero VAD turns with the text of a streaming recognition service.

`UnifiedStreamSpeechDetector` is `SileroStreamSpeechDetector` with its segment recognition
replaced by a streaming recognition engine, such as Azure or Amazon Transcribe. Silero VAD
decides where each recording starts and ends, as in the parent, and the engine gives the
text. Audio filters, `on_speech_started`, turn-end gates, the turn-taking gate, and text
validation work as in the parent.

Each session keeps one recognition stream open for as long as it lives. The stream gets
all audio as it arrives, and the detector takes a result for the recording whose audio
it is in, by the time the service gives for it.
"""

import asyncio
from functools import partial
import logging
import time
from typing import Awaitable, Callable, Dict, List, Optional

from .filters.base import AudioFilter
from .stream import RecordingSession, SileroStreamSpeechDetector
from .stream_recognition.base import (
    StreamRecognitionEngine,
    StreamRecognitionResult,
    StreamRecognitionStream,
)
from .turn_end_gates.base import TurnEndGate
from .turn_taking_gates import TurnTakingGate
from ..stt.base import SpeechRecognitionResult, SpeechRecognizer

logger = logging.getLogger(__name__)

# Seconds of audio for which a phrase outside any recording is kept, as the pre-roll of a
# recording that starts soon can include its audio.
UNCLAIMED_PHRASE_SECONDS = 10.0

# Seconds by which the last speech that VAD heard can end after the final results of a
# recording and still count as theirs. VAD judges each chunk as a whole, so it can hear speech
# a little past where the service ends a phrase. A phrase added after a pause long enough for
# the service to start a new phrase ends later than that.
SPEECH_END_TOLERANCE = 0.25


class UnifiedRecordingSession(RecordingSession):
    def __init__(
        self,
        session_id: str,
        preroll_buffer_count: int = 5,
        vad_iterator=None,
        bytes_per_second: int = 32000,
    ):
        super().__init__(session_id, preroll_buffer_count, vad_iterator)
        self.bytes_per_second = bytes_per_second
        self.recognition_stream: Optional[StreamRecognitionStream] = None
        # The audio clock: bytes sent to the recognition stream. The times of results are on it,
        # in seconds. The detector compares them with its own points as bytes of the clock, so
        # that float error does not decide which side of a point a phrase is on.
        self.sent_bytes: int = 0
        # The latest result of each phrase, until no recording can include the phrase. A phrase
        # that a recording that ended used before its final result maps to None until that
        # result, so that its later results are not used.
        self.phrases: Dict[str, Optional[StreamRecognitionResult]] = {}
        # The byte of the clock where the audio of the current recording, with its pre-roll, starts.
        self.recording_start: Optional[int] = None
        # Phrases that start before this byte of the clock go to no recording: they are in the
        # speech of a recording that was dropped, or in audio that was dropped or muted.
        self.used_until: int = 0

    def reset_turn_end_timing(self):
        super().reset_turn_end_timing()
        # Whether the turn end has stopped waiting for final results since the silence threshold.
        self.final_wait_over = False

    def reset(self):
        if self.is_recording:
            # The recording that ends uses up its phrases. A final one gets no more results.
            for phrase in self.recording_phrases():
                if phrase.is_final:
                    del self.phrases[phrase.phrase_id]
                else:
                    self.phrases[phrase.phrase_id] = None
        super().reset()
        self.recording_start = None

    def is_used_phrase(self, phrase_id: str) -> bool:
        """Return True for a phrase that a recording that ended used before its final result."""
        return phrase_id in self.phrases and self.phrases[phrase_id] is None

    def byte_at(self, seconds: float) -> int:
        """Return the byte of the audio clock at the time."""
        return round(seconds * self.bytes_per_second)

    def processed_bytes(self) -> int:
        """Return the byte of the audio clock where the audio that VAD has taken ends."""
        waiting_bytes = sum(len(chunk) for chunk, _ in self.pending_samples)
        return self.sent_bytes - waiting_bytes

    def last_speech_end(self) -> int:
        """Return the byte of the audio clock where the last chunk that VAD heard as speech ends."""
        return self.processed_bytes() - self.byte_at(self.silence_duration)

    def recording_phrases(self) -> List[StreamRecognitionResult]:
        """Return the phrases in the audio of the current recording, in the order they start.

        A phrase that starts in audio that VAD has not taken yet, which waits while a turn
        ends, is in the audio of the next recording.
        """
        if self.recording_start is None:
            return []
        processed = self.processed_bytes()
        return sorted(
            (
                phrase for phrase in self.phrases.values()
                if phrase is not None
                and self.used_until <= self.byte_at(phrase.start) < processed
                and self.byte_at(phrase.end) > self.recording_start
            ),
            key=lambda phrase: phrase.start,
        )


class UnifiedStreamSpeechDetector(SileroStreamSpeechDetector):
    """Silero VAD decides the turns, and a streaming recognition engine gives their text.

    The turn ends at the later of two points: when the silence reaches
    `silence_duration_threshold`, and when the recording has final results. A recording has
    them when it has text, none of its phrases is partial, and they reach the last speech
    that VAD heard in it, so a phrase that the service has not given yet keeps the turn
    waiting. Until then the recording stays open, as for a turn-end gate that answers wait,
    so speech during the wait continues the turn. After waiting `final_wait_timeout` seconds
    past the threshold, the turn ends with the text it has, partial results included. The
    turn-end gates run after the wait.
    """

    def __init__(
        self,
        *,
        engine: StreamRecognitionEngine,
        final_wait_timeout: float = 1.0,
        volume_db_threshold: Optional[float] = None,
        silence_duration_threshold: float = 0.5,
        max_duration: float = 10.0,
        min_duration: float = 0.2,
        min_text_length: int = 2,
        sample_rate: int = 16000,
        channels: int = 1,
        preroll_buffer_count: int = 5,
        to_linear16: Optional[Callable[[bytes], bytes]] = None,
        debug: bool = False,
        # Custom ONNX model override. Use hub_cache_path for fully local
        # Silero VAD model + utils loading.
        model_path: Optional[str] = None,
        hub_cache_path: Optional[str] = None,
        speech_probability_threshold: float = 0.5,
        chunk_size: int = 512,
        model_pool_size: int = 1,
        on_recording_started: Optional[Callable[[str], Awaitable[None]]] = None,
        on_recording_started_min_duration: float = 1.5,
        on_recording_started_min_text_length: int = 2,
        use_vad_iterator: bool = False,
        audio_filters: Optional[List[AudioFilter]] = None,
        turn_end_gates: Optional[List[TurnEndGate]] = None,
        turn_taking_gate: Optional[TurnTakingGate] = None,
    ):
        super().__init__(
            # The engine recognizes the stream: no recognizer, and no segment recognition.
            speech_recognizer=None,
            segment_silence_threshold=float("inf"),
            volume_db_threshold=volume_db_threshold,
            silence_duration_threshold=silence_duration_threshold,
            max_duration=max_duration,
            min_duration=min_duration,
            min_text_length=min_text_length,
            sample_rate=sample_rate,
            channels=channels,
            preroll_buffer_count=preroll_buffer_count,
            to_linear16=to_linear16,
            debug=debug,
            model_path=model_path,
            hub_cache_path=hub_cache_path,
            speech_probability_threshold=speech_probability_threshold,
            chunk_size=chunk_size,
            model_pool_size=model_pool_size,
            on_recording_started=on_recording_started,
            on_recording_started_min_duration=on_recording_started_min_duration,
            on_recording_started_min_text_length=on_recording_started_min_text_length,
            use_vad_iterator=use_vad_iterator,
            audio_filters=audio_filters,
            turn_end_gates=turn_end_gates,
            turn_taking_gate=turn_taking_gate,
        )
        self.engine = engine
        self.final_wait_timeout = final_wait_timeout
        # The closing of the streams of deleted sessions.
        self._closing_streams: set = set()

    def get_config(self) -> dict:
        return {**super().get_config(), "final_wait_timeout": self.final_wait_timeout}

    def set_speech_recognizer(self, session_id: str, speech_recognizer: SpeechRecognizer) -> None:
        raise NotImplementedError(
            "UnifiedStreamSpeechDetector recognizes speech with its engine, not with a SpeechRecognizer."
        )

    def get_session(self, session_id: str) -> UnifiedRecordingSession:
        if session_id not in self.recording_sessions:
            self.recording_sessions[session_id] = UnifiedRecordingSession(
                session_id,
                self.preroll_buffer_count,
                self._create_vad_iterator(session_id),
                bytes_per_second=self.sample_rate * self.channels * 2,
            )
        return super().get_session(session_id)

    # Audio to the recognition stream

    def _apply_audio_filters(self, samples: bytes, session_id: str) -> bytes:
        """Apply the filters, and send what they give to the session's recognition stream.

        process_samples() applies the filters to each chunk as it arrives, before the chunk
        can wait for a turn end, so this is where the stream gets the audio without delay.
        While muted, the stream gets silence of the same length instead, which keeps it open
        and the times of its results in step with the audio.
        """
        samples = super()._apply_audio_filters(samples, session_id)
        if samples:
            session = self.get_session(session_id)
            audio = bytes(len(samples)) if self.should_mute() else samples
            self._get_recognition_stream(session).send(audio)
            session.sent_bytes += len(audio)
        return samples

    def _get_recognition_stream(self, session: UnifiedRecordingSession) -> StreamRecognitionStream:
        if session.recognition_stream is None:
            session.recognition_stream = self.engine.open_stream(
                session.session_id,
                sample_rate=self.sample_rate,
                channels=self.channels,
                on_result=partial(self._handle_result, session),
                on_error=partial(self._handle_recognition_error, session),
            )
        return session.recognition_stream

    # Results from the recognition stream

    async def _handle_result(self, session: UnifiedRecordingSession, result: StreamRecognitionResult):
        """Keep the result for the recording whose audio it is in, and update the recording's text."""
        if not self._is_current_session(session):
            return
        if session.is_used_phrase(result.phrase_id):
            # A later result of a phrase that a recording that ended has used.
            if result.is_final:
                # The last result of the phrase.
                del session.phrases[result.phrase_id]
            return
        # The result replaces the earlier one of its phrase, also when it moves the phrase into
        # audio that no recording uses: the phrase is then forgotten with its earlier text.
        session.phrases[result.phrase_id] = result
        self._drop_unclaimable_phrases(session)
        if self.debug and result.phrase_id not in session.phrases:
            logger.info(f"Recognition result not used: text={result.text}, start={result.start:.2f}, end={result.end:.2f}")
        await self._update_recognized_text(session)

    async def _handle_recognition_error(self, session: UnifiedRecordingSession, error: Exception):
        if self._is_current_session(session):
            await self._execute_on_speech_recognition_error(error, session.session_id)

    async def _update_recognized_text(self, session: UnifiedRecordingSession):
        """Give the recording the text of its phrases, and notify the callbacks when it changes."""
        if not session.is_recording:
            return
        text = self._recording_text(session)
        if text == session.last_recognized_text:
            return
        session.last_recognized_text = text
        if text is None:
            return
        recording_id = session.recording_id
        await self._execute_on_speech_detecting(text, session)
        # The recording can end while the callbacks run. The next one checks its own text.
        if session.recording_id == recording_id:
            await self._check_and_trigger_recording_started(session)

    def _recording_text(self, session: UnifiedRecordingSession) -> Optional[str]:
        texts = [phrase.text for phrase in session.recording_phrases() if phrase.text]
        return self.engine.text_separator.join(texts) if texts else None

    def _has_final_results(self, session: UnifiedRecordingSession) -> bool:
        """Return True when the recording has text, none of its phrases is partial, and they
        reach the last speech that VAD heard in it."""
        phrases = session.recording_phrases()
        return (
            any(phrase.text for phrase in phrases)
            and all(phrase.is_final for phrase in phrases)
            and session.byte_at(max(phrase.end for phrase in phrases) + SPEECH_END_TOLERANCE) >= session.last_speech_end()
        )

    def _drop_unclaimable_phrases(self, session: UnifiedRecordingSession):
        """Forget the phrases that neither the current recording nor a later one can include.

        A phrase that a recording that ended used is kept until its final result.
        """
        if session.recording_start is not None:
            horizon = session.recording_start
        else:
            horizon = session.processed_bytes() - session.byte_at(UNCLAIMED_PHRASE_SECONDS)
        session.phrases = {
            phrase_id: phrase for phrase_id, phrase in session.phrases.items()
            if phrase is None or (
                session.byte_at(phrase.start) >= session.used_until and session.byte_at(phrase.end) > horizon
            )
        }

    def _stop_using_audio_before(self, session: UnifiedRecordingSession, end: int):
        """Give no recording the phrases that start in the stream's audio before the byte."""
        session.used_until = max(session.used_until, end)
        self._drop_unclaimable_phrases(session)

    # Recording and turn end

    async def _process_filtered_samples(self, samples: bytes, muted: bool, session: UnifiedRecordingSession) -> bool:
        was_recording = session.is_recording
        is_recording = await super()._process_filtered_samples(samples, muted, session)
        if muted:
            # The parent drops the recording and the pre-roll, as reset_session_audio_state()
            # drops them, so no recording uses the audio up to here.
            self._stop_using_audio_before(session, session.processed_bytes())
        if is_recording and not was_recording:
            # The pre-roll, which ends with this chunk, starts the audio of the recording.
            preroll_bytes = sum(len(chunk) for chunk in session.preroll_buffer)
            session.recording_start = session.processed_bytes() - preroll_bytes
            self._drop_unclaimable_phrases(session)
            # The service can give text for the pre-roll before VAD starts the recording.
            await self._update_recognized_text(session)
        return is_recording

    async def _decide_turn_end(self, session: UnifiedRecordingSession) -> bool:
        """End the turn at the later of the silence threshold and the recording's final results.

        Until both are reached, the recording stays open, so speech resets the silence and
        continues the turn. Then the parent decides the turn end as usual, with the turn-end
        gates and the text the recording has.
        """
        # The audio that VAD has taken by now can start phrases that the service gave before.
        await self._update_recognized_text(session)
        if self._is_silence_turn_end(session) and not session.final_wait_over:
            self._mark_silence_threshold_reached(session)
            if self._is_waiting_for_final_results(session):
                return session.is_recording
            self._end_final_wait(session)
        at_silence = self._is_silence_turn_end(session)
        speech_end = session.last_speech_end()
        recording_id = session.recording_id
        is_recording = await super()._decide_turn_end(session)
        if at_silence and not is_recording and not self._is_dispatched(session, recording_id):
            # A recording dropped at a silence, as too short, without text, or with invalid
            # text, takes the phrases in its speech with it, also those that the service gives
            # after the end. A dispatched recording uses up only the phrases it has, so the next
            # recording can take a phrase that the service gives late, as after max_duration.
            self._stop_using_audio_before(session, speech_end)
        return is_recording

    def _is_silence_turn_end(self, session: UnifiedRecordingSession) -> bool:
        """Return True when the parent would end the turn on silence, rather than on max_duration."""
        return (
            session.is_recording
            and session.record_duration < self.max_duration
            and session.silence_duration >= self.silence_duration_threshold
        )

    def _is_dispatched(self, session: UnifiedRecordingSession, recording_id: str) -> bool:
        """Return True when the recording that ended went to on_speech_detected.

        The parent keeps the task for on_speech_detected until it finishes, which is after the
        turn end has returned.
        """
        return recording_id in session.pending_speech_tasks

    def _is_waiting_for_final_results(self, session: UnifiedRecordingSession) -> bool:
        waited = session.silence_duration - self.silence_duration_threshold
        return waited < self.final_wait_timeout and not self._has_final_results(session)

    def _end_final_wait(self, session: UnifiedRecordingSession):
        """Stop waiting, and count the wait as recognition time rather than turn-end gate time."""
        session.final_wait_over = True
        waited = time.perf_counter() - session.silence_threshold_reached_at
        session.stt_after_threshold_time = (session.stt_after_threshold_time or 0.0) + waited
        if self.debug:
            logger.info(
                f"Final results wait ended: waited={waited:.3f}s, final={self._has_final_results(session)}, "
                f"text={session.last_recognized_text}, session={session.session_id}"
            )

    async def _recognize_audio(self, session: UnifiedRecordingSession, data: bytes):
        """Return no text: the engine recognizes the stream, not a buffer.

        The parent calls this when a turn ends without text, and uses the result only if the
        recording still has no text when the turn end resumes. The turn-end decision makes
        the text again from the phrases before that, so text that the service gives in the
        meantime is used, and text that a later result takes back is not.
        """
        return SpeechRecognitionResult(text=None)

    # Session lifecycle

    def reset_session_audio_state(self, session_id: str, clear_preroll: bool = True):
        super().reset_session_audio_state(session_id, clear_preroll)
        if session := self.recording_sessions.get(session_id):
            # The stream has received the dropped audio too. Its results are not used.
            self._stop_using_audio_before(session, session.processed_bytes())

    def delete_session(self, session_id: str):
        """Delete the session, and close its recognition stream in the background."""
        session = self.recording_sessions.get(session_id)
        super().delete_session(session_id)
        if session is not None and session.recognition_stream is not None:
            stream, session.recognition_stream = session.recognition_stream, None
            self._close_stream_later(stream)

    async def finalize_session(self, session_id):
        """End the session, and close its recognition stream before returning."""
        session = self.recording_sessions.get(session_id)
        stream = None
        if session is not None:
            stream, session.recognition_stream = session.recognition_stream, None
        await super().finalize_session(session_id)
        if stream is not None:
            await self._close_stream(stream)

    def _close_stream_later(self, stream: StreamRecognitionStream):
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            logger.error("Cannot close the recognition stream of a deleted session without a running event loop")
            return
        task = loop.create_task(self._close_stream(stream))
        self._closing_streams.add(task)
        task.add_done_callback(self._closing_streams.discard)

    async def _close_stream(self, stream: StreamRecognitionStream):
        try:
            await stream.close()
        except Exception:
            logger.error("Error closing the recognition stream", exc_info=True)
