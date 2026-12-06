import asyncio
from collections import deque
import logging
import struct
import time
from typing import Callable, Optional, Dict, List, Awaitable
from uuid import uuid4
from .silero import SileroSpeechDetector, RecordingSession as SileroRecordingSession
from .filters.base import AudioFilter
from .turn_end_gates.base import TurnEndGate
from .turn_taking_gates import TurnTakingGate
from ..stt.base import SpeechRecognizer

logger = logging.getLogger(__name__)


class RecordingSession(SileroRecordingSession):
    def __init__(self, session_id: str, preroll_buffer_count: int = 5, vad_iterator=None):
        super().__init__(session_id, preroll_buffer_count, vad_iterator)
        self.recording_id: Optional[str] = None
        self.recording_metadata: dict = {}
        self._speech_recognizer_override: Optional[SpeechRecognizer] = None
        # Segment tracking for on_speech_detecting hook
        # TODO: Remove segment_buffer after compatibility review. Partial STT
        # is cumulative for the current utterance and can use immutable
        # snapshots of buffer; this legacy state remains exposed via callbacks.
        self.segment_buffer: bytearray = bytearray()
        self.segment_duration: float = 0
        self.segment_silence_duration: float = 0  # Silence duration within segment
        self.segment_fired: bool = False  # Prevent consecutive firing
        # Recognition task tracking
        self.pending_recognition_task: Optional[asyncio.Task] = None
        self.recognition_sequence: int = 0  # Sequence number for ordering
        # Final speech callbacks can still be running after a recording resets.
        self.pending_speech_tasks: dict[str, asyncio.Task] = {}
        # The recognition that the turn end waits for, without awaiting it.
        self.turn_end_recognition: Optional[asyncio.Task] = None
        self.turn_end_waiting_since: Optional[float] = None
        # Recognition of the whole recording when no segment was recognized.
        self.final_recognition: Optional[asyncio.Task] = None
        # Filtered chunks not processed yet, each with whether it arrived while muted.
        # They wait while the turn end waits. reset() keeps them, as they follow the
        # recording that ends.
        self.pending_samples: deque[tuple[bytes, bool]] = deque()

    def reset(self):
        super().reset()
        self.recording_id = None
        self.recording_metadata = {}
        # Reset segment tracking
        self.segment_buffer.clear()
        self.segment_duration = 0
        self.segment_silence_duration = 0
        self.segment_fired = False
        self.pending_recognition_task = None
        # Count on instead of back to 0. A segment recognition still running for the recording
        # that ends keeps a smaller number, so it is never taken for the latest one again.
        self.recognition_sequence += 1
        self.turn_end_recognition = None
        self.final_recognition = None

    def set_speech_recognizer(self, speech_recognizer: SpeechRecognizer) -> None:
        """Set the speech recognizer override for this stream session."""
        self._speech_recognizer_override = speech_recognizer

    def get_speech_recognizer(self) -> Optional[SpeechRecognizer]:
        """Return this stream session's speech recognizer override, if any."""
        return self._speech_recognizer_override

    def clear_speech_recognizer(self) -> None:
        """Clear the override so the detector uses its default recognizer."""
        self._speech_recognizer_override = None


class SileroStreamSpeechDetector(SileroSpeechDetector):
    def __init__(
        self,
        *,
        speech_recognizer: SpeechRecognizer,
        volume_db_threshold: Optional[float] = None,
        silence_duration_threshold: float = 0.5,
        segment_silence_threshold: float = 0.2,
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
            volume_db_threshold=volume_db_threshold,
            silence_duration_threshold=silence_duration_threshold,
            max_duration=max_duration,
            min_duration=min_duration,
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
            use_vad_iterator=use_vad_iterator,
            audio_filters=audio_filters,
            turn_end_gates=turn_end_gates,
            turn_taking_gate=turn_taking_gate,
        )
        self.speech_recognizer = speech_recognizer
        self.segment_silence_threshold = segment_silence_threshold
        self.min_text_length = min_text_length
        self.on_recording_started_min_text_length = on_recording_started_min_text_length
        self.recording_sessions: Dict[str, RecordingSession] = {}
        self._on_speech_detecting: List[Callable[[str, RecordingSession], Awaitable[None]]] = []
        self._on_speech_started: List[Callable[[str, dict], None]] = []
        self._on_speech_recognition_error: List[Callable[[Exception, str], Awaitable[None]]] = []
        self._validate_recognized_text: Optional[Callable[[str], Optional[str]]] = None

    def get_config(self) -> dict:
        return {**super().get_config(), "min_text_length": self.min_text_length}

    def on_speech_started(self, func: Callable[[str, dict], None]) -> Callable[[str, dict], None]:
        """Register a synchronous callback for the first voiced frame of each recording.

        The callback receives (session_id, metadata) and can update metadata in place.
        """
        self._on_speech_started.append(func)
        return func

    def _execute_on_speech_started(self, session_id: str, metadata: dict):
        for handler in self._on_speech_started:
            try:
                handler(session_id, metadata)
            except Exception:
                logger.exception("Error in on_speech_started callback")

    def on_speech_detecting(self, func: Callable[[str, RecordingSession], Awaitable[None]]) -> Callable[[str, RecordingSession], Awaitable[None]]:
        """Register callback for speech detecting (partial results).

        The callback is called with (text: str, session: RecordingSession).
        """
        self._on_speech_detecting.append(func)
        return func

    def validate_recognized_text(self, func: Callable[[str], Optional[str]]):
        self._validate_recognized_text = func
        return func

    def on_speech_recognition_error(self, func: Callable[[Exception, str], Awaitable[None]]) -> Callable[[Exception, str], Awaitable[None]]:
        """Register callback for speech recognition errors.

        The callback is called with (error: Exception, session_id: str).
        """
        self._on_speech_recognition_error.append(func)
        return func

    async def _execute_on_speech_detecting(self, text: str, session: RecordingSession):
        """Execute on_speech_detecting callbacks."""
        for handler in self._on_speech_detecting:
            try:
                await handler(text, session)
            except Exception:
                logger.error("Error in on_speech_detecting callback", exc_info=True)

    async def _execute_on_speech_recognition_error(self, error: Exception, session_id: str):
        """Execute on_speech_recognition_error callbacks."""
        for handler in self._on_speech_recognition_error:
            try:
                await handler(error, session_id)
            except Exception:
                logger.error("Error in on_speech_recognition_error callback", exc_info=True)

    def set_speech_recognizer(
        self,
        session_id: str,
        speech_recognizer: SpeechRecognizer,
    ) -> None:
        session = self.recording_sessions.get(session_id)
        if session is None:
            session = self.get_session(session_id)
        session.set_speech_recognizer(speech_recognizer)

    def get_speech_recognizer(self, session_id: str) -> SpeechRecognizer:
        session = self.recording_sessions.get(session_id)
        if session is None:
            return self.speech_recognizer
        return self._get_speech_recognizer(session)

    def clear_speech_recognizer(self, session_id: str) -> None:
        session = self.recording_sessions.get(session_id)
        if session is not None:
            session.clear_speech_recognizer()

    def _get_speech_recognizer(self, session: RecordingSession) -> SpeechRecognizer:
        speech_recognizer = session.get_speech_recognizer()
        if speech_recognizer is not None:
            return speech_recognizer
        return self.speech_recognizer

    async def _recognize_audio(self, session: RecordingSession, data: bytes):
        speech_recognizer = self._get_speech_recognizer(session)
        return await speech_recognizer.recognize(session.session_id, data)

    async def execute_on_speech_detected(self, recorded_data: bytes, text: str, metadata: dict, recorded_duration: float, session_id: str):
        await self._execute_on_speech_detected(recorded_data, text, metadata, recorded_duration, session_id)

    def _dispatch_speech_detected(self, session: RecordingSession, text: str, recorded_duration: float):
        recording_id = session.recording_id
        metadata = {
            **session.recording_metadata,
            **(self._build_vad_performance_metadata(session) or {}),
            "recording_id": recording_id,
        }
        task = asyncio.create_task(self.execute_on_speech_detected(
            bytes(session.buffer), text, metadata, recorded_duration, session.session_id,
        ))
        if recording_id is None:
            return

        pending = session.pending_speech_tasks
        pending[recording_id] = task

        def discard_finished(finished: asyncio.Task):
            if pending.get(recording_id) is finished:
                del pending[recording_id]

        task.add_done_callback(discard_finished)

    def _is_recognition_running(self, session: RecordingSession) -> bool:
        """Return True while the latest segment recognition is running."""
        task = session.pending_recognition_task
        return task is not None and not task.done()

    def _is_current_session(self, session: RecordingSession) -> bool:
        """Return True while the session is the one in use for its ID, not one that ended."""
        return self.recording_sessions.get(session.session_id) is session

    def _is_turn_end_waiting(self, session: RecordingSession) -> bool:
        """Return True while the turn end waits for a recognition."""
        task = session.turn_end_recognition
        return task is not None and not task.done()

    def _defer_turn_end(self, session: RecordingSession, recognition: asyncio.Task):
        """Decide the turn end when the recognition finishes, instead of awaiting it here.

        Until then the state stays as it is: process_samples keeps the chunks after
        this one pending, so the turn ends on the audio up to this point.
        """
        session.turn_end_recognition = recognition
        session.turn_end_waiting_since = time.perf_counter()

    async def _resume_turn_end(self, session: RecordingSession):
        """Decide the turn end that waited for a recognition that has finished."""
        if session.silence_threshold_reached_at is not None:
            elapsed = time.perf_counter() - session.turn_end_waiting_since
            session.stt_after_threshold_time = (
                session.stt_after_threshold_time or 0.0
            ) + elapsed
        session.turn_end_recognition = None
        # Let the tasks that the recognition started, such as on_recording_started
        # handlers, run before the turn ends, as they did when the turn end awaited it.
        await asyncio.sleep(0)
        await self._decide_turn_end(session)

    async def _recognize_final(self, session: RecordingSession, data: bytes) -> Optional[str]:
        """Recognize the whole recording when no segment was recognized."""
        try:
            result = await self._recognize_audio(session, data)
            return result.text
        except Exception as ex:
            logger.error("Error in final recognition", exc_info=True)
            if self._is_current_session(session):
                await self._execute_on_speech_recognition_error(ex, session.session_id)
            return None

    def _mark_silence_threshold_reached(self, session: RecordingSession):
        super()._mark_silence_threshold_reached(session)
        if session.stt_after_threshold_time is None:
            session.stt_after_threshold_time = 0.0

    async def _should_end_turn_with_gate(self, session: RecordingSession, recorded_duration: float) -> bool:
        return await super()._should_end_turn_with_gate(
            session,
            recorded_duration,
            text=session.last_recognized_text,
        )

    async def process_samples(self, samples: bytes, session_id: str) -> bool:
        if self.to_linear16:
            samples = self.to_linear16(samples)

        # Apply acoustic filters (near-field gate, noise suppression, etc.)
        samples = self._apply_audio_filters(samples, session_id)

        session = self.get_session(session_id)

        # Filters and muting take each chunk as it arrives. The rest takes the chunks in
        # order, but none while the turn end waits for a recognition, so that the turn ends
        # on the audio up to that point, as it did when this method awaited the recognition.
        # A call stops where a recording ends, so that it returns False for that end.
        if samples:
            # Empty when a filter is buffering audio, or dropped this chunk.
            session.pending_samples.append((samples, self.should_mute()))
        if self._is_turn_end_waiting(session):
            return session.is_recording
        if session.turn_end_recognition is not None:
            await self._resume_turn_end(session)
            if not session.is_recording:
                return False
        while session.pending_samples and not self._is_turn_end_waiting(session):
            was_recording = session.is_recording
            # Starting a recording clears the volume threshold, which get_session() sets again.
            self._restore_amplitude_threshold(session)
            chunk, muted = session.pending_samples.popleft()
            await self._process_filtered_samples(chunk, muted, session)
            if was_recording and not session.is_recording:
                break
        return session.is_recording

    async def _process_filtered_samples(self, samples: bytes, muted: bool, session: RecordingSession) -> bool:
        session_id = session.session_id
        if muted:
            self.turn_end_gate_manager.reset_session(session_id, session=session)
            session.reset()
            session.preroll_buffer.clear()
            session.vad_buffer.clear()
            logger.debug("SileroStreamSpeechDetector is muted.")
            return False

        session.preroll_buffer.append(samples)
        session.vad_buffer.extend(samples)

        # Calculate sample duration
        sample_duration = (len(samples) / 2) / (self.sample_rate * self.channels)

        # Use Silero VAD only when we have enough data (minimum chunk_size)
        speech_detected = False
        if len(session.vad_buffer) >= self.chunk_size * 2:  # chunk_size * 2 bytes (16-bit samples)
            # Take the required chunk size from the end of buffer
            vad_chunk = bytes(session.vad_buffer[-self.chunk_size * 2:])
            speech_detected = self._detect_speech_silero(vad_chunk, session)
            if speech_detected and session.amplitude_threshold is not None:
                # Check the volume if threshold is set
                max_amplitude = float(max(abs(sample) for sample, in struct.iter_unpack("<h", samples)))
                if max_amplitude <= session.amplitude_threshold:
                    speech_detected = False

            # Keep only the last chunk_size worth of data to avoid unbounded growth
            if len(session.vad_buffer) > self.chunk_size * 4:  # Keep 2x chunk_size
                session.vad_buffer = session.vad_buffer[-self.chunk_size * 2:]

        if self.debug:
            logger.debug(f"Speech detected: {speech_detected}, duration: {session.record_duration:.2f}, session: {session.session_id}")

        recording_metadata = None
        if speech_detected:
            if not session.is_recording and self._on_speech_started:
                recording_metadata = {}
                self._execute_on_speech_started(session_id, recording_metadata)
            await self._execute_on_voiced(session_id)

        if not session.is_recording:
            if speech_detected:
                # Start recording
                session.reset()
                session.recording_id = str(uuid4())
                if recording_metadata is not None:
                    session.recording_metadata = recording_metadata
                session.is_recording = True

                for f in session.preroll_buffer:
                    session.buffer.extend(f)

                session.buffer.extend(samples)
                session.record_duration += sample_duration

        else:
            # In Recording
            session.buffer.extend(samples)
            session.record_duration += sample_duration

            # Always add to segment buffer (need silence for accurate recognition)
            session.segment_buffer.extend(samples)
            session.segment_duration += sample_duration

            if speech_detected:
                session.reset_turn_end_timing()
                session.silence_duration = 0
                self.turn_end_gate_manager.reset_session(session.session_id, session=session)
                session.segment_silence_duration = 0
                # Reset fired flag when speech resumes
                session.segment_fired = False
            else:
                session.silence_duration += sample_duration
                session.segment_silence_duration += sample_duration

            # Detect segment end: silence exceeded threshold, has content, and not already fired
            if (session.segment_silence_duration >= self.segment_silence_threshold and
                len(session.segment_buffer) > 0 and
                not session.segment_fired
            ):
                session.segment_fired = True
                segment_data = bytes(session.buffer)
                # Increment sequence number for this recognition
                session.recognition_sequence += 1
                current_seq = session.recognition_sequence
                # Run recognition on segment
                async def _run_segment_recognition(data: bytes, sess: RecordingSession, seq: int):
                    try:
                        result = await self._recognize_audio(sess, data)
                        # Only update if this is still the latest sequence
                        recognized_text = result.text or ""
                        # Only update if this is still the latest sequence
                        if recognized_text and seq == sess.recognition_sequence:
                            sess.last_recognized_text = recognized_text
                            await self._execute_on_speech_detecting(recognized_text, sess)
                            # Check on_recording_started trigger condition after recognition
                            await self._check_and_trigger_recording_started(sess)
                    except Exception as ex:
                        logger.error("Error in segment recognition", exc_info=True)
                        if self._is_current_session(sess):
                            await self._execute_on_speech_recognition_error(ex, sess.session_id)
                session.pending_recognition_task = asyncio.create_task(_run_segment_recognition(segment_data, session, current_seq))

            # Check on_recording_started trigger condition (without text, duration-based only)
            await self._check_and_trigger_recording_started(session)
            await self._decide_turn_end(session)

        return session.is_recording

    async def _decide_turn_end(self, session: RecordingSession) -> bool:
        """End the turn at max duration or after silence, or defer it to a recognition."""
        if session.is_recording:
            if session.record_duration >= self.max_duration:
                if self._is_recognition_running(session):
                    self._defer_turn_end(session, session.pending_recognition_task)
                    return session.is_recording

                if self.debug:
                    logger.info(f"Recording max duration reached: {session.record_duration} sec")

                # Use last recognized text if available
                final_text = session.last_recognized_text
                if final_text:
                    if self._validate_recognized_text:
                        if validation := self._validate_recognized_text(final_text):
                            if self.debug:
                                logger.info(f"Invalid recognized text: {final_text} / validation: {validation}")
                            self.turn_end_gate_manager.reset_session(session.session_id, session=session)
                            session.reset()
                            return session.is_recording

                    self._dispatch_speech_detected(session, final_text, session.duration_to_speech_end())
                else:
                    if self.debug:
                        logger.info("No text recognized at max duration, skipping")
                self.turn_end_gate_manager.reset_session(session.session_id, session=session)
                session.reset()

            elif session.silence_duration >= self.silence_duration_threshold:
                self._mark_silence_threshold_reached(session)
                recorded_duration = session.record_duration - session.silence_duration
                if self._is_recognition_running(session):
                    self._defer_turn_end(session, session.pending_recognition_task)
                    return session.is_recording
                if (recorded_duration < self.min_duration and
                    len(session.last_recognized_text or "") < self.min_text_length
                ):
                    if self.debug:
                        logger.info(f"Recording too short: {recorded_duration} sec")
                else:
                    # The gate has passed already once the final recognition has started.
                    if session.final_recognition is None:
                        if not await self._should_end_turn_with_gate(session, recorded_duration):
                            return session.is_recording

                        if self.debug:
                            logger.info(f"Recording finished: {recorded_duration} sec")

                    # Use last recognized text if available, otherwise run final recognition
                    final_text = session.last_recognized_text
                    if final_text is None:
                        if session.final_recognition is None:
                            # No segment was recognized, run recognition on full buffer
                            session.final_recognition = asyncio.create_task(
                                self._recognize_final(session, bytes(session.buffer))
                            )
                            self._defer_turn_end(session, session.final_recognition)
                            return session.is_recording
                        # A recognition that ended cancelled has no text, as one that failed.
                        recognition = session.final_recognition
                        final_text = None if recognition.cancelled() else recognition.result()

                    if final_text:
                        if self._validate_recognized_text:
                            if validation := self._validate_recognized_text(final_text):
                                if self.debug:
                                    logger.info(f"Invalid recognized text: {final_text} / validation: {validation}")
                                session.reset()
                                return session.is_recording

                        self._dispatch_speech_detected(session, final_text, recorded_duration)
                    else:
                        if self.debug:
                            logger.info("No text recognized, skipping")
                session.reset()

        return session.is_recording

    def get_session(self, session_id: str):
        session = self.recording_sessions.get(session_id)
        if session is None:
            vad_iterator = self._create_vad_iterator(session_id)
            session = RecordingSession(session_id, self.preroll_buffer_count, vad_iterator)
            self.recording_sessions[session_id] = session
        self._init_turn_taking_session(session_id)
        self._restore_amplitude_threshold(session)
        return session

    def _restore_amplitude_threshold(self, session: RecordingSession):
        """Set the detector's volume threshold again on a session whose reset() cleared it."""
        if session.amplitude_threshold is None:
            session.amplitude_threshold = self.amplitude_threshold

    def reset_session_audio_state(self, session_id: str, clear_preroll: bool = True):
        """Reset recording-related audio state while keeping session metadata.

        Unlike reset(), this also clears preroll_buffer, vad_buffer, pending_samples, and
        cancels the latest segment recognition in progress. reset() intentionally preserves
        these for continuous recording operation. Use this at turn boundaries
        to prevent residual audio from leaking into the next turn.
        """
        session = self.recording_sessions.get(session_id)
        if not session:
            return
        self.turn_end_gate_manager.reset_session(session_id, session=session)

        dropped_buffer_bytes = len(session.buffer)
        dropped_preroll_bytes = sum(len(f) for f in session.preroll_buffer)
        dropped_vad_bytes = len(session.vad_buffer)
        dropped_segment_bytes = len(session.segment_buffer)
        dropped_record_duration = session.record_duration
        dropped_silence_duration = session.silence_duration
        dropped_segment_duration = session.segment_duration
        pending_task_alive = session.pending_recognition_task is not None and not session.pending_recognition_task.done()
        was_recording = session.is_recording

        if session.pending_recognition_task is not None and not session.pending_recognition_task.done():
            session.pending_recognition_task.cancel()

        session.reset()
        session.vad_buffer.clear()
        session.pending_samples.clear()
        if clear_preroll:
            session.preroll_buffer.clear()
        if self.debug:
            logger.info(
                "force_reset_session_audio_state: session=%s, clear_preroll=%s, was_recording=%s, pending_task_alive=%s, dropped_buffer_bytes=%s, dropped_preroll_bytes=%s, dropped_vad_bytes=%s, dropped_segment_bytes=%s, dropped_record_duration=%.3f, dropped_silence_duration=%.3f, dropped_segment_duration=%.3f",
                session_id,
                clear_preroll,
                was_recording,
                pending_task_alive,
                dropped_buffer_bytes,
                dropped_preroll_bytes,
                dropped_vad_bytes,
                dropped_segment_bytes,
                dropped_record_duration,
                dropped_silence_duration,
                dropped_segment_duration
            )

    def delete_session(self, session_id: str):
        """Delete the session, with the chunks it keeps."""
        if session := self.recording_sessions.get(session_id):
            # A call that is still taking the kept chunks stops after the current one.
            session.pending_samples.clear()
        super().delete_session(session_id)
