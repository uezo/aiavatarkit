import asyncio
from copy import copy
from datetime import datetime, timedelta, timezone
import logging
import numpy as np
import os
import struct
import threading
import time
import torch
from typing import Any, AsyncGenerator, Callable, List, Optional, Dict, Awaitable
from . import SpeechDetector
from .base import RecordingSessionBase
from .filters.base import AudioFilter, RecoverableAudioFilterError
from .turn_end_gates.base import TurnEndGate
from .turn_taking_gates import TurnTakingGate
from .turn_end_gates.manager import TurnEndGateManager

logger = logging.getLogger(__name__)


class RecordingSession(RecordingSessionBase):
    def __init__(self, session_id: str, preroll_buffer_count: int = 5, vad_iterator=None):
        super().__init__(session_id, preroll_buffer_count)
        self.amplitude_threshold: Optional[float] = None
        self.vad_buffer: bytearray = bytearray()
        self.vad_iterator = vad_iterator
        self.is_speech_active: bool = False  # VAD state: True after 'start', False after 'end'
        self.turn_end_gate_hold_active: bool = False
        self.turn_end_gate_hold_timeout: Optional[float] = None
        self.turn_end_gate_hold_reasons: List[str] = []
        self.reset_turn_end_timing()

    def reset_turn_end_timing(self):
        self.speech_end_at: Optional[datetime] = None
        self.silence_threshold_reached_at: Optional[float] = None
        self.silence_threshold_time: Optional[float] = None
        self.stt_after_threshold_time: Optional[float] = None
        self.turn_end_gate_time: Optional[float] = None
        self.turn_end_gate_held: Optional[bool] = None

    def snapshot_turn_end_timing(self) -> Optional[Dict[str, Any]]:
        if self.speech_end_at is None:
            return None
        return {
            "speech_end_at": self.speech_end_at,
            "silence_threshold_time": self.silence_threshold_time,
            "stt_after_threshold_time": self.stt_after_threshold_time,
            "turn_end_gate_time": self.turn_end_gate_time,
            "turn_end_gate_held": self.turn_end_gate_held,
        }

    def duration_to_speech_end(self) -> float:
        """Return the recorded duration up to the marked speech end.

        The silence after that end is left out, as at a silence-based turn end.
        Without a marked speech end, this is the whole recording.
        """
        if self.speech_end_at is None:
            return self.record_duration
        return self.record_duration - self.silence_duration

    def reset(self):
        super().reset()
        self.is_speech_active = False
        self.turn_end_gate_hold_active = False
        self.turn_end_gate_hold_timeout = None
        self.turn_end_gate_hold_reasons = []
        self.amplitude_threshold = None
        self.reset_turn_end_timing()
        # Reset VAD iterator state for next utterance
        if self.vad_iterator:
            self.vad_iterator.reset_states()
        # Don't reset vad_buffer here as it's used for continuous processing


class SileroSpeechDetector(SpeechDetector):
    def __init__(
        self,
        *,
        volume_db_threshold: Optional[float] = None,
        silence_duration_threshold: float = 0.5,
        max_duration: float = 10.0,
        min_duration: float = 0.2,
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
        use_vad_iterator: bool = False,
        audio_filters: Optional[List[AudioFilter]] = None,
        turn_end_gates: Optional[List[TurnEndGate]] = None,
        turn_taking_gate: Optional[TurnTakingGate] = None,
    ):
        super().__init__(
            sample_rate=sample_rate,
            on_recording_started_min_duration=on_recording_started_min_duration,
            turn_taking_gate=turn_taking_gate,
        )
        self.audio_filters = audio_filters or []
        self._volume_db_threshold = volume_db_threshold
        if volume_db_threshold is not None:
            self.amplitude_threshold = 32767 * (10 ** (self.volume_db_threshold / 20.0))
        else:
            self.amplitude_threshold = None
        self.silence_duration_threshold = silence_duration_threshold
        self.max_duration = max_duration
        self.min_duration = min_duration
        self.channels = channels
        self.debug = debug
        self.preroll_buffer_count = preroll_buffer_count
        self.to_linear16 = to_linear16
        self.recording_sessions: Dict[str, RecordingSession] = {}
        if on_recording_started:
            self._on_recording_started.append(on_recording_started)

        # Silero VAD specific parameters
        self.speech_probability_threshold = speech_probability_threshold
        self.chunk_size = chunk_size
        self.model_pool_size = model_pool_size
        self.use_vad_iterator = use_vad_iterator
        self.turn_end_gates = turn_end_gates or []
        self.turn_end_gate_manager = TurnEndGateManager(
            self.turn_end_gates,
            debug=debug,
            log=logger,
        )

        # Initialize Silero VAD model pool
        self._init_silero_model(model_path, hub_cache_path)

    def get_config(self) -> dict:
        return {
            "volume_db_threshold": self.volume_db_threshold,
            "silence_duration_threshold": self.silence_duration_threshold,
            "max_duration": self.max_duration,
            "min_duration": self.min_duration,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "preroll_buffer_count": self.preroll_buffer_count,
            "debug": self.debug,
            "speech_probability_threshold": self.speech_probability_threshold,
            "chunk_size": self.chunk_size,
            "use_vad_iterator": self.use_vad_iterator,
        }

    def set_config(self, config: dict) -> dict:
        allowed_keys = self.get_config().keys()
        updated = {}
        for k, v in config.items():
            if v is None:
                continue
            if k not in allowed_keys:
                continue
            if k == "speech_probability_threshold":
                self.set_speech_probability_threshold(v)
                updated[k] = v
            else:
                try:
                    setattr(self, k, v)
                    updated[k] = v
                except Exception:
                    pass
        return updated

    @property
    def volume_db_threshold(self) -> float:
        return self._volume_db_threshold

    @volume_db_threshold.setter
    def volume_db_threshold(self, value: Optional[float]):
        self._volume_db_threshold = value
        if value is not None:
            self.amplitude_threshold = 32767 * (10 ** (value / 20.0))
            logger.debug(f"Updated volume_db_threshold to {value} dB, amplitude_threshold={self.amplitude_threshold}")
        else:
            self.amplitude_threshold = None
            logger.debug("Volume threshold disabled (set to None)")

    def _init_silero_model(self, model_path: Optional[str] = None, hub_cache_path: Optional[str] = None):
        """Load shared ONNX engines; inference history belongs to each session."""
        try:
            if model_path and os.path.splitext(model_path)[1].lower() != ".onnx":
                raise ValueError(
                    "model_path must be a Silero ONNX (.onnx) model. Custom JIT "
                    "models are no longer supported; provide the corresponding "
                    "ONNX model or omit model_path to use the default model."
                )
            # Initialize model pool and locks
            self.model_pool = []
            self.model_locks = []

            if hub_cache_path:
                if not os.path.isdir(hub_cache_path):
                    raise FileNotFoundError(f"Silero VAD hub cache path not found: {hub_cache_path}")

                def load_hub_model_and_utils():
                    return torch.hub.load(
                        repo_or_dir=hub_cache_path,
                        model="silero_vad",
                        source="local",
                        onnx=True,
                        force_onnx_cpu=True,
                    )
            else:
                def load_hub_model_and_utils():
                    # Load default Silero VAD model. torch.hub uses its cache when available.
                    return torch.hub.load(
                        repo_or_dir="snakers4/silero-vad",
                        model="silero_vad",
                        force_reload=False,
                        onnx=True,
                        force_onnx_cpu=True,
                    )

            hub_model, utils = load_hub_model_and_utils()

            self.get_speech_timestamps = utils[0]
            self.save_audio = utils[1]
            self.read_audio = utils[2]
            self.VADIterator = utils[3]
            self.collect_chunks = utils[4]
            # Store VAD iterator class for per-session creation
            self.VADIteratorClass = self.VADIterator
            
            for i in range(self.model_pool_size):
                if model_path:
                    # Use the wrapper from the same hub source as the utilities,
                    # including when hub_cache_path points to a local checkout.
                    model = type(hub_model)(model_path, force_onnx_cpu=True)
                else:
                    if i == 0:
                        model = hub_model
                    else:
                        model, _ = load_hub_model_and_utils()
                
                self.model_pool.append(model)
                self.model_locks.append(threading.Lock())
            
            logger.info(f"Silero VAD model pool initialized successfully with {self.model_pool_size} models")
            
        except Exception as ex:
            logger.error(f"Failed to initialize Silero VAD model pool: {ex}")
            raise

    def _bytes_to_numpy(self, audio_bytes: bytes) -> np.ndarray:
        # Convert bytes to int16 array
        audio_int16 = np.frombuffer(audio_bytes, dtype=np.int16)

        # Convert to float32 and normalize to [-1, 1]
        audio_float32 = audio_int16.astype(np.float32) / 32768.0
        
        return audio_float32

    def _get_model_and_lock(self, session_id: str):
        """Select an ONNX engine template and lock, not session inference state."""
        if self.model_pool_size == 1:
            return self.model_pool[0], self.model_locks[0]
        
        # Use session_id hash to consistently assign model
        model_idx = hash(session_id) % self.model_pool_size
        return self.model_pool[model_idx], self.model_locks[model_idx]

    def _create_vad_iterator(self, session_id: str, model=None):
        if model is None:
            template, _ = self._get_model_and_lock(session_id)
            # OnnxWrapper.reset_states replaces its recurrent state, context,
            # sample-rate and batch-size history. A shallow copy therefore keeps
            # the expensive ONNX Runtime session shared while owning its history.
            model = copy(template)
            model.reset_states()
        return self.VADIteratorClass(
            model,
            threshold=self.speech_probability_threshold,
            sampling_rate=self.sample_rate,
        )

    def _detect_speech_silero(self, audio_bytes: bytes, session: RecordingSession) -> bool:
        try:
            # Convert bytes to numpy array
            audio_np = self._bytes_to_numpy(audio_bytes)

            # Convert to torch tensor
            audio_tensor = torch.from_numpy(audio_np)

            # Both inference modes use the same session-owned state wrapper.
            _, model_lock = self._get_model_and_lock(session.session_id)
            model = session.vad_iterator.model

            with model_lock:
                if self.use_vad_iterator:
                    # Use session's VAD iterator for stateful processing (with smoothing)
                    speech_dict = session.vad_iterator(audio_tensor, return_seconds=False)

                    # Update state based on speech_dict
                    if speech_dict:
                        if "start" in speech_dict:
                            session.is_speech_active = True
                        elif "end" in speech_dict:
                            session.is_speech_active = False

                    # Return current state (maintains previous state when no boundary detected)
                    return session.is_speech_active
                else:
                    # Use model directly (no smoothing)
                    with torch.no_grad():
                        speech_prob = model(audio_tensor, self.sample_rate).item()
                    return speech_prob > self.speech_probability_threshold

        except Exception as e:
            logger.error(f"Error in Silero VAD detection: {e}")
            return False

    async def _should_end_turn_with_gate(
        self,
        session: RecordingSession,
        recorded_duration: float,
        text: Optional[str] = None,
    ) -> bool:
        """Confirm a VAD turn-end candidate with optional gates."""
        should_end = await self.turn_end_gate_manager.should_end_turn(
            session=session,
            audio_factory=lambda: bytes(session.buffer),
            sample_rate=self.sample_rate,
            channels=self.channels,
            recorded_duration=recorded_duration,
            silence_duration=session.silence_duration,
            silence_duration_threshold=self.silence_duration_threshold,
            text=text,
        )
        if self.turn_end_gates:
            if not should_end and session.turn_end_gate_hold_active:
                session.turn_end_gate_held = True
            elif should_end:
                self._finalize_turn_end_gate_timing(session)
        return should_end

    def _mark_silence_threshold_reached(self, session: RecordingSession):
        if session.silence_threshold_reached_at is not None:
            return
        now_monotonic = time.perf_counter()
        session.silence_threshold_reached_at = now_monotonic
        session.speech_end_at = datetime.now(timezone.utc) - timedelta(
            seconds=session.silence_duration
        )
        session.silence_threshold_time = session.silence_duration
        if self.turn_end_gates:
            session.turn_end_gate_held = False

    def _finalize_turn_end_gate_timing(self, session: RecordingSession):
        if (
            not self.turn_end_gates
            or session.silence_threshold_reached_at is None
            or session.turn_end_gate_time is not None
        ):
            return
        stt_time = session.stt_after_threshold_time or 0.0
        session.turn_end_gate_time = max(
            0.0,
            time.perf_counter() - session.silence_threshold_reached_at - stt_time,
        )

    def _build_vad_performance_metadata(self, session: RecordingSession) -> Optional[dict]:
        self._finalize_turn_end_gate_timing(session)
        timing = session.snapshot_turn_end_timing()
        return {"vad_performance": timing} if timing is not None else None

    async def execute_on_speech_detected(
        self,
        recorded_data: bytes,
        recorded_duration: float,
        session_id: str,
        metadata: Optional[dict] = None,
    ):
        await self._execute_on_speech_detected(
            recorded_data, None, metadata, recorded_duration, session_id
        )

    def _apply_audio_filters(self, samples: bytes, session_id: str) -> bytes:
        for audio_filter in self.audio_filters:
            try:
                samples = audio_filter.process(samples, session_id)
            except RecoverableAudioFilterError as exc:
                logger.warning(
                    "Dropped audio chunk after recoverable filter error: filter=%s, session=%s, audio_bytes=%s, error=%s",
                    type(audio_filter).__name__, session_id, len(samples), exc,
                )
                return b""
        return samples

    async def process_samples(self, samples: bytes, session_id: str) -> bool:
        if self.to_linear16:
            samples = self.to_linear16(samples)

        # Apply acoustic filters (near-field gate, noise suppression, etc.)
        samples = self._apply_audio_filters(samples, session_id)

        session = self.get_session(session_id)

        if not samples:
            # A filter is buffering audio, or this chunk was dropped.
            return session.is_recording

        if self.should_mute():
            self.turn_end_gate_manager.reset_session(session_id, session=session)
            session.reset()
            session.preroll_buffer.clear()
            session.vad_buffer.clear()
            logger.debug("SileroSpeechDetector is muted.")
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
            logger.debug(f"Speech detected: {speech_detected}, duration: {session.record_duration:.2f}, silence: {session.silence_duration:.2f}, session: {session.session_id}")

        if speech_detected:
            await self._execute_on_voiced(session_id)

        if not session.is_recording:
            if speech_detected:
                # Start recording
                session.reset()
                session.is_recording = True

                for f in session.preroll_buffer:
                    session.buffer.extend(f)

                session.buffer.extend(samples)
                session.record_duration += sample_duration

        else:
            # In Recording
            session.buffer.extend(samples)
            session.record_duration += sample_duration

            if speech_detected:
                session.reset_turn_end_timing()
                session.silence_duration = 0
                self.turn_end_gate_manager.reset_session(session.session_id, session=session)
            else:
                session.silence_duration += sample_duration

            # Check if we've exceeded min_duration and call callback once
            # Check on_recording_started trigger condition
            await self._check_and_trigger_recording_started(session)

            if session.record_duration >= self.max_duration:
                if self.debug:
                    logger.info(f"Recording max duration reached: {session.record_duration} sec")
                recorded_data = bytes(session.buffer)
                metadata = self._build_vad_performance_metadata(session)
                asyncio.create_task(self.execute_on_speech_detected(
                    recorded_data,
                    session.duration_to_speech_end(),
                    session.session_id,
                    metadata,
                ))
                self.turn_end_gate_manager.reset_session(session.session_id, session=session)
                session.reset()

            elif session.silence_duration >= self.silence_duration_threshold:
                self._mark_silence_threshold_reached(session)
                recorded_duration = session.record_duration - session.silence_duration
                if recorded_duration < self.min_duration:
                    if self.debug:
                        logger.info(f"Recording too short: {recorded_duration} sec")
                else:
                    if not await self._should_end_turn_with_gate(session, recorded_duration):
                        return session.is_recording

                    if self.debug:
                        logger.info(f"Recording finished: {recorded_duration} sec")
                    recorded_data = bytes(session.buffer)
                    metadata = self._build_vad_performance_metadata(session)
                    asyncio.create_task(self.execute_on_speech_detected(
                        recorded_data,
                        recorded_duration,
                        session.session_id,
                        metadata,
                    ))
                session.reset()

        return session.is_recording

    async def process_stream(self, input_stream: AsyncGenerator[bytes, None], session_id: str):
        logger.info("SileroSpeechDetector start processing stream.")

        try:
            async for data in input_stream:
                if not data:
                    break
                await self.process_samples(data, session_id)
                await asyncio.sleep(0.0001)
        finally:
            await self.finalize_session(session_id)

        logger.info("SileroSpeechDetector finish processing stream.")

    async def finalize_session(self, session_id):
        turn_taking_session = self._close_turn_taking_session(session_id)
        self.delete_session(session_id)
        if turn_taking_session is not None:
            await turn_taking_session.aclose()

    def get_session(self, session_id: str):
        session = self.recording_sessions.get(session_id)
        if session is None:
            vad_iterator = self._create_vad_iterator(session_id)
            session = RecordingSession(session_id, self.preroll_buffer_count, vad_iterator)
            self.recording_sessions[session_id] = session
        self._init_turn_taking_session(session_id)
        if session.amplitude_threshold is None:
            session.amplitude_threshold = self.amplitude_threshold
        return session

    def reset_session(self, session_id: str):
        if session := self.recording_sessions.get(session_id):
            self.turn_end_gate_manager.reset_session(session_id, session=session)
            session.reset()

    def reset_session_audio_state(self, session_id: str, clear_preroll: bool = True):
        """Reset recording-related audio state while keeping session metadata.

        Unlike reset(), this also clears preroll_buffer and vad_buffer which
        reset() intentionally preserves for continuous recording operation.
        Use this at turn boundaries to prevent residual audio from leaking
        into the next turn.
        """
        if session := self.recording_sessions.get(session_id):
            self.turn_end_gate_manager.reset_session(session_id, session=session)
            dropped_buffer_bytes = len(session.buffer)
            dropped_preroll_bytes = sum(len(f) for f in session.preroll_buffer)
            dropped_vad_bytes = len(session.vad_buffer)
            was_recording = session.is_recording
            recorded_duration = session.record_duration
            silence_duration = session.silence_duration
            session.reset()
            session.vad_buffer.clear()
            if clear_preroll:
                session.preroll_buffer.clear()
            if self.debug:
                logger.info(
                    "Silero VAD audio state reset: session=%s, clear_preroll=%s, was_recording=%s, dropped_buffer_bytes=%s, dropped_preroll_bytes=%s, dropped_vad_bytes=%s, recorded_duration=%.3f, silence_duration=%.3f",
                    session_id,
                    clear_preroll,
                    was_recording,
                    dropped_buffer_bytes,
                    dropped_preroll_bytes,
                    dropped_vad_bytes,
                    recorded_duration,
                    silence_duration
                )

    def delete_session(self, session_id: str):
        self._close_turn_taking_session(session_id)
        if session_id in self.recording_sessions:
            self.turn_end_gate_manager.reset_session(session_id, session=self.recording_sessions[session_id])
            self.recording_sessions[session_id].reset()
            del self.recording_sessions[session_id]
        else:
            self.turn_end_gate_manager.reset_session(session_id)
        for audio_filter in self.audio_filters:
            try:
                audio_filter.reset_session(session_id)
            except Exception:
                logger.error("Error resetting audio filter session state", exc_info=True)

    def get_session_data(self, session_id: str, key: str):
        session = self.recording_sessions.get(session_id)
        if session:
            return session.data.get(key)

    def set_session_data(self, session_id: str, key: str, value: any, create_session: bool = False):
        if create_session:
            session = self.get_session(session_id)
        else:
            session = self.recording_sessions.get(session_id)

        if session:
            session.data[key] = value

    def set_speech_probability_threshold(self, threshold: float):
        """Set Silero VAD speech probability threshold"""
        self.speech_probability_threshold = threshold
        # Preserve the session-owned model binding when rebuilding iterators.
        for session in self.recording_sessions.values():
            session.vad_iterator = self._create_vad_iterator(
                session.session_id, model=session.vad_iterator.model
            )
        logger.debug(f"Updated Silero VAD speech probability threshold to {threshold}")

    def reset_vad_state(self, session_id: str = None):
        """Reset VAD iterator state for specific session or all sessions"""
        if session_id:
            session = self.recording_sessions.get(session_id)
            if session and session.vad_iterator:
                session.vad_iterator.reset_states()
                logger.debug(f"Silero VAD state reset for session {session_id}")
        else:
            # Reset all sessions
            for session in self.recording_sessions.values():
                if session.vad_iterator:
                    session.vad_iterator.reset_states()
            logger.debug("Silero VAD state reset for all sessions")

    def set_volume_db_threshold(self, session_id: str, value: float):
        session = self.get_session(session_id)
        session.amplitude_threshold = 32767 * (10 ** (value / 20.0))
