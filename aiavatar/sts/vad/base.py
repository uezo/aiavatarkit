from abc import ABC, abstractmethod
import asyncio
from collections import deque
import logging
from typing import AsyncGenerator, Dict, List, Callable, Awaitable, Optional, Any
from .turn_taking_gates import TurnTakingGate, TurnTakingSession

logger = logging.getLogger(__name__)


class RecordingSessionBase:
    """Base class for recording sessions with common interface for on_recording_started trigger."""
    def __init__(self, session_id: str, preroll_buffer_count: int = 5):
        self.session_id = session_id
        self.is_recording: bool = False
        self.buffer: bytearray = bytearray()
        self.silence_duration: float = 0
        self.record_duration: float = 0
        self.preroll_buffer: deque = deque(maxlen=preroll_buffer_count)
        self.data: dict = {}
        self.on_recording_started_triggered: bool = False
        # For text-based trigger condition (used by stream detector)
        self.last_recognized_text: Optional[str] = None

    def reset(self):
        self.buffer.clear()
        self.is_recording = False
        self.silence_duration = 0
        self.record_duration = 0
        self.on_recording_started_triggered = False
        self.last_recognized_text = None


class SpeechDetector(ABC):
    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        on_recording_started_min_duration: float = 1.5,
        on_recording_started_min_text_length: int = 2,
        turn_taking_gate: Optional[TurnTakingGate] = None,
    ):
        self.sample_rate = sample_rate
        self._on_speech_detected: List[Callable[[bytes, str, dict, float, str], Awaitable[None]]] = []
        self.turn_taking_gate = turn_taking_gate
        self.should_mute = lambda: False
        self._on_recording_started: List[Callable[[str], Awaitable[None]]] = []
        self._on_voiced: List[Callable[[str], Awaitable[None]]] = []
        self._should_trigger_recording_started: Optional[Callable[[Optional[str], Any], bool]] = None
        self._session_data: Dict[str, Dict[str, Any]] = {}
        # Parameters for on_recording_started trigger
        self.on_recording_started_min_duration = on_recording_started_min_duration
        self.on_recording_started_min_text_length = on_recording_started_min_text_length

    def on_speech_detected(self, func: Callable[[bytes, str, dict, float, str], Awaitable[None]]) -> Callable[[bytes, str, dict, float, str], Awaitable[None]]:
        """Register callback for speech detection.

        The callback is called with (data: bytes, text: str, metadata: dict, recorded_duration: float, session_id: str).
        Only inputs accepted by the optional turn-taking gate are notified.
        All callbacks run in registration order; return values are ignored.
        """
        self._on_speech_detected.append(func)
        return func

    def _init_turn_taking_session(self, session_id: str) -> None:
        """Ensure gate state exists without replacing an existing live session."""
        if self.turn_taking_gate is not None:
            self.turn_taking_gate.get_session(
                session_id, create=True,
                default_skip_condition=self._default_skip_turn_taking,
            )

    def _default_skip_turn_taking(self, text: Optional[str], recorded_duration: float) -> bool:
        # Allow for rounding: a duration summed from chunk lengths can fall just under the threshold it reaches.
        return recorded_duration >= self.on_recording_started_min_duration - 1e-9

    def _close_turn_taking_session(self, session_id: str) -> Optional[TurnTakingSession]:
        if self.turn_taking_gate is not None:
            return self.turn_taking_gate.close_session(session_id)

    async def _execute_on_speech_detected(self, data: bytes, text: str, metadata: dict, recorded_duration: float, session_id: str):
        """Evaluate the gate before notifying any speech-detected callback."""
        if self.turn_taking_gate is not None:
            decision = await self.turn_taking_gate.evaluate(
                session_id, text, recorded_duration=recorded_duration,
                recording_id=(metadata or {}).get("recording_id"),
                speech_end_at=((metadata or {}).get("vad_performance") or {}).get("speech_end_at"),
            )
            if not decision.should_take_turn:
                return
        if not self._on_speech_detected:
            logger.info(f"Speech detected: len={recorded_duration} sec")
            return
        for handler in self._on_speech_detected:
            try:
                await handler(data, text, metadata, recorded_duration, session_id)
            except Exception:
                logger.error("Error in on_speech_detected callback", exc_info=True)

    def on_recording_started(self, func: Callable[[str], Awaitable[None]]) -> Callable[[str], Awaitable[None]]:
        self._on_recording_started.append(func)
        return func

    def on_voiced(self, func: Callable[[str], Awaitable[None]]) -> Callable[[str], Awaitable[None]]:
        """Register callback for voice activity detection.

        The callback is called with (session_id: str) when voice is detected.
        """
        self._on_voiced.append(func)
        return func

    async def _execute_on_voiced(self, session_id: str):
        """Execute on_voiced callbacks if registered."""
        if not self._on_voiced:
            return
        for handler in self._on_voiced:
            try:
                await handler(session_id)
            except Exception:
                logger.error("Error in on_voiced callback", exc_info=True)

    def should_trigger_recording_started(self, func: Callable[[Optional[str], Any], bool]):
        """Decorator to set custom trigger condition for on_recording_started callback.

        The function receives (text: Optional[str], session: Any) and returns bool.
        If not set, subclasses should use their default trigger logic.
        """
        self._should_trigger_recording_started = func
        return func

    def _default_should_trigger_recording_started(self, text: Optional[str], session: RecordingSessionBase) -> bool:
        """Use duration only with a turn-taking gate; otherwise also use text length."""
        # Duration-based condition. Allow for rounding, as _default_skip_turn_taking does.
        if session.record_duration - session.silence_duration >= self.on_recording_started_min_duration - 1e-9:
            return True
        # Short acknowledgments must reach the gate before they can stop playback.
        if self.turn_taking_gate is None and text and len(text) >= self.on_recording_started_min_text_length:
            return True
        return False

    async def _check_and_trigger_recording_started(self, session: RecordingSessionBase, text: Optional[str] = None):
        """Check trigger condition and fire on_recording_started callback if met."""
        if session.on_recording_started_triggered or not self._on_recording_started:
            return

        # Use text from parameter or session
        check_text = text if text is not None else session.last_recognized_text

        # Use custom function if provided, otherwise use default
        if self._should_trigger_recording_started:
            should_trigger = self._should_trigger_recording_started(check_text, session)
        else:
            should_trigger = self._default_should_trigger_recording_started(check_text, session)

        if should_trigger:
            session.on_recording_started_triggered = True
            for handler in self._on_recording_started:
                async def _run(h, session_id):
                    try:
                        await h(session_id)
                    except Exception:
                        logger.error("Error in on_recording_started callback", exc_info=True)
                asyncio.create_task(_run(handler, session.session_id))

    def get_config(self) -> dict:
        return {}

    def set_config(self, config: dict) -> dict:
        allowed_keys = self.get_config().keys()
        updated = {}
        for k, v in config.items():
            if v is None:
                continue
            if k not in allowed_keys:
                continue
            try:
                setattr(self, k, v)
                updated[k] = v
            except Exception:
                pass
        return updated

    def get_session_data(self, session_id: str, key: str) -> Any:
        """Return a value stored for a detector session."""
        session_data = self._session_data.get(session_id)
        if session_data is not None:
            return session_data.get(key)

    def set_session_data(
        self,
        session_id: str,
        key: str,
        value: Any,
        create_session: bool = False,
    ) -> None:
        """Store a value for a detector session, optionally creating it."""
        if create_session:
            session_data = self._session_data.setdefault(session_id, {})
        else:
            session_data = self._session_data.get(session_id)

        if session_data is not None:
            session_data[key] = value

    @abstractmethod
    async def process_samples(self, samples: bytes, session_id: str = None):
        pass

    @abstractmethod
    async def process_stream(self, input_stream: AsyncGenerator[bytes, None], session_id: str = None):
        pass

    @abstractmethod
    async def finalize_session(self, session_id: str):
        pass


class SpeechDetectorDummy(SpeechDetector):
    async def process_samples(self, samples, session_id = None):
        pass

    async def process_stream(self, input_stream, session_id = None):
        pass

    async def finalize_session(self, session_id):
        if session := self._close_turn_taking_session(session_id):
            await session.aclose()
        self._session_data.pop(session_id, None)
