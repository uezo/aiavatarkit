"""Coordinate response delivery with a user who is still speaking."""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
import logging

from ..sts.deferred_answer import DeferredAnswerScheduler
from ..sts.models import STSRequest, STSResponse
from .base import Adapter
from .models import AIAvatarResponse

logger = logging.getLogger(__name__)


@dataclass
class _FirstAudio:
    transaction_id: str
    hold: bool = False
    supersedes: str | None = None


@dataclass
class _Session:
    active: _FirstAudio | None = None
    # The first acceptance notification stores the turn; the other takes it.
    unpaired: dict[str, _FirstAudio] = field(default_factory=dict)


class FirstResponseAudioHold:
    """Hold the first non-ACK audio for VAD requests and deferred voice answers.

    With barge-in enabled, wait for the VAD to settle the user's speech. A
    SileroStream recording may also be awaiting a turn-taking/accept decision.
    An explicit ``applies_to`` replaces the default request selection.
    """

    def __init__(self, *, applies_to: Callable[[STSRequest], bool] | None = None):
        self._applies_to = applies_to
        self._adapter: Adapter | None = None
        self._vad = None
        self._debug = False
        self._sessions: dict[str, _Session] = {}

    def bind(self, adapter: Adapter) -> None:
        """Register the hold on one adapter's channel, once."""
        if self._adapter is not None:
            raise RuntimeError("FirstResponseAudioHold is already bound to an adapter")
        self._adapter = adapter
        sts = adapter.sts
        self._vad = sts.vad
        self._debug = getattr(sts, "debug", False)
        sts.on_accepted(self._on_accepted, channels=adapter.channel)
        sts.on_response(self._on_pipeline_response, channels=adapter.channel)
        adapter.on_response(self._on_response)
        sts.on_finalize(self._on_finalize)
        sts.on_shutdown(self._on_shutdown)

    async def _on_accepted(self, request: STSRequest) -> None:
        session_id = request.session_id
        session = self._sessions.setdefault(session_id, _Session())
        transaction_id = request.transaction_id
        # Dispatch continues through the response. This recording has passed
        # the gate; its remaining handoff is the adapter's accepted notification.
        recording = getattr(self._vad, "recording_sessions", {}).get(session_id)
        recording_id = (request.metadata or {}).get("recording_id")
        if request.audio_duration > 0 and isinstance(recording_id, str) and recording is not None:
            getattr(recording, "pending_speech_tasks", {}).pop(recording_id, None)
        turn = session.unpaired.pop(transaction_id, None)
        if turn is None:
            previous_id = session.active.transaction_id if session.active is not None else None
            turn = _FirstAudio(transaction_id, supersedes=previous_id)
            session.unpaired[transaction_id] = turn
        if self._applies_to is None:
            turn.hold = request.audio_duration > 0 or DeferredAnswerScheduler.is_resume(request)
        else:
            turn.hold = self._applies_to(request)

    async def _on_finalize(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    async def _on_shutdown(self) -> None:
        self._sessions.clear()

    async def _on_pipeline_response(self, request: STSRequest, response: STSResponse) -> None:
        # A superseded transaction's final can be filtered out before adapter hooks.
        if response.type in ("final", "canceled", "cancelled", "error"):
            session = self._sessions.get(request.session_id)
            if session is not None:
                session.unpaired.pop(request.transaction_id, None)

    async def _on_response(self, message: AIAvatarResponse, response: STSResponse) -> None:
        session_id = response.session_id
        transaction_id = response.transaction_id
        session = self._sessions.get(session_id)
        if response.type in ("accepted", "start") and transaction_id:
            session = self._sessions.setdefault(session_id, _Session())
            if session.active is not None and session.active.transaction_id == transaction_id:
                return
            turn = session.unpaired.pop(transaction_id, None)
            if turn is None:
                if response.type == "start":
                    return
                turn = session.unpaired[transaction_id] = _FirstAudio(transaction_id)
            session.active = turn
            return
        if session is None or not transaction_id:
            return
        active = session.active
        if response.type in ("final", "canceled", "cancelled", "error"):
            session.unpaired.pop(transaction_id, None)
            if active is not None and active.transaction_id == transaction_id:
                session.active = None
            return
        if active is None or active.transaction_id != transaction_id or not active.hold:
            return
        if (
            response.type != "chunk" or not message.audio_data
            or (message.voice_text_tag or response.voice_text_tag) == "ack"
            or (response.metadata or {}).get("is_guardrail_triggered")
        ):
            return
        active.hold = False

        recordings = getattr(self._vad, "recording_sessions", {})
        recording = recordings.get(session_id)
        if recording is None:
            return
        logged = False
        while (
            self._sessions.get(session_id) is session and session.active is active
            and recordings.get(session_id) is recording
            and self._vad.get_session_data(session_id, "barge_in_enabled") is True
        ):
            if recording.is_recording and getattr(recording, "on_recording_started_triggered", False):
                await asyncio.sleep(0)  # Let the VAD's scheduled mute run before delivery.
                return
            pending = getattr(recording, "pending_speech_tasks", {})
            if not recording.is_recording and not pending and not any(
                turn.supersedes == transaction_id for turn in session.unpaired.values()
            ):
                return
            if self._debug and not logged:
                logger.info("Holding first response audio: transaction=%s", transaction_id)
                logged = True
            await asyncio.sleep(0.02)
