"""Exercise InterruptionContext with a fake pipeline. No providers, files, or network."""

from types import SimpleNamespace

import pytest

from aiavatar.sts import playback as sts_playback
from aiavatar.sts.interruption import InterruptionContext
from aiavatar.sts.models import STSRequest, STSResponse


SESSION = "session"
CONTEXT = "conversation"


class FakeVAD:
    def on_speech_started(self, handler):
        self.speech_started = handler
        return handler


class FakePipeline:
    def __init__(self):
        self.vad = FakeVAD()
        self.channels = {}

    def on_before_start(self, handler=None, *, channels=None):
        self.before_start = handler
        self.channels["before_start"] = channels
        return handler

    def on_before_llm(self, handler=None, *, channels=None):
        self.before_llm = handler
        self.channels["before_llm"] = channels
        return handler

    async def run_hooks(self, request):
        await self.before_start(request)
        await self.before_llm(request)

    def on_finalize(self, handler):
        self.finalize = handler
        return handler

    def on_shutdown(self, handler):
        self.shutdown = handler
        return handler


def capture(sts):
    metadata = {}
    sts.vad.speech_started(SESSION, metadata)
    return metadata


@pytest.mark.asyncio
async def test_notes_wrap_the_request_in_order_with_custom_templates():
    sts = FakePipeline()
    context = InterruptionContext(
        get_active_transaction_id={SESSION: "answer"}.get,
        spoken_template="Heard [{spoken_text}] {request_text}",
        discarded_template="Dropped [{discarded_text}] {request_text}",
    )
    context.bind(sts, channels="websocket")
    context.open_session(SESSION)
    context.observe(STSResponse(type="start", session_id=SESSION, context_id=CONTEXT, transaction_id="answer"))
    for text in ("ABCD", "EFGH"):
        context.observe(STSResponse(
            type="chunk", session_id=SESSION, transaction_id="answer", voice_text=text, audio_data=b"voice",
        ))
    context.handle_playback_event(
        SESSION, event="start", playback_id="first", transaction_id="answer", text="ABCD", duration_seconds=4,
    )
    context.handle_playback_event(SESSION, event="end", playback_id="first", completed=True)
    context.handle_playback_event(SESSION, event="discarded", transaction_id="answer", text="EFGH")

    request = STSRequest(
        session_id=SESSION, context_id=CONTEXT, text="<channel name='ws' />Wait", recognized_text="Wait",
        metadata=capture(sts),
    )
    assert InterruptionContext.get_interruption(request).spoken_text == "ABCD"

    # The interruption note comes before start; discard reports are read later.
    await sts.before_start(request)
    assert request.text == "Heard [ABCD] <channel name='ws' />Wait"
    await sts.before_llm(request)

    assert sts.channels == {"before_start": "websocket", "before_llm": "websocket"}
    assert request.text == "Dropped [EFGH] Heard [ABCD] <channel name='ws' />Wait"


@pytest.mark.asyncio
async def test_before_audio_note_quotes_the_recognized_text_of_unanswered_turns():
    sts = FakePipeline()
    active = {}
    context = InterruptionContext(
        get_active_transaction_id=active.get, before_audio_template="Pending [{previous_request}] {request_text}",
    )
    context.bind(sts)
    context.open_session(SESSION)

    first = STSRequest(
        session_id=SESSION, context_id=CONTEXT, transaction_id="first",
        text="$Current date and time: now\n\nPlan a trip.", recognized_text="Plan a trip.",
    )
    context.track(first)
    await sts.run_hooks(first)
    assert first.text == "$Current date and time: now\n\nPlan a trip."
    context.observe(STSResponse(type="start", session_id=SESSION, context_id=CONTEXT, transaction_id="first"))
    active[SESSION] = "first"

    # The first answer has sent no audio when the user speaks again.
    second = STSRequest(
        session_id=SESSION, context_id=CONTEXT, transaction_id="second",
        text="Add lunch.", recognized_text="Add lunch.", metadata=capture(sts),
    )
    await sts.run_hooks(second)
    assert second.text == "Pending [Plan a trip.] Add lunch."


def open_context(monkeypatch):
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(sts_playback, "monotonic", lambda: clock.now)
    sts = FakePipeline()
    active = {}
    context = InterruptionContext(
        get_active_transaction_id=active.get,
        spoken_template="Heard [{spoken_text}] {request_text}",
        before_audio_template="Pending [{previous_request}] {request_text}",
    )
    context.bind(sts)
    context.open_session(SESSION)
    return sts, context, active, clock


def start_response(context, active, transaction_id):
    context.observe(STSResponse(type="start", session_id=SESSION, context_id=CONTEXT, transaction_id=transaction_id))
    active[SESSION] = transaction_id


def send_audio(context, transaction_id, text, *, ack=False):
    context.observe(STSResponse(
        type="chunk", session_id=SESSION, transaction_id=transaction_id, voice_text=text, audio_data=b"voice",
    ))
    if not ack:
        context.mark_answered(SESSION, transaction_id)


def play(context, clock, transaction_id, text, *, at):
    # One character per second.
    clock.now = at
    context.handle_playback_event(
        SESSION, event="start", playback_id=transaction_id, transaction_id=transaction_id,
        text=text, duration_seconds=len(text),
    )


async def user_turn(sts, transaction_id, text, metadata):
    request = STSRequest(
        session_id=SESSION, context_id=CONTEXT, transaction_id=transaction_id,
        text=text, recognized_text=text, metadata=metadata,
    )
    await sts.before_start(request)
    return request.text


async def speak_over_first_answer(monkeypatch):
    """B starts speaking one second into A's answer, which stops a second later."""
    sts, context, active, clock = open_context(monkeypatch)
    assert await user_turn(sts, "A", "a?", capture(sts)) == "a?"
    start_response(context, active, "A")
    send_audio(context, "A", "AAAA")
    play(context, clock, "A", "AAAA", at=10)
    clock.now = 11
    onset = capture(sts)
    clock.now = 12
    context.handle_playback_event(SESSION, event="end", playback_id="A", completed=False)
    assert await user_turn(sts, "B", "b?", onset) == "Heard [A] b?"
    return sts, context, active, clock


@pytest.mark.asyncio
@pytest.mark.parametrize("onset_before_start", [True, False], ids=["onset-before-start", "onset-after-start"])
async def test_turns_without_answers_after_heard_audio_replace_spoken_note(monkeypatch, onset_before_start):
    sts, context, active, _ = await speak_over_first_answer(monkeypatch)
    # C can start speaking before B's response starts. A barge-in mute then drops B's whole answer.
    if onset_before_start:
        onset = capture(sts)
        start_response(context, active, "B")
    else:
        start_response(context, active, "B")
        onset = capture(sts)
    assert await user_turn(sts, "C", "c?", onset) == "Pending [b?] c?"

    start_response(context, active, "C")
    assert await user_turn(sts, "D", "d?", capture(sts)) == "Pending [b?\nc?] d?"


@pytest.mark.asyncio
@pytest.mark.parametrize(("played", "heard"), [(True, "CC"), (False, "AA")], ids=["played", "not-played"])
async def test_spoken_note_returns_after_a_later_answer_is_sent(monkeypatch, played, heard):
    sts, context, active, clock = await speak_over_first_answer(monkeypatch)
    start_response(context, active, "B")
    assert await user_turn(sts, "C", "c?", capture(sts)) == "Pending [b?] c?"

    # C's answer covers both requests. D speaks over it, or before the client reports its playback.
    start_response(context, active, "C")
    send_audio(context, "C", "CCCC")
    if played:
        play(context, clock, "C", "CCCC", at=20)
        clock.now = 22
    assert await user_turn(sts, "D", "d?", capture(sts)) == f"Heard [{heard}] d?"


@pytest.mark.asyncio
async def test_answer_sent_before_the_turn_starts_keeps_spoken_note(monkeypatch):
    sts, context, active, _ = await speak_over_first_answer(monkeypatch)
    start_response(context, active, "B")
    onset = capture(sts)
    # B's answer reached the client before the barge-in mute. Answers are checked when C starts.
    send_audio(context, "B", "BBBB")
    assert await user_turn(sts, "C", "c?", onset) == "Heard [AA] c?"


@pytest.mark.asyncio
async def test_resumed_answer_keeps_spoken_note_without_quoting_its_request(monkeypatch):
    sts, context, active, clock = open_context(monkeypatch)
    assert await user_turn(sts, "Q", "q?", capture(sts)) == "q?"
    # A deferred answer sends only an ACK and an ordinary final.
    start_response(context, active, "Q")
    send_audio(context, "Q", "OK", ack=True)
    context.observe(STSResponse(type="final", session_id=SESSION, transaction_id="Q"))
    context.mark_answered(SESSION, "Q")

    # The resumed answer has no user turn of its own, and D speaks over it.
    start_response(context, active, "R")
    send_audio(context, "R", "RRRR")
    play(context, clock, "R", "RRRR", at=30)
    clock.now = 32
    assert await user_turn(sts, "D", "d?", capture(sts)) == "Heard [RR] d?"


@pytest.mark.asyncio
async def test_requests_outside_open_sessions_or_user_turns_are_unchanged():
    sts = FakePipeline()
    context = InterruptionContext(get_active_transaction_id=lambda _session_id: None)
    context.bind(sts)
    request = STSRequest(session_id=SESSION, context_id=CONTEXT, text="Hello", recognized_text="Hello")

    await sts.run_hooks(request)
    assert capture(sts) == {}

    context.open_session(SESSION)
    await sts.run_hooks(request)
    assert request.text == "Hello"
    assert context.get_ledger(SESSION) is not None

    await sts.finalize(SESSION)
    assert context.get_ledger(SESSION) is None
    assert capture(sts) == {}


def test_requires_a_vad_that_reports_speech_start():
    sts = FakePipeline()
    sts.vad = object()
    context = InterruptionContext(get_active_transaction_id=lambda _session_id: None)
    with pytest.raises(ValueError, match="on_speech_started"):
        context.bind(sts)


def test_plugin_registers_hooks_only_when_bound_once():
    sts = FakePipeline()
    context = InterruptionContext(get_active_transaction_id=lambda _session_id: None)
    assert not hasattr(sts, "before_start")

    context.bind(sts)
    assert hasattr(sts, "before_start")
    with pytest.raises(RuntimeError, match="already bound"):
        context.bind(FakePipeline())
