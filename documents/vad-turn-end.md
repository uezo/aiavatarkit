# Semantic turn end

Acoustic VAD ends a turn when the user has been silent long enough. That is wrong whenever
someone pauses mid-thought — after a conjunction, during a filler, or while recalling a
name. Turn-end gates run *after* the silence threshold is reached and decide whether the
utterance is really finished.

- [Smart Turn Gate](#smart-turn-gate)
- [Filler-Only Gate](#filler-only-gate)
- [Namo Turn Gate](#namo-turn-gate)
- [Jev Turn Gate](#jev-turn-gate)
- [OpenAI Decisions Turn Gate](#openai-decisions-turn-gate)
- [Microsoft Decision Turn Gate](#microsoft-decision-turn-gate)
- [LLM Turn Gate](#llm-turn-gate)
- [Session Hold Gate](#session-hold-gate)
- [Custom Gate](#custom-gate)
- [See also](#see-also)

AIAvatarKit supports semantic VAD by combining acoustic VAD with optional turn-end gates. The acoustic VAD first detects a turn-end candidate from silence, then turn-end gates inspect audio, recognized text, or model-specific signals to decide whether the user's utterance is semantically complete.

`SileroSpeechDetector` and `SileroStreamSpeechDetector` can use built-in gates such as Smart Turn, Filler-only, Namo Turn, Jev, OpenAI Decisions, Microsoft Decision, and LLM-based gates. You can also implement your own `TurnEndGate` when you need domain-specific turn-end logic. Gates are called only after `silence_duration_threshold` has already been reached. All gates must pass to end the turn. If any gate returns "wait", the detector keeps the current recording open until the user resumes speaking or the waiting gate's timeout forces the turn to end.

This is useful for utterances that contain a short pause but are likely to continue, such as trailing conjunctions, filler phrases, or incomplete requests.

```python
vad = SileroSpeechDetector(
    silence_duration_threshold=0.5,
    turn_end_gates=[my_gate],
)
```

Gate timeouts are measured after `silence_duration_threshold` has been reached. For example, with `silence_duration_threshold=0.5` and a gate timeout of `2.0`, the longest silence wait is approximately 2.5 seconds.

Gate coordination is handled by `TurnEndGateManager`. VAD detectors only ask the manager whether the current turn-end candidate should end or keep recording. The manager keeps per-session wait state, passes previous gate decisions through `TurnEndGateContext`, and uses the longest timeout among gates that returned wait. If the detector reaches `max_duration`, it still ends the turn even when a gate is holding it, so gate waits cannot keep the recording buffer open forever. The reported `recorded_duration` then ends at the speech end where the hold started, without the silence held after it.

Gates can opt into background execution by setting `run_in_background=True`. Background gates do not block audio processing while they are pending. While pending, their `timeout` is used as a provisional wait timeout, so a detector can be configured with only background gates. When a background gate finishes, its result replaces the provisional pending decision. If the result is still pending when the timeout expires, it is ignored and the turn ends.

`SmartTurnEndGate` and `NamoTurnEndGate` use one ONNX Runtime session per gate instance and serialize inference with an internal lock. This is fine for typical usage because gates run only after a VAD turn-end candidate, not for every audio chunk. For very high concurrency, create separate gate instances per detector or worker process, or add a small gate/session pool if turn-end gate latency becomes visible.

## Smart Turn Gate

`SmartTurnEndGate` uses [pipecat-ai/smart-turn](https://github.com/pipecat-ai/smart-turn) to classify the current recorded audio as complete or incomplete.

```sh
pip install "aiavatar[smart-turn]"
```

```python
from aiavatar.sts.vad.silero import SileroSpeechDetector
from aiavatar.sts.vad.turn_end_gates.smart_turn import SmartTurnEndGate

turn_end_gate = SmartTurnEndGate(
    threshold=0.5,
    timeout=1.5,
    debug=True,
)

vad = SileroSpeechDetector(
    silence_duration_threshold=0.5,
    turn_end_gates=[turn_end_gate],
    debug=True,
)
```

To use a local Smart Turn ONNX model instead of downloading from Hugging Face, set `model_path`:

```python
turn_end_gate = SmartTurnEndGate(
    model_path="/models/smart-turn-v3.2-cpu.onnx",
)
```

## Filler-Only Gate

`FillerOnlyTurnEndGate` waits longer when the recognized text is only a filler phrase, or ends with a trailing filler phrase, such as "えっと", "あの", "um", or "uh". It normalizes text before matching, so spaces, punctuation, and symbols are ignored; for example, "えっと。" matches "えっと". One-character fillers such as "あ" are not used for trailing-filler matching, and short replies that can be meaningful answers, such as "うん", are not included in the default filler list.

This gate is most useful with `SileroStreamSpeechDetector`, because it needs recognized text.

```python
from aiavatar.sts.vad.turn_end_gates import FillerOnlyTurnEndGate, FillerPhrase

filler_gate = FillerOnlyTurnEndGate(
    name="filler",
    fillers=[
        FillerPhrase("あの", match="suffix", timeout=6.0),
        FillerPhrase("えっと", match="suffix"),
        "um",  # str means exact match
    ],
    timeout=5.0,
    debug=True,
)
```

## Namo Turn Gate

`NamoTurnEndGate` uses [videosdk-live/NAMO-Turn-Detector-v1](https://github.com/videosdk-live/NAMO-Turn-Detector-v1) to classify recognized text as end-of-turn or not-end-of-turn. It is most useful with `SileroStreamSpeechDetector`, because the stream detector can pass accumulated partial recognition text to the gate.

```sh
pip install "aiavatar[namo-turn]"
```

This gate is part of the built-in application's default stack, so the `aiavatar` command
offers to install the extra for you on first run — see
[Getting started](getting-started.md#semantic-vad-dependencies). In your own scripts, install
it yourself.

```python
from aiavatar.sts.vad.stream import SileroStreamSpeechDetector
from aiavatar.sts.vad.turn_end_gates.filler import FillerOnlyTurnEndGate
from aiavatar.sts.vad.turn_end_gates.namo_turn import NamoTurnEndGate

filler_gate = FillerOnlyTurnEndGate(
    name="filler",
    timeout=5.0,
)

turn_end_gate = NamoTurnEndGate(
    name="namo",
    language="ja",   # Japanese model. Use language=None for the multilingual model.
    threshold=0.5,
    force_end_phrases=["こんにちは"],
    timeout=1.5,
    debug=True,
)

vad = SileroStreamSpeechDetector(
    speech_recognizer=speech_recognizer,
    segment_silence_threshold=0.05,
    silence_duration_threshold=0.5,
    turn_end_gates=[
        filler_gate,
        turn_end_gate,
    ],
    debug=True,
)
```

`threshold` is the minimum predicted probability of class 1 ("End of Turn"). Higher values require stronger evidence before ending the turn, so they hold the turn more often.

`force_end_phrases` is an optional list of exact utterances that should end the turn without running the model. Matching ignores case, whitespace, full-width variants, punctuation, and symbols, so `"こんにちは。"` matches `"こんにちは"`. Longer utterances such as `"こんにちは、今日は相談があります"` do not match.

For long recordings, Namo keeps the end of the recognized text when tokenized text exceeds the model limit, because turn-end detection depends most on the final words. If no text is available, `NamoTurnEndGate` defaults to ending the turn. You can change this with `no_text_should_end=False`.

To run Namo from local files without downloading from Hugging Face, set both `model_path` and `tokenizer_path`:

```python
turn_end_gate = NamoTurnEndGate(
    language="ja",
    model_path="/models/namo/model_quant.onnx",
    tokenizer_path="/models/namo/tokenizer",
)
```

## Jev Turn Gate

`JevTurnEndGate` sends recognized text to TypeSafe's Jev API and asks whether the speaker's turn should be held open. It uses [Noul](https://docs.typesafe.ai/primitives/noul), which returns the probability of a yes answer. Here, that value is `p_hold`: a higher value means the speaker is more likely to continue. Use `SileroStreamSpeechDetector` to supply accumulated partial recognition text.

The default policy has three hold durations:

| Hold probability | Decision | Additional silence timeout |
| --- | --- | --- |
| `p_hold < 0.6` | Allow the turn to end | None |
| `0.6 <= p_hold < 0.8` | Hold briefly | 0.4 seconds |
| `0.8 <= p_hold < 0.9` | Hold | 1.0 second |
| `p_hold >= 0.9` | Hold longer | 2.0 seconds |

Pass a long-lived `httpx.AsyncClient` and your API key. The gate reuses the client; the application owns it and must close it after stopping audio processing and pending gate tasks. In this example, the application supplies `speech_recognizer` and an async `serve_audio(vad)` function that runs and shuts down the detector before returning.

```python
import os

import httpx

from aiavatar.sts.vad.stream import SileroStreamSpeechDetector
from aiavatar.sts.vad.turn_end_gates.jev import JevTurnEndGate


async def run(speech_recognizer, serve_audio):
    async with httpx.AsyncClient() as http_client:
        jev_gate = JevTurnEndGate(
            http_client=http_client,
            api_key=os.environ["TYPESAFE_API_KEY"],
            model="jev-latest",
            # Omit hold_ranges to use the three default ranges above.
            request_timeout=1.0,
            run_in_background=True,
        )
        vad = SileroStreamSpeechDetector(
            speech_recognizer=speech_recognizer,
            silence_duration_threshold=0.5,
            turn_end_gates=[jev_gate],
        )
        await serve_audio(vad)
```

Set `hold_ranges` to one or more `(minimum_probability, additional_silence_seconds)` pairs to use any number of ranges. The highest matching threshold wins, including an exact boundary match; below the first threshold, the gate allows the turn to end. For example, this configuration uses four hold durations:

```python
jev_gate = JevTurnEndGate(
    http_client=http_client,
    api_key=os.environ["TYPESAFE_API_KEY"],
    hold_ranges=[
        (0.55, 0.3),
        (0.70, 0.6),
        (0.85, 1.2),
        (0.95, 3.0),
    ],
)
```

Thresholds must be finite numbers in `[0, 1]`, in strictly increasing order. Durations must be finite positive seconds in nondecreasing order. An empty range list, duplicate thresholds, malformed pairs, or invalid numbers raise `ValueError` during construction. The gate copies the supplied ranges, so changing the input list later does not change its policy. To allow immediate completion below a score, put that score in the first range; do not add a zero-second range.

For a two-range policy, you can also use `hold_threshold`, `long_hold_threshold`, `hold_timeout`, and `long_hold_timeout`. Supplying any of these fills omitted values with `0.5`, `0.8`, `0.8`, and `2.0`, respectively. These arguments cannot be combined with `hold_ranges`; omit all policy arguments to use the three default ranges.

The gate's default name is `"jev"`. Set `instructions` to customize the Noul question while preserving the meaning that yes means hold. Returned `TurnEndDecision.confidence` is `1 - p_hold`, the estimated end-of-turn probability, matching Namo's convention. It is not a separate confidence value from Jev.

Set `debug=True` on `JevTurnEndGate` to log one INFO line per successful evaluation, including the transcript, decision, hold probability, elapsed seconds, and hold timeout. Newlines in the transcript are escaped so the record stays on one line. Keep the detector's `debug=False` if you do not need its additional VAD and gate-manager logs; the Jev logger must be enabled at INFO level to display these records.

Jev runs in the background by default. Inference starts **after** the normal silence threshold, so API latency is not hidden inside that initial silence wait. Hold timeouts count additional silence in incoming PCM audio from the threshold, not from the API response. `request_timeout` limits the API request in wall-clock seconds; while the request is pending, the provisional gate timeout is the larger of `request_timeout` and the longest configured hold duration. The selected range replaces that provisional timeout when the response arrives; if its silence budget is already exhausted, the next manager check allows the turn to end. Measure STT and API wall-clock latency together when tuning responsiveness.

During a latched silence hold, the manager does not call the API again. Speech resuming cancels a pending decision and allows a fresh decision at the next turn-end candidate. Empty text makes no request and allows the turn to end; request failures, malformed responses, and request timeouts also allow it to end. Task cancellation propagates normally.

Set `turn_end_gates=[jev_gate]` to use Jev alone. If combined with other gates, any waiting gate still holds the turn, and the longest active timeout applies.

## OpenAI Decisions Turn Gate

`DecisionsTurnEndGate` uses the [OpenAI Decisions API](https://developers.openai.com/api/docs/guides/decisions)
to estimate whether the speaker will continue. Its `hold` predicate returns
`p_hold`: a higher probability means the turn should remain open. Like Jev, it
evaluates recognized text; audio is not uploaded. It uses the existing `httpx`
dependency and needs no additional SDK or provider extra.

Pass your OpenAI API key and an application-owned `httpx.AsyncClient`. The gate
does not read environment variables itself. In this example, `serve_audio(vad)`
runs and shuts down the detector, including pending gate work, before returning:

```python
import os

import httpx

from aiavatar.sts.vad.stream import SileroStreamSpeechDetector
from aiavatar.sts.vad.turn_end_gates.decisions import DecisionsTurnEndGate


async def run(speech_recognizer, serve_audio):
    async with httpx.AsyncClient() as http_client:
        decisions_gate = DecisionsTurnEndGate(
            http_client=http_client,
            api_key=os.environ["OPENAI_API_KEY"],
            model="gpt-6-luna",
            request_timeout=1.0,
            run_in_background=True,
        )
        vad = SileroStreamSpeechDetector(
            speech_recognizer=speech_recognizer,
            silence_duration_threshold=0.5,
            turn_end_gates=[decisions_gate],
        )
        await serve_audio(vad)
```

| Option | Default | Meaning |
| --- | --- | --- |
| `http_client`, `api_key` | Required | Reusable HTTPX async client and OpenAI API key. |
| `model` | `"gpt-6-luna"` | Decisions model name. |
| `name` | `"decisions"` | Gate name; use distinct names for multiple instances in one manager. |
| `hold_ranges` | `((0.6, 0.4), (0.8, 1.0), (0.9, 2.0))` | Pairs of minimum hold probability and additional silence seconds. |
| `request_timeout` | `1.0` | Total HTTP request deadline in seconds, also applied to HTTPX I/O phases. |
| `run_in_background` | `True` | Evaluate without blocking audio processing. |
| `instructions` | Built-in instructions | Replacement instructions; true must mean hold the turn open. |
| `debug` | `False` | Log successful evaluations, including the transcript. |

The default hold policy matches [Jev's three ranges](#jev-turn-gate): below 0.6
the turn ends; thresholds of 0.6, 0.8, and 0.9 hold it for an additional 0.4, 1.0,
and 2.0 seconds respectively. The highest matching threshold wins, including an
exact boundary match. For custom `hold_ranges`, thresholds must be finite numbers
in `[0, 1]` in strictly increasing order; durations must be finite positive
seconds in nondecreasing order. The gate copies the ranges at construction.

The legacy `hold_threshold`, `long_hold_threshold`, `hold_timeout`, and
`long_hold_timeout` arguments select a two-range policy. Supplying any of
them fills omitted values with 0.5, 0.8, 0.8 seconds, and 2.0 seconds respectively.
Do not combine them with `hold_ranges`; omit all policy arguments for the three
default ranges.

Hold durations count additional silence after the VAD threshold, not after the
API response. While a background request is pending, the manager uses
`max(request_timeout, longest_hold_timeout)` as a provisional timeout, with
reason `decisions_pending` for the default gate name. The actual result replaces
that provisional hold. Returned `confidence` is `1 - p_hold`.

The request sends one named `hold` predicate to `POST https://api.openai.com/v1/decisions`.
Its JSON text `input` contains the transcript and recording/silence durations.
The default instructions reproduce Jev's judging policy and true/false criteria.
Custom `instructions` replace the **entire predicate instruction**, including
the criteria; Jev instead keeps a separate criteria field when its instructions
are customized.

Answers are selected by name rather than array position. Missing or duplicate
answers, wrong types, invalid JSON, and probabilities outside finite `[0, 1]`
are rejected; booleans are not probabilities. Empty text skips the API and
allows completion. Timeouts, HTTP errors, and malformed responses also allow
completion, with no confidence. Cancellation propagates. Requests are neither
automatically retried nor redirected. Error logs contain exception types rather
than response bodies, headers, or exception messages.

Result reasons are `decisions_complete`, `decisions_incomplete`,
`decisions_long_hold`, `decisions_no_text`, and `decisions_error`.
For the separate interruption classifier, see
[DecisionsTurnTakingGate](vad-turn-taking.md#decisionsturntakinggate).

The test file includes mock-transport checks and live API cases. Live cases run
automatically when `OPENAI_API_KEY` is available in the environment or
`pytest.ini`'s `[pytest] env` block, and incur API usage charges. No additional
opt-in flag is required; only missing credentials cause live cases to skip.

```sh
python3 -m pytest -c /dev/null --rootdir=. -p no:cacheprovider \
  tests/sts/vad/test_decisions_gates.py -q
```

## Microsoft Decision Turn Gate

`MicrosoftDecisionTurnEndGate` sends recognized text to a deployed
[Microsoft-Decision-1 model](https://ai.azure.com/catalog/models/Microsoft-Decision-1)
in Microsoft Foundry. It implements the same Noul hold question and hold-time
policy as `JevTurnEndGate`, using the deployed model's `answers.hold.noul` value
as `p_hold`. Audio is not uploaded. It uses the existing `httpx` dependency.

Copy the **full inference endpoint** and **deployment name** from the deployment's
Details page. Use an API key for that same Foundry resource. An Azure OpenAI key
for a different resource will not work. The deployment name is sent as `model`;
it need not be the catalog model name `Microsoft-Decision-1`.

```python
import os

import httpx

from aiavatar.sts.vad.stream import SileroStreamSpeechDetector
from aiavatar.sts.vad.turn_end_gates.microsoft_decision import MicrosoftDecisionTurnEndGate


async def run(speech_recognizer, serve_audio):
    async with httpx.AsyncClient() as http_client:
        decision_gate = MicrosoftDecisionTurnEndGate(
            http_client=http_client,
            api_key=os.environ["DECISION_API_KEY"],
            endpoint=os.environ["DECISION_ENDPOINT"],
            deployment_name=os.environ["DECISION_DEPLOYMENT_NAME"],
            request_timeout=1.0,
            run_in_background=True,
        )
        vad = SileroStreamSpeechDetector(
            speech_recognizer=speech_recognizer,
            silence_duration_threshold=0.5,
            turn_end_gates=[decision_gate],
        )
        await serve_audio(vad)
```

For example, `DECISION_ENDPOINT` has the form
`https://YOUR-RESOURCE.services.ai.azure.com/providers/microsoft/v1/systemone`,
and `DECISION_DEPLOYMENT_NAME` might be `Decision-1`. The gate sends the key in
the `api-key` header and does not follow redirects. It does not read environment
variables or configuration files itself; the application supplies its settings.

The default gate name is `microsoft_decision`. Its default ranges are identical
to Jev's: below `0.6`, allow the turn to end; from `0.6`, wait up to `0.4` seconds;
from `0.8`, wait up to `1.0` second; from `0.9`, wait up to `2.0` seconds. These are
additional silence durations counted from the VAD threshold, not from receipt
of the API response. `hold_ranges`, the four legacy threshold/timeout options,
`instructions`, `run_in_background`, and `debug` behave as documented for Jev
above. Matching defaults do not imply equally calibrated model probabilities;
evaluate the thresholds with representative transcripts.

The HTTP client remains application-owned. Background requests are canceled
when speech resumes or the session is reset, and the manager does not repeatedly
request scores during a latched silence hold. `request_timeout` defaults to
`1.0` second and bounds the complete request. Empty transcripts, timeouts, HTTP
errors, and invalid probabilities allow the turn to end. Cancellation propagates.
`TurnEndDecision.confidence` means `1 - p_hold`. Debug logging includes the text;
failure logs exclude response bodies, request headers, and exception messages.

To check the API locally with synthetic Japanese examples, set the three
environment variables above and run:

```sh
python -m examples.turn_end_gate_microsoft_decision
python -m examples.turn_end_gate_microsoft_decision --text '確認するので少し待ってください。'
```

The example makes billable requests and prints the hold probability, selected
timeout, and client-observed elapsed time. Use `--request-timeout 3` to inspect a
slow deployment separately from the default one-second gate deadline. Stop audio
processing and pending gate work before closing the HTTP client in a live app.


## LLM Turn Gate

`LLMTurnEndGate` uses an OpenAI-compatible Chat Completions client to make a slower but more flexible text-based decision. It is useful as a second-stage gate after a cheaper gate has already decided to wait. It runs in the background by default, so the current audio receive loop is not blocked while waiting for the LLM response.

Pass a long-lived client instance to the constructor. The gate reuses that client instead of creating one per decision, so the underlying HTTP connection pool can be reused.

```python
from openai import AsyncOpenAI

from aiavatar.sts.vad.stream import SileroStreamSpeechDetector
from aiavatar.sts.vad.turn_end_gates import FillerOnlyTurnEndGate
from aiavatar.sts.vad.turn_end_gates.llm import LLMTurnEndGate
from aiavatar.sts.vad.turn_end_gates.namo_turn import NamoTurnEndGate

openai_client = AsyncOpenAI(api_key=OPENAI_API_KEY)

filler_gate = FillerOnlyTurnEndGate(
    name="filler",
    timeout=5.0,
)

namo_gate = NamoTurnEndGate(
    name="namo",
    language="ja",
    threshold=0.5,
    timeout=1.5,
)

llm_gate = LLMTurnEndGate(
    openai_client=openai_client,
    model="gpt-4.1-mini",
    depends_on=["filler", "namo"],
    timeout=10.0,
    request_timeout=2.0,
    debug=True,
)

vad = SileroStreamSpeechDetector(
    speech_recognizer=speech_recognizer,
    silence_duration_threshold=0.5,
    turn_end_gates=[
        filler_gate,
        namo_gate,
        llm_gate,
    ],
)
```

When `depends_on` is set, the LLM gate runs only if one of the named previous gates returned
wait. The value can be a string or a list of gate names. In the example above, normal
utterances do not call the LLM; the LLM is only called when the filler or Namo gate waits.

A background LLM gate contributes its timeout as soon as it starts, even while its result is
still pending. The manager uses the longest timeout among all waiting and pending gates; it
does not wait for one gate's timeout and then add another.

For example, suppose Namo returns wait with `timeout=3.0` and the LLM gate has `timeout=5.0`.
The times below start after `silence_duration_threshold` has already been reached:

```text
0 seconds  Namo returns wait; the background LLM gate starts.
3 seconds  The LLM may still be pending. The turn stays open because its 5-second timeout applies.
5 seconds  If the LLM is still pending, the turn ends.
```

If the LLM returns an end decision after 2 seconds, the Namo timeout remains and the turn can
end after 3 seconds. If it returns an end decision after 4 seconds, Namo's timeout has already
passed, so the turn ends then. If the LLM returns wait, the 5-second timeout remains.

`timeout` controls how long the gate may keep the turn open. `request_timeout` separately
limits the LLM API request itself.

`LLMTurnEndGate` accepts `temperature` and `reasoning_effort`, but only passes them to the API when they are explicitly set. Use the option supported by the model you choose.

## Session Hold Gate

`SessionHoldTurnEndGate` lets application logic hold the next turn-end candidate for a specific session. Unlike gates that inspect the current audio or recognized text, this gate is armed in advance when the application knows that the next answer may need more thinking time.

For example, a restaurant-search assistant may ask the user to choose a cuisine, describe their preferences, or recall an area or budget. These answers often begin with hesitation and contain pauses, such as "Well... maybe Italian." The assistant can prefix questions like these with a control tag such as `<require_restaurant_preferences />`. When the tag is detected, the session hold gate allows a longer pause for the next user answer instead of ending the turn at the normal silence threshold.

```python
from aiavatar.sts.llm import LLMResponse
from aiavatar.sts.vad.silero import SileroSpeechDetector
from aiavatar.sts.vad.turn_end_gates.session_hold import SessionHoldTurnEndGate

REQUIRE_PREFERENCES_TAG = "<require_restaurant_preferences />"

session_hold_gate = SessionHoldTurnEndGate(debug=True)

vad = SileroSpeechDetector(
    silence_duration_threshold=0.5,
    turn_end_gates=[session_hold_gate],
    debug=True,
)

# Pass vad to AIAvatar when creating aiavatar_app.

# Prompt convention for the LLM:
# Prefix a question with <require_restaurant_preferences /> when its answer may
# require the user to recall details, compare options, or think aloud.
# Example:
# <require_restaurant_preferences />What kind of food are you in the mood for?

@aiavatar_app.sts.process_llm_chunk
async def hold_restaurant_preference_answer(
    llm_chunk: LLMResponse,
    session_id: str,
    user_id: str,
) -> dict:
    if REQUIRE_PREFERENCES_TAG in (llm_chunk.text or ""):
        session_hold_gate.hold(
            session_id,
            timeout=3.0,
            reason="restaurant_preferences",
        )
    return {}
```

The tag is detected while the LLM response is streaming, before the next user turn, and AIAvatarKit removes control tags such as this one from the synthesized voice text. With the settings above, the normal turn-end candidate is detected after 0.5 seconds of silence, and the armed gate can keep the recording open for up to 3.0 additional seconds. The hold is consumed by that candidate; subsequent turns use the normal silence threshold unless another tagged response arms the gate again.

## Custom Gate

Implement `TurnEndGate` to plug in your own decision logic. Gates receive the current recorded audio, timing information, the session id, recognized text when available, and a context containing previous gate decisions.

```python
from aiavatar.sts.vad.turn_end_gates import TurnEndDecision, TurnEndGate, TurnEndGateContext

class MyTurnEndGate(TurnEndGate):
    async def should_end_turn(
        self,
        *,
        audio: bytes,
        sample_rate: int,
        channels: int,
        recorded_duration: float,
        silence_duration: float,
        session_id: str,
        text: str | None = None,
        session=None,
        context: TurnEndGateContext | None = None,
    ) -> TurnEndDecision:
        if text and text.endswith("and"):
            return TurnEndDecision(should_end=False, confidence=0.9, reason="continues", timeout=3.0)
        return TurnEndDecision(should_end=True, confidence=0.9, reason="complete")
```

## See also

- [Speech detector](vad.md) — the detectors that gates plug into
- [Audio filters](vad-filters.md) — processing audio before detection

---

[← Documentation index](../README.md#-documentation)
