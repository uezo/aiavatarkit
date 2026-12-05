# Unified stream speech detector

`UnifiedStreamSpeechDetector` combines Silero VAD with a cloud streaming speech recognition
service. Silero VAD decides where each turn starts and ends, as in
`SileroStreamSpeechDetector`, and the service gives the text. Everything that
`SileroStreamSpeechDetector` adds therefore also works with Azure Speech or Amazon Transcribe:
audio filters, `on_speech_started`, partial results, turn-end gates, turn-taking gates, and text
validation.

| Engine | Class | Module | Extra install |
| --- | --- | --- | --- |
| Azure Speech | `AzureStreamRecognitionEngine` | `aiavatar.sts.vad.stream_recognition.azure` | `azure-cognitiveservices-speech` |
| Amazon Transcribe | `AmazonTranscribeStreamRecognitionEngine` | `aiavatar.sts.vad.stream_recognition.amazon_transcribe` | `amazon-transcribe` |

To recognize audio with a batch `SpeechRecognizer`, use `SileroStreamSpeechDetector`.

## Usage

```python
from aiavatar.sts.vad.unified_stream import UnifiedStreamSpeechDetector
from aiavatar.sts.vad.stream_recognition.azure import AzureStreamRecognitionEngine

vad = UnifiedStreamSpeechDetector(
    engine=AzureStreamRecognitionEngine(
        azure_subscription_key=AZURE_API_KEY,
        azure_region=AZURE_REGION,
        azure_language="ja-JP",
        segmentation_silence_timeout=0.3,  # Shorter than silence_duration_threshold
    ),
    silence_duration_threshold=0.5,
    final_wait_timeout=1.0,
    # The other SileroStreamSpeechDetector parameters, such as audio_filters,
    # turn_end_gates and turn_taking_gate, work as there.
)
```

```python
from aiavatar.sts.vad.unified_stream import UnifiedStreamSpeechDetector
from aiavatar.sts.vad.stream_recognition.amazon_transcribe import AmazonTranscribeStreamRecognitionEngine

vad = UnifiedStreamSpeechDetector(
    engine=AmazonTranscribeStreamRecognitionEngine(
        aws_region="ap-northeast-1",
        aws_access_key_id=AWS_ACCESS_KEY_ID,          # Optional: default credential chain if omitted
        aws_secret_access_key=AWS_SECRET_ACCESS_KEY,  # Optional
        aws_language="ja-JP",
        partial_results_stability="high",             # Optional: partial-result stabilization
    ),
)
```

The detector takes the parameters of `SileroStreamSpeechDetector` except `speech_recognizer`
and `segment_silence_threshold`, plus `engine` and `final_wait_timeout`. It is a subclass of
`SileroStreamSpeechDetector`, so adapters that check for a stream detector treat it as one.

## When the turn ends

The turn ends at the later of two points:

- the silence after the last speech reaches `silence_duration_threshold`, as in
  `SileroStreamSpeechDetector`;
- the recording has final results: it has text, none of its phrases is partial, and they reach
  the last speech that Silero VAD heard in it.

The service gives a phrase some time after it ends, often after the silence has reached the
threshold. The last condition keeps the turn open for a phrase that the user adds after a pause,
even when the phrases before it are already final. Silero VAD judges each chunk as a whole, so
speech that it hears up to 0.25 seconds past the end of the last phrase still counts as reached.

When the silence reaches the threshold first, the recording stays open and the detector waits
for the final results, as it does for a turn-end gate that answers wait. Speech during the wait
resets the silence and continues the turn. When the recording has no final results after
`final_wait_timeout` seconds past the threshold, the turn ends with the text it has, including
partial results. A recording with no text at all, such as noise, is dropped after that wait.
The turn uses the text that the recording has when it ends, so a partial result that a later
result takes back, such as with an empty final result, is not used. A turn also waits that long when Silero VAD hears speech after the last phrase that the service
gives no result for, as can happen for a cough. A final result without text counts too: Azure
gives one for a sound that it cannot recognize, and the turn then ends at the threshold.

The turn-end gates run after the wait, so text-based gates see the final text. Their timeouts
count from the silence threshold, as always, so the wait uses part of them. In
`metadata["vad_performance"]`, the wait counts as `stt_after_threshold_time`.

`max_duration` ends the recording without waiting, with the text it has.

For Azure, keep `segmentation_silence_timeout` shorter than `silence_duration_threshold`. Azure
then usually makes the phrases final before the silence reaches the threshold, and the turn
ends at the threshold. With a longer value, the turn ends when Azure makes the last phrase final.

## One stream for each session

Each session opens one recognition stream with its first audio and keeps it until the session
ends: `finalize_session()` closes it before returning, and `delete_session()` closes it in the
background. The stream does not reconnect for each turn. An engine connects again only when its
connection fails or the service ends the stream, and waits longer each time connecting fails
again.

The stream receives all audio after the audio filters, as it arrives. While `should_mute`
returns `True`, it receives silence of the same length instead, so the service does not close
the stream and its times stay in step with the audio. The service bills that silence like other
audio.

### Which turn a result belongs to

The service gives each result the time of its phrase in the audio it received. The detector
counts the audio it sends on the same clock, and gives each result to the recording whose audio
it is in:

- A result whose audio is in the pre-roll of a recording belongs to that recording, even when it
  arrives before Silero VAD starts the recording.
- A recording that ends uses up the phrases it has. The detector tells phrases apart by
  `phrase_id`, so their later results are not used, even when those change the times of the
  phrase or arrive after the next recording starts.
- A phrase that a recording that ended did not use belongs to the next recording when its audio
  is in that recording's audio, pre-roll included. This happens when the service gives a phrase
  only after the turn has ended, such as a short phrase that the user adds just before the end,
  or the start of the next utterance, which the service can hear a little before Silero VAD
  does. After `max_duration` ends a recording, the speech goes on into the next recording in
  the same way. A recording that the turn-taking gate does not take counts as ended, not as
  dropped, since the gate decides after the turn has ended.
- When a recording is dropped at a silence, as too short, without text, or with invalid text,
  the phrases that start in its speech, before the end of the last speech that Silero VAD heard
  in it, are dropped with it, also when the service gives them only after the end.
- Phrases that start in audio that `reset_session_audio_state()` drops, or before muted audio,
  are not used: the detector drops the recording and its pre-roll in both cases.
- A later result replaces the earlier one of its phrase. When it moves the phrase into speech or
  audio that is dropped, the phrase leaves the recording with its earlier text.

The phrases of one recording are joined in order. Languages written without spaces (`ja`, `zh`,
`yue`) join them as they are, and other languages with a space; set `text_separator` on the
engine to change it. `on_speech_detecting` receives the text of the recording so far whenever
it changes, and `on_recording_started` can trigger on its length, as with segment recognition.
When a later result takes back all the text, `on_speech_detecting` is not called with empty
text, so a handler that starts work from the text, such as pre-generating a quick response,
does not start it from nothing. The turn then ends without the text it took back.

## Differences from SileroStreamSpeechDetector

- Speech during the wait for final results continues the turn. `SileroStreamSpeechDetector`
  ends the turn on the audio up to the threshold while it waits for recognition. Two utterances
  with a short pause between them can therefore become one turn.
- There is no `SpeechRecognizer`: `set_speech_recognizer()` raises `NotImplementedError`.
- When a turn ends with partial text (after `final_wait_timeout`, or at `max_duration`) and the
  user goes on speaking, the service may continue the same phrase. The ended recording has used
  that phrase, so the words after the end are not used. In the same way, the words of a phrase
  that goes on past `reset_session_audio_state()` or a mute are not used.
  `SileroStreamSpeechDetector` recognizes the audio of the next recording, so it keeps them.
- `AmazonTranscribeStreamRecognitionEngine` takes mono audio only.

## Writing an engine

An engine implements `StreamRecognitionEngine.open_stream()` and returns a
`StreamRecognitionStream` (`aiavatar.sts.vad.stream_recognition`):

- `send(audio)` takes PCM16 audio without blocking and without raising.
- Results are `StreamRecognitionResult(phrase_id, text, is_final, start, end)`. `start` and `end`
  are seconds of the audio sent to the stream, counted from its first byte and across
  reconnects, including audio that a broken connection lost. The results of one phrase share
  `phrase_id`, and the last one is final. Do not give another phrase of the stream the same
  `phrase_id`, also after a reconnect: the detector tells phrases apart by it, so the results of
  one phrase can change its `start` and `end`, and `start` can equal `end`. The detector compares
  `end` with the speech that Silero VAD hears, so an `end` well before the end of the phrase's
  audio makes turns wait.
- Results and errors are delivered on the event loop, one at a time and in order, awaiting each
  handler.
- `close()` delivers nothing after it returns.

## Tests

The deterministic tests use a fake engine for the detector, and fake SDK objects for the
engines. No provider, network, or credentials are used. Run from the repository root:

```sh
python -m pytest -c /dev/null --rootdir=. -p no:cacheprovider \
  tests/sts/vad/test_unified_stream.py tests/sts/vad/test_stream_recognition_engines.py -q
```

## See also

- [Speech detector (VAD)](vad.md) — the other detectors, including `SileroStreamSpeechDetector`
- [Semantic turn end](vad-turn-end.md) — gates that hold a turn through a pause
- [Semantic turn taking](vad-turn-taking.md) — gates for speech during assistant playback
- [Audio filters](vad-filters.md) — filters that run before detection and recognition
