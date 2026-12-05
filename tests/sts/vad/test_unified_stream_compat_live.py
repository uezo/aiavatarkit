"""The real-audio tests of SileroStreamSpeechDetector, run on UnifiedStreamSpeechDetector.

The tests are taken from test_stream.py as they are. This module replaces
SileroStreamSpeechDetector in that module with UnifiedStreamSpeechDetector and a live engine,
so the detectors that the tests make, in their bodies and in the `detector` fixture, are
unified ones. They take the parameters of SileroStreamSpeechDetector; `speech_recognizer` and
`segment_silence_threshold` have no counterpart and are ignored. Each test runs with the Azure
engine and with the Amazon Transcribe engine.

Only the tests that send real speech (tests/sts/stt/data/hello.wav) or use the real STT are
taken. The other tests in test_stream.py use a fake VAD model and fake recognizers with
synthetic audio, which a live engine cannot recognize.

Integration test: it uses the real Silero VAD model, and sends audio to Azure Speech and
Amazon Transcribe, which bill for it. Credentials come from the process environment:
AZURE_API_KEY and AZURE_REGION for Azure; AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, the
optional AWS_SESSION_TOKEN, and AWS_REGION or AWS_DEFAULT_REGION (default ap-northeast-1) for
Amazon. An engine without its configuration or SDK is skipped. Nothing is written to disk.
"""

import asyncio
import os

import pytest
import pytest_asyncio

import test_stream as stream_tests
# The fixtures of the taken tests.
from test_stream import detector, speech_recognizer, stt_wav_path, test_output_dir  # noqa: F401
from aiavatar.sts.vad.unified_stream import UnifiedStreamSpeechDetector


# The taken tests.
test_process_samples_speech_detection_with_text = stream_tests.test_process_samples_speech_detection_with_text
test_on_speech_detecting_callback = stream_tests.test_on_speech_detecting_callback
test_on_recording_started_callback = stream_tests.test_on_recording_started_callback
test_on_recording_started_with_text_condition = stream_tests.test_on_recording_started_with_text_condition
test_should_trigger_recording_started_custom = stream_tests.test_should_trigger_recording_started_custom
test_silence_only_no_detection = stream_tests.test_silence_only_no_detection
test_segment_tracking_reset_on_session_reset = stream_tests.test_segment_tracking_reset_on_session_reset
test_detector_inherits_from_silero_detector = stream_tests.test_detector_inherits_from_silero_detector
test_max_duration_exceeded = stream_tests.test_max_duration_exceeded
test_volume_db_threshold_filtering = stream_tests.test_volume_db_threshold_filtering
test_session_data = stream_tests.test_session_data
test_recognition_sequence_ordering = stream_tests.test_recognition_sequence_ordering
test_muted_detector = stream_tests.test_muted_detector


def test_the_taken_tests_get_unified_detectors(detector):
    assert isinstance(detector, UnifiedStreamSpeechDetector)


def azure_engine():
    pytest.importorskip("azure.cognitiveservices.speech")
    key, region = os.getenv("AZURE_API_KEY"), os.getenv("AZURE_REGION")
    if not (key and region):
        pytest.skip("AZURE_API_KEY and AZURE_REGION are not set")
    from aiavatar.sts.vad.stream_recognition.azure import AzureStreamRecognitionEngine
    return AzureStreamRecognitionEngine(azure_subscription_key=key, azure_region=region, azure_language="ja-JP")


def amazon_engine():
    pytest.importorskip("amazon_transcribe")
    key_id, secret = os.getenv("AWS_ACCESS_KEY_ID"), os.getenv("AWS_SECRET_ACCESS_KEY")
    if not (key_id and secret):
        pytest.skip("AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY are not set")
    from aiavatar.sts.vad.stream_recognition.amazon_transcribe import AmazonTranscribeStreamRecognitionEngine
    return AmazonTranscribeStreamRecognitionEngine(
        aws_region=os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or "ap-northeast-1",
        aws_access_key_id=key_id,
        aws_secret_access_key=secret,
        aws_session_token=os.getenv("AWS_SESSION_TOKEN"),
        aws_language="ja-JP",
    )


@pytest.fixture(params=["azure", "amazon"])
def engine(request):
    return {"azure": azure_engine, "amazon": amazon_engine}[request.param]()


@pytest_asyncio.fixture(autouse=True)
async def unified_detectors(engine, monkeypatch):
    """Make test_stream.py create unified detectors with the engine, and close their streams."""
    unified_detectors = []
    unclosed_streams = []

    class UnifiedAsSileroStream(UnifiedStreamSpeechDetector):
        def __init__(self, *, speech_recognizer=None, segment_silence_threshold=None, **kwargs):
            super().__init__(engine=engine, **kwargs)
            unified_detectors.append(self)

        def _close_stream_later(self, stream):
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                # The `detector` fixture deletes its sessions after the test's event loop has stopped.
                unclosed_streams.append(stream)
                return
            super()._close_stream_later(stream)

    monkeypatch.setattr(stream_tests, "SileroStreamSpeechDetector", UnifiedAsSileroStream)
    yield
    for unified in unified_detectors:
        for session_id in list(unified.recording_sessions):
            await unified.finalize_session(session_id)
        await asyncio.gather(*unified._closing_streams, return_exceptions=True)
    for stream in unclosed_streams:
        await stream.close()
