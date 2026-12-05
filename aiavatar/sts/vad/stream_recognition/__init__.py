"""Streaming recognition engines for UnifiedStreamSpeechDetector.

The engines that use a provider SDK are in their own modules, so that importing this
package does not need any SDK:

- `aiavatar.sts.vad.stream_recognition.azure.AzureStreamRecognitionEngine`
- `aiavatar.sts.vad.stream_recognition.amazon_transcribe.AmazonTranscribeStreamRecognitionEngine`
"""

from .base import (
    StreamRecognitionEngine,
    StreamRecognitionResult,
    StreamRecognitionStream,
    default_text_separator,
)
