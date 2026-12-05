"""Azure Speech streaming recognition for UnifiedStreamSpeechDetector."""

import asyncio
import logging
from typing import Optional

from .base import (
    ErrorHandler,
    ResultHandler,
    StreamRecognitionEngine,
    StreamRecognitionResult,
    StreamRecognitionStream,
)

logger = logging.getLogger(__name__)

# Azure gives times in ticks of 100 nanoseconds.
TICKS_PER_SECOND = 10_000_000
# Seconds to wait before replacing a connection that failed, doubling up to the maximum.
RETRY_DELAY_MIN = 1.0
RETRY_DELAY_MAX = 30.0
# Seconds to wait for a recognizer to stop.
STOP_TIMEOUT = 5.0


class AzureStreamRecognitionEngine(StreamRecognitionEngine):
    """Azure Speech continuous recognition, with one recognizer for each session.

    `segmentation_silence_timeout` is the silence, in seconds, after which Azure makes a
    phrase final. Keep it shorter than the detector's `silence_duration_threshold`, so that
    the phrases of a recording are usually final when the silence reaches the threshold.
    None leaves Azure's default.
    """

    def __init__(
        self,
        *,
        azure_subscription_key: str,
        azure_region: str,
        azure_language: str = "ja-JP",
        segmentation_silence_timeout: Optional[float] = 0.3,
        text_separator: Optional[str] = None,
        debug: bool = False,
    ):
        super().__init__(language=azure_language, text_separator=text_separator, debug=debug)
        self.azure_subscription_key = azure_subscription_key
        self.azure_region = azure_region
        self.azure_language = azure_language
        self.segmentation_silence_timeout = segmentation_silence_timeout
        self.speechsdk = self._import_sdk()

    def _import_sdk(self):
        # pip install azure-cognitiveservices-speech
        import azure.cognitiveservices.speech as speechsdk
        return speechsdk

    def open_stream(
        self,
        session_id: str,
        *,
        sample_rate: int,
        channels: int,
        on_result: ResultHandler,
        on_error: ErrorHandler,
    ) -> "AzureRecognitionStream":
        return AzureRecognitionStream(
            self, session_id,
            sample_rate=sample_rate, channels=channels, on_result=on_result, on_error=on_error,
        )

    def create_recognizer(self, sample_rate: int, channels: int):
        """Create a recognizer that reads a push stream, and return both."""
        sdk = self.speechsdk
        speech_config = sdk.SpeechConfig(subscription=self.azure_subscription_key, region=self.azure_region)
        speech_config.speech_recognition_language = self.azure_language
        if self.segmentation_silence_timeout is not None:
            speech_config.set_property(
                sdk.PropertyId.Speech_SegmentationSilenceTimeoutMs,
                str(int(self.segmentation_silence_timeout * 1000)),
            )
        audio_format = sdk.audio.AudioStreamFormat(
            samples_per_second=sample_rate, bits_per_sample=16, channels=channels,
        )
        push_stream = sdk.audio.PushAudioInputStream(stream_format=audio_format)
        recognizer = sdk.SpeechRecognizer(
            speech_config=speech_config,
            audio_config=sdk.audio.AudioConfig(stream=push_stream),
        )
        return recognizer, push_stream


class _Connection:
    """One recognizer, and where its audio starts on the clock of the stream."""

    def __init__(self, generation: int, recognizer, push_stream, base: float):
        self.generation = generation
        self.recognizer = recognizer
        self.push_stream = push_stream
        self.base = base
        # The phrase of the next recognizing event. Each recognized event ends a phrase.
        self.phrase_index = 0
        # The start of the recognition, which runs on a worker thread.
        self.started: Optional[asyncio.Future] = None


class AzureRecognitionStream(StreamRecognitionStream):
    """A session's recognizer.

    The SDK calls the event handlers on its own threads. They pass what the events say to
    the event loop, which delivers the results in the order the SDK gave them. When the
    recognizer fails, the error is delivered, and a new recognizer takes the audio sent
    after a delay.
    """

    def __init__(
        self,
        engine: AzureStreamRecognitionEngine,
        session_id: str,
        *,
        sample_rate: int,
        channels: int,
        on_result: ResultHandler,
        on_error: ErrorHandler,
    ):
        self.engine = engine
        self.session_id = session_id
        self.sample_rate = sample_rate
        self.channels = channels
        self.bytes_per_second = sample_rate * channels * 2
        self.on_result = on_result
        self.on_error = on_error
        self.loop = asyncio.get_running_loop()
        # Results and errors to deliver, in order.
        self.events: asyncio.Queue = asyncio.Queue()
        self.sent_bytes = 0
        self.connection: Optional[_Connection] = None
        self.generation = 0
        # When to replace a connection that failed, in loop time, and the delay after the next failure.
        self.reconnect_at: Optional[float] = None
        self.retry_delay = RETRY_DELAY_MIN
        self.closed = False
        self.stopping: set = set()
        self.delivery = self.loop.create_task(self._deliver())
        self._connect()

    def send(self, audio: bytes) -> None:
        if self.closed:
            return
        if self.connection is None and self.reconnect_at is not None and self.loop.time() >= self.reconnect_at:
            self._connect()
        if self.connection is not None:
            try:
                self.connection.push_stream.write(audio)
            except Exception as ex:
                self._fail(self.connection, ex)
        self.sent_bytes += len(audio)

    async def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        connection, self.connection = self.connection, None
        self.delivery.cancel()
        await asyncio.gather(self.delivery, return_exceptions=True)
        if connection is not None:
            await self._stop(connection)
        await asyncio.gather(*self.stopping, return_exceptions=True)

    def _connect(self):
        self.reconnect_at = None
        self.generation += 1
        try:
            recognizer, push_stream = self.engine.create_recognizer(self.sample_rate, self.channels)
        except Exception as ex:
            self._fail(None, ex)
            return
        # The audio sent from now on is the audio of this recognizer.
        connection = _Connection(self.generation, recognizer, push_stream, self.sent_bytes / self.bytes_per_second)
        recognizer.recognizing.connect(lambda evt: self._from_sdk(connection, "recognizing", evt))
        recognizer.recognized.connect(lambda evt: self._from_sdk(connection, "recognized", evt))
        recognizer.canceled.connect(lambda evt: self._from_sdk(connection, "canceled", evt))
        self.connection = connection
        connection.started = self.loop.run_in_executor(None, recognizer.start_continuous_recognition)
        connection.started.add_done_callback(lambda future: self._on_started(connection, future))
        if self.engine.debug:
            logger.info(f"Azure recognizer {connection.generation} started at {connection.base:.2f}s: session={self.session_id}")

    def _on_started(self, connection: _Connection, future: asyncio.Future):
        if not future.cancelled() and future.exception() is not None:
            self._fail(connection, future.exception())

    def _from_sdk(self, connection: _Connection, kind: str, evt):
        """Read an SDK event on the SDK's thread, and pass what it says to the event loop."""
        try:
            if kind == "canceled":
                details = evt.cancellation_details
                data = (details.reason, details.error_details)
            else:
                result = evt.result
                data = (result.reason, result.text, result.offset, result.duration)
            self.loop.call_soon_threadsafe(self._on_sdk_event, connection, kind, data)
        except Exception:
            logger.error("Error handling an Azure recognition event", exc_info=True)

    def _on_sdk_event(self, connection: _Connection, kind: str, data: tuple):
        if self.closed or connection is not self.connection:
            return
        sdk = self.engine.speechsdk
        if kind == "recognizing":
            _, text, offset, duration = data
            self._put_result(connection, text, offset, duration, is_final=False)
        elif kind == "recognized":
            reason, text, offset, duration = data
            if reason == sdk.ResultReason.RecognizedSpeech:
                self._put_result(connection, text, offset, duration, is_final=True)
            elif reason == sdk.ResultReason.NoMatch:
                # The phrase has no text after all.
                self._put_result(connection, "", offset, duration, is_final=True)
            else:
                return
            connection.phrase_index += 1
        elif kind == "canceled":
            reason, error_details = data
            if reason == sdk.CancellationReason.Error:
                self._fail(connection, RuntimeError(f"Azure speech recognition error: {error_details}"))

    def _put_result(self, connection: _Connection, text: Optional[str], offset: int, duration: int, is_final: bool):
        start = connection.base + (offset or 0) / TICKS_PER_SECOND
        self.events.put_nowait(StreamRecognitionResult(
            phrase_id=f"{connection.generation}-{connection.phrase_index}",
            text=text or "",
            is_final=is_final,
            start=start,
            end=start + (duration or 0) / TICKS_PER_SECOND,
        ))
        # The connection works.
        self.retry_delay = RETRY_DELAY_MIN

    def _fail(self, connection: Optional[_Connection], error: Exception):
        """Deliver the error, and let send() replace the connection after a delay."""
        if self.closed or (connection is not None and connection is not self.connection):
            return
        logger.warning(f"Azure recognition failed: session={self.session_id}, error={error}")
        self.events.put_nowait(error)
        if connection is not None:
            self.connection = None
            self._stop_later(connection)
        self.reconnect_at = self.loop.time() + self.retry_delay
        self.retry_delay = min(self.retry_delay * 2, RETRY_DELAY_MAX)

    def _stop_later(self, connection: _Connection):
        task = self.loop.create_task(self._stop(connection))
        self.stopping.add(task)
        task.add_done_callback(self.stopping.discard)

    async def _stop(self, connection: _Connection):
        try:
            connection.push_stream.close()
        except Exception:
            logger.warning("Error closing an Azure push stream", exc_info=True)
        if connection.started is not None:
            # Stop after the start has returned, so that the two do not run at once.
            await asyncio.wait({connection.started}, timeout=STOP_TIMEOUT)
        try:
            await asyncio.wait_for(
                self.loop.run_in_executor(None, connection.recognizer.stop_continuous_recognition),
                timeout=STOP_TIMEOUT,
            )
        except Exception:
            logger.warning("Error stopping an Azure recognizer", exc_info=True)

    async def _deliver(self):
        while True:
            event = await self.events.get()
            try:
                if isinstance(event, Exception):
                    await self.on_error(event)
                else:
                    await self.on_result(event)
            except Exception:
                logger.error("Error handling an Azure recognition result", exc_info=True)
