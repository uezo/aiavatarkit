"""Amazon Transcribe streaming recognition for UnifiedStreamSpeechDetector."""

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

# Seconds to wait before connecting again after connecting failed, doubling up to the maximum.
RETRY_DELAY_MIN = 1.0
RETRY_DELAY_MAX = 30.0
# A transcription that ran this many seconds before it failed connects again at once.
STABLE_SECONDS = 10.0
# Seconds to wait for a transcription to start, and for its last results when the stream closes.
START_TIMEOUT = 10.0
CLOSE_TIMEOUT = 2.0


class AmazonTranscribeStreamRecognitionEngine(StreamRecognitionEngine):
    """Amazon Transcribe streaming, with one transcription for each session.

    Set `partial_results_stability` ("low", "medium" or "high") to turn on partial-result
    stabilization, which makes the partial text that a turn can end with steadier.
    The engine takes mono audio only.
    """

    def __init__(
        self,
        *,
        aws_region: str = "ap-northeast-1",
        aws_access_key_id: Optional[str] = None,
        aws_secret_access_key: Optional[str] = None,
        aws_session_token: Optional[str] = None,
        aws_language: str = "ja-JP",
        partial_results_stability: Optional[str] = None,
        text_separator: Optional[str] = None,
        debug: bool = False,
    ):
        super().__init__(language=aws_language, text_separator=text_separator, debug=debug)
        self.aws_region = aws_region
        self.aws_access_key_id = aws_access_key_id
        self.aws_secret_access_key = aws_secret_access_key
        self.aws_session_token = aws_session_token
        self.aws_language = aws_language
        self.partial_results_stability = partial_results_stability
        self.client_class = self._import_sdk()

    def _import_sdk(self):
        # pip install amazon-transcribe
        from amazon_transcribe.client import TranscribeStreamingClient
        return TranscribeStreamingClient

    def open_stream(
        self,
        session_id: str,
        *,
        sample_rate: int,
        channels: int,
        on_result: ResultHandler,
        on_error: ErrorHandler,
    ) -> "AmazonTranscribeRecognitionStream":
        if channels != 1:
            raise ValueError("AmazonTranscribeStreamRecognitionEngine takes mono audio only")
        return AmazonTranscribeRecognitionStream(
            self, session_id, sample_rate=sample_rate, on_result=on_result, on_error=on_error,
        )

    async def start_transcription(self, sample_rate: int):
        """Start one streaming transcription, and return the SDK's stream."""
        client = self.client_class(
            region=self.aws_region,
            credential_resolver=self._create_credential_resolver(),
        )
        options = {}
        if self.partial_results_stability:
            options.update(
                enable_partial_results_stabilization=True,
                partial_results_stability=self.partial_results_stability,
            )
        return await client.start_stream_transcription(
            language_code=self.aws_language,
            media_sample_rate_hz=sample_rate,
            media_encoding="pcm",
            **options,
        )

    def _create_credential_resolver(self):
        """Use the explicit credentials if given, otherwise the default credential chain."""
        if self.aws_access_key_id and self.aws_secret_access_key:
            from amazon_transcribe.auth import StaticCredentialResolver
            return StaticCredentialResolver(
                access_key_id=self.aws_access_key_id,
                secret_access_key=self.aws_secret_access_key,
                session_token=self.aws_session_token,
            )
        return None


class AmazonTranscribeRecognitionStream(StreamRecognitionStream):
    """A session's transcription.

    It connects when audio comes, and connects again when the transcription ends or fails:
    at once after a transcription that ran for a while, and after a growing delay while
    connecting fails, dropping the audio that comes meanwhile.
    """

    def __init__(
        self,
        engine: AmazonTranscribeStreamRecognitionEngine,
        session_id: str,
        *,
        sample_rate: int,
        on_result: ResultHandler,
        on_error: ErrorHandler,
    ):
        self.engine = engine
        self.session_id = session_id
        self.sample_rate = sample_rate
        self.bytes_per_second = sample_rate * 2
        self.on_result = on_result
        self.on_error = on_error
        # Audio to send, each with where it starts on the clock. None closes the stream.
        self.audio: asyncio.Queue = asyncio.Queue()
        self.sent_bytes = 0
        self.generation = 0
        self.closed = False
        self.task = asyncio.get_running_loop().create_task(self._run())

    def send(self, audio: bytes) -> None:
        if self.closed:
            return
        self.audio.put_nowait((self.sent_bytes, audio))
        self.sent_bytes += len(audio)

    async def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.audio.put_nowait(None)
        try:
            # Let the transcription end, so that the SDK does not deliver to cancelled futures.
            await asyncio.wait_for(self.task, timeout=CLOSE_TIMEOUT)
        except asyncio.TimeoutError:
            logger.warning(f"Amazon Transcribe stream did not end in time: session={self.session_id}")
        except Exception:
            logger.warning("Error closing an Amazon Transcribe stream", exc_info=True)

    async def _run(self):
        loop = asyncio.get_running_loop()
        retry_delay = RETRY_DELAY_MIN
        # A transcription that ends as the stream closes may have taken the None that closes it.
        while not self.closed:
            item = await self.audio.get()
            if item is None:
                return
            connected_at = loop.time()
            try:
                if await self._transcribe(*item):
                    return
                # The service ended the transcription. Connect again when audio comes.
                continue
            except asyncio.CancelledError:
                raise
            except Exception as ex:
                logger.warning(f"Amazon Transcribe stream failed: session={self.session_id}, error={ex}")
                await self._report(ex)
            if loop.time() - connected_at >= STABLE_SECONDS:
                retry_delay = RETRY_DELAY_MIN
                continue
            if await self._wait_dropping_audio(retry_delay):
                return
            retry_delay = min(retry_delay * 2, RETRY_DELAY_MAX)

    async def _transcribe(self, position: int, first_audio: bytes) -> bool:
        """Run one transcription. Return True when the stream closes, False when the service ends it."""
        stream = await asyncio.wait_for(self.engine.start_transcription(self.sample_rate), timeout=START_TIMEOUT)
        self.generation += 1
        base = position / self.bytes_per_second
        if self.engine.debug:
            logger.info(f"Amazon Transcribe stream {self.generation} started at {base:.2f}s: session={self.session_id}")
        receiver = asyncio.create_task(self._receive(stream, self.generation, base))
        sender = asyncio.create_task(self._send(stream, first_audio))
        try:
            done, _ = await asyncio.wait({sender, receiver}, return_when=asyncio.FIRST_COMPLETED)
            if sender in done:
                sender.result()
                # The stream closes. The service gives the last results, then ends.
                await asyncio.wait({receiver}, timeout=CLOSE_TIMEOUT)
                return True
            receiver.result()
            return False
        finally:
            for task in (sender, receiver):
                task.cancel()
            await asyncio.gather(sender, receiver, return_exceptions=True)

    async def _send(self, stream, first_audio: bytes):
        await stream.input_stream.send_audio_event(audio_chunk=first_audio)
        while True:
            item = await self.audio.get()
            if item is None:
                await stream.input_stream.end_stream()
                return
            await stream.input_stream.send_audio_event(audio_chunk=item[1])

    async def _receive(self, stream, generation: int, base: float):
        async for event in stream.output_stream:
            transcript = getattr(event, "transcript", None)
            if transcript is None:
                continue
            for result in transcript.results or []:
                await self._deliver(self._to_result(result, generation, base))

    def _to_result(self, result, generation: int, base: float) -> StreamRecognitionResult:
        alternatives = result.alternatives or []
        text = (alternatives[0].transcript if alternatives else "") or ""
        start_time = result.start_time or 0.0
        end_time = result.end_time if result.end_time is not None else start_time
        return StreamRecognitionResult(
            phrase_id=f"{generation}-{result.result_id}",
            text=text,
            is_final=not result.is_partial,
            start=base + start_time,
            end=base + end_time,
        )

    async def _wait_dropping_audio(self, delay: float) -> bool:
        """Drop the audio that comes for `delay` seconds. Return True if the stream closes meanwhile."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + delay
        while (remaining := deadline - loop.time()) > 0:
            try:
                if await asyncio.wait_for(self.audio.get(), timeout=remaining) is None:
                    return True
            except asyncio.TimeoutError:
                break
        return self.closed

    async def _deliver(self, result: StreamRecognitionResult):
        try:
            await self.on_result(result)
        except Exception:
            logger.error("Error handling an Amazon Transcribe result", exc_info=True)

    async def _report(self, error: Exception):
        try:
            await self.on_error(error)
        except Exception:
            logger.error("Error handling an Amazon Transcribe error", exc_info=True)
