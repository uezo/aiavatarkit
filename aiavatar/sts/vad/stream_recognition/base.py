"""The interface between UnifiedStreamSpeechDetector and a streaming recognition service."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Awaitable, Callable, Optional


@dataclass(frozen=True)
class StreamRecognitionResult:
    """A partial or final result for one phrase of a recognition stream.

    `start` and `end` are seconds of the audio sent to the stream: 0.0 is its first byte,
    and reconnecting does not restart the count. The results of one phrase share
    `phrase_id`, and the last of them has `is_final=True`.
    """
    phrase_id: str
    text: str
    is_final: bool
    start: float
    end: float


ResultHandler = Callable[[StreamRecognitionResult], Awaitable[None]]
ErrorHandler = Callable[[Exception], Awaitable[None]]


class StreamRecognitionStream(ABC):
    """One session's connection to a recognition service, open for the whole session.

    The stream delivers results and errors on the event loop that opened it, one at a time
    and in order: it awaits each handler before calling the next.
    """

    @abstractmethod
    def send(self, audio: bytes) -> None:
        """Send PCM16 audio without blocking and without raising.

        Every byte sent counts in the times of the results, including audio that a broken
        connection loses, so that the times stay in step with the audio the detector has.
        """

    @abstractmethod
    async def close(self) -> None:
        """Close the connection. Results and errors are not delivered after it returns."""


# Languages written without spaces between words. Their phrases are joined as they are.
LANGUAGES_WITHOUT_SPACES = {"ja", "zh", "yue"}


def default_text_separator(language: Optional[str]) -> str:
    """Return the text that joins the phrases of one recording in the language."""
    code = (language or "").split("-")[0].lower()
    return "" if code in LANGUAGES_WITHOUT_SPACES else " "


class StreamRecognitionEngine(ABC):
    """A streaming recognition service, which opens a stream for each session."""

    def __init__(self, *, language: str, text_separator: Optional[str] = None, debug: bool = False):
        self.language = language
        self.text_separator = default_text_separator(language) if text_separator is None else text_separator
        self.debug = debug

    @abstractmethod
    def open_stream(
        self,
        session_id: str,
        *,
        sample_rate: int,
        channels: int,
        on_result: ResultHandler,
        on_error: ErrorHandler,
    ) -> StreamRecognitionStream:
        """Open a stream for the session. Called on the event loop; it may connect in the background."""
