"""Offline audio, recognizers and detector fixture for stream VAD tests."""

import asyncio
from types import SimpleNamespace

import pytest_asyncio

from aiavatar.sts.vad.stream import SileroStreamSpeechDetector


VOICE = b"\x01\x00" * 1600  # 0.1 seconds at 16 kHz, mono PCM16
OTHER_VOICE = b"\x02\x00" * 1600
SILENCE = b"\x00\x00" * 1600


class Recognizer:
    """Answer the texts in order. While held, each recognition waits for release()."""

    def __init__(self, *texts, held=False):
        self.texts = texts
        self.inputs = []
        self.tasks = []  # The tasks that run the recognitions, to wait for them to end.
        self.released = asyncio.Event()
        if not held:
            self.released.set()

    def hold(self):
        self.released.clear()

    def release(self):
        self.released.set()

    async def recognize(self, session_id, data):
        self.inputs.append(data)
        self.tasks.append(asyncio.current_task())
        text = self.texts[len(self.inputs) - 1]
        await self.released.wait()
        return SimpleNamespace(text=text)


class OneByOneRecognizer(Recognizer):
    """Hold each recognition until finish() is called for it, so they can end in any order."""

    def __init__(self, *texts):
        super().__init__(*texts)
        self.finished = [asyncio.Event() for _ in texts]

    async def recognize(self, session_id, data):
        finished = self.finished[len(self.inputs)]
        result = await super().recognize(session_id, data)
        await finished.wait()
        return result

    async def finish(self, index):
        """End the recognition of the call at the index, and wait until it is handled."""
        await until(lambda: len(self.tasks) > index)
        self.finished[index].set()
        await asyncio.wait_for(self.tasks[index], timeout=1)

    def release(self):
        super().release()
        for finished in self.finished:
            finished.set()


@pytest_asyncio.fixture
async def make_detector(monkeypatch):
    monkeypatch.setattr(SileroStreamSpeechDetector, "_init_silero_model", lambda *args: None)
    monkeypatch.setattr(SileroStreamSpeechDetector, "_create_vad_iterator", lambda *args: None)
    monkeypatch.setattr(
        SileroStreamSpeechDetector, "_detect_speech_silero",
        lambda self, data, session: any(data),
    )
    made = []

    def make(recognizer, **options):
        config = dict(segment_silence_threshold=0.1, silence_duration_threshold=0.2, min_duration=0.1)
        config.update(options)
        detector = SileroStreamSpeechDetector(speech_recognizer=recognizer, **config)
        detector.final = []

        @detector.on_speech_detected
        async def on_final(audio, text, metadata, duration, session_id):
            detector.final.append((text, duration))

        made.append((detector, recognizer))
        return detector

    yield make

    for detector, recognizer in made:
        recognizer.release()
        # process_stream can delete the session while recognition is still running.
        await asyncio.gather(*recognizer.tasks, return_exceptions=True)
        for session_id, session in list(detector.recording_sessions.items()):
            tasks = [
                session.pending_recognition_task, session.final_recognition,
                *session.pending_speech_tasks.values(),
            ]
            await asyncio.gather(*[task for task in tasks if task is not None], return_exceptions=True)
            await detector.finalize_session(session_id)


async def feed(detector, chunk, session_id="s"):
    """Feed a chunk. It fails instead of hanging if the chunk waits for a recognition."""
    return await asyncio.wait_for(detector.process_samples(chunk, session_id), timeout=1)


async def until(condition):
    async def poll():
        while not condition():
            await asyncio.sleep(0)
    await asyncio.wait_for(poll(), timeout=1)
