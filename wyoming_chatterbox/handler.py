"""Wyoming event handler for Chatterbox TTS."""

import asyncio
import logging

from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.error import Error
from wyoming.event import Event
from wyoming.info import Attribution, Describe, Info, TtsProgram, TtsVoice
from wyoming.server import AsyncEventHandler
from wyoming.tts import (
    Synthesize,
    SynthesizeChunk,
    SynthesizeStart,
    SynthesizeStop,
    SynthesizeStopped,
)

from . import __version__
from .text import SentenceSplitter, split_text

_LOGGER = logging.getLogger(__name__)

SAMPLE_WIDTH = 2  # 16-bit
CHANNELS = 1


class ChatterboxEventHandler(AsyncEventHandler):
    """Speaks whole texts (synthesize) and replies that are still being written (synthesize-start)."""

    def __init__(self, reader, writer, engine, generate_lock: asyncio.Lock, strip: bool = True):
        super().__init__(reader, writer)
        self.engine = engine
        self.generate_lock = generate_lock
        self.strip = strip
        self._splitter: SentenceSplitter | None = None  # set while text is streaming in
        self._voice: str | None = None
        self._started = False  # AudioStart sent
        self._failed = False
        self._dirty = False  # memory to release

    async def handle_event(self, event: Event) -> bool:
        """Handle Wyoming protocol events."""
        if Describe.is_type(event.type):
            await self.write_event(self._info().event())

        elif SynthesizeStart.is_type(event.type):
            self._begin(SynthesizeStart.from_event(event).voice)
            self._splitter = SentenceSplitter(self.strip)

        elif SynthesizeChunk.is_type(event.type):
            if self._splitter is not None:
                await self._speak(self._splitter.feed(SynthesizeChunk.from_event(event).text))

        elif SynthesizeStop.is_type(event.type):
            if self._splitter is not None:
                pieces, self._splitter = self._splitter.flush(), None
                await self._speak(pieces)
                await self._finish(streamed=True)

        elif Synthesize.is_type(event.type):
            # while streaming, Home Assistant also sends the whole text for older servers
            if self._splitter is None:
                synthesize = Synthesize.from_event(event)
                self._begin(synthesize.voice)
                await self._speak(split_text(synthesize.text, self.strip))
                await self._finish()

        return True

    async def disconnect(self) -> None:
        """Release memory when the client leaves in the middle of a reply."""
        await self._release()

    def _begin(self, voice) -> None:
        self._voice = voice.name if voice is not None else None
        if self._voice is not None and self._voice not in self.engine.voices:
            _LOGGER.warning("Unknown voice %s, using %s", self._voice, self.engine.voices[0])
        self._started = self._failed = False

    async def _speak(self, pieces: list[str]) -> None:
        """Generate and send one piece at a time.

        Peak VRAM stays at the size of the longest piece and the first audio
        arrives sooner. The model holds state, so one piece generates at a time.
        """
        for piece in pieces:
            if self._failed:
                return
            _LOGGER.info("Synthesizing: %s", piece)
            self._dirty = True
            try:
                async with self.generate_lock:
                    audio = await asyncio.get_running_loop().run_in_executor(
                        None, self.engine.generate, piece, self._voice
                    )
            except Exception as err:
                _LOGGER.exception("Synthesis failed: %s", piece)
                self._failed = True
                await self.write_event(
                    Error(text=f"Speech generation failed: {err}", code=type(err).__name__).event()
                )
                return
            await self._start_audio()
            await self._write_audio(audio)

    async def _start_audio(self) -> None:
        if not self._started:
            self._started = True
            await self.write_event(
                AudioStart(
                    rate=self.engine.sample_rate, width=SAMPLE_WIDTH, channels=CHANNELS
                ).event()
            )

    async def _finish(self, streamed: bool = False) -> None:
        # sent after an error too, or a client that ignores errors waits forever
        await self._start_audio()
        await self.write_event(AudioStop().event())
        if streamed:
            await self.write_event(SynthesizeStopped().event())
        _LOGGER.info("Synthesis %s", "failed" if self._failed else "complete")
        await self._release()

    async def _release(self) -> None:
        """Release memory between requests: ~100 ms, so after AudioStop and off the event loop."""
        if self._dirty:
            self._dirty = False
            async with self.generate_lock:
                await asyncio.get_running_loop().run_in_executor(None, self.engine.release)

    async def _write_audio(self, audio: bytes) -> None:
        """Send PCM in chunks of 100 ms."""
        rate = self.engine.sample_rate
        size = rate // 10 * SAMPLE_WIDTH * CHANNELS
        for i in range(0, len(audio), size):
            await self.write_event(
                AudioChunk(
                    audio=audio[i : i + size], rate=rate, width=SAMPLE_WIDTH, channels=CHANNELS
                ).event()
            )

    def _info(self) -> Info:
        return Info(
            tts=[
                TtsProgram(
                    name="chatterbox",
                    description="Chatterbox TTS with voice cloning",
                    attribution=Attribution(
                        name="Resemble AI", url="https://github.com/resemble-ai/chatterbox"
                    ),
                    installed=True,
                    version=__version__,
                    supports_synthesize_streaming=True,
                    voices=[
                        TtsVoice(
                            name=name,
                            description="Custom cloned voice" if name == "custom" else name,
                            attribution=Attribution(name="Custom", url=""),
                            installed=True,
                            version=__version__,
                            languages=["en"],
                        )
                        for name in self.engine.voices
                    ],
                )
            ]
        )
