"""Have a running server speak, and check with Whisper that the words come out right.

Usage: speech_test.py PORT. Talks to the server like Home Assistant does: once with a
whole text and once streaming. Imports and a healthy start do not prove that a
dependency update still produces speech, this does.
"""

import asyncio
import difflib
import sys
import time

import numpy as np
from faster_whisper import WhisperModel
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.client import AsyncTcpClient
from wyoming.error import Error
from wyoming.tts import (
    Synthesize,
    SynthesizeChunk,
    SynthesizeStart,
    SynthesizeStop,
    SynthesizeStopped,
)

WHOLE = "The front door is unlocked, and the garage light is still on."
STREAMED = "The washing machine has finished. Tomorrow will be cloudy with some rain in the afternoon."
MIN_MATCH = 0.8


def words(text: str) -> list[str]:
    return "".join(c for c in text.lower() if c.isalnum() or c == " ").split()


async def speak(port: int, text: str, stream: bool) -> tuple[np.ndarray, int]:
    pcm, rate, start, first = b"", 0, time.time(), None
    async with AsyncTcpClient("127.0.0.1", port) as client:
        if stream:
            await client.write_event(SynthesizeStart().event())
            for i in range(0, len(text), 5):
                await client.write_event(SynthesizeChunk(text=text[i : i + 5]).event())
            await client.write_event(SynthesizeStop().event())
        else:
            await client.write_event(Synthesize(text=text).event())
        last = SynthesizeStopped if stream else AudioStop
        while True:
            event = await asyncio.wait_for(client.read_event(), 300)
            if event is None:
                raise RuntimeError("the server hung up")
            if Error.is_type(event.type):
                raise RuntimeError(Error.from_event(event).text)
            if AudioStart.is_type(event.type):
                rate = AudioStart.from_event(event).rate
            elif AudioChunk.is_type(event.type):
                first = first or time.time() - start
                pcm += AudioChunk.from_event(event).audio
            if last.is_type(event.type):
                break
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
    print(
        f"{'streamed' if stream else 'whole'}: {len(samples) / rate:.1f}s of audio, "
        f"first after {first:.1f}s, all after {time.time() - start:.1f}s, "
        f"peak {np.abs(samples).max():.2f}"
    )
    return samples, rate


def main() -> int:
    whisper = WhisperModel("base.en", device="cpu", compute_type="int8")
    failed = False
    for text, stream in ((WHOLE, False), (STREAMED, True)):
        samples, rate = asyncio.run(speak(int(sys.argv[1]), text, stream))
        # Whisper wants 16 kHz; linear interpolation is good enough to recognise words
        at_16k = np.interp(
            np.arange(0, len(samples), rate / 16000), np.arange(len(samples)), samples
        ).astype(np.float32)
        heard = " ".join(s.text.strip() for s in whisper.transcribe(at_16k)[0])
        match = difflib.SequenceMatcher(None, words(text), words(heard)).ratio()
        print(f"  {'PASS' if match >= MIN_MATCH else 'FAIL'} {match:.0%} heard: {heard}")
        failed |= match < MIN_MATCH
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
