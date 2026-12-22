"""The Wyoming conversation, with a stand-in for the model."""

import asyncio
from functools import partial

from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.client import AsyncTcpClient
from wyoming.error import Error
from wyoming.info import Describe, Info
from wyoming.server import AsyncServer
from wyoming.tts import (
    Synthesize,
    SynthesizeChunk,
    SynthesizeStart,
    SynthesizeStop,
    SynthesizeStopped,
    SynthesizeVoice,
)

from wyoming_chatterbox.handler import ChatterboxEventHandler


class FakeEngine:
    sample_rate = 24000
    voices = ["custom", "anna"]

    def __init__(self):
        self.said, self.released = [], 0

    def generate(self, text, voice=None):
        if "explode" in text:
            raise RuntimeError("out of memory")
        self.said.append((text, voice))
        return b"\x01\x00" * 6000

    def release(self):
        self.released += 1


def converse(talk, port, **options):
    async def run():
        engine = FakeEngine()
        server = AsyncServer.from_uri(f"tcp://127.0.0.1:{port}")
        await server.start(
            partial(ChatterboxEventHandler, engine=engine, generate_lock=asyncio.Lock(), **options)
        )
        try:
            async with AsyncTcpClient("127.0.0.1", port) as client:
                await asyncio.wait_for(talk(client, engine), 10)
            await asyncio.sleep(0.2)
        finally:
            await server.stop()
        return engine

    return asyncio.run(run())


async def read_until(client, last):
    types = []
    while event := await client.read_event():
        types.append(event.type)
        if last.is_type(event.type):
            break
    return types


def test_describe():
    async def talk(client, _):
        await client.write_event(Describe().event())
        program = Info.from_event(await client.read_event()).tts[0]
        assert program.supports_synthesize_streaming
        assert [v.name for v in program.voices] == ["custom", "anna"]

    converse(talk, 18801)


def test_whole_text():
    async def talk(client, _):
        await client.write_event(
            Synthesize(text="The light is **on** now. 🎉", voice=SynthesizeVoice(name="anna")).event()
        )
        types = await read_until(client, AudioStop)
        assert types == ["audio-start"] + ["audio-chunk"] * 3 + ["audio-stop"]

    engine = converse(talk, 18802)
    assert engine.said == [("The light is on now.", "anna")]
    assert engine.released == 1


def test_streaming_speaks_early_and_only_once():
    async def talk(client, engine):
        await client.write_event(SynthesizeStart().event())
        await client.write_event(SynthesizeChunk(text="The first sentence is here. A").event())
        assert AudioStart.is_type((await client.read_event()).type)
        assert AudioChunk.is_type((await client.read_event()).type)
        assert len(engine.said) == 1
        await client.write_event(SynthesizeChunk(text="nd the second one too.").event())
        await client.write_event(Synthesize(text="everything again, for old servers").event())
        await client.write_event(SynthesizeStop().event())
        types = await read_until(client, SynthesizeStopped)
        assert types[-2:] == ["audio-stop", "synthesize-stopped"] and "audio-start" not in types

    engine = converse(talk, 18803)
    assert [t for t, _ in engine.said] == ["The first sentence is here.", "And the second one too."]
    assert engine.released == 1


def test_strip_can_be_turned_off():
    async def talk(client, _):
        await client.write_event(Synthesize(text="That is **so** funny! 😂").event())
        await read_until(client, AudioStop)

    assert converse(talk, 18804, strip=False).said == [("That is **so** funny! 😂", None)]


def test_error_is_reported_and_the_server_carries_on():
    async def talk(client, _):
        await client.write_event(Synthesize(text="This one will explode, sadly.").event())
        event = await client.read_event()
        assert Error.is_type(event.type) and "out of memory" in Error.from_event(event).text
        await read_until(client, AudioStop)
        await client.write_event(Synthesize(text="This one is fine again.").event())
        assert "audio-chunk" in await read_until(client, AudioStop)

    converse(talk, 18805)


def test_memory_is_released_when_the_client_leaves():
    async def talk(client, _):
        await client.write_event(SynthesizeStart().event())
        await client.write_event(SynthesizeChunk(text="The first sentence is here. A").event())
        await client.read_event()

    assert converse(talk, 18806).released == 1
