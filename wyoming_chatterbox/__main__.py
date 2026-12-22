#!/usr/bin/env python3
"""Wyoming server for Chatterbox TTS."""

import argparse
import asyncio
import logging
import os
from functools import partial
from pathlib import Path

from wyoming.server import AsyncServer

from . import __version__
from .engine import Engine
from .handler import ChatterboxEventHandler
from .model import DTYPES, MODELS, SDPA_BACKENDS, configure_sdpa, load_model, release_memory

_LOGGER = logging.getLogger(__name__)


def parse_bool(value: str) -> bool:
    """Parse true/false the ways people write it in a container variable."""
    value = value.strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    raise argparse.ArgumentTypeError(f"expected true or false, not {value!r}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Wyoming Chatterbox TTS server")
    parser.add_argument(
        "--uri",
        required=True,
        help="Server URI (e.g., tcp://0.0.0.0:10201)",
    )
    parser.add_argument(
        "--voice-ref",
        required=True,
        help="Path to voice reference WAV file (10-30s of speech); other WAV files next to it become extra voices",
    )
    parser.add_argument(
        "--volume-boost",
        type=float,
        default=os.environ.get("VOLUME_BOOST") or None,
        help="Fixed output volume multiplier, instead of --loudness (env: VOLUME_BOOST)",
    )
    parser.add_argument(
        "--loudness",
        type=float,
        default=os.environ.get("LOUDNESS") or "-16",
        help="Loudness in LUFS every sentence is brought to (env: LOUDNESS, default: -16)",
    )
    parser.add_argument(
        "--strip-markdown-emoji",
        type=parse_bool,
        metavar="true|false",
        default=os.environ.get("STRIP_MARKDOWN_EMOJI") or "true",
        help="Leave Markdown and emoji out of the speech (env: STRIP_MARKDOWN_EMOJI, default: true)",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Torch device: cuda or cpu (default: cuda)",
    )
    parser.add_argument(
        "--model",
        default="standard",
        choices=MODELS,
        help="Chatterbox variant (default: standard)",
    )
    parser.add_argument(
        "--dtype",
        default="float32",
        choices=list(DTYPES),
        help="Precision for the T3 model (default: float32)",
    )
    parser.add_argument(
        "--sdpa",
        # flash/cuDNN attention garbles nano in bfloat16 on an rtx 5060 ti (blackwell)
        default="efficient",
        choices=SDPA_BACKENDS,
        help="Attention kernels PyTorch may use; efficient disables flash and cuDNN (default: efficient)",
    )
    parser.add_argument(
        "--s3gen-dtype",
        default="float32",
        choices=list(DTYPES),
        help="Precision for the S3Gen flow (speech tokens to mel); the vocoder stays float32 (default: float32)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(levelname)s:%(name)s:%(message)s",
    )

    # Validate voice reference
    voice_ref = Path(args.voice_ref)
    if not voice_ref.exists():
        _LOGGER.error("Voice reference file not found: %s", voice_ref)
        return 1

    asyncio.run(run_server(args, voice_ref))
    return 0


async def run_server(args, voice_ref: Path):
    """Run the Wyoming server."""
    _LOGGER.info(
        "Loading Chatterbox %s model on %s (T3 %s, S3Gen flow %s)...",
        args.model,
        args.device,
        args.dtype,
        args.s3gen_dtype,
    )
    configure_sdpa(args.sdpa)
    model = load_model(args.model, args.device, args.dtype, args.s3gen_dtype)

    engine = Engine(model, voice_ref, args.loudness, args.volume_boost)
    engine.generate("Ready.")
    release_memory()

    _LOGGER.info(
        "Starting server at %s (voices: %s, %s, Markdown and emoji %s)",
        args.uri,
        ", ".join(engine.voices),
        f"loudness {args.loudness:.0f} LUFS"
        if args.volume_boost is None
        else f"volume boost {args.volume_boost:.1f}x",
        "left out" if args.strip_markdown_emoji else "spoken",
    )

    server = AsyncServer.from_uri(args.uri)
    await server.run(
        partial(
            ChatterboxEventHandler,
            engine=engine,
            generate_lock=asyncio.Lock(),
            strip=args.strip_markdown_emoji,
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
