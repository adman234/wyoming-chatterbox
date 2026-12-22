"""The loaded model with its voices."""

import logging
from pathlib import Path

from .audio import to_pcm
from .model import drop_voice_encoders, embed_voice, release_memory

_LOGGER = logging.getLogger(__name__)

DEFAULT_VOICE = "custom"


class Engine:
    """Generates speech. The model is shared, so call generate from one thread at a time."""

    def __init__(self, model, voice_ref: Path, loudness: float, volume_boost: float | None):
        self.sample_rate = model.sr
        self._model = model
        self._loudness = loudness
        self._volume_boost = volume_boost

        _LOGGER.info("Preparing voice %s: %s", DEFAULT_VOICE, voice_ref)
        self._voices = {DEFAULT_VOICE: embed_voice(model, str(voice_ref))}
        for path in sorted(voice_ref.parent.iterdir()):
            if path.suffix.lower() != ".wav" or path.name == voice_ref.name:
                continue
            if path.stem in self._voices:
                _LOGGER.warning("Skipping %s: there is already a voice called %s", path, path.stem)
                continue
            _LOGGER.info("Preparing voice %s: %s", path.stem, path)
            try:
                self._voices[path.stem] = embed_voice(model, str(path))
            except Exception:
                _LOGGER.exception("Skipping %s: it cannot be used as a voice", path)
        drop_voice_encoders(model)

    @property
    def voices(self) -> list[str]:
        """Voice names, the default first."""
        return list(self._voices)

    def generate(self, text: str, voice: str | None = None) -> bytes:
        """Return text as 16-bit mono PCM."""
        self._model.conds = self._voices.get(voice, self._voices[DEFAULT_VOICE])
        wav = self._model.generate(text).cpu().numpy()
        return to_pcm(wav, self.sample_rate, self._loudness, self._volume_boost)

    def release(self) -> None:
        """Hand unused memory back to the system."""
        release_memory()
