"""Output level: loudness normalisation, fixed boost and a limiter."""

import numpy as np
import pyloudnorm

MAX_GAIN = 10.0  # 20 dB, so near silence is not turned into noise
LIMIT_START = 0.8


def loudness_gain(samples: np.ndarray, rate: int, target_lufs: float) -> float:
    """Return the factor that brings speech to target_lufs."""
    # the meter needs at least one 400 ms block
    shortest = rate // 2
    if 0 < len(samples) < shortest:
        samples = np.tile(samples, shortest // len(samples) + 1)
    loudness = pyloudnorm.Meter(rate).integrated_loudness(samples) if len(samples) else -np.inf
    if not np.isfinite(loudness):
        return 1.0
    return min(10 ** ((target_lufs - loudness) / 20), MAX_GAIN)


def limit(samples: np.ndarray) -> np.ndarray:
    """Round off peaks above LIMIT_START instead of cutting them at full scale."""
    level = np.abs(samples)
    room = 1.0 - LIMIT_START
    rounded = LIMIT_START + room * np.tanh((level - LIMIT_START) / room)
    return np.where(level > LIMIT_START, np.sign(samples) * rounded, samples)


def to_pcm(
    samples: np.ndarray, rate: int, target_lufs: float, volume_boost: float | None = None
) -> bytes:
    """Set the level and convert to 16-bit PCM. A fixed boost replaces normalisation."""
    samples = np.atleast_1d(np.asarray(samples, dtype=np.float64).squeeze())
    gain = volume_boost if volume_boost is not None else loudness_gain(samples, rate, target_lufs)
    return (limit(samples * gain) * 32767).astype("<i2").tobytes()
