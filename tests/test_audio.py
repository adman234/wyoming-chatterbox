import numpy as np
import pyloudnorm
import pytest

from wyoming_chatterbox.audio import limit, to_pcm

RATE = 24000


def tone(seconds, level):
    return level * np.sin(2 * np.pi * 440 * np.arange(int(RATE * seconds)) / RATE)


def decode(pcm):
    return np.frombuffer(pcm, dtype="<i2") / 32767


@pytest.mark.parametrize("level", [0.05, 0.2, 0.6])
def test_loudness_is_the_same_for_quiet_and_loud(level):
    out = decode(to_pcm(tone(2, level), RATE, -16))
    assert pyloudnorm.Meter(RATE).integrated_loudness(out) == pytest.approx(-16, abs=0.3)


def test_short_silent_and_empty_audio():
    assert np.abs(decode(to_pcm(tone(0.1, 0.05), RATE, -16))).max() > 0.1
    assert not decode(to_pcm(np.zeros(RATE), RATE, -16)).any()
    assert to_pcm(np.zeros((1, 0)), RATE, -16) == b""


def test_fixed_boost():
    assert np.abs(decode(to_pcm(tone(1, 0.2), RATE, -16, 3.0))).max() == pytest.approx(0.6, abs=0.01)


def test_limiter_rounds_peaks_and_leaves_the_rest():
    x = np.linspace(-3, 3, 601)
    y = limit(x)
    quiet = np.abs(x) <= 0.8
    assert (y[quiet] == x[quiet]).all()
    assert np.abs(y).max() <= 1.0 and (np.diff(y) >= 0).all()
