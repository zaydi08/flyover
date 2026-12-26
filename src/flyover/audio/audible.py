"""How far away a plane could have been and still have been found, at each moment.

Silence only says something about planes the detectors would have caught. The microphone's
sensitivity is unknown, so this can't be worked out from loudness alone. Instead the usual reach
is taken from real tracked passes, and changes as the background gets louder or quieter.

It assumes the recording can pick up planes at all. At about half the test sites almost none were
found though many passed, so silence through a whole recording is weak evidence.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import percentile_filter

from .spectrogram import stft_power

STEP_S = 5.0
BANDS = {"jet": (120.0, 3500.0), "propeller": (40.0, 800.0)}
# Slant distance, m, at which half the tracked passes were found, at the test sites where planes could
# be heard. The share found at distance d is about 1 / (1 + (d / reach) ** 2). See docs/decisions-audio.md.
REACH = {"jet": 2750.0, "propeller": 1650.0}
# The background is the quiet part of the minutes around, so a passing plane doesn't hide itself.
AROUND_S = 185.0
MAX_GAIN = 1.25  # however quiet it gets, faint planes are lost to wind and distance


def audible(x: np.ndarray, rate: int) -> dict:
    """Metres per 5 s step, for jets and propeller planes. None where there is no usable sound."""
    n = int(len(x) / rate / STEP_S)
    out: dict = {"t0_s": 0.0, "dt_s": STEP_S}
    looks = 10
    times = (np.arange(n * looks) + 0.5) * STEP_S / looks
    power, freqs = stft_power(x, rate, times, 0.25, 30.0, 4000.0, pad=1)
    for kind, (lo, hi) in BANDS.items():
        if n == 0 or (kind == "jet" and rate < 2 * hi):
            out[kind] = [None] * n
            continue
        # Equal weight for each part of the band, or rumble would decide everything.
        edges = np.geomspace(lo, hi, 9)
        parts = [power[:, (freqs >= a) & (freqs < b)].mean(axis=1) for a, b in zip(edges[:-1], edges[1:], strict=True)]
        parts = np.array(parts).reshape(len(parts), n, looks)
        dead = np.median(parts, axis=(0, 2)) < 1e-13
        level = 10 * np.log10(np.median(parts, axis=2) + 1e-14).mean(axis=0)
        level = percentile_filter(level, 20, int(AROUND_S / STEP_S), mode="nearest")
        usual = np.median(level[~dead]) if (~dead).any() else 0.0
        reach = REACH[kind] * np.minimum(10 ** ((usual - level) / 20), MAX_GAIN)
        out[kind] = [None if d else round(float(r)) for d, r in zip(dead, reach, strict=True)]
    return out
