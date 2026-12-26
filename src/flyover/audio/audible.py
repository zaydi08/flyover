"""How far away a plane could have been and still have been found, at each moment.

Silence only says something about planes the detectors would have caught. The microphone's
sensitivity is unknown, so this can't be worked out from loudness alone. Instead the reach in
quiet moments is taken from real tracked passes, and shrinks as other sound gets louder.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter

from .spectrogram import stft_power

STEP_S = 5.0
BANDS = {"jet": (120.0, 3500.0), "propeller": (40.0, 800.0)}
# Slant distance, m, at which about half the tracked passes were found (see docs/decisions-audio.md).
REACH = {"jet": 2500.0, "propeller": 1500.0}
SMOOTH_S = 25.0  # a pass has to be followed for longer than one bang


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
        level = median_filter(level, int(SMOOTH_S / STEP_S), mode="nearest")
        quiet = np.percentile(level[~dead], 20) if (~dead).any() else 0.0
        reach = REACH[kind] * 10 ** (-np.maximum(level - quiet, 0) / 20)
        out[kind] = [None if d else round(float(r)) for d, r in zip(dead, reach, strict=True)]
    return out
