"""Fine-resolution spectrogram below 1 kHz, measured against background noise.

Values are power divided by the local noise power, so plain noise averages 1
at every pitch and time, and a value of 10 means 10 dB above the noise.
"""

from __future__ import annotations

import itertools
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.fft import rfft

WINDOW_S = 2.0
HOP_S = 0.25
FMIN = 20.0
FMAX = 1000.0
NOISE_BAND_HZ = 16.0
NOISE_TIME_S = 4.0
CORES = os.cpu_count() or 1


@njit(cache=True, fastmath=True)
def add(total, row, weight):
    """total += weight * row. On its own, with matching slices, the compiler turns this into vector instructions."""
    for f in range(len(total)):
        total[f] += weight * row[f]


@dataclass
class Spectrogram:
    snr: np.ndarray  # [time, frequency], linear, noise averages 1. 0 = no sound.
    times: np.ndarray  # centre of each window, seconds from the start
    freqs: np.ndarray  # Hz
    window_s: float


def stft_power(
    x: np.ndarray, rate: int, times: np.ndarray, window_s: float, fmin: float, fmax: float, pad: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    """Hann-window power at the given window centres. Outside the sound is zero."""
    n = int(round(window_s * rate))
    win = np.hanning(n + 1)[:-1].astype(np.float32)
    win /= np.sqrt(np.sum(win**2))
    nfft = 1 << int(np.ceil(np.log2(n * pad)))
    freqs = np.arange(nfft // 2 + 1) * rate / nfft
    keep = (freqs >= fmin) & (freqs <= fmax)
    starts = np.round(np.asarray(times) * rate).astype(int) - n // 2
    out = np.empty((len(starts), int(keep.sum())), np.float32)
    for a in range(0, len(starts), 256):
        s = np.clip(starts[a : a + 256], -n, len(x))
        first, last = s.min(), s.max() + n
        near = x[max(first, 0) : max(last, 0)]  # only the part these windows touch, with silence around the ends
        if first < 0 or last > len(x):
            near = np.concatenate([np.zeros(max(-first, 0), x.dtype), near, np.zeros(max(last - len(x), 0), x.dtype)])
        frames = np.lib.stride_tricks.sliding_window_view(near, n)[s - first] * win
        # Threads don't pay off for a handful of short windows.
        z = rfft(frames, nfft, workers=CORES if frames.size > 1e6 else 1)[:, keep]
        out[a : a + 256] = z.real**2 + z.imag**2
    return out, freqs[keep]


def noise_floor(power: np.ndarray, times: np.ndarray, freqs: np.ndarray, time_s: float = NOISE_TIME_S) -> np.ndarray:
    """Noise power from medians over small time-by-pitch tiles, interpolated.

    Medians across pitch ignore narrow tones, so a plane that hums at a steady
    note does not get counted as noise and erased. A median over time alone
    would do that on short recordings.
    """
    nt, nf = power.shape
    dt = times[1] - times[0] if nt > 1 else 1.0
    bt = min(max(int(round(time_s / dt)), 1), nt)
    bf = min(max(int(round(NOISE_BAND_HZ / (freqs[1] - freqs[0]))), 1), nf)
    te = np.linspace(0, nt, max(nt // bt, 1) + 1).astype(int)
    fe = np.linspace(0, nf, max(nf // bf, 1) + 1).astype(int)
    tiles = np.empty((len(te) - 1, len(fe) - 1))
    tall = np.diff(te)
    for h in np.unique(tall):  # tiles of one height are done together, which is far faster than one by one
        mine = np.flatnonzero(tall == h)
        rows = te[mine][:, None] + np.arange(h)
        for k, (c, d) in enumerate(itertools.pairwise(fe)):
            tiles[mine, k] = np.median(power[:, c:d][rows].reshape(len(mine), -1), axis=1)
    tiles = np.log(np.maximum(tiles / np.log(2), 1e-30))  # exponential: median = mean ln 2
    tc, fc = (te[:-1] + te[1:] - 1) / 2, (fe[:-1] + fe[1:] - 1) / 2
    rows = np.array([np.interp(np.arange(nf), fc, r) for r in tiles], np.float32)
    pos = np.interp(np.arange(nt), tc, np.arange(len(tc)))
    lo = np.minimum(pos.astype(int), len(tc) - 1)
    hi = np.minimum(lo + 1, len(tc) - 1)
    w = (pos - lo)[:, None].astype(np.float32)
    level = rows[lo] * (1 - w) + rows[hi] * w
    return np.exp(level, out=level)


def spectrogram(
    x: np.ndarray,
    rate: int,
    t0: float = 0.0,
    t1: float | None = None,
    fmin: float = FMIN,
    fmax: float = FMAX,
    window_s: float = WINDOW_S,
    hop_s: float = HOP_S,
) -> Spectrogram:
    t1 = len(x) / rate if t1 is None else t1
    times = t0 + hop_s / 2 + np.arange(max(int((t1 - t0) / hop_s), 1)) * hop_s
    # Work on a wider pitch range so the floor is well measured at the edges.
    lo, hi = max(fmin - NOISE_BAND_HZ, 10.0), min(fmax + NOISE_BAND_HZ, rate / 2 * 0.95)
    power, freqs = stft_power(x, rate, times, window_s, lo, hi)
    # Filled gaps and digital silence carry no information.
    silent = power.max(axis=1) < 1e-13
    snr = np.divide(power, noise_floor(power, times, freqs), out=power)
    snr[silent] = 0
    keep = (freqs >= fmin) & (freqs <= fmax)
    return Spectrogram(snr[:, keep], times, freqs[keep], window_s)


def steady_lines(
    x: np.ndarray, rate: int, fmin: float = FMIN, fmax: float = FMAX, min_fraction: float = 0.6, level: float = 6.0
) -> np.ndarray:
    """Pitches that stay loud for most of the recording: mains hum, fans, fridges."""
    duration = len(x) / rate
    if duration < 120:
        return np.zeros(0)  # too short to tell a hum from a distant plane
    spec = spectrogram(x, rate, fmin=fmin, fmax=fmax, hop_s=max(duration / 600, 1.0))
    live = spec.snr.max(axis=1) > 0
    if not live.any():
        return np.zeros(0)
    return spec.freqs[(spec.snr[live] > level).mean(axis=0) > min_fraction]


def _resample(a: np.ndarray, centres: np.ndarray, lo: float, hi: float, n: int) -> np.ndarray:
    """Map rows at ``centres`` onto n pixels spanning lo..hi.

    Several rows in one pixel keep the loudest, so a thin faint line survives.
    """
    edges = np.linspace(lo, hi, n + 1)
    a0 = np.searchsorted(centres, edges[:-1])
    a1 = np.searchsorted(centres, edges[1:])
    mid = (edges[:-1] + edges[1:]) / 2
    pos = np.interp(mid, centres, np.arange(len(centres)))
    i = np.minimum(pos.astype(int), len(centres) - 1)
    j = np.minimum(i + 1, len(centres) - 1)
    w = (pos - i)[:, None].astype(np.float32)
    out = a[i] * (1 - w) + a[j] * w
    for k in np.flatnonzero(a1 - a0 > 1):
        out[k] = a[a0[k] : a1[k]].max(axis=0)
    return out


def image(
    x: np.ndarray,
    rate: int,
    t0: float,
    t1: float,
    fmin: float,
    fmax: float,
    cols: int,
    rows: int,
    db_range: tuple[float, float] = (0.0, 25.0),
) -> np.ndarray:
    """uint8 [pitch low to high, time]. Pixels split the requested ranges evenly."""
    hop = float(np.clip((t1 - t0) / cols, 0.05, WINDOW_S / 2))
    window = float(np.clip((t1 - t0) / 30, 0.5, WINDOW_S))
    lo, hi = db_range
    out = np.empty((rows, cols), np.uint8)
    edges = np.linspace(t0, t1, cols + 1)
    # A few minutes at a time, so memory stays flat on very long recordings.
    step = max(int(600 / ((t1 - t0) / cols)), 1)

    def draw(a):
        b = min(a + step, cols)
        spec = spectrogram(x, rate, edges[a], edges[b], fmin, fmax, window, hop)
        db = np.log10(np.maximum(spec.snr, 1e-3, out=spec.snr), out=spec.snr)
        db *= 10
        db = _resample(db, spec.times, edges[a], edges[b], b - a)
        db = _resample(db.T, spec.freqs, fmin, fmax, rows)
        out[:, a:b] = (np.clip((db - lo) / (hi - lo), 0, 1) * 255).round()

    with ThreadPoolExecutor(min(CORES, 2)) as pool:
        list(pool.map(draw, range(0, cols, step)))
    return out
