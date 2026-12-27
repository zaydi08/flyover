"""Turn a hand-drawn box on the spectrogram into a Doppler curve.

A passing plane's tone only ever falls, so the tracer looks for the falling
path through the box that is least likely to be noise, then reads the pitch
off each window. Points are only returned where the tone is really there.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
from numba import njit

from .spectrogram import CORES, noise_floor, stft_power

ASSUMED_SNR = 5.0  # tone-to-noise power the path score is tuned for
SCORE_CAP = 8.0  # so one loud bang can't steer the path
MIN_POINT_SNR = 8.0  # weaker windows give no point
NULL_RUNS = 16  # noise-only trials that set the chance level
MIN_Z = 5.0
MIN_POINTS = 8
MIN_DROP = 0.01  # a fall smaller than 1% carries no usable Doppler
SIGMA_SCALE = 0.62  # set on simulated tuning seeds, see docs/decisions-audio.md


@dataclass(frozen=True)
class Box:
    t0: float
    t1: float
    f0: float
    f1: float


@dataclass
class Curve:
    ok: bool
    error: str | None = None
    warnings: list[str] = field(default_factory=list)
    times: np.ndarray = field(default_factory=lambda: np.zeros(0))
    freqs: np.ndarray = field(default_factory=lambda: np.zeros(0))
    sigmas: np.ndarray = field(default_factory=lambda: np.zeros(0))
    z: float = 0.0  # path score, in standard deviations above noise alone
    window_s: float = 0.0


def _score(snr: np.ndarray) -> np.ndarray:
    """Log likelihood ratio, fading tone in noise against noise alone."""
    s = ASSUMED_SNR
    return np.minimum(snr * s / (1 + s) - np.log1p(s), SCORE_CAP)


@njit(cache=True, nogil=True)
def _best_path(score: np.ndarray, max_drop: int) -> tuple[np.ndarray, float]:
    """Best path that falls, or stays level give or take one bin."""
    nt, nf = score.shape
    max_drop = min(max_drop, nf - 1)
    back = np.empty((nt, nf), np.int32)
    total, before = score[0].copy(), score[0].copy()
    for t in range(1, nt):
        before[:] = total
        for f in range(nf):
            best = max(f - 1, 0)
            for k in range(best + 1, min(f + max_drop, nf - 1) + 1):
                if before[k] > before[best]:
                    best = k
            back[t, f] = best
            total[f] = before[best] + score[t, f]
    path = np.empty(nt, np.int64)
    path[-1] = total.argmax()
    for t in range(nt - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path, total.max()


def _analyse(x, rate, box: Box, window: float, lines: np.ndarray):
    hop = window / 2  # neighbouring points stay close to independent
    times = np.arange(box.t0 + hop / 2, box.t1, hop)
    margin = 24.0
    lo, hi = max(box.f0 - margin, 10.0), min(box.f1 + margin, rate / 2 * 0.95)
    power, freqs = stft_power(x, rate, times, window, lo, hi, pad=4)
    silent = power.max(axis=1) < 1e-13
    snr = power / noise_floor(power, times, freqs)
    snr[silent] = 0
    keep = (freqs >= box.f0) & (freqs <= box.f1)
    snr, freqs = snr[:, keep], freqs[keep]
    score = _score(snr)
    score[silent] = 0
    for line in lines:
        score[:, np.abs(freqs - line) < 1.5 / window] = 0
    return times, freqs, snr, score


def _max_drop(freqs: np.ndarray, window: float) -> int:
    """A tone sweeping faster than this smears out of its window anyway."""
    df = freqs[1] - freqs[0]
    return max(int(np.ceil(3.0 / window / df)), 2)


def _slope(times, freqs, path) -> float:
    f = freqs[path]
    k = min(4, len(f) - 1)
    return float(np.max(f[:-k] - f[k:]) / (times[k] - times[0])) if k else 0.0


def _read_points(times, freqs, snr, path, window):
    """Interpolated peak next to the path in every window with a clear tone."""
    df = freqs[1] - freqs[0]
    reach = max(int(round(0.75 / window / df)), 1)
    ts, fs, ss = [], [], []
    for i, p in enumerate(path):
        a, b = max(p - reach, 0), min(p + reach + 1, len(freqs))
        j = a + int(snr[i, a:b].argmax())
        if snr[i, j] < MIN_POINT_SNR or j in (0, len(freqs) - 1):
            continue
        left, mid, right = np.log(np.maximum(snr[i, j - 1 : j + 2], 1e-9))
        curve = left - 2 * mid + right
        if curve >= 0:
            continue  # not a peak: the shoulder of something louder
        ts.append(times[i])
        fs.append(freqs[j] + 0.5 * (left - right) / curve * df)
        ss.append(SIGMA_SCALE / (window * np.sqrt(snr[i, j] - 1)))
    return np.array(ts), np.array(fs), np.array(ss)


def trace_box(x: np.ndarray, rate: int, box: Box, lines: np.ndarray | None = None, seed: int = 0) -> Curve:
    duration = len(x) / rate
    box = Box(
        max(min(box.t0, box.t1), 0.0),
        min(max(box.t0, box.t1), duration),
        max(min(box.f0, box.f1), 10.0),
        min(max(box.f0, box.f1), rate / 2 * 0.9),
    )
    if box.t1 - box.t0 < 4 or box.f1 - box.f0 < 2:
        return Curve(False, "This box is too small. Draw it around the whole falling curve.")
    lines = np.zeros(0) if lines is None else lines

    # Start from a slope guessed from the box, then match the window to the curve.
    slope = 3 * (box.f1 - box.f0) / (box.t1 - box.t0)
    window = float(np.clip(1 / np.sqrt(slope), 0.5, 3.0))
    for _ in range(2):
        times, freqs, snr, score = _analyse(x, rate, box, window, lines)
        path, total = _best_path(score, _max_drop(freqs, window))
        better = float(np.clip(1 / np.sqrt(max(_slope(times, freqs, path), 1e-6)), 0.5, 3.0))
        if abs(np.log(better / window)) < 0.2:
            break
        window = better
    times, freqs, snr, score = _analyse(x, rate, box, window, lines)
    path, total = _best_path(score, _max_drop(freqs, window))

    # How good a path does pure noise give in a box this size?
    rng = np.random.default_rng(seed)
    span = Box(0.0, box.t1 - box.t0, box.f0, box.f1)
    noises = [rng.normal(size=int(span.t1 * rate)).astype(np.float32) for _ in range(NULL_RUNS)]
    with ThreadPoolExecutor(CORES) as pool:
        scores = pool.map(lambda noise: _analyse(noise, rate, span, window, lines)[3], noises)
        null = [_best_path(s, _max_drop(freqs, window))[1] for s in scores]
    z = float((total - np.mean(null)) / np.std(null))

    if z < MIN_Z:
        return Curve(False, "No clear falling tone in this box.", z=z, window_s=window)
    t, f, s = _read_points(times, freqs, snr, path, window)
    if len(t) < MIN_POINTS:
        return Curve(False, "The tone in this box is too faint to measure.", z=z, window_s=window)
    n = max(len(f) // 6, 2)
    high, low = np.median(f[:n]), np.median(f[-n:])
    drop = (high - low) / high
    if drop < MIN_DROP:
        return Curve(
            False,
            "This tone stays level, so it is probably hum or a machine and not a passing plane.",
            z=z,
            window_s=window,
        )
    warnings = []
    if drop < 0.05:
        warnings.append("Only a small part of the pitch fall is visible, so speed and distance will be uncertain.")
    if len(t) < 0.5 * len(times):
        warnings.append("The tone is only heard in part of the box.")
    edge = 1.5 / window
    if f.max() > box.f1 - edge or f.min() < box.f0 + edge:
        warnings.append("The curve touches the edge of the box. Try a taller box.")
    return Curve(True, None, warnings, t, f, s, z, window)
