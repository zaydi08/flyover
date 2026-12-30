"""Find airliners by the ripple that the ground adds to their roar.

A jet's roar has few clear tones, but a microphone hears it twice: directly, and a moment
later off the ground. The two copies cancel at evenly spaced pitches, which shows up as dark
and bright bands. The delay between them is 2 * h * H / (c * R), for a microphone h above flat
ground and a plane at height H and slant distance R. So every band's pitch is proportional
to R / H: the bands sink as a plane comes closer, turn, and climb as it leaves.

That gives the distance over time up to one unknown factor. For a straight pass it measures
the closest time and distance / speed, but not distance and speed separately.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit, prange
from scipy.ndimage import uniform_filter1d

from ..turns import in_turn
from .spectrogram import add, stft_power

STEP_S = 0.5
LOG_STEP = 0.015
FMIN, FMAX = 120.0, 3500.0
TAUS = np.geomspace(4.0, 32.0, 10)  # distance / speed at the closest point, s
REACH_S = 45.0
REACH_TAU = 1.6  # bands are followed this many taus either side of the closest point
MIN_RATE = 8000  # samples per second needed for FMAX
CHUNK_S = 600.0
# On the tuning recordings: 26 of 29 finds above 3 on Adelaide streets came during labelled aircraft.
LIKELY, POSSIBLE = 6.0, 3.0
# Loud tones score too, but on few pitches: 21% in simulation, against 30% or more for tracked planes.
MIN_SPREAD = 0.27
# One-sigma errors against tracked passes, on the tuning recordings.
TIME_SD, LN_TAU_SD = 4.0, 0.28


@dataclass
class Ripple:
    """One pass."""

    time_s: float  # when the closest point was heard
    tau: float  # closest distance / speed, s
    score: float

    def band(self, t: np.ndarray, pitch: float) -> np.ndarray:
        """The pitch over time of the band that sits at ``pitch`` when the plane is closest."""
        return pitch * np.sqrt(1 + ((np.asarray(t) - self.time_s) / self.tau) ** 2)

    @property
    def confidence(self) -> str:
        return "likely" if self.score >= LIKELY else "possible"


def bands(x: np.ndarray, rate: int, t0: float, t1: float) -> np.ndarray:
    """[time, ln pitch] with loudness, broad colour and steady hum taken out, in noise units."""
    n_time = int((t1 - t0) / STEP_S)
    pitch = FMIN * np.exp(np.arange(int(np.log(FMAX / FMIN) / LOG_STEP)) * LOG_STEP)
    looks = 4
    times = t0 + (np.arange(n_time * looks) + 0.5) * STEP_S / looks
    power, freqs = stft_power(x, rate, times, STEP_S / looks, FMIN * 0.8, FMAX * 1.1)
    power = power.reshape(n_time, looks, -1).mean(axis=1)
    total = np.concatenate([np.zeros((n_time, 1)), np.cumsum(power, axis=1, dtype=np.float64)], axis=1)
    a = np.searchsorted(freqs, pitch * np.exp(-LOG_STEP))
    b = np.maximum(np.searchsorted(freqs, pitch * np.exp(LOG_STEP)), a + 1)
    out = np.log((total[:, b] - total[:, a]) / (b - a) + 1e-14)
    out -= uniform_filter1d(out, 25, axis=1, mode="nearest")
    out -= uniform_filter1d(out, 241, axis=0, mode="nearest")
    out /= np.median(np.abs(out), axis=1, keepdims=True) * 1.48 + 1e-6
    return np.clip(out, -3, 3).astype(np.float32)


def _shapes():
    n = int(REACH_S / STEP_S)
    t = np.arange(-n, n + 1) * STEP_S
    u = t / TAUS[:, None]
    shift = np.round(0.5 * np.log1p(u**2) / LOG_STEP).astype(np.int64)
    weight = np.where(np.abs(u) < REACH_TAU, 1 / np.sqrt(1 + u**2), 0).astype(np.float32)
    return shift, weight


@in_turn
@njit(parallel=True, cache=True, fastmath=True)
def _scan(z, shift, weight):
    """How much all pitches agree along each curve: 1 for noise, more when bands follow it."""
    nt, nf = z.shape
    ns, m = shift.shape
    half = m // 2
    out = np.zeros((nt, ns), np.float32)
    for c in prange(nt):
        for s in range(ns):
            total, norm = np.zeros(nf, np.float32), np.zeros(nf, np.float32)
            for j in range(max(0, half - c), min(m, nt - c + half)):
                w = weight[s, j]
                if w == 0:
                    continue
                k, row = shift[s, j], c + j - half
                a, b = max(0, -k), min(nf, nf - k)
                add(total[a:b], z[row, a + k : b + k], w)
                norm[a:b] += w * w
            power, n = 0.0, 0
            for f in range(nf):
                if norm[f] > 3:
                    power += total[f] * total[f] / norm[f]
                    n += 1
            if n > 40:
                out[c, s] = power / n
    return out


def _sample(z, rows, shift):
    """z at the given rows, moved by a fractional number of pitch steps; NaN outside."""
    f = np.arange(z.shape[1]) + shift[:, None]
    i = np.floor(f).astype(int)
    w = f - i
    ok = (i >= 0) & (i + 1 < z.shape[1])
    i = np.clip(i, 0, z.shape[1] - 2)
    r = rows[:, None]
    return np.where(ok, z[r, i] * (1 - w) + z[r, i + 1] * w, np.nan)


def _agreement(z, t, time, tau) -> np.ndarray:
    """For each pitch, how well its level holds along the curve: 1 on average for noise."""
    rows = np.flatnonzero(np.abs(t - time) < REACH_TAU * tau)
    u = (t[rows] - time) / tau
    s = _sample(z, rows, 0.5 * np.log1p(u**2) / LOG_STEP)
    w = (1 / np.sqrt(1 + u**2))[:, None] * np.isfinite(s)
    norm = (w**2).sum(axis=0)
    good = norm > 3
    return np.nansum(w * s, axis=0)[good] ** 2 / norm[good]


def _follow(z, t, time, tau):
    """Closest time and tau at which the bands agree best."""
    p = np.array([time, tau])
    for size in (1.0, 0.5, 0.25):
        for _ in range(4):
            steps = [(a * size, b * size) for a in (-1, 0, 1) for b in (-1, 0, 1)]
            grid = [(p[0] + 0.1 * a * p[1], p[1] * np.exp(0.15 * b)) for a, b in steps]
            values = [v.mean() if len(v := _agreement(z, t, *q)) > 40 else 0.0 for q in grid]
            k = int(np.argmax(values))
            if k == 4:
                break
            p = np.array(grid[k])
    return float(p[0]), float(p[1])


def find_ripples(x: np.ndarray, rate: int, min_score: float = POSSIBLE) -> list[Ripple]:
    if rate < MIN_RATE:
        return []
    shift, weight = _shapes()
    duration, found = len(x) / rate, []
    for start in np.arange(0, max(duration - REACH_S, 1), CHUNK_S):
        t0, t1 = max(start - 60, 0.0), min(start + CHUNK_S + 60, duration)
        z = bands(x, rate, t0, t1)
        t = t0 + (np.arange(len(z)) + 0.5) * STEP_S
        # The same bands bent the wrong way, or not at all, are something other than a pass.
        up = _scan(z, shift, weight)
        score = up - np.maximum(_scan(z, -shift, weight), _scan(z, shift * 0, weight))
        score[(t < start) | (t >= start + CHUNK_S)] = 0
        while score.max() > min_score:
            i, k = np.unravel_index(score.argmax(), score.shape)
            time, tau = _follow(z, t, t[i], TAUS[k])
            each = _agreement(z, t, time, tau)
            if len(each) and (each > 2.7).mean() > MIN_SPREAD:
                found.append(Ripple(time, tau, float(score[i, k])))
            score[np.abs(t - t[i]) < max(1.5 * TAUS[k], 15)] = 0
    kept: list[Ripple] = []
    for r in sorted(found, key=lambda r: -r.score):  # refining can bring two finds to the same pass
        if all(abs(r.time_s - k.time_s) > max(0.5 * k.tau, 10) for k in kept):
            kept.append(r)
    return sorted(kept, key=lambda r: r.time_s)


def measure(x: np.ndarray, rate: int, t0: float, t1: float) -> Ripple | None:
    """The clearest pass whose closest point lies between two moments."""
    a = max(int((t0 - 90) * rate), 0)
    near = find_ripples(x[a : int((t1 + 90) * rate)], rate, 1.5)
    for r in near:
        r.time_s += a / rate
    return max((r for r in near if t0 <= r.time_s <= t1), key=lambda r: r.score, default=None)
