"""Find airliners by the whine of their engines, a broad tone that falls as they pass.

Fan and turbine tones of jets sit above the propeller range and are several percent wide, so
they need short windows and wide pitch steps. Like a propeller's tone they give speed and
distance separately, which the ground-echo ripple (ripple.py) can't.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit, prange
from scipy.ndimage import uniform_filter1d
from scipy.optimize import minimize

from ..physics import straight_flyby
from ..turns import in_turn
from .spectrogram import add, stft_power
from .trace import Curve

STEP_S = 0.5
LOG_STEP = 0.0075
FMIN, FMAX = 500.0, 5400.0
SPEEDS = np.arange(60.0, 171.0, 15.0)  # m/s
TAUS = np.geomspace(3.0, 24.0, 10)  # distance / speed, s
REACH_TAU = 1.8  # the tone is followed this many taus either side of the closest point
COVER = 0.8  # share of the curve that must lie inside the recording and the pitch range
MIN_RATE = 12000
SCAN_MIN = 6.0
# On the tuning recordings 25 of 33 finds from 11 up matched a tracked aircraft, 5 of 17 from 9 to 11, and
# hardly more than luck below. On streets all 24 finds from 9 up came during labelled aircraft.
LIKELY, POSSIBLE = 11.0, 9.0


@dataclass
class Whine:
    time_s: float
    f0: float
    speed: float
    tau: float
    score: float  # in noise units, counting only what no level or gently sliding tone explains
    curve: Curve

    @property
    def confidence(self) -> str:
        return "likely" if self.score >= LIKELY else "possible"


def _pitches() -> np.ndarray:
    return FMIN * np.exp(np.arange(int(np.log(FMAX / FMIN) / LOG_STEP)) * LOG_STEP)


def tone_map(x: np.ndarray, rate: int) -> np.ndarray:
    """[time, ln pitch]: how far each narrow band stands above its neighbours, in noise units."""
    n, pitch, looks = int(len(x) / rate / STEP_S), _pitches(), 4
    out = np.zeros((n, len(pitch)), np.float32)
    for a in range(0, n, 600):
        m = min(600, n - a)
        times = (a + (np.arange(m * looks) + 0.5) / looks) * STEP_S
        power, freqs = stft_power(x, rate, times, 0.2, FMIN * 0.95, FMAX * 1.05, pad=1)
        power = power.reshape(m, looks, -1).mean(axis=1)
        total = np.concatenate([np.zeros((m, 1)), np.cumsum(power, axis=1, dtype=np.float64)], axis=1)
        i = np.searchsorted(freqs, pitch * np.exp(-LOG_STEP))
        j = np.maximum(np.searchsorted(freqs, pitch * np.exp(LOG_STEP)), i + 1)
        out[a : a + m] = np.log((total[:, j] - total[:, i]) / (j - i) + 1e-14)
    out -= uniform_filter1d(out, 15, axis=1, mode="nearest")
    out -= uniform_filter1d(out, 121, axis=0, mode="nearest")  # steady machines
    out /= np.median(np.abs(out), axis=1, keepdims=True) * 1.48 + 1e-6
    return np.clip(out, -2, 3)


def _shapes():
    n = int(REACH_TAU * TAUS[-1] / STEP_S)
    t = np.arange(-n, n + 1) * STEP_S
    kind = np.array([(v, tau) for v in SPEEDS for tau in TAUS])
    shift = np.array([np.round(np.log(straight_flyby(t, 1.0, v, v * tau, 0.0)) / LOG_STEP) for v, tau in kind])
    weight = np.array([np.where(np.abs(t) <= REACH_TAU * tau, 1 / np.hypot(1, t / tau), 0) for _, tau in kind])
    return shift.astype(np.int64), weight.astype(np.float32), kind


@in_turn
@njit(parallel=True, cache=True, fastmath=True)
def _scan(z, shift, weight):
    nt, nf = z.shape
    ns, m = shift.shape
    half = m // 2
    best = np.zeros((nt, nf), np.float32)
    which = np.zeros((nt, nf), np.int16)
    for c in prange(nt):
        for s in range(ns):
            total, norm, full = np.zeros(nf, np.float32), np.zeros(nf, np.float32), 0.0
            for j in range(m):
                g = weight[s, j]
                if g == 0:
                    continue
                full += g * g
                row, k = c + j - half, shift[s, j]
                if row < 0 or row >= nt:
                    continue
                a, b = max(0, -k), min(nf, nf - k)
                add(total[a:b], z[row, a + k : b + k], g)
                norm[a:b] += g * g
            for f in range(nf):
                if norm[f] > COVER * full:
                    level = total[f] / np.sqrt(norm[f])
                    if level > best[c, f]:
                        best[c, f] = level
                        which[c, f] = s
    return best, which


def _along(z, time, col, v, tau):
    """Rows, pitch columns, values and weights along one curve."""
    a, b = max(int((time - REACH_TAU * tau) / STEP_S), 0), min(int((time + REACH_TAU * tau) / STEP_S) + 1, len(z))
    rows = np.arange(a, b)
    t = (rows + 0.5) * STEP_S - time
    cols = col + np.log(straight_flyby(t, 1.0, v, v * tau, 0.0)) / LOG_STEP
    i = np.floor(cols).astype(int)
    inside = (i >= 0) & (i + 1 < z.shape[1])
    i = np.clip(i, 0, z.shape[1] - 2)
    w = cols - np.floor(cols)
    value = np.where(inside, z[rows, i] * (1 - w) + z[rows, i + 1] * w, 0)
    return rows, cols, value, np.where(inside, 1 / np.hypot(1, t / tau), 0)


def _bend(z, time, col, v, tau) -> float:
    """The score left after taking out the best level or gently sliding tone."""
    rows, cols, value, weight = _along(z, time, col, v, tau)
    norm = np.sqrt((weight**2).sum())
    if norm == 0:
        return 0.0
    score = value * weight
    start = np.arange(cols.min() - 3, cols.max() + 4)
    worst = float(score.sum())
    for slide in np.arange(-6, 7) / 60:
        line = start[:, None] + slide * (rows - time / STEP_S)
        worst = min(worst, float(np.where(np.abs(cols - line) > 1.5, score, 0).sum(axis=1).min()))
    return worst / norm


def _refine(z, time, col, v, tau):
    def loss(p):
        if not (40 < p[2] < 220 and 1 < p[3] < 60):
            return 0.0
        _, _, value, weight = _along(z, *p)
        return -float((value * weight).sum() / np.sqrt(max((weight**2).sum(), 1.0)))

    start = np.array([time, col, v, tau])
    steps = np.array([0.15 * tau, 1.5, 15.0, 0.2 * tau])
    simplex = np.vstack([start, start + np.diag(steps)])
    return minimize(loss, start, method="Nelder-Mead", options={"initial_simplex": simplex, "maxiter": 400}).x


def _points(z, time, col, v, tau) -> Curve:
    """Where the tone really is near the fitted curve, one point per second or so."""
    pitch = _pitches()
    rows, cols, _, _ = _along(z, time, col, v, tau)
    lags = np.arange(-5, 6)
    near = np.full((len(rows), len(lags)), -2.0)
    for k, lag in enumerate(lags):
        i = np.round(cols + lag).astype(int)
        ok = (i >= 0) & (i < z.shape[1])
        near[ok, k] = z[rows[ok], i[ok]]
    size = max(int(round(tau / 5 / STEP_S)), 2)
    at, freq, sigma = [], [], []
    for a in range(0, len(rows) - size + 1, size):
        level = near[a : a + size].mean(axis=0)
        k = int(np.argmax(level))
        if level[k] * np.sqrt(size) < 2.5 or k in (0, len(lags) - 1):
            continue
        share = np.clip(level[k - 1 : k + 2], 0, None)
        shift = lags[k] + float((share * [-1, 0, 1]).sum() / share.sum())
        c = cols[a : a + size].mean() + shift
        at.append((rows[a : a + size].mean() + 0.5) * STEP_S)
        freq.append(pitch[0] * np.exp(c * LOG_STEP))
        sigma.append(freq[-1] * LOG_STEP * 1.5 / np.sqrt(level[k] * size))
    ok = len(at) >= 8
    return Curve(
        ok, None if ok else "The tone is too faint to follow.", [], np.array(at), np.array(freq), np.array(sigma)
    )


def find_whines(x: np.ndarray, rate: int, min_score: float = POSSIBLE) -> list[Whine]:
    if rate < MIN_RATE or len(x) < 10 * rate:
        return []
    z = tone_map(x, rate)
    shift, weight, kind = _shapes()
    best, which = _scan(z, shift, weight)
    pitch, found = _pitches(), []
    while best.max() > SCAN_MIN:
        i, j = np.unravel_index(best.argmax(), best.shape)
        v, tau = kind[which[i, j]]
        gap = int(max(tau, 5) / STEP_S)
        best[max(0, i - gap) : i + gap + 1, max(0, j - 16) : j + 17] = 0
        if _bend(z, (i + 0.5) * STEP_S, j, v, tau) < 0.8 * min_score:
            continue
        time, col, v, tau = _refine(z, (i + 0.5) * STEP_S, float(j), v, tau)
        score = _bend(z, time, col, v, tau)
        if score >= min_score:
            f0 = float(pitch[0] * np.exp(col * LOG_STEP))
            found.append(Whine(float(time), f0, float(v), float(tau), score, _points(z, time, col, v, tau)))
    kept: list[Whine] = []
    for w in sorted(found, key=lambda w: -w.score):  # other tones of the same jet bend at the same moment
        if all(abs(w.time_s - k.time_s) > max(k.tau, 10) for k in kept):
            kept.append(w)
    return kept
