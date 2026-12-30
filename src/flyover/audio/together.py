"""Find aircraft by all their falling tones at once, from propeller hum to jet engine whine.

Every tone of a passing plane is bent by the same speed, distance and moment, whatever its pitch. Alone, most
of them are too faint to trust. So each possible pass is scored by adding up the tones that follow it.
Like any falling tone this gives speed and distance separately, which the ground-echo ripple (ripple.py) can't.

A plane with one clear tone is measured more exactly from that tone (detect.py, tones.py), so those finds come first.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from numba import njit, prange
from scipy.ndimage import uniform_filter1d
from scipy.optimize import minimize

from ..physics import C_STANDARD, straight_flyby
from ..turns import in_turn
from .spectrogram import CORES, add, stft_power
from .trace import Curve

STEP_S = 0.5
PACKED = 40.0  # the map is handed to the search in bytes, 1/40 of a noise unit each
LOG_STEP = 0.0075
FMIN, FMAX = 60.0, 5400.0
BANDS = ((0, 200, 0.8, 1), (200, 500, 0.4, 2), (500, 1e9, 0.2, 4))  # from, to (Hz), window (s), looks per step
SPEEDS = np.array([45.0, 60, 75, 90, 105, 125, 145, 165])  # m/s
TAUS = np.geomspace(3.0, 50.0, 13)  # distance / speed, s
REACH_TAU, REACH_S = 1.8, 45.0  # tones are followed this many taus either side of the closest point, up to 45 s
COVER = 0.7  # share of a tone that must lie inside the recording and the pitch range
MIN_RATE = 12000
FLOOR = 9.0  # squared noise units a tone must beat before it adds to the score
SCAN_MIN = 25.0
MAX_FINDS = 150
SLIDES = np.arange(-15, 16) / 60  # pitch steps per time step: up to about 0.4% a second
MIN_SPEED = 50.0  # m/s. Slower finds were mostly road traffic: dropping them lost no match on the tuning recordings
# On the tuning recordings 45 of 46 finds that matched a tracked aircraft were below 0.15, simulated echoes at 0.33 up.
MAX_RISE = 0.25
MIN_TAU, MAX_TAU = 2.0, 70.0
# On 14 h of tuning recordings 39 of 80 finds from 8 up matched a tracked aircraft (10 by luck), 30 of 45 from 12 up
# (7 by luck). On streets all 22 finds came during labelled aircraft.
LIKELY, POSSIBLE = 12.0, 8.0


@dataclass
class Together:
    time_s: float
    speed: float
    tau: float
    score: float  # in noise units, counting only what no level or gently sliding tone explains
    pitches: list[float]  # the tones that agree, at the closest point, clearest first

    @property
    def confidence(self) -> str:
        return "likely" if self.score >= LIKELY else "possible"

    @property
    def f0(self) -> float:
        return self.pitches[0]

    @property
    def curve(self) -> Curve:
        """The clearest tone, drawn from the fit to all of them, so a refit gives back the same speed and distance."""
        side = min(REACH_TAU * self.tau, REACH_S)
        t = np.linspace(self.time_s - side, self.time_s + side, 41)
        f = straight_flyby(t, self.f0, self.speed, self.speed * self.tau, self.time_s)
        return Curve(True, None, [], t, f, 0.002 * f, self.score, STEP_S)


def _pitches() -> np.ndarray:
    return FMIN * np.exp(np.arange(int(np.log(FMAX / FMIN) / LOG_STEP)) * LOG_STEP)


def tone_map(x: np.ndarray, rate: int) -> np.ndarray:
    """[time, ln pitch]: how far each narrow band stands above its neighbours, in noise units."""
    n, pitch = int(len(x) / rate / STEP_S), _pitches()
    out = np.zeros((n, len(pitch)), np.float32)
    bands = [(np.flatnonzero((pitch >= lo) & (pitch < hi)), window, looks) for lo, hi, window, looks in BANDS]
    for c, window, looks in bands:
        for a in range(0, n, 600):
            m = min(600, n - a)
            times = (a + (np.arange(m * looks) + 0.5) / looks) * STEP_S
            top = min(pitch[c[-1]] * 1.07, 5800.0)
            power, freqs = stft_power(x, rate, times, window, pitch[c[0]] * 0.93, top, pad=2)
            power = power.reshape(m, looks, -1).mean(axis=1)
            total = np.concatenate([np.zeros((m, 1)), np.cumsum(power, axis=1, dtype=np.float64)], axis=1)
            i = np.searchsorted(freqs, pitch[c] * np.exp(-LOG_STEP))
            j = np.maximum(np.searchsorted(freqs, pitch[c] * np.exp(LOG_STEP)), i + 1)
            out[a : a + m, c] = np.log((total[:, j] - total[:, i]) / (j - i) + 1e-14)
    out -= uniform_filter1d(out, 15, axis=1, mode="nearest")
    out -= uniform_filter1d(out, 121, axis=0, mode="nearest")  # steady machines
    for c, _, _ in bands:
        out[:, c] /= np.median(np.abs(out[:, c]), axis=1)[:, None] * 1.48 + 1e-6
    return np.clip(out, -2, 3)


def _shapes():
    n = int(REACH_S / STEP_S)
    t = np.arange(-n, n + 1) * STEP_S
    kind = np.array([(v, tau) for v in SPEEDS for tau in TAUS])
    shift = np.array([np.round(np.log(straight_flyby(t, 1.0, v, v * tau, 0.0)) / LOG_STEP) for v, tau in kind])
    tau = kind[:, 1:]
    reach = np.minimum(REACH_TAU * tau, REACH_S)
    weight = np.where(np.abs(t) <= reach, 1 / np.hypot(1, t / tau), 0)
    return shift.astype(np.int64), weight.astype(np.float32), kind


@in_turn
@njit(parallel=True, cache=True, fastmath=True)
def _scan(z, shift, weight):
    """[time, shape]: the score of every possible pass, at every second step."""
    nt, nf = z.shape
    ns, m = shift.shape
    half = m // 2
    out = np.zeros((nt, ns), np.float32)
    # Away from the ends of the recording a shape is weighed the same at every moment, so that is worked out once.
    used, whole = np.zeros((ns, 2), np.int64), np.zeros((ns, nf), np.float32)
    for s in range(ns):
        on = np.flatnonzero(weight[s])
        used[s] = on[0], on[-1]
        for j in on:
            g, k = weight[s, j], shift[s, j]
            whole[s, max(0, -k) : min(nf, nf - k)] += g * g
    for i in prange((nt + 1) // 2):
        c = 2 * i
        for s in range(ns):
            total, norm, full = np.zeros(nf, np.float32), whole[s], 0.0
            inside = c + used[s, 0] - half >= 0 and c + used[s, 1] - half < nt
            if not inside:
                norm = np.zeros(nf, np.float32)
            for j in range(used[s, 0], used[s, 1] + 1):
                g = weight[s, j]
                full += g * g
                row, k = c + j - half, shift[s, j]
                if row < 0 or row >= nt:
                    continue
                a, b = max(0, -k), min(nf, nf - k)
                add(total[a:b], z[row, a + k : b + k], g)
                if not inside:
                    norm[a:b] += g * g
            last, here, score = 0.0, 0.0, 0.0
            for f in range(nf + 1):  # peaks only, so that one broad tone counts once
                ahead = total[f] / np.sqrt(norm[f]) if f < nf and norm[f] > COVER * full else 0.0
                if here > ahead and here >= last and here * here > FLOOR:
                    score += here * here - FLOOR
                last, here = here, ahead
            out[c, s] = score
    return out


def _along(z, time, v, tau, rising=False):
    """How well each pitch follows this pass, or its mirror image, with the parts that make it up."""
    side = min(REACH_TAU * tau, REACH_S)
    rows = np.arange(max(int((time - side) / STEP_S), 0), min(int((time + side) / STEP_S) + 1, len(z)))
    t = (rows + 0.5) * STEP_S - time
    shift = np.log(straight_flyby(t, 1.0, v, v * tau, 0.0)) / LOG_STEP * (-1 if rising else 1)
    weight = 1 / np.hypot(1, t / tau)
    whole = (1 / np.hypot(1, np.arange(-side, side, STEP_S) / tau) ** 2).sum()
    low = np.floor(shift).astype(int)
    part = (shift - low)[:, None].astype(np.float32)
    nf = z.shape[1]
    cols = np.arange(nf)[None] + low[:, None]
    inside = (cols >= 0) & (cols < nf - 1)
    cols = np.clip(cols, 0, nf - 2)
    value = np.where(inside, z[rows[:, None], cols] * (1 - part) + z[rows[:, None], cols + 1] * part, 0)
    value = value * weight[:, None]
    norm = (weight[:, None] ** 2 * inside).sum(axis=0)
    score = value.sum(axis=0) / np.sqrt(np.maximum(norm, 1e-6))
    score[norm < COVER * whole] = 0
    return score, value, norm, shift, rows


def _peaks(score):
    mid = score[1:-1]
    return np.flatnonzero((mid > score[:-2]) & (mid >= score[2:]) & (mid**2 > FLOOR)) + 1


def _bend(z, time, v, tau):
    """The score left after taking the best level or gently sliding tone out of each tone, and the tones that count."""
    score, value, norm, shift, rows = _along(z, time, v, tau)
    peaks, left, tones = _peaks(score), 0.0, []
    for j in peaks[np.argsort(-score[peaks])][:12]:
        along, cols = value[:, j], j + shift
        start = np.arange(cols.min() - 3, cols.max() + 4)
        worst = float(along.sum())
        for slide in SLIDES:
            line = start[:, None] + slide * (rows - rows.mean())
            worst = min(worst, float(np.where(np.abs(cols - line) > 1.5, along, 0).sum(axis=1).min()))
        bend = worst / np.sqrt(norm[j])
        if bend**2 > FLOOR and bend > 0:
            left += bend**2 - FLOOR
            tones.append((bend, float(FMIN * np.exp(j * LOG_STEP))))
    return float(np.sqrt(left)), [pitch for _, pitch in sorted(tones, reverse=True)]


def _rise(z, time, v, tau) -> float:
    """The most evidence for tones that climb again just after, as a share of those that fall. A ground echo's do."""
    fall = _along(z, time, v, tau)[0]
    fall = (fall[_peaks(fall)] ** 2 - FLOOR).sum()
    best = 0.0
    for after in np.arange(0.5, 3.1, 0.25) * tau:
        climb = _along(z, time + after, v, tau, rising=True)[0]
        best = max(best, float((climb[_peaks(climb)] ** 2 - FLOOR).sum()))
    return best / max(float(fall), 1e-6)


@njit(cache=True, nogil=True)
def _agreement(z, time, v, tau):
    """The sum over the peaks of _along's score, compiled because the refinement asks for it over ten thousand times."""
    nt, nf = z.shape
    side = min(REACH_TAU * tau, REACH_S)
    a, b = max(int((time - side) / STEP_S), 0), min(int((time + side) / STEP_S) + 1, nt)
    total, norm, whole = np.zeros(nf), np.zeros(nf), 0.0
    for i in range(int(np.ceil(2 * side / STEP_S))):
        whole += 1 / (1 + ((i * STEP_S - side) / tau) ** 2)
    c, d = C_STANDARD, v * tau
    for r in range(a, b):
        t = (r + 0.5) * STEP_S - time
        # straight_flyby() for one moment
        s = t + d / c
        x = (c * c * s - np.sqrt(c**4 * s * s - (c * c - v * v) * (c * c * s * s - d * d))) / (c * c - v * v)
        shift = -np.log(1 + v * v * x / (np.sqrt(d * d + (v * x) ** 2) * c)) / LOG_STEP
        w2 = 1 / (1 + (t / tau) ** 2)
        g = np.sqrt(w2)
        low = int(np.floor(shift))
        part = shift - low
        p, q = g * (1 - part), g * part
        for f in range(max(0, -low), min(nf, nf - 1 - low)):
            total[f] += p * z[r, f + low] + q * z[r, f + low + 1]
            norm[f] += w2
    out, last, here = 0.0, 0.0, 0.0
    for f in range(nf):
        ahead = total[f] / np.sqrt(max(norm[f], 1e-6)) if norm[f] >= COVER * whole else 0.0
        if f > 1 and here > last and here >= ahead and here * here > FLOOR:
            out += here * here - FLOOR
        last, here = here, ahead
    return out


def _refine(z, time, v, tau):
    def loss(p):
        if not (35 < p[1] < 200 and MIN_TAU < p[2] < MAX_TAU):
            return 0.0
        return -_agreement(z, *p)

    start = [time, v, tau]
    simplex = [start, [time + 0.2 * tau, v, tau], [time, v * 1.2, tau], [time, v, tau * 1.25]]
    options = {"initial_simplex": simplex, "maxiter": 250, "xatol": 0.05, "fatol": 0.1}
    return minimize(loss, start, method="Nelder-Mead", options=options).x


def pack(z: np.ndarray) -> np.ndarray:
    """The map in bytes, a quarter of the size, to hand to the search."""
    return np.round(z * PACKED).astype(np.int8)


def can_look(x: np.ndarray, rate: int) -> bool:
    return rate >= MIN_RATE and len(x) >= 10 * rate


def find_together(x: np.ndarray, rate: int, min_score: float = POSSIBLE, z: np.ndarray | None = None) -> list[Together]:
    """z: the tone_map of this sound, if it was made before."""
    if not can_look(x, rate):
        return []
    z = tone_map(x, rate) if z is None else z
    shift, weight, kind = _shapes()
    scores, starts = _scan(z, shift, weight), []
    for _ in range(MAX_FINDS):
        i, s = np.unravel_index(scores.argmax(), scores.shape)
        if scores[i, s] < SCAN_MIN:
            break
        v, tau = kind[s]
        gap = int(max(tau, 6) / STEP_S)
        scores[max(0, i - gap) : i + gap + 1] = 0
        starts.append(((i + 0.5) * STEP_S, v, tau))

    def look(start):
        time, v, tau = _refine(z, *start)
        score, pitches = _bend(z, time, v, tau)
        if score >= min_score and v >= MIN_SPEED and _rise(z, time, v, tau) <= MAX_RISE:
            return Together(float(time), float(v), float(tau), score, pitches)
        return None

    with ThreadPoolExecutor(CORES) as pool:
        found = [p for p in pool.map(look, starts) if p]
    kept: list[Together] = []
    for p in sorted(found, key=lambda p: -p.score):
        if all(abs(p.time_s - k.time_s) > max(min(k.tau, 25), 10) for k in kept):
            kept.append(p)
    return kept
