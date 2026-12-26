"""Find passing planes in a recording without being told where to look.

On a logarithmic pitch axis every tone of a plane makes the same falling curve, whose
shape depends only on speed and on distance / speed. So the detector slides a set of
physically possible curves over the whole recording and adds up the evidence along each.
Hum stays level. An engine changing speed rises as well as falls, which a plane passing
overhead never does, so rising tones around the same moment count against a find.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numba import njit, prange

from ..physics import straight_flyby
from .extract import AudioError
from .measure import curve_to_event
from .spectrogram import noise_floor, stft_power
from .trace import Box, Curve, trace_box

STEP_S = 0.5
LOG_STEP = 0.0075  # three quarters of a percent in pitch
FMIN, FMAX = 40.0, 800.0
# Fast sweeps at high pitch need short windows, faint low tones long ones.
BANDS = ((0.0, 150.0, 2.0), (150.0, 400.0, 1.0), (400.0, 1e9, 0.5))
SPEEDS = np.arange(40.0, 141.0, 10.0)  # m/s
TIMES = np.geomspace(1.5, 25.0, 9)  # distance / speed, s
REACH = 45.0  # s either side of the closest point
PEAK_SNR = 12.0  # tone-to-noise power at the closest point the score is tuned for
SNR_CAP = 25.0  # so a bang or one loud moment can't carry a detection
LIKELY = 300.0
POSSIBLE = 150.0
MAX_RISE = 0.6  # most evidence for rising tones allowed, as a share of the falling score
LIKELY_RISE = 0.4
RISE_S = 30.0  # how far from the closest point rising tones count
MIN_GAIN = 0.35  # leaves out moments when the plane is too far off to be heard
CHUNK_S = 600.0


@dataclass
class Found:
    """One plane. ``boxes`` holds a box per tone, strongest first."""

    time_s: float  # when the plane was heard at its closest
    score: float
    speed: float  # rough, from the best curve in the set
    distance: float
    boxes: list[Box] = field(default_factory=list)
    curve: Curve | None = None
    rise: float = 0.0  # score of the best rising curve nearby

    @property
    def confidence(self) -> str:
        return "likely" if self.score >= LIKELY and self.rise < LIKELY_RISE * self.score else "possible"


def log_spectrogram(x: np.ndarray, rate: int, t0: float, t1: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tone-to-noise power on a log pitch axis: [time, pitch]."""
    times = np.arange(t0 + STEP_S / 2, t1, STEP_S)
    pitch = FMIN * np.exp(np.arange(int(np.log(FMAX / FMIN) / LOG_STEP)) * LOG_STEP)
    out = np.empty((len(times), len(pitch)), np.float32)
    for lo, hi, window in BANDS:
        cols = np.flatnonzero((pitch >= lo) & (pitch < hi))
        power, freqs = stft_power(x, rate, times, window, max(pitch[cols[0]] - 30, 10), pitch[cols[-1]] + 30)
        # The noise level is taken window by window, so a bang or a gust raises its own bar.
        snr = power / noise_floor(power, times, freqs, time_s=STEP_S)
        snr[power.max(axis=1) < 1e-13] = 0
        at = (pitch[cols] - freqs[0]) / (freqs[1] - freqs[0])
        i = np.clip(at.astype(int), 0, len(freqs) - 2)
        w = (at - i).astype(np.float32)
        out[:, cols] = snr[:, i] * (1 - w) + snr[:, i + 1] * w
    return times, pitch, out


def _shapes():
    """Pitch offset in log steps, and expected tone-to-noise power, for each curve."""
    n = int(REACH / STEP_S)
    t = np.arange(-n, n + 1) * STEP_S
    shift, strength, kind = [], [], []
    for v in SPEEDS:
        for tau in TIMES:
            f = straight_flyby(t, 1.0, v, v * tau, 0.0)
            shift.append(np.round(np.log(f) / LOG_STEP).astype(np.int64))
            strength.append(PEAK_SNR / (1 + (t / tau) ** 2))
            kind.append((v, tau))
    return np.array(shift), np.array(strength), np.array(kind)


@njit(parallel=True, cache=True, fastmath=True)
def _scan(snr, shift, gain, cost, need):
    """Best curve through every (closest time, pitch) and its score."""
    nt, nf = snr.shape
    ns, m = shift.shape
    half = m // 2
    best = np.zeros((nt, nf), np.float32)
    which = np.zeros((nt, nf), np.int16)
    for c in prange(nt):
        total = np.empty(nf, np.float32)
        for s in range(ns):
            # The bend itself must be inside the recording.
            if c < need[s] or c + need[s] >= nt:
                continue
            total[:] = 0
            for j in range(max(0, half - c), min(m, nt - c + half)):
                g = gain[s, j]
                if g < MIN_GAIN:  # too far away to be expected above the noise
                    continue
                row = c + j - half
                k = shift[s, j]
                a, b = max(0, -k), min(nf, nf - k)
                e = cost[s, j]
                for f in range(a, b):
                    total[f] += g * snr[row, f + k] - e
                for f in range(0, a):
                    total[f] -= e
                for f in range(b, nf):
                    total[f] -= e
            for f in range(nf):
                if total[f] > best[c, f]:
                    best[c, f] = total[f]
                    which[c, f] = s
    return best, which


def _bend_score(snr, row, col, shift, gain, cost) -> float:
    """The part of a curve's score that no level or gently sliding tone can explain.

    Hum and the level start of another pass both score well where a curve lies along them.
    For each straight tone nearby, count only the points of the curve away from it.
    """
    nt, nf = snr.shape
    j = np.flatnonzero(gain >= MIN_GAIN)
    rows = row + j - len(shift) // 2
    ok = (rows >= 0) & (rows < nt)
    j, rows = j[ok], rows[ok]
    cols = col + shift[j]
    inside = (cols >= 0) & (cols < nf)
    score = gain[j] * np.where(inside, snr[rows, np.clip(cols, 0, nf - 1)], 0) - cost[j]
    start = np.arange(cols.min() - 3, cols.max() + 4)
    worst = float(score.sum())
    for slide in np.arange(-6, 7) / 60:  # log steps per frame, up to 15% over 100 s
        line = start[:, None] + slide * (rows - row)
        worst = min(worst, float(np.where(np.abs(cols - line) > 1.5, score, 0).sum(axis=1).min()))
    return worst


def _candidates(x, rate, lines, min_score):
    shift, strength, kind = _shapes()
    gain = (strength / (1 + strength)).astype(np.float32)
    cost = np.log1p(strength).astype(np.float32)
    need = np.ceil(np.maximum(0.7 * kind[:, 1], 1.5) / STEP_S).astype(np.int64)
    duration = len(x) / rate
    found = []
    for start in np.arange(0, max(duration - REACH, 1), CHUNK_S):
        t0, t1 = max(start - REACH, 0), min(start + CHUNK_S + REACH, duration)
        times, pitch, snr = log_spectrogram(x, rate, t0, t1)
        snr = np.minimum(snr, SNR_CAP)
        for line in lines:
            snr[:, np.abs(pitch - line) < 1.0] = 1.0
        best, which = _scan(snr, shift, gain, cost, need)
        mine = (times >= start) & (times < start + CHUNK_S)
        best[~mine] = 0
        while best.max() > min_score:
            i, j = np.unravel_index(best.argmax(), best.shape)
            k = which[i, j]
            v, tau = kind[k]
            bend = _bend_score(snr, i, j, shift[k], gain[k], cost[k])
            if bend > min_score:
                found.append((bend, float(times[i]), float(pitch[j]), float(v), float(tau)))
            near = np.abs(times - times[i]) < max(1.5 * tau, 4)
            best[np.ix_(near, np.abs(np.log(pitch / pitch[j])) < 0.12)] = 0
    return sorted(found, reverse=True)


def _rise_score(x, rate, lines, t) -> float:
    """How well the best rising curve near ``t`` scores, by the same measure as a falling one."""
    shift, strength, kind = _shapes()
    gain = (strength / (1 + strength)).astype(np.float32)
    cost = np.log1p(strength).astype(np.float32)
    need = np.ceil(np.maximum(0.7 * kind[:, 1], 1.5) / STEP_S).astype(np.int64)
    side = RISE_S + REACH
    times, pitch, snr = log_spectrogram(x, rate, max(t - side, 0), min(t + side, len(x) / rate))
    snr = np.minimum(snr, SNR_CAP)
    for line in lines:
        snr[:, np.abs(pitch - line) < 1.0] = 1.0
    best, which = _scan(snr, -shift, gain, cost, need)
    best[np.abs(times - t) >= RISE_S] = 0
    rise = 0.0
    for _ in range(6):  # the strongest few, since hum can lead before the straight part is taken out
        i, j = np.unravel_index(best.argmax(), best.shape)
        if best[i, j] <= rise:
            break
        k = which[i, j]
        rise = max(rise, _bend_score(snr, i, j, -shift[k], gain[k], cost[k]))
        best[max(0, i - 8) : i + 9, max(0, j - 16) : j + 17] = 0
    return rise


def _measurable(curve: Curve, v: float, d: float) -> bool:
    """Whether the traced curve gives a speed and distance, and they agree with the detector's.

    The search needs both, so a find without them is no use, and engines rarely pass.
    """
    try:
        e = curve_to_event(curve)
    except AudioError:
        return False
    return 0.7 < e.v / v < 1.4 and 0.5 < e.d / d < 2.0


def _box(t, f0, v, tau, duration) -> Box:
    side = float(np.clip(3 * tau, 8, 30))
    a, b = max(t - side, 0.0), min(t + side, duration)
    hi, lo = straight_flyby(np.array([a, b]), f0, v, v * tau, t)
    return Box(a, b, float(lo * 0.95), float(hi * 1.05))


def find_flyovers(
    x: np.ndarray, rate: int, lines: np.ndarray | None = None, min_score: float = POSSIBLE
) -> list[Found]:
    """Planes in the recording, in time order. Every one has a curve that could be measured."""
    lines = np.zeros(0) if lines is None else lines
    planes: list[Found] = []
    for score, t, f0, v, tau in _candidates(x, rate, lines, min_score):
        box = _box(t, f0, v, tau, len(x) / rate)
        # Tones that bend at the same moment belong to one plane.
        same = next((p for p in planes if abs(p.time_s - t) < max(1.5 * tau, 1.5 * p.distance / p.speed, 6)), None)
        if same is not None:
            same.boxes.append(box)
            continue
        curve = trace_box(x, rate, box, lines)
        if curve.ok and _measurable(curve, v, v * tau):
            planes.append(Found(t, score, float(v), float(v * tau), [box], curve))
    for p in planes:
        p.rise = _rise_score(x, rate, lines, p.time_s)
    return sorted((p for p in planes if p.rise < MAX_RISE * p.score), key=lambda p: p.time_s)
