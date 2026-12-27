"""Follow a plane's falling tone point by point, so that its exact shape can be compared with recorded flights.

The finders describe a pass by three numbers, as if the plane flew straight at one speed. Real planes don't, and how
the tone departs from that shape says a lot about where the listener was. This starts from a finder's curve, looks a
few percent to either side of it in the map of tones, and reads off where the tone really was every two seconds. A
plane's overtones move together, so they are added up.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..physics import straight_flyby
from .together import FMIN, LOG_STEP, PACKED, STEP_S, _along, _peaks

BLOCK = 4  # rows of the map per point: 2 s
WIDE = 8  # half steps of pitch to either side of the guide, 0.375% each
FAR_TAU, FAR_S = 2.2, 100.0  # how long a tone is followed either side of the closest point
MOVE = 0.35  # cost of moving one half step sideways between two points, in noise units squared
CLEAR = 2.0  # noise units a point must stand out by
MIN_POINTS = 8
UNTRACED = 0.2  # confidence in a find whose tone can't be followed
STRAIGHT = 0.0025  # rms in ln pitch that reading a clear, straight pass leaves
NEIGHBOURS = 3.0  # points next to each other share their errors


@dataclass
class Line:
    t: np.ndarray  # s since the start of the recording
    y: np.ndarray  # ln of pitch over the pitch at rest
    sd: np.ndarray
    time_s: float  # the straight pass that fits best
    speed: float
    tau: float
    rms: float  # what that leaves over: the more, the less the plane flew straight
    cov: np.ndarray  # of (time, ln tau, ln speed), from the reading errors and the turning


def _straight(t, y, sd, time, v, tau):
    """Best straight pass through the points: time, ln v, ln tau and a free level. Returns them and the misfit."""
    p = np.array([time, np.log(v), np.log(tau)])
    low, high = np.array([time - 25, np.log(35), np.log(2)]), np.array([time + 25, np.log(230), np.log(90)])

    def misfit(p):
        r = y - np.log(straight_flyby(t, 1.0, np.exp(p[1]), np.exp(p[1] + p[2]), p[0]))
        w = 1 / sd**2
        return (r - (w * r).sum() / w.sum()) / sd

    mu, r = 1e-2, misfit(p)
    for _ in range(40):
        J = np.stack([(misfit(p + h) - r) / h.sum() for h in np.diag([0.05, 1e-3, 1e-3])], 1)
        A, g = J.T @ J + np.diag([0, 1 / 0.6**2, 1 / 1.5**2]) * 0.01, J.T @ r
        q = np.clip(p - np.linalg.solve(A + mu * np.diag(np.diag(A)), g), low, high)
        s = misfit(q)
        if s @ s < r @ r:
            done = np.abs(q - p).max() < 1e-4
            p, r, mu = q, s, mu / 4
            if done:
                break
        else:
            mu *= 5
            if mu > 1e6:
                break
    J = np.stack([(misfit(p + h) - r) / h.sum() for h in np.diag([0.05, 1e-3, 1e-3])], 1)
    cov = np.linalg.inv(J.T @ J + np.diag([1e-4, 1 / 0.6**2, 1 / 1.5**2]))
    return p[0], np.exp(p[1]), np.exp(p[2]), r, cov[np.ix_([0, 2, 1], [0, 2, 1])]


def follow(z, time, v, tau, f0=None, turns=3) -> Line | None:
    """The tone of a pass found at `time` with this speed and distance / speed. z: tone_map(), not packed."""
    for _ in range(turns):
        score = _along(z, time, v, tau)[0]
        near = (
            score
            if f0 is None
            else np.where(np.abs(np.arange(len(score)) - np.log(f0 / FMIN) / LOG_STEP) < 6, score, 0)
        )
        tones = _peaks(near if f0 is not None and near.max() > 3 else score)
        tones = tones[np.argsort(-score[tones])][:6]
        tones = tones[score[tones] > max(3.0, 0.3 * score[tones].max(initial=0))]
        if not len(tones):
            return None
        side = min(FAR_TAU * tau, FAR_S)
        a, b = max(int((time - side) / STEP_S), 0), min(int((time + side) / STEP_S), len(z))
        b -= (b - a) % BLOCK
        if b - a < MIN_POINTS * BLOCK:
            return None
        rows = np.arange(a, b)
        guide = np.log(straight_flyby((rows + 0.5) * STEP_S - time, 1.0, v, v * tau, 0.0)) / LOG_STEP
        off = np.arange(-WIDE, WIDE + 1) / 2
        gain = np.zeros((len(rows), len(off)))
        weight = score[tones] / np.linalg.norm(score[tones])
        for j, w in zip(tones, weight, strict=True):
            x = j + guide[:, None] + off
            low = np.floor(x).astype(int)
            part, ok = x - low, (low >= 0) & (low < z.shape[1] - 1)
            low = np.clip(low, 0, z.shape[1] - 2)
            gain += np.where(ok, z[rows[:, None], low] * (1 - part) + z[rows[:, None], low + 1] * part, 0) * w
        gain = gain.reshape(-1, BLOCK, len(off)).sum(1) / np.sqrt(BLOCK)
        # the smoothest strong path through it
        cost = MOVE * (np.arange(len(off))[:, None] - np.arange(len(off))[None]) ** 2
        total, back = gain[0].copy(), []
        for g in gain[1:]:
            q = total[None] - cost
            back.append(q.argmax(1))
            total = q.max(1) + g
        path = [int(total.argmax())]
        for k in back[::-1]:
            path.append(int(k[path[-1]]))
        path = np.array(path[::-1])
        k = np.arange(len(path))
        here = gain[k, path]
        inner = np.clip(path, 1, len(off) - 2)
        lo, mid, hi = gain[k, inner - 1], gain[k, inner], gain[k, inner + 1]
        bend = lo - 2 * mid + hi
        fine = np.where(
            (bend < -1e-6) & (path == inner), np.clip(0.5 * (lo - hi) / np.where(bend < -1e-6, bend, -1), -0.5, 0.5), 0
        )
        ok = (here > CLEAR) & (path > 0) & (path < len(off) - 1)
        if ok.sum() < MIN_POINTS:
            return None
        t = ((rows[::BLOCK] + BLOCK / 2) * STEP_S)[ok]
        y = (guide.reshape(-1, BLOCK).mean(1) + off[path] + fine / 2)[ok] * LOG_STEP
        sd = LOG_STEP * np.clip(1.6 / here[ok], 0.15, 0.8)
        time, v, tau, r, cov = _straight(t, y, sd, time, v, tau)
    rms = float(np.sqrt(np.mean((r * sd) ** 2)))
    turns = np.clip(rms / STRAIGHT, 1, 3)
    cov = NEIGHBOURS * cov + np.diag(np.square([2.0 * turns, 0.10 * turns, 0.04 * turns]))
    return Line(t, y, sd, float(time), float(v), float(tau), rms, cov)


def trace(passes, z):
    """The passes with their traced lines and what those say about time, distance and speed. z: packed tone map.

    Finds that turn out to be the same plane, such as one of its overtones, become one. Returns the passes that are
    left, in order of time, and which of the given ones they were.
    """
    z = np.asarray(z, np.float32) / PACKED
    clear, other = [], []
    for i, p in enumerate(passes):
        q = None if p.ln_v is None else follow(z, p.tca, np.exp(p.ln_v), np.exp(p.ln_tau))
        near = q is not None and abs(q.time_s - p.tca) <= max(12.0, 0.8 * np.exp(p.ln_tau))
        (clear if near else other).append((i, p, q))
    lines, out = [], []

    def known(q):
        return any(abs(k.time_s - q.time_s) < 0.35 * max(k.tau, q.tau) for k in lines)

    for i, p, q in sorted(clear, key=lambda x: -len(x[2].t)):
        if known(q):
            continue
        lines.append(q)
        found = dict(tca=q.time_s, ln_tau=float(np.log(q.tau)), ln_v=float(np.log(q.speed)), cov=q.cov)
        sd = np.sqrt(np.diag(q.cov))
        out.append((replace(p, tca_sd=float(sd[0]), ln_tau_sd=float(sd[1]), line=(q.t, q.y, q.sd), **found), i))
    for i, p, q in other:
        if q is None or not known(q):
            out.append((p if p.ln_v is None else replace(p, confidence=UNTRACED), i))
    out.sort(key=lambda x: x[0].tca)
    return [p for p, _ in out], [i for _, i in out]
