"""Check the search's best places against the sound itself.

The search sums up each heard plane in three numbers: when it was closest, how far away and how fast. Real planes
turn, climb and change speed, and all of that bends the pitch curve too. So for each place that came out well, this
works out the exact curve that every matched plane's recorded path would have made there, sound delay included, and
adds up how much sound lies along it. The place may move a little, and one clock error is shared by all planes. A
place whose curves collect nearly as much sound as the best free curve at that moment gains belief, others lose it.

Drawing the exact curve for each candidate and adding up the spectrogram under it follows the method described in the
YouTube video credited in the README. The code is our own.
"""

from __future__ import annotations

import numpy as np
from numba import njit
from scipy.optimize import minimize

from .audio.together import COVER, FLOOR, LOG_STEP, PACKED, REACH_S, REACH_TAU, STEP_S
from .places import distance
from .tracks import EARTH_R, STEP

C = 340.0
PLACES = 25  # places checked
APART = 600.0  # m, closer places with the same planes are one
ROOM, CLOCK = 1500.0, 6.0  # m and s that a place and its start may move
CRUISE = 100.0  # m/s, turns a distance into how long to follow the curve
FAINT = 30.0  # nothing is said about a plane whose best free curve collects less than this
# ln of how much more common a share of the best free curve is at the true place than at false ones. From the
# 14 tuning recordings and wrong days. It says more for clear planes than for faint ones.
SHARE, BELIEF = (0.0, 0.55, 0.8, 1.05, 1.4), (-1.5, -1.2, 0.2, 1.2, 1.6)
CLEAR, TRUST = (50.0, 2000.0), (0.6, 1.5)


@njit(cache=True, fastmath=True, nogil=True)
def collect(z, te, pos, start, east, north):
    """Sound along the curve this path makes for a listener moved by (east, north): sum of squared tone scores.

    z: [half seconds since the recording's start, ln pitch]. te, pos: the path, evenly in time.
    """
    n = len(te)
    far, ta = np.empty(n), np.empty(n)
    k = 0
    for i in range(n):
        far[i] = np.sqrt((pos[i, 0] - east) ** 2 + (pos[i, 1] - north) ** 2 + pos[i, 2] ** 2)
        ta[i] = te[i] + far[i] / C - start
        if far[i] < far[k]:
            k = i
    if k == 0 or k == n - 1:  # it never comes closest
        return 0.0
    side = min(REACH_TAU * max(far[k] / CRUISE, 3.0), REACH_S)
    a = max(int((max(ta[k] - side, ta[1])) / STEP_S), 0)
    b = min(int((min(ta[k] + side, ta[n - 2])) / STEP_S) + 1, len(z))
    if b - a < 8:
        return 0.0
    nf = z.shape[1]
    total, norm, whole = np.zeros(nf + 2), np.zeros(nf + 2), 0.0
    i = 1
    for r in range(a, b):
        x = (r + 0.5) * STEP_S
        while i < n - 2 and ta[i + 1] < x:
            i += 1
        w = min(max((x - ta[i]) / (ta[i + 1] - ta[i]), 0.0), 1.0)
        pitch0 = -np.log((ta[i + 1] - ta[i - 1]) / (te[i + 1] - te[i - 1]))
        j = min(i + 2, n - 1)
        pitch1 = -np.log((ta[j] - ta[i]) / (te[j] - te[i]))
        shift = ((1 - w) * pitch0 + w * pitch1) / LOG_STEP
        g = far[k] / ((1 - w) * far[i] + w * far[i + 1])
        whole += g * g
        low = int(np.floor(shift))
        part = shift - low
        for f in range(max(0, -low), min(nf, nf - 1 - low)):
            total[f + 1] += g * ((1 - part) * z[r, f + low] + part * z[r, f + low + 1])
            norm[f + 1] += g * g
    score, last, here = 0.0, 0.0, 0.0
    for f in range(1, nf + 2):  # peaks only, so that one broad tone counts once
        ahead = total[f] / (PACKED * np.sqrt(norm[f])) if norm[f] > COVER * whole else 0.0
        if here > ahead and here >= last and here * here > FLOOR:
            score += here * here - FLOOR
        last, here = here, ahead
    return score


def _path(nodes, track, lat, lon, ground, when):
    """The recorded path about a listener, every half second, as smooth as the reported velocities say."""
    i = np.flatnonzero(nodes.track == track)
    i = i[np.abs(nodes.t[i] - when) < 200]
    if len(i) < 4:
        return None
    runs = np.split(i, np.flatnonzero(np.diff(nodes.t[i]) > STEP + 0.1) + 1)
    i = min(runs, key=lambda r: np.abs(nodes.t[r] - when).min())
    if len(i) < 4:
        return None
    t = nodes.t[i]
    te = np.arange(t[0], t[-1], 0.5)
    k = np.clip(np.searchsorted(t, te, "right") - 1, 0, len(i) - 2)
    u = (te - t[k]) / STEP
    at = ((nodes.lon[i] - lon) * np.cos(lat) * EARTH_R, (nodes.lat[i] - lat) * EARTH_R, nodes.z[i] - ground)
    speed = (nodes.vx[i], nodes.vy[i], nodes.vz[i])
    pos = [
        (2 * u**3 - 3 * u**2 + 1) * p[k]
        + (u**3 - 2 * u**2 + u) * STEP * v[k]
        + (3 * u**2 - 2 * u**3) * p[k + 1]
        + (u**3 - u**2) * STEP * v[k + 1]
        for p, v in zip(at, speed, strict=True)
    ]
    return te, np.array(pos, float).T.copy()


def _free(z, tca, tau, v):
    """The most sound any straight pass near this one collects."""
    t = np.arange(-120, 120.1, 0.5)

    def loss(p):
        if not (35 < p[1] < 220 and 2 < p[2] < 75) or abs(p[0] - tca) > 8:
            return 0.0
        d = p[1] * p[2]
        path = np.c_[p[1] * t, np.full(len(t), d), np.zeros(len(t))]
        return -collect(z, t + p[0] - d / C, path, 0.0, 0.0, 0.0)

    first = [(tca + a, b, c) for a in (-4, 0, 4) for b in (60, 90, 125, 155) for c in tau * np.array([0.67, 1, 1.5])]
    best = min((np.clip(p, (0, 36, 2.1), (1e9, 219, 74)) for p in first), key=loss)
    step = best + np.array([[0, 0, 0], [1.5, 0, 0], [0, 0.12 * best[1], 0], [0, 0, 0.15 * best[2]]])
    return -min(minimize(loss, best, method="Nelder-Mead", options={"initial_simplex": step, "maxiter": 80}).fun, 0.0)


def _settle(z, paths, start, clock):
    """Move the listener and the clock to where the curves collect most sound: (east, north, seconds), each score."""

    def each(p):
        return np.array([collect(z, te, pos, start + p[2], p[0], p[1]) for te, pos in paths])

    def loss(p):
        return 0.0 if abs(p[2]) > clock or np.hypot(p[0], p[1]) > ROOM else -float(np.sqrt(each(p)).sum())

    c = min(2.0, clock / 2)
    tries = np.array([(0, 0, 0), (400, 0, c), (-400, 0, -c), (0, 400, -c), (0, -400, c)], float)
    best = min(tries, key=loss)
    step = best + np.array([[0, 0, 0], [250, 0, 0], [0, 250, 0], [0, 0, 0.75 * c]])
    p = minimize(loss, best, method="Nelder-Mead", options={"initial_simplex": step, "maxiter": 110}).x
    p = p if loss(p) < loss(best) else best
    return p, each(p)


def belief(sound, free):
    return float(np.interp(sound / free, SHARE, BELIEF) * np.interp(np.log(free), np.log(CLEAR), TRUST))


def check(found, passes, nodes, terrain, z, clock=CLOCK):
    """Re-weigh the best spots of a search by the sound, in place.

    z: packed tone map (together.py), from the moment the passes are timed from.
    clock: s that the start may move, no more than the time hint allows.
    """
    falls = [j for j, p in enumerate(passes) if p.ln_v is not None]
    picks, group = [], []
    for s in found.spots:
        same = next(
            (i for i, p in enumerate(picks) if p.tracks == s.tracks and distance(p.lat, p.lon, s.lat, s.lon) < APART),
            None,
        )
        if same is None and len(picks) < PLACES:
            same = len(picks)
            picks.append(s)
        group.append(same)
    if not picks or not falls:
        return found
    free = {j: _free(z, passes[j].tca, np.exp(passes[j].ln_tau), np.exp(passes[j].ln_v)) for j in falls}
    moved, says = [], []
    for s in picks:
        ground = float(terrain(np.degrees(s.lat), np.degrees(s.lon))[0])
        mine, paths = [], []
        for j in falls:
            path = None
            if s.tracks[j] >= 0:
                path = _path(nodes, s.tracks[j], s.lat, s.lon, ground, s.start + passes[j].tca)
            if path is not None:
                mine.append(j)
                paths.append(path)
        if not paths:
            moved.append((0.0, 0.0, 0.0))
            says.append(0.0)
            continue
        p, sound = _settle(z, paths, s.start, max(min(clock, CLOCK), 0.5))
        moved.append(p)
        says.append(sum(belief(a, free[j]) for a, j in zip(sound, mine, strict=True) if free[j] > FAINT))
    usual = float(np.median(says))
    for s, g in zip(found.spots, group, strict=True):
        s.mass *= np.exp(usual if g is None else says[g])
        if g is not None:
            east, north, late = moved[g]
            first = picks[g]
            if s is not first:  # its neighbours settle in the same place
                s.lat, s.lon, s.start = first.lat, first.lon, first.start
            else:
                s.lat += north / EARTH_R
                s.lon += east / (EARTH_R * np.cos(s.lat))
                s.start += late
    total = sum(s.mass for s in found.spots) + found.nothing
    for s in found.spots:
        s.mass /= total
    found.nothing /= total
    found.checked = found.score + float(np.log(total))
    found.spots.sort(key=lambda s: -s.mass)
    return found
