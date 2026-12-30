"""Compare the traced tone of each heard plane with the exact curve its recorded path makes at a place.

The first look at a place uses three numbers per plane. This one uses the whole traced line: the plane's reported
positions and velocities give the pitch a listener would hear at every moment, sound delay included, and the place
and one clock error are moved until the lines fit best. Small enough to do for every place the search considers.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from .terrain import elevation
from .tracks import EARTH_R, MAX_GAP
from .turns import in_turn

C = 340.0
MODEL_SD = np.array(
    [0.003, 0.007]
)  # propeller planes and jets, ln pitch: wind, position errors and what else the recorded path doesn't tell
BAD = np.array([0.008, 0.014])  # rms in ln pitch over which a line is left out
# How well lines fit at true places of the building recordings, for propeller planes and jets: middle and spread of
# ln(rms), and the share that fits like that at all. At false places a first line fits about as often, because the
# place can move to suit it. A second one must then fit without help, which few do: 0.4% below 0.004.
REAL = np.array([[np.log(0.0030), 0.38, 0.75], [np.log(0.0063), 0.45, 0.80]])
ROOM_M, ROOM_S = 1500.0, 6.0  # how far a place and its start may move, as one standard deviation


@njit(cache=True)
def _state(te, i, t, lat, lon, z, vx, vy, vz, track, lat0, lon0, h0, cl):
    """Position and velocity about the listener at time te, starting to look from node i. Returns the node too."""
    n = len(t)
    while i + 2 < n and track[i + 2] == track[i] and t[i + 1] <= te and t[i + 2] - t[i + 1] <= MAX_GAP:
        i += 1
    while i > 0 and track[i - 1] == track[i] and t[i] > te and t[i] - t[i - 1] <= MAX_GAP:
        i -= 1
    j = i + 1
    if j >= n or track[j] != track[i] or t[j] - t[i] > MAX_GAP:
        return i, False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    h = t[j] - t[i]
    u = (te - t[i]) / h
    ok = -0.6 < u < 1.6  # a little beyond the end of a track is fine
    a, b = 2 * u**3 - 3 * u**2 + 1, (u**3 - 2 * u**2 + u) * h
    c, d = 1 - a, (u**3 - u**2) * h
    da, db = (6 * u**2 - 6 * u) / h, 3 * u**2 - 4 * u + 1
    dd = 3 * u**2 - 2 * u
    x0, x1 = (lon[i] - lon0) * cl, (lon[j] - lon0) * cl
    y0, y1 = (lat[i] - lat0) * EARTH_R, (lat[j] - lat0) * EARTH_R
    z0, z1 = z[i] - h0, z[j] - h0
    return (
        i, ok,
        a * x0 + b * vx[i] + c * x1 + d * vx[j], a * y0 + b * vy[i] + c * y1 + d * vy[j],
        a * z0 + b * vz[i] + c * z1 + d * vz[j],
        da * (x0 - x1) + db * vx[i] + dd * vx[j], da * (y0 - y1) + db * vy[i] + dd * vy[j],
        da * (z0 - z1) + db * vz[i] + dd * vz[j],
    )  # fmt: skip


@njit(cache=True)
def heard(times, node, nd, vel, track, lat0, lon0, h0, out):
    """ln(pitch heard / pitch at rest) at each arrival time, nan where the path isn't known."""
    t, lat, lon, z = nd
    vx, vy, vz = vel
    cl = np.cos(lat0) * EARTH_R
    i, delay = node, -1.0
    for k in range(len(times)):
        if delay < 0:
            _, _, x, y, h, _, _, _ = _state(times[k], i, t, lat, lon, z, vx, vy, vz, track, lat0, lon0, h0, cl)
            delay = np.sqrt(x * x + y * y + h * h) / C
        ok, rate = False, 0.0
        for _ in range(12):
            i, ok, x, y, h, u, v, w = _state(times[k] - delay, i, t, lat, lon, z, vx, vy, vz, track, lat0, lon0, h0, cl)
            r = np.sqrt(x * x + y * y + h * h) + 1e-3
            rate = min(max((x * u + y * v + h * w) / r / C, -0.8), 0.8)
            off = r / C - delay
            delay += off / (1 + rate)
            if abs(off) < 0.003:
                break
        out[k] = -np.log(1 + rate) if ok else np.nan


@njit(cache=True)
def _misfit(p, lat, lon, start, who, lines, n, nd, vel, track, zargs, r, used):
    """Weighted leftovers of every line at this place and clock, each line at its own best level."""
    cl = np.cos(lat) * EARTH_R
    la, lo = lat + p[1] / EARTH_R, lon + p[0] / cl
    h0 = elevation(np.degrees(la), np.degrees(lo), *zargs)
    for j in range(len(who)):
        r[j] = 0.0
        used[j] = 0
        if who[j] < 0 or n[j] == 0:
            continue
        m = n[j]
        x = r[j, :m]
        heard(lines[j, 0, :m] + start + p[2], who[j], nd, vel, track, la, lo, h0, x)
        total, whole = 0.0, 0.0
        for k in range(m):
            if np.isfinite(x[k]):
                w = lines[j, 2, k]
                total += w * (lines[j, 1, k] - x[k])
                whole += w
                used[j] += 1
        for k in range(m):
            x[k] = np.sqrt(lines[j, 2, k]) * (lines[j, 1, k] - x[k] - total / whole) if np.isfinite(x[k]) else 0.0


@njit(cache=True)
def settle(lat, lon, start, who, lines, n, nd, vel, track, zargs, clock, steps=6):
    """Move one place to where the lines fit best: (east, north, late), then per line the misfit rms and points used."""
    m, K = len(who), lines.shape[2]
    p, r, s = np.zeros(3), np.empty((m, K)), np.empty((m, K))
    used, u2 = np.zeros(m, np.int64), np.zeros(m, np.int64)
    J = np.empty((3, m, K))
    prior = np.array([1 / ROOM_M**2, 1 / ROOM_M**2, 1 / clock**2])
    h = np.array([40.0, 40.0, 0.4])
    _misfit(p, lat, lon, start, who, lines, n, nd, vel, track, zargs, r, used)
    cost, mu = (r * r).sum() + (prior * p * p).sum(), 1e-3
    A = np.zeros((3, 3))
    for _ in range(steps):
        for a in range(3):
            q = p.copy()
            q[a] += h[a]
            _misfit(q, lat, lon, start, who, lines, n, nd, vel, track, zargs, s, u2)
            J[a] = (s - r) / h[a]
        g = np.zeros(3)
        for a in range(3):
            g[a] = (J[a] * r).sum() + prior[a] * p[a]
            for b in range(3):
                A[a, b] = (J[a] * J[b]).sum()
            A[a, a] += prior[a]
        better = False
        for _ in range(4):
            q = p - np.linalg.solve(A + mu * np.diag(np.diag(A)), g)
            _misfit(q, lat, lon, start, who, lines, n, nd, vel, track, zargs, s, u2)
            c = (s * s).sum() + (prior * q * q).sum()
            if c < cost and np.all(u2 * 10 >= used * 9):
                better = True
                break
            mu = max(mu, 1e-3) * 10
        if not better:
            break
        gain, move = cost - c, np.hypot(q[0] - p[0], q[1] - p[1])
        p, cost, mu = q, c, mu / 5
        r[:], used[:] = s, u2
        if gain < 0.05 and move < 20:
            break
    return p, r, used, A


@in_turn
@njit(cache=True, parallel=True)
def settle_all(rows, who, lines, n, nd, vel, track, zargs, clock, bad):
    """settle() for every row (lat, lon, start). Out: lat, lon, start, 6 of the covariance, then rms and share used."""
    m = who.shape[1]
    out = np.full((len(rows), 9 + 2 * m), np.nan)
    for q in prange(len(rows)):
        lat, lon, start = rows[q]
        mine = who[q].copy()
        for _ in range(m):
            p, r, used, A = settle(lat, lon, start, mine, lines, n, nd, vel, track, zargs, clock)
            # A line that can't be made to fit was traced or matched wrongly: go on without it.
            worst, at, count = 1.0, -1, 0
            for j in range(m):
                if used[j]:
                    count += 1
                    rms = np.sqrt((r[j] ** 2).sum() / lines[j, 2, : n[j]].sum())
                    if rms / bad[j] > worst:
                        worst, at = rms / bad[j], j
            if at < 0 or count < 2:
                break
            mine[at] = -1
            out[q, 9 + at] = worst * bad[at]
            out[q, 9 + m + at] = -1.0
        out[q, 0] = lat + p[1] / EARTH_R
        out[q, 1] = lon + p[0] / (np.cos(lat) * EARTH_R)
        out[q, 2] = start + p[2]
        c = np.linalg.inv(A)
        out[q, 3:9] = np.array([c[0, 0], c[0, 1], c[1, 1], c[0, 2], c[1, 2], c[2, 2]])
        for j in range(m):
            if used[j]:
                whole = lines[j, 2, : n[j]].sum()
                out[q, 9 + j] = np.sqrt((r[j] ** 2).sum() / whole)
                out[q, 9 + m + j] = used[j] / n[j]
    return out


def pack(lines, jet, points=40):
    """Lines (t, y, sd) or None as one array [line, (time, ln pitch, weight), point] and the points in each."""
    out, n = np.zeros((len(lines), 3, points)), np.zeros(len(lines), np.int64)
    for j, x in enumerate(lines):
        if x is None:
            continue
        t, y, sd = x
        w = 1 / (sd**2 + MODEL_SD[int(jet[j])] ** 2)
        if len(t) > points:  # neighbours joined
            k = np.arange(len(t)) * points // len(t)
            whole = np.bincount(k, w)
            t, y, w = np.bincount(k, w * t) / whole, np.bincount(k, w * y) / whole, whole
        n[j] = len(t)
        out[j, :, : n[j]] = t, y, w
    return out, n


def weigh(rows, lines, n, jet, nodes, zargs, half):
    """Rows of everywhere.refine() moved to where the traced lines fit best, and scored by how well they do."""
    m = len(n)
    who = np.where(np.isfinite(rows[:, :1]), rows[:, 11:], -1).astype(np.int64)
    good = np.flatnonzero(((who >= 0) & (n > 0)).any(1))
    if not len(good):
        return rows
    nd = (nodes.t, nodes.lat, nodes.lon, nodes.z)
    vel = tuple(np.asarray(v, np.float64) for v in (nodes.vx, nodes.vy, nodes.vz))
    o = settle_all(
        rows[good, 2:5],
        who[good],
        lines,
        n,
        nd,
        vel,
        nodes.track,
        zargs,
        max(min(half, ROOM_S), 0.5),
        BAD[jet.astype(int)],
    )
    says = belief(o[:, 9 : 9 + m], o[:, 9 + m :], jet)
    out = rows.copy()
    c, d = rows[good, 5:11], o[:, 3:9]
    out[good, 0] += says + 0.5 * (_volume(c) - _volume(d))
    out[good, 2:5], out[good, 5:11] = o[:, :3], d
    return out


def belief(rms, used, jet):
    """ln evidence of lines that fit this well, for each row of (rows, lines). used: see settle_all()."""
    fits = (used > 0.6) & np.isfinite(rms)
    lost = np.isfinite(used) & (used != 0) & ~fits
    at, wide, share = REAL[jet.astype(int)].T
    x = np.maximum(np.log(np.clip(np.where(fits, rms, 1.0), 1e-4, 1.0)), at - 0.07)
    real = share * np.exp(-0.5 * ((x - at) / wide) ** 2) / wide / np.sqrt(2 * np.pi) + (1 - share) / 1.6
    alone = np.log(real / 0.32)
    more = np.log(real / np.minimum(3.2 * 0.0044 * (np.exp(x) / 0.004) ** 3.2, 0.35))
    first = np.argmin(np.where(fits, x - at, np.inf), 1)
    says = np.where(np.arange(rms.shape[1]) == first[:, None], alone, more)
    return np.where(fits, says, np.where(lost, np.log((1 - share) / 0.95), 0.0)).sum(1)


def _volume(c):
    """ln of the determinant of covariances given as their six numbers."""
    a, b, d, e, f, g = c.T
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.log(a * (d * g - f * f) - b * (b * g - f * e) + e * (b * f - d * e))
