"""Ask every place what it would have heard, and compare that with what was heard.

The other search starts from the recording and builds places out of pairs of matching planes. This one starts
from the sky. Each plane that passes a grid cell gives one entry there: when its closest point is heard, how far
away it was, how fast it flew and the chance that a recorder would have picked it up. For one cell and one start
time the whole recording is then judged at once:

    ln score = sum over heard passes of ln(chance of hearing this plane * fit / rate of unexplained passes)
             + sum over planes that should have been heard but weren't of ln(1 - chance of hearing them)

So any number of passes can be used, each may be missing from the flight data, and silence counts, but only as
much as the planes in it could have been heard. Cells cost one entry per plane that passes them, which keeps the
whole country within reach of a laptop.

Luck is measured by asking the same question again with the same passes moved to shuffled times.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numba import njit, prange

from .places import distance
from .terrain import elevation
from .tracks import EARTH_R, MAX_GAP

C = 340.0
KINDS = {"P": 0, "J": 1, "H": 2, "U": 3}
REACH = np.array([6000.0, 9000.0, 5000.0, 6000.0])  # m, slant distance beyond which a pass is ignored, by class
# Chance of finding a pass in the sound: PMAX / (1 + (distance / (gain * MID)) ** 2), by class.
PMAX = np.array([0.9, 0.9, 0.8, 0.8])
MID = np.array([2500.0, 4000.0, 2000.0, 2500.0])
# How well this recording hears compared with that is unknown, and one that misses a plane misses the next too. So
# the score is averaged over these gains. A place then can't be ruled out by silence alone, only made less likely.
GAINS = np.array([0.15, 0.4, 0.8, 1.3])
# ln weight for a pass that sounds like (row: propeller, jet, unsure) being a plane of class (column). "Jet" means
# found by the ripple of its roar, which a loud propeller plane has too.
MATCH = np.log(np.array([[1.0, 0.02, 0.3, 0.5], [0.4, 1.0, 0.3, 0.5], [1.0, 1.0, 1.0, 1.0]]))
SOUNDS = {"propeller": 0, "jet": 1}
QUIET = 1.0  # weight of silence; 1 trusts the hearing model completely
CONFIDENCE = 0.4  # chance that a heard pass is in the flight data, when the detector doesn't say
LN_TAU = (2.9, 0.8)  # ln(distance / speed) of passes in general: mean and sd
LN_V_SPAN = 1.6
LOW = 0.5  # planes lower in the sky than this (height over distance) are often missed: their silence isn't counted
ONE_PASS = 40.0  # s, closest points of one plane nearer in time than this are one pass
BIN = 5.0  # s, step of the hearing distance over time
TIME_SD = 1.0  # s, wind and timing errors on each closest approach
MAX_LUCK, MIN_PLANES, MAX_RADIUS = 0.01, 3, 10e3  # what a match needs before a place is named
FINE_GRID, ZOOM, ZOOM_PLACES = 400.0, 8e3, 3  # m, m around each, places looked at again after a coarse search
FLOOR_SD = 100.0  # m, error of any spot that the model doesn't know about
TAU_SD = 0.15  # and on ln(distance / speed)


@dataclass
class Pass:
    """One heard flyover. tau = closest distance / speed, in seconds. v is None when the sound doesn't give it."""

    tca: float
    tca_sd: float
    ln_tau: float
    ln_tau_sd: float
    sounds: str = ""
    ln_v: float | None = None
    cov: np.ndarray | None = None  # of (tca, ln tau, ln v), when v is known
    confidence: float | None = None  # the detector's own, 0 to 1


@dataclass
class Spot:
    lat: float  # radians
    lon: float
    start: float
    ln_score: float  # evidence of the match, before the hints
    mass: float  # share of the probability
    cov: np.ndarray  # of (east, north, start)
    tracks: list  # plane matched to each pass, -1 for none
    quiet: float  # ln penalty for planes that should have been heard


@dataclass
class Found:
    spots: list
    score: float  # ln of the average score over the hints: how much better than "nothing matches anywhere"
    shuffled: list = field(default_factory=list)
    nothing: float = 1.0  # probability left on "no place explains this"


def arrays(passes, length):
    """Observations, information matrices and ln normalisers (relative to an unexplained pass) of the passes."""
    n = len(passes)
    obs, info, ln = np.zeros((n, 3)), np.zeros((n, 3, 3)), np.zeros(n)
    sound = np.array([SOUNDS.get(p.sounds, 2) for p in passes])
    rate = np.log(n / length)
    for i, p in enumerate(passes):
        obs[i, 0], obs[i, 1] = p.tca, p.ln_tau
        sure = np.clip(CONFIDENCE if p.confidence is None else p.confidence, 0.05, 0.9)
        other = (
            rate
            - np.log(sure / (1 - sure))
            - 0.5 * ((p.ln_tau - LN_TAU[0]) / LN_TAU[1]) ** 2
            - np.log(LN_TAU[1] * np.sqrt(2 * np.pi))
        )
        if p.ln_v is None:
            c = np.diag([p.tca_sd**2 + TIME_SD**2, p.ln_tau_sd**2 + TAU_SD**2])
            info[i, :2, :2] = np.linalg.inv(c)
            ln[i] = -np.log(2 * np.pi) - 0.5 * np.linalg.slogdet(c)[1] - other
        else:
            c = p.cov + np.diag([TIME_SD**2, TAU_SD**2, 0.03**2])
            obs[i, 2] = p.ln_v
            info[i] = np.linalg.inv(c)
            ln[i] = -1.5 * np.log(2 * np.pi) - 0.5 * np.linalg.slogdet(c)[1] - other + np.log(LN_V_SPAN)
    return obs, info, ln, sound


@njit(cache=True)
def _legs(t, lat, lon, z, track, cls, reach, floor):
    """Start node of every usable stretch between two neighbouring nodes low enough to hear."""
    keep = np.zeros(len(t), np.bool_)
    for i in range(len(t) - 1):
        if track[i] == track[i + 1] and 0 < t[i + 1] - t[i] <= MAX_GAP:
            keep[i] = z[i] - floor[i] < reach[cls[i]]
    return np.flatnonzero(keep)


@njit(cache=True)
def _direction(i, nd, track):
    """Unit heading at a node, averaged over the stretches on both sides, so neighbouring strips share an edge."""
    t, lat, lon = nd[0], nd[1], nd[2]
    a = i - 1 if i > 0 and track[i - 1] == track[i] and t[i] - t[i - 1] <= MAX_GAP else i
    b = i + 1 if i + 1 < len(t) and track[i + 1] == track[i] and t[i + 1] - t[i] <= MAX_GAP else i
    x, y = (lon[b] - lon[a]) * np.cos(lat[i]), lat[b] - lat[a]
    r = np.hypot(x, y)
    return (x / r, y / r) if r > 0 else (1.0, 0.0)


@njit(cache=True)
def closest(i, lat0, lon0, h0, nd, track, walk):
    """Closest approach to a listener near node i: (node, arrival time, distance, speed), node -1 if none."""
    t, lat, lon, z = nd[0], nd[1], nd[2], nd[3]
    cl = np.cos(lat0) * EARTH_R
    for _ in range(walk):
        j = i + 1
        if j >= len(t) or track[j] != track[i] or t[j] - t[i] > MAX_GAP:
            return -1, 0.0, 0.0, 0.0
        x0, y0, z0 = (lon[i] - lon0) * cl, (lat[i] - lat0) * EARTH_R, z[i] - h0
        x1, y1, z1 = (lon[j] - lon0) * cl, (lat[j] - lat0) * EARTH_R, z[j] - h0
        dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
        l2 = dx * dx + dy * dy + dz * dz
        if l2 <= 100 * (t[j] - t[i]) ** 2:
            return -1, 0.0, 0.0, 0.0
        w = -(x0 * dx + y0 * dy + z0 * dz) / l2
        if w < -0.02 and i > 0 and track[i - 1] == track[i] and t[i] - t[i - 1] <= MAX_GAP:
            i -= 1
            continue
        if w > 1.02:
            i += 1
            continue
        w = min(max(w, 0.0), 1.0)
        r = np.sqrt((x0 + w * dx) ** 2 + (y0 + w * dy) ** 2 + (z0 + w * dz) ** 2)
        return i, t[i] + w * (t[j] - t[i]) + r / C, r, np.sqrt(l2) / (t[j] - t[i])
    return -1, 0.0, 0.0, 0.0


@njit(cache=True)
def _strip(i, nd, track, la0, lo0, dla, dlo, ny, nx, reach, count, out, zargs, ground):
    """Entries of one stretch: every cell of this tile whose closest approach falls on it."""
    t, lat, lon, z = nd[0], nd[1], nd[2], nd[3]
    j = i + 1
    k = np.cos(la0 + 0.5 * ny * dla)
    ux0, uy0 = _direction(i, nd, track)
    ux1, uy1 = _direction(j, nd, track)
    y0, y1 = lat[i] * EARTH_R, lat[j] * EARTH_R
    x0, x1 = lon[i] * k * EARTH_R, lon[j] * k * EARTH_R
    gy, gx = dla * EARTH_R, dlo * k * EARTH_R
    oy, ox = (la0 + 0.5 * dla) * EARTH_R, (lo0 + 0.5 * dlo) * k * EARTH_R
    dx, dy, dz = x1 - x0, y1 - y0, z[j] - z[i]
    dt = t[j] - t[i]
    speed = np.sqrt(dx * dx + dy * dy + dz * dz) / dt
    n = 0
    if speed < 10:  # hovering or a stuck position: no closest point to speak of
        return 0
    r0 = max(int(np.ceil((min(y0, y1) - reach - oy) / gy)), 0)
    r1 = min(int(np.floor((max(y0, y1) + reach - oy) / gy)), ny - 1)
    for r in range(r0, r1 + 1):
        y = oy + r * gy
        lo, hi = min(x0, x1) - reach, max(x0, x1) + reach
        # ahead of the first edge: (x - x0) ux0 + (y - y0) uy0 >= 0; behind the second: the same < 0
        for ux, b, sign in ((ux0, ux0 * x0 - uy0 * (y - y0), 1.0), (ux1, ux1 * x1 - uy1 * (y - y1), -1.0)):
            s, v = sign * ux, sign * b
            if abs(s) < 1e-6:
                if v > 0:
                    hi = lo - 1
            elif s > 0:
                lo = max(lo, v / s)
            else:
                hi = min(hi, v / s)
        c0, c1 = max(int(np.ceil((lo - ox) / gx)), 0), min(int(np.floor((hi - ox) / gx)), nx - 1)
        for c in range(c0, c1 + 1):
            x = ox + c * gx
            f0 = (x - x0) * ux0 + (y - y0) * uy0
            f1 = (x - x1) * ux1 + (y - y1) * uy1
            w = f0 / (f0 - f1) if f0 > f1 else 0.5
            h = z[i] + w * dz - ground[r, c]
            d = np.sqrt((x0 + w * dx - x) ** 2 + (y0 + w * dy - y) ** 2 + h * h)
            if d > reach or h < 0:
                continue
            if not count:
                out[n, 0], out[n, 1] = r * nx + c, t[i] + w * dt + d / C
                out[n, 2], out[n, 3], out[n, 4] = d, speed, i
            n += 1
    return n


@njit(cache=True)
def p_hear(d, k, gain, pmax, mid):
    return pmax[k] / (1 + (d / (gain * mid[k])) ** 2)


@njit(cache=True)
def _fit(e, j, start, obs, info, ln, sound, match, k, soft):
    """ln evidence that pass j is this entry (arrival, distance, speed), without the chance of hearing it."""
    a, b = e[0] - start - obs[j, 0], np.log(e[1] / e[2]) - obs[j, 1]
    v = np.log(e[2]) - obs[j, 2]
    w = info[j]
    q = w[0, 0] * a * a + w[1, 1] * b * b + 2 * w[0, 1] * a * b
    if w[2, 2] > 0:
        q += w[2, 2] * v * v + 2 * v * (w[0, 2] * a + w[1, 2] * b)
    return ln[j] + match[sound[j], k] - 0.5 * q / soft


@njit(cache=True)
def _cell(E, cls, obs, info, ln, sound, match, hear, t0, t1, length, gain, grid_m, quiet, best_s):
    """Best start time of one cell. E: entries (arrival, distance, speed) sorted by arrival."""
    n, m = len(E), len(obs)
    pmax, mid = hear
    # running total of the cost of silence
    miss = np.empty(n + 1)
    miss[0] = 0.0
    lp = np.empty(n)
    for i in range(n):
        p = p_hear(E[i, 1], cls[i], gain, pmax, mid)
        lp[i] = np.log(p) - quiet * np.log(1 - p)
        miss[i + 1] = miss[i] + quiet * np.log(1 - p)
    # every start time at which some pass would line up with some plane
    cap = 256
    S, G, J = np.empty(cap), np.empty(cap), np.empty(cap, np.int64)
    q = 0
    lo = 0
    for j in range(m):
        for i in range(n):
            s = E[i, 0] - obs[j, 0]
            if s < t0 or s > t1:
                continue
            soft = 1 + (0.35 * grid_m / E[i, 1]) ** 2 * info[j, 1, 1]
            g = _fit(E[i], j, s, obs, info, ln, sound, match, cls[i], soft) + lp[i]
            if g < 0.3:
                continue
            if q == cap:
                cap *= 2
                S, G, J = np.append(S, np.empty(q)), np.append(G, np.empty(q)), np.append(J, np.empty(q, np.int64))
            S[q], G[q], J[q] = s, g, j
            q += 1
    if q == 0:
        return -np.inf
    o = np.argsort(S[:q])
    top = -np.inf
    tol = 2.0 + 0.35 * grid_m * (1 / 90.0 + 1 / C)
    each = np.zeros(m)
    lo = 0
    for a in range(q):
        s = S[o[a]]
        while S[o[lo]] < s - 3 * tol:
            lo += 1
        each[:] = 0
        b = lo
        while b < q and S[o[b]] <= s + 3 * tol:
            r = o[b]
            g = G[r] - 0.5 * ((S[r] - s) / tol) ** 2
            if g > each[J[r]]:
                each[J[r]] = g
            b += 1
        tot = each.sum()
        if tot <= top:
            continue
        i0, i1 = np.searchsorted(E[:, 0], s + 5), np.searchsorted(E[:, 0], s + length - 5)
        tot += miss[max(i1, i0)] - miss[i0]
        if tot > top:
            top = tot
            best_s[0] = s
    return top


@njit(cache=True, parallel=True)
def sweep(tiles, first, legs, dla, dlo, ny, nx, nd, track, cls, sets, info, ln, sound, match, hear, prior,
          t0, t1, length, gain, grid_m, quiet, keep, zargs, reach):  # fmt: skip
    """Best score and start time per cell, for each set of pass times. Keeps the `keep` best cells per tile and set."""
    n_sets = len(sets)
    out = np.full((len(tiles), n_sets, keep, 4), -np.inf)
    for q in prange(len(tiles)):
        la0, lo0 = tiles[q]
        ground = np.empty((ny, nx))
        for r in range(ny):
            for c in range(nx):
                ground[r, c] = elevation(np.degrees(la0 + (r + 0.5) * dla), np.degrees(lo0 + (c + 0.5) * dlo), *zargs)
        none = np.empty((0, 5))
        L = legs[first[q] : first[q + 1]]
        total = 0
        for i in L:
            total += _strip(i, nd, track, la0, lo0, dla, dlo, ny, nx, reach[cls[i]], True, none, zargs, ground)
        if total == 0:
            continue
        E = np.empty((total, 5))
        a = 0
        for i in L:
            a += _strip(i, nd, track, la0, lo0, dla, dlo, ny, nx, reach[cls[i]], False, E[a:], zargs, ground)
        E = E[np.argsort(E[:, 0] * 1e7 + (E[:, 1] - t0 + 1e5))]
        best_s = np.zeros(1)
        a = 0
        while a < total:
            b = a
            while b < total and E[b, 0] == E[a, 0]:
                b += 1
            cell = int(E[a, 0])
            p = prior[q, cell]
            if p > -1e300:
                k = np.empty(b - a, np.int64)
                F = np.empty((b - a, 3))
                who = np.empty(b - a, np.int64)
                n = 0
                for i in range(a, b):  # one pass, even if a weaving or circling plane comes closest several times
                    w = track[int(E[i, 4])]
                    same = -1
                    for h in range(n - 1, -1, -1):
                        if E[i, 1] - F[h, 0] > ONE_PASS:
                            break
                        if who[h] == w:
                            same = h
                            break
                    if same < 0:
                        F[n], k[n], who[n] = E[i, 1:4], cls[int(E[i, 4])], w
                        n += 1
                    elif E[i, 2] < F[same, 1]:
                        F[same, 1:3] = E[i, 2:4]  # keeps the earlier arrival, so entries stay in order
                for u in range(n_sets):
                    s = _cell(
                        F[:n], k[:n], sets[u], info, ln, sound, match, hear, t0, t1, length, gain, grid_m, quiet,
                        best_s,
                    )  # fmt: skip
                    s += p
                    if s > out[q, u, keep - 1, 0]:
                        w = keep - 1
                        while w > 0 and out[q, u, w - 1, 0] < s:
                            out[q, u, w] = out[q, u, w - 1]
                            w -= 1
                        out[q, u, w, 0], out[q, u, w, 1] = s, best_s[0]
                        out[q, u, w, 2] = la0 + (cell // nx + 0.5) * dla
                        out[q, u, w, 3] = lo0 + (cell % nx + 0.5) * dlo
            a = b
    return out


@njit(cache=True)
def _around(lat, lon, start, length, L, nd, track, cls, reach, zargs):
    """All passes a listener here would get during the recording: arrival, distance, speed, node, height."""
    h0 = elevation(np.degrees(lat), np.degrees(lon), *zargs)
    out = np.empty((64, 5))
    n = 0
    cl = np.cos(lat) * EARTH_R
    for i in L:
        far = reach[cls[i]]
        if abs(nd[1][i] - lat) * EARTH_R > far or abs(nd[2][i] - lon) * cl > far:
            continue
        if nd[0][i] < start - 60 or nd[0][i] > start + length + 30:
            continue
        c, ta, d, v = closest(i, lat, lon, h0, nd, track, 1)
        if c < 0 or d > far or ta < start - 15 or ta > start + length + 15:
            continue
        same = -1
        for q in range(n - 1, -1, -1):  # one pass, even if a weaving or circling plane comes closest several times
            if track[int(out[q, 3])] != track[i]:
                break
            if abs(out[q, 0] - ta) < ONE_PASS:
                same = q
                break
        if same >= 0:
            if d < out[same, 1]:
                out[same, 0], out[same, 1], out[same, 2], out[same, 3], out[same, 4] = ta, d, v, i, nd[3][i] - h0
            continue
        if n == len(out):
            out = np.concatenate((out, np.empty((n, 5))))
        out[n, 0], out[n, 1], out[n, 2], out[n, 3], out[n, 4] = ta, d, v, i, nd[3][i] - h0
        n += 1
    return out[:n]


@njit(cache=True)
def judge(
    lat, lon, start, L, nd, track, cls, obs, info, ln, sound, match, hear, length, half, gains, quiet, reach, zargs
):
    """Full score at one place and start time: ln score, ln cost of silence, node matched to each pass (-1: none)."""
    A = _around(lat, lon, start, length, L, nd, track, cls, reach, zargs)
    pmax, mid = hear
    m, n = len(obs), len(A)
    F = np.empty((m, n))
    r = np.empty(n)
    inside = np.empty(n, np.bool_)
    for i in range(n):
        k = cls[int(A[i, 3])]
        r[i] = half[k, min(max(int((A[i, 0] - start) / BIN), 0), half.shape[1] - 1)]
        inside[i] = start + 5 < A[i, 0] < start + length - 5
        for j in range(m):
            F[j, i] = _fit(A[i], j, start, obs, info, ln, sound, match, k, 1.0)
    totals, silences = np.empty(len(gains)), np.empty(len(gains))
    best = np.full(m, -1)
    for g in range(len(gains)):
        who = np.full(m, -1)
        used = np.zeros(n, np.bool_)
        lp, cost = np.empty(n), np.zeros(n)
        for i in range(n):
            p = pmax[cls[int(A[i, 3])]] / (1 + (A[i, 1] / (gains[g] * r[i])) ** 2)
            lp[i] = np.log(p)
            if inside[i] and A[i, 4] > LOW * A[i, 1]:
                cost[i] = quiet * np.log(1 - p)
        silences[g] = cost.sum()
        totals[g] = silences[g]
        while True:  # give each plane to one pass, strongest match first
            b, bj, bi = 0.0, -1, -1
            for j in range(m):
                if who[j] >= 0:
                    continue
                for i in range(n):
                    v = F[j, i] + lp[i] - cost[i]
                    if not used[i] and v > b:
                        b, bj, bi = v, j, i
            if bj < 0:
                break
            totals[g] += b
            who[bj] = int(A[bi, 3])
            used[bi] = True
        if totals[g] == totals[: g + 1].max():
            best[:] = who
            silent = silences[g]
    top = totals.max()
    return top + np.log(np.exp(totals - top).mean()), silent, best


@njit(cache=True)
def _solve_place(lat, lon, start, who, nd, track, obs, info, zargs, room):
    """Move the place and start time to where the matched planes fit best. Returns them and their covariance."""
    m = len(obs)
    p = np.array([0.0, 0.0, 0.0])
    H = np.zeros((3, 3))
    cl = np.cos(lat) * EARTH_R
    step = np.array([60.0, 60.0, 1.0])
    for _ in range(6):
        H[:] = 0
        for a in range(2):
            H[a, a] = 1 / room**2
        H[2, 2] = 1e-6
        g = -H @ p
        used = 0
        for j in range(m):
            if who[j] < 0:
                continue
            f = np.empty((3, 3))
            r = np.empty(3)
            ok = True
            for a in range(-1, 3):
                q = p.copy()
                if a >= 0:
                    q[a] += step[a]
                la, lo = lat + q[1] / EARTH_R, lon + q[0] / cl
                h0 = elevation(np.degrees(la), np.degrees(lo), *zargs)
                i, ta, d, v = closest(who[j], la, lo, h0, nd, track, 40)
                if i < 0:
                    ok = False
                    break
                y = np.array([ta - start - q[2], np.log(d / v), np.log(v)])
                if a < 0:
                    r[:] = obs[j] - y
                    base = y
                else:
                    f[:, a] = (y - base) / step[a]
            if not ok:
                continue
            used += 1
            H += f.T @ info[j] @ f
            g += f.T @ info[j] @ r
        if used == 0:
            return lat, lon, start, np.full((3, 3), np.nan)
        dp = np.linalg.solve(H, g)
        big = max(np.hypot(dp[0], dp[1]) / 600.0, abs(dp[2]) / 8.0, 1.0)
        p += dp / big
        if big == 1.0 and np.hypot(dp[0], dp[1]) < 10:
            break
    return lat + p[1] / EARTH_R, lon + p[0] / cl, start + p[2], np.linalg.inv(H)


@njit(cache=True, parallel=True)
def refine(rows, near, legs, nd, track, cls, obs, info, ln, sound, match, hear, length, half, gains, quiet, reach, zargs, grid_m):  # fmt: skip # noqa: E501
    """Polish starting points (start, lat, lon). Rows out: ln score, silence, lat, lon, start, cov (6), then nodes."""
    m = len(obs)
    out = np.full((len(rows), 11 + m), -np.inf)
    for q in prange(len(rows)):
        s, lat, lon = rows[q]
        L = legs[near[q, 0] : near[q, 1]]
        args = (L, nd, track, cls, obs, info, ln, sound, match, hear, length, half, gains, quiet, reach, zargs)
        best = -np.inf
        for _ in range(3):
            total, silent, who = judge(lat, lon, s, *args)
            if who.max() < 0:
                break
            # one plane alone leaves the place free along its track: hold each start to its own cell
            room = 3000.0 if (who >= 0).sum() > 1 else 0.4 * grid_m
            la, lo, st, cov = _solve_place(lat, lon, s, who, nd, track, obs, info, zargs, room)
            if np.isnan(cov[0, 0]):  # no matched plane has a closest point near here after all
                break
            t2, q2, w2 = judge(la, lo, st, *args)
            if t2 < total:
                la, lo, st, t2, q2, w2 = lat, lon, s, total, silent, who
            if t2 <= best + 0.05:
                break
            best = t2
            out[q, 0], out[q, 1], out[q, 2], out[q, 3], out[q, 4] = t2, q2, la, lo, st
            out[q, 5:11] = np.array([cov[0, 0], cov[0, 1], cov[1, 1], cov[0, 2], cov[1, 2], cov[2, 2]])
            out[q, 11:] = w2
            lat, lon, s = la, lo, st
    return out


@njit(cache=True)
def _assign(tiles, size, legs, nd, cls, reach, margin_lat):
    """For each tile, the stretches that can reach into it, as (first, legs)."""
    n = len(tiles)
    row = np.floor((nd[1][legs] - margin_lat) / size).astype(np.int64)
    lookup = {}
    for q in range(n):
        lookup[(int(round((tiles[q, 0] - margin_lat) / size)), int(round((tiles[q, 1] + 4.0) / size)))] = q
    count = np.zeros(n + 1, np.int64)
    for turn in range(2):
        if turn:
            first = np.cumsum(count)
            fill = first[:-1].copy()
            out = np.empty(first[-1], np.int64)
        for u in range(len(legs)):
            i = legs[u]
            far = (reach[cls[i]] + 300.0) / EARTH_R
            wide = far / np.cos(nd[1][i])
            for a in range(int(np.floor((nd[1][i] - far - margin_lat) / size)), row[u] + 3):
                if a * size + margin_lat > nd[1][i] + far:
                    break
                for b in range(
                    int(np.floor((nd[2][i] - wide + 4.0) / size)), int(np.floor((nd[2][i] + wide + 4.0) / size)) + 1
                ):
                    if (a, b) in lookup:
                        q = lookup[(a, b)]
                        if turn:
                            out[fill[q]] = i
                            fill[q] += 1
                        else:
                            count[q + 1] += 1
    return first, out


class Sky:
    """Flight tracks and terrain. `find` answers one recording."""

    def __init__(self, nodes, terrain):
        self.nodes, self.terrain = nodes, terrain
        self.cls = np.array([KINDS[c] for c in nodes.kind], np.int64)[nodes.track]
        self.floor = terrain(np.degrees(nodes.lat), np.degrees(nodes.lon))

    def _tiles(self, where, size):
        """Corners of the tiles that hold any allowed place."""
        if where.radius:
            d = 1.05 * where.radius / EARTH_R
            la = np.arange(np.floor((where.lat - d) / size), np.ceil((where.lat + d) / size))
            w = d / np.cos(where.lat)
            lo = np.arange(np.floor((where.lon - w + 4) / size), np.ceil((where.lon + w + 4) / size))
        else:
            la = np.arange(np.floor(np.radians(24) / size), np.ceil(np.radians(50) / size))
            lo = np.arange(np.floor((np.radians(-125) + 4) / size), np.ceil((np.radians(-66) + 4) / size))
        a, b = np.meshgrid(la * size, lo * size - 4, indexing="ij")
        return np.c_[a.ravel(), b.ravel()]

    def find(self, passes, length, when, where, shuffles=0, seed=0, grid_m=None, audible=None, quiet=QUIET, keep=6,
             polish=1500, progress=None, stop=None):  # fmt: skip
        """Score every place `where` allows, for start times `when` allows.

        shuffles: also score this many copies of the recording with the passes moved to random times.
        audible: distance in metres at which half the passing planes would be found, every BIN seconds, as
        {"jet": [...], "propeller": [...]} with nan where unknown.
        progress(share done) is called now and then; stop() returning True ends the search with None.
        """
        n = self.nodes
        if grid_m is None:
            grid_m = FINE_GRID if where.area < 2e10 else 1000.0
        obs, info, ln, sound = arrays(passes, length)
        half = np.repeat(MID[:, None], max(int(np.ceil(length / BIN)), 1), 1)
        for name, kinds in (("propeller", "PHU"), ("jet", "J")):
            given = np.asarray((audible or {}).get(name, []), float)[: half.shape[1]]
            for k in kinds:
                r = half[KINDS[k], : len(given)]
                r[:] = np.where(np.isfinite(given), np.clip(given, 100, REACH[KINDS[k]]), r)
        hear = (PMAX, np.median(half, 1))
        t0, t1 = when.centre - when.half, when.centre + when.half
        rng = np.random.default_rng(seed)
        sets = [obs]
        for _ in range(shuffles):
            o = obs.copy()
            o[:, 0] = scatter(obs[:, 0], length, rng)
            sets.append(o)
        sets = np.array(sets)
        use = (n.t > t0 - 60) & (n.t < t1 + length + 60)
        a, b = (np.flatnonzero(use)[[0, -1]] + [0, 1]) if use.any() else (0, 0)
        legs = a + _legs(
            n.t[a:b], n.lat[a:b], n.lon[a:b], n.z[a:b], n.track[a:b], self.cls[a:b], REACH, self.floor[a:b]
        )
        legs = legs[use[legs]]
        nd = (n.t, n.lat, n.lon, n.z)
        common = (nd, n.track, self.cls, info, ln, sound, MATCH, hear)

        def scan(grid_m, which, near=None, tick=None):
            """Refined hypotheses for each of the sets in `which`, everywhere or only around some places."""
            tiles, prior, dla, dlo, ny, nx = self._cells(where, grid_m, near)
            if not len(tiles):
                return [np.empty((0, 11 + len(passes)))] * len(which)
            size = ny * dla
            first, own = _assign(tiles, size, legs, nd, self.cls, REACH, float(tiles[:, 0].min()))
            top = []
            step = max(len(tiles) // 40, 16)
            for q in range(0, len(tiles), step):
                if stop and stop():
                    return None
                nd_, track_, cls_, *model = common
                top.append(
                    sweep(tiles[q : q + step], first[q : q + step + 1], own, dla, dlo, ny, nx, nd_, track_, cls_,
                          sets[which], *model, prior[q : q + step], t0, t1, length, 0.6, grid_m, quiet, keep,
                          self.terrain.args, REACH)
                )  # fmt: skip
                if tick:
                    tick(min(1, (q + step) / len(tiles)))
            top = np.concatenate(top)
            tile = np.repeat(np.arange(len(tiles)), keep)
            out = []
            for i, u in enumerate(which):
                t = top[:, i].reshape(-1, 4)
                o = np.argsort(-t[:, 0])[: polish if u == 0 else max(polish // 5, 50)]
                o = o[np.isfinite(t[o, 0])]
                reach = np.c_[first[tile[o]], first[tile[o] + 1]]
                nd_, track_, cls_, _, *model = common
                out.append(
                    refine(t[o, 1:4], reach, own, nd_, track_, cls_, sets[u], info, *model, length, half, GAINS, quiet,
                           REACH, self.terrain.args, grid_m)
                )  # fmt: skip
            return out

        rows = scan(grid_m, list(range(len(sets))), tick=(lambda x: progress(0.9 * x)) if progress else None)
        if rows is None:
            return None
        if grid_m > FINE_GRID:  # a wide search uses a coarse grid, so look again, closer, around its best places
            for u in range(len(sets)):
                best = []
                for x in self._sum_up(rows[u], when, where)[0]:
                    if all(distance(x.lat, x.lon, *y) > ZOOM for y in best):
                        best.append((x.lat, x.lon))
                    if len(best) == ZOOM_PLACES:
                        break
                if best:
                    more = scan(FINE_GRID, [u], best)
                    if more is None:
                        return None
                    rows[u] = np.concatenate([rows[u], more[0]])
        out = [self._sum_up(r, when, where) for r in rows]
        if progress:
            progress(1.0)
        return Found(out[0][0], out[0][1], [x[1] for x in out[1:]], out[0][2])

    def _cells(self, where, grid_m, near):
        """Tiles of 32 by up to 32 cells that hold any allowed place, and ln prior of each cell."""
        cells = 32
        dla = grid_m / EARTH_R
        size = cells * dla
        tiles = self._tiles(where, size)
        if near is not None and len(tiles):
            mid = tiles + size / 2
            tiles = tiles[np.any([distance(mid[:, 0], mid[:, 1], *x) < ZOOM + size * EARTH_R for x in near], 0)]
        # square tiles in degrees, so cells get narrower to the north; keep them near grid_m by using fewer
        r = (np.arange(cells) + 0.5) * dla
        lat = tiles[:, 0, None, None] + r[None, :, None]
        nx = max(int(round(cells * np.cos(np.median(tiles[:, 0])))), 4) if len(tiles) else cells
        dlo = size / nx
        lon = tiles[:, 1, None, None] + ((np.arange(nx) + 0.5) * dlo)[None, None, :]
        lat, lon = np.broadcast_to(lat, (len(tiles), cells, nx)), np.broadcast_to(lon, (len(tiles), cells, nx))
        prior = where.ln(lat, lon).reshape(len(tiles), cells * nx)
        on = np.isfinite(prior).any(1)
        return tiles[on], prior[on], dla, dlo, cells, nx

    def _sum_up(self, rows, when, where):
        """Hypotheses to spots with probabilities."""
        rows = rows[np.isfinite(rows[:, 0])]
        if not len(rows):
            return [], 0.0, 1.0
        la, lo, st, c = rows[:, 2], rows[:, 3], rows[:, 4], rows[:, 5:11]
        cov = np.empty((len(rows), 3, 3))
        for a, b, q in ((0, 0, 0), (0, 1, 1), (1, 1, 2), (0, 2, 3), (1, 2, 4), (2, 2, 5)):
            cov[:, a, b] = cov[:, b, a] = c[:, q]
        edge = np.clip(st, when.centre - when.half, when.centre + when.half)
        v = rows[:, 0] + where.ln(la, lo) + when.ln(edge) - 0.5 * ((st - edge) / 2) ** 2
        v += 1.5 * np.log(2 * np.pi) + 0.5 * np.linalg.slogdet(cov)[1]
        ok = np.isfinite(v)
        rows, v, cov = rows[ok], v[ok], cov[ok]
        who = rows[:, 11:].astype(np.int64)
        tr = np.where(who >= 0, self.nodes.track[who], -1)
        o = np.argsort(-v)
        one = (tr >= 0).sum(1) == 1
        far = np.where(one, 100.0, 300.0)
        key = np.c_[tr, np.round(rows[:, 2] * EARTH_R / far), np.round(rows[:, 3] * EARTH_R * 0.8 / far)]
        o = np.sort(np.unique(key[o].astype(np.int64), axis=0, return_index=True)[1])
        o = np.argsort(-v)[o]
        if not len(o):
            return [], 0.0, 1.0
        top = max(v[o[0]], 0.0)
        w = np.exp(v[o] - top)
        total = w.sum() + np.exp(-top)
        spots = [
            Spot(rows[i, 2], rows[i, 3], rows[i, 4], rows[i, 0], w[q] / total, cov[i], tr[i].tolist(), rows[i, 1])
            for q, i in enumerate(o[:300])
        ]
        return spots, float(top + np.log(total)), float(np.exp(-top) / total)


def chance(found):
    """How likely the best of the shuffled copies would score as well as the real recording (0 to 1).

    Extreme scores follow a Gumbel law, fitted here to the shuffled ones. Its spread is kept above one unit so a
    lucky run of similar shuffles can't make a match look certain.
    """
    x = np.array(found.shuffled)
    beta = max(x.std(ddof=1), 1.0) * np.sqrt(6) / np.pi
    return float(-np.expm1(-np.exp(-(found.score - (x.mean() - 0.5772 * beta)) / beta)))


def spread(found, share=0.8):
    """Radius in metres around the first spot that holds this share of the probability, inf if none does."""
    first = found.spots[0]
    # each spot is a blob, not a point: spread its share over a few distances from its centre
    far, mass = [], []
    for x in found.spots:
        r = distance(x.lat, x.lon, first.lat, first.lon)
        sd = np.sqrt((x.cov[0, 0] + x.cov[1, 1]) / 2 + FLOOR_SD**2)
        for q in np.sqrt(-2 * np.log(1 - (np.arange(5) + 0.5) / 5)):  # fifths of a two-dimensional bell
            far.append(np.hypot(r, q * sd))
            mass.append(x.mass / 5)
    o = np.argsort(far)
    q = np.searchsorted(np.cumsum(np.array(mass)[o]), share)
    return float(far[o[q]]) if q < len(o) else np.inf


def verdict(found):
    """Judge a result: dict of passed, radius (m, holds 80% of the probability), luck (0 to 1), planes matched."""
    if not found.spots or len(found.shuffled) < 5:
        return dict(passed=False, radius=np.inf, luck=1.0, planes=0)
    radius, luck = spread(found), chance(found)
    planes = len({i for i in found.spots[0].tracks if i >= 0})
    return dict(passed=bool(luck < MAX_LUCK and planes >= MIN_PLANES and radius <= MAX_RADIUS), radius=radius,
                luck=luck, planes=planes)  # fmt: skip


def scatter(tca, length, rng):
    """The same number of passes at random times in the recording, no two closer than the closest two heard."""
    n = len(tca)
    gap = min(np.diff(np.sort(tca)).min() if n > 1 else 0.0, 0.5 * length / n)
    lo, hi = min(tca.min(), 0.0), max(tca.max(), length)
    free = np.sort(rng.uniform(0, hi - lo - gap * (n - 1), n)) + gap * np.arange(n) + lo
    return rng.permutation(free)


def from_event(e, sounds="propeller"):
    """A fitted straight pass (tca, speed, distance) as a Pass."""
    from .locate import straight_pass_error

    m = np.array([[1, 0, 0], [0, -1 / e.v, 1], [0, 1 / e.v, 0]])
    c = m @ straight_pass_error(e) @ m.T
    return Pass(e.tca, c[0, 0] ** 0.5, float(np.log(e.d / e.v)), c[1, 1] ** 0.5, sounds, float(np.log(e.v)), c)
