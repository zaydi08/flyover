"""The exact-curve search of exact.py, for hundreds of places at once.

``settle`` gives what ``exact._settle`` gives, with three differences. It follows the pass that was matched, even when
the same plane comes by again. It adds up only the pitches near the heard tone. And it is compiled, with each stretch
of path worked out once, which makes it over ten times faster on four cores.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from .audio.together import COVER, FLOOR, LOG_STEP, PACKED, REACH_S, REACH_TAU, STEP_S
from .terrain import elevation
from .tracks import EARTH_R, STEP

C = 340.0
CRUISE = 100.0  # m/s, turns a distance into how long to follow the curve, as in exact.py
FINE = 10  # path points per node step: one every half second
AROUND = int(150 / STEP)  # nodes of path kept on both sides of a closest approach
NEAR = 60  # path points on each side of the matched node among which the plane is closest
ROWS = int(2 * REACH_S / STEP_S) + 4
LATE = 75.0  # s, how far from the heard moment the closest approach may be
NOWHERE = (np.empty(0), np.empty(0), np.empty(0), np.empty(0), 0, 0)
ROOM = 1500.0  # m, how far settle() may move a place, as in exact.py


@njit(cache=True)
def _paths(who, t, lat, lon, z, vx, vy, vz, track):
    """Smooth paths around the nodes in ``who``, every half second, with the first point of each node (-1: none)."""
    n = len(t)
    need = np.zeros(n, np.bool_)
    for i in who.ravel():
        if i < 0:
            continue
        for way in (-1, 1):
            j = i
            for _ in range(AROUND):
                a = j if way > 0 else j - 1
                if a < 0 or a + 1 >= n or track[a] != track[a + 1] or abs(t[a + 1] - t[a] - STEP) > 0.1:
                    break
                need[a] = True
                j += way
    first = np.full(n, -1)
    count = 0
    for i in range(n):
        if need[i]:
            first[i] = count
            count += FINE
    out = np.empty((count, 4))  # time, lat, lon, height
    for i in range(n):
        if first[i] < 0:
            continue
        east = STEP / (EARTH_R * np.cos(lat[i]))
        north = STEP / EARTH_R
        for k in range(FINE):
            u = k / FINE
            a, b, c, d = 2 * u**3 - 3 * u**2 + 1, u**3 - 2 * u**2 + u, 3 * u**2 - 2 * u**3, u**3 - u**2
            q = first[i] + k
            out[q, 0] = t[i] + u * STEP
            out[q, 1] = a * lat[i] + c * lat[i + 1] + north * (b * vy[i] + d * vy[i + 1])
            out[q, 2] = a * lon[i] + c * lon[i + 1] + east * (b * vx[i] + d * vx[i + 1])
            out[q, 3] = a * z[i] + c * z[i + 1] + STEP * (b * vz[i] + d * vz[i + 1])
    return first, out


@njit(cache=True)
def _stretch(i, first, path, lat, lon, ground):
    """One plane's path as seen from a place: times, east, north, height, and the points close to node i's time.

    Empty if there is no node (-1) or too little path around it.
    """
    if i < 0:
        return NOWHERE
    if first[i] < 0:  # the last node of a stretch: its path ends just before it
        i -= 1
    if i < 0 or first[i] < 0:
        return NOWHERE
    a = b = first[i]
    half = AROUND * FINE
    while a > 0 and first[i] - a < half and abs(path[a, 0] - path[a - 1, 0] - STEP_S) < 0.05:
        a -= 1
    while b < len(path) - 1 and b - first[i] < half and abs(path[b + 1, 0] - path[b, 0] - STEP_S) < 0.05:
        b += 1
    if b - a < 30:
        return NOWHERE
    part = path[a : b + 1]
    x, y = (part[:, 2] - lon) * np.cos(lat) * EARTH_R, (part[:, 1] - lat) * EARTH_R
    k = first[i] - a
    return part[:, 0].copy(), x, y, part[:, 3] - ground, max(k - NEAR, 0), min(k + NEAR, b - a) + 1


@njit(cache=True, fastmath=True)
def _far(line, i, east, north):
    _, x, y, h, _, _ = line
    return np.sqrt((x[i] - east) ** 2 + (y[i] - north) ** 2 + h[i] ** 2)


@njit(cache=True, fastmath=True)
def _closest(line, east, north):
    """The point of the path closest to a spot, on the pass that was matched. -1 if it never comes closest."""
    k, least = -1, np.inf
    for i in range(line[4], line[5]):
        d = _far(line, i, east, north)
        if d < least:
            k, least = i, d
    n = len(line[0])
    while k > 0 and _far(line, k - 1, east, north) < _far(line, k, east, north):
        k -= 1
    while k < n - 1 and _far(line, k + 1, east, north) < _far(line, k, east, north):
        k += 1
    return k if 0 < k < n - 1 else -1


@njit(cache=True, fastmath=True)
def _curve(line, start, east, north, shift, gain):
    """The curve heard at one spot: (first row of the tone map, rows filled). shift: in columns."""
    k = _closest(line, east, north)
    if k < 0:
        return 0, 0
    te = line[0]
    n = len(te)
    least = _far(line, k, east, north)
    middle = te[k] + least / C - start
    side = min(REACH_TAU * max(least / CRUISE, 3.0), REACH_S)
    a = b = k
    while a > 0 and te[a] + _far(line, a, east, north) / C - start > middle - side - 1.0:
        a -= 1
    while b < n - 1 and te[b] + _far(line, b, east, north) / C - start < middle + side + 1.0:
        b += 1
    a, b = max(a - 1, 0), min(b + 2, n - 1)
    m = b - a + 1
    if m < 6:
        return 0, 0
    dist, ta, pitch = np.empty(m), np.empty(m), np.empty(m)
    for i in range(m):
        dist[i] = _far(line, a + i, east, north)
        ta[i] = te[a + i] + dist[i] / C - start
    for i in range(1, m - 1):
        pitch[i] = -np.log((ta[i + 1] - ta[i - 1]) / (2 * STEP_S)) / LOG_STEP
    pitch[m - 1] = pitch[m - 2]
    r0 = int(np.floor(max(middle - side, ta[1]) / STEP_S))
    r1 = min(int(np.floor(min(middle + side, ta[m - 2]) / STEP_S)) + 1, r0 + len(shift))
    i = 1
    for r in range(r0, r1):
        at = (r + 0.5) * STEP_S
        while i < m - 2 and ta[i + 1] < at:
            i += 1
        w = min(max((at - ta[i]) / (ta[i + 1] - ta[i]), 0.0), 1.0)
        shift[r - r0] = (1 - w) * pitch[i] + w * pitch[i + 1]
        gain[r - r0] = least / ((1 - w) * dist[i] + w * dist[i + 1])
    return r0, max(r1 - r0, 0)


@njit(cache=True, fastmath=True)
def _add(total, row, weight):
    for f in range(len(total)):
        total[f] += weight * row[f]


@njit(cache=True, fastmath=True)
def _sound(z, first, rows, shift, gain, lo, hi):
    """Sum of squared tone scores over the peaks in pitch columns lo to hi, for a curve that starts at row ``first``."""
    nf = z.shape[1]
    a, b = max(-first, 0), min(rows, len(z) - first)
    if b - a < 8:
        return 0.0
    c0, c1 = max(lo - 1, 0), min(hi + 2, nf)  # one column more on both sides, to tell whether the edges are peaks
    width = c1 - c0
    total, norm = np.zeros(width, np.float32), np.zeros(width, np.float32)
    whole, even = 0.0, 0.0  # weight of all rows, and of those that hold every column
    for r in range(a, b):
        g = gain[r]
        whole += g * g
        low = int(np.floor(shift[r]))
        s, e = max(c0, -low), min(c1, nf - 1 - low)
        if e <= s:
            continue
        part = shift[r] - low
        _add(total[s - c0 : e - c0], z[first + r, s + low : e + low], np.float32(g * (1 - part)))
        _add(total[s - c0 : e - c0], z[first + r, s + low + 1 : e + low + 1], np.float32(g * part))
        if s == c0 and e == c1:
            even += g * g
        else:
            norm[s - c0 : e - c0] += np.float32(g * g)
    score, last, here = 0.0, 0.0, 0.0
    for f in range(width + 1):  # peaks only, so that one broad tone counts once
        ahead = 0.0
        if f < width and norm[f] + even > COVER * whole:
            ahead = total[f] / (PACKED * np.sqrt(norm[f] + even))
        if here > ahead and here >= last and here * here > FLOOR and lo <= c0 + f - 1 <= hi:
            score += here * here - FLOOR
        last, here = here, ahead
    return score


@njit(cache=True)
def _late(line, start):
    """When the matched pass is heard at its closest, counted from ``start``."""
    k = _closest(line, 0.0, 0.0)
    return np.inf if k < 0 else line[0][k] + _far(line, k, 0.0, 0.0) / C - start


@njit(cache=True)
def _all(z, first_row, lines, bands, start, p, clock, shift, gain, each):
    """The sum of the square roots of every plane's sound at one move (east, north, seconds). Fills ``each``."""
    each[:] = 0.0
    if abs(p[2]) > clock or np.hypot(p[0], p[1]) > ROOM:
        return 0.0
    for j, line in enumerate(lines):
        if len(line[0]):
            r0, count = _curve(line, start + p[2], p[0], p[1], shift, gain)
            if count:
                each[j] = _sound(z, first_row + r0, count, shift, gain, bands[j, 0], bands[j, 1])
    return np.sqrt(each).sum()


@njit(cache=True)
def _climb(z, first_row, lines, bands, start, clock, shift, gain, each):
    """The move with the most sound: five first tries and then Nelder-Mead."""
    args = (clock, shift, gain, each)
    c = min(2.0, clock / 2)
    tries = np.array([(0, 0, 0), (400, 0, c), (-400, 0, -c), (0, 400, -c), (0, -400, c)])
    value = np.array([-_all(z, first_row, lines, bands, start, p, *args) for p in tries])
    x = np.zeros((4, 3)) + tries[value.argmin()]
    x[1, 0] += 250
    x[2, 1] += 250
    x[3, 2] += 0.75 * c
    v = np.array([-_all(z, first_row, lines, bands, start, p, *args) for p in x])
    for _ in range(110):
        o = np.argsort(v, kind="mergesort")
        x, v = x[o], v[o]
        if np.abs(x[1:] - x[0]).max() <= 1e-4 and np.abs(v[1:] - v[0]).max() <= 1e-4:
            break
        middle = (x[0] + x[1] + x[2]) / 3
        out = 2 * middle - x[3]
        a = -_all(z, first_row, lines, bands, start, out, *args)
        if a < v[0]:
            more = 3 * middle - 2 * x[3]
            b = -_all(z, first_row, lines, bands, start, more, *args)
            x[3], v[3] = (more, b) if b < a else (out, a)
        elif a < v[2]:
            x[3], v[3] = out, a
        else:
            half = 1.5 * middle - 0.5 * x[3] if a < v[3] else 0.5 * middle + 0.5 * x[3]
            b = -_all(z, first_row, lines, bands, start, half, *args)
            if (b <= a) if a < v[3] else (b < v[3]):
                x[3], v[3] = half, b
            else:
                for i in range(1, 4):
                    x[i] = x[0] + 0.5 * (x[i] - x[0])
                    v[i] = -_all(z, first_row, lines, bands, start, x[i], *args)
    p = x[v.argmin()].copy()
    _all(z, first_row, lines, bands, start, p, *args)
    return p


@njit(cache=True, parallel=True)
def _settle(z, first_row, first, path, zargs, places, who, tca, bands, clock):
    n, m = who.shape
    moved, sound = np.zeros((n, 3)), np.full((n, m), np.nan)
    for q in prange(n):
        lat, lon, start = places[q]
        ground = elevation(np.degrees(lat), np.degrees(lon), *zargs)
        lines = [_stretch(who[q, j], first, path, lat, lon, ground) for j in range(m)]
        known = [len(line[0]) > 0 for line in lines]
        for j in range(m):
            if known[j] and abs(_late(lines[j], start) - tca[j]) > LATE:
                lines[j] = NOWHERE
        shift, gain, each = np.empty(ROWS), np.empty(ROWS), np.zeros(m)
        moved[q] = _climb(z, first_row, lines, bands, start, clock, shift, gain, each)
        for j in range(m):
            if known[j]:
                sound[q, j] = each[j]
    return moved, sound


def settle(z, first_row, nodes, track, zargs, places, who, tca, bands, clock):
    """Move each place and its clock to where the curves of its planes collect most sound.

    z: packed tone map (together.pack), a row per half second, a column per step of ln pitch.
    first_row: the row where the time that ``tca`` counts from is zero.
    nodes, track, zargs: flight tracks (tracks.Nodes), nodes.track, and Terrain.args.
    places: (n, 3) lat, lon (radians) and start. who: (n, m) node nearest to each plane's closest approach, -1: none.
    tca: (m,) when each plane was heard at its closest. bands: (m, 2) first and last pitch column of its tones.
    clock: s that the start may be off.

    Returns moved (n, 3), the move east and north in metres and the change of start in seconds, shared by a place's
    planes, and sound (n, m), what exact.collect() gives there for those columns. nan: no plane, or no path to follow.
    0 too if the pass is heard more than LATE seconds from ``tca``, or its recorded path ends before the closest point.
    """
    places, who = np.asarray(places, float).reshape(-1, 3), np.asarray(who, np.int64)
    tca, bands = np.asarray(tca, float), np.asarray(bands, np.int64)
    who = who.reshape(len(places), len(tca))
    if not who.size:
        return np.zeros((len(places), 3)), np.full(who.shape, np.nan)
    n = nodes
    first, path = _paths(who, n.t, n.lat, n.lon, n.z, n.vx, n.vy, n.vz, np.asarray(track))
    z = np.ascontiguousarray(z, np.int8)
    return _settle(z, first_row, first, path, zargs, places, who, tca, bands, float(clock))
