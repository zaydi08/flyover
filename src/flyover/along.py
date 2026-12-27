"""Follow a recorded plane through the spectrogram: the curve its path makes at a place, and the sound along it."""

from __future__ import annotations

import numpy as np
from numba import njit

from .audio.together import COVER, FLOOR, LOG_STEP, PACKED, REACH_S, REACH_TAU, STEP_S
from .tracks import EARTH_R, STEP

C = 340.0
CRUISE = 100.0  # m/s, turns a distance into how long to follow the curve
FINE = 10  # path points per node step: one every half second
AROUND = int(150 / STEP)  # nodes of path kept on both sides of a closest approach
NEAR = 60  # path points on each side of the matched node among which the plane is closest
ROWS = int(2 * REACH_S / STEP_S) + 4
NOWHERE = (np.empty(0), np.empty(0), np.empty(0), np.empty(0), 0, 0)


@njit(cache=True)
def paths(who, t, lat, lon, z, vx, vy, vz, track):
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
def stretch(i, first, path, lat, lon, ground):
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
def away(line, i, east, north):
    _, x, y, h, _, _ = line
    return np.sqrt((x[i] - east) ** 2 + (y[i] - north) ** 2 + h[i] ** 2)


@njit(cache=True, fastmath=True)
def nearest(line, east, north):
    """The point of the path closest to a spot, on the pass that was matched. -1 if it never comes closest."""
    k, least = -1, np.inf
    for i in range(line[4], line[5]):
        d = away(line, i, east, north)
        if d < least:
            k, least = i, d
    n = len(line[0])
    while k > 0 and away(line, k - 1, east, north) < away(line, k, east, north):
        k -= 1
    while k < n - 1 and away(line, k + 1, east, north) < away(line, k, east, north):
        k += 1
    return k if 0 < k < n - 1 else -1


@njit(cache=True, fastmath=True)
def curve(line, start, east, north, shift, gain):
    """The curve heard at one spot: (first row of the tone map, rows filled). shift: in columns."""
    k = nearest(line, east, north)
    if k < 0:
        return 0, 0
    te = line[0]
    n = len(te)
    least = away(line, k, east, north)
    middle = te[k] + least / C - start
    side = min(REACH_TAU * max(least / CRUISE, 3.0), REACH_S)
    a = b = k
    while a > 0 and te[a] + away(line, a, east, north) / C - start > middle - side - 1.0:
        a -= 1
    while b < n - 1 and te[b] + away(line, b, east, north) / C - start < middle + side + 1.0:
        b += 1
    a, b = max(a - 1, 0), min(b + 2, n - 1)
    m = b - a + 1
    if m < 6:
        return 0, 0
    dist, ta, pitch = np.empty(m), np.empty(m), np.empty(m)
    for i in range(m):
        dist[i] = away(line, a + i, east, north)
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
def collect(z, first, rows, shift, gain, lo, hi):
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
