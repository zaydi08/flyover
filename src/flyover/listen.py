"""Listen for every recorded plane near a place, also the ones nobody noticed in the sound.

A plane too faint to be found on its own still leaves a trace, and at the right place its recorded path says exactly
where in the spectrogram to look. This adds up the sound along the curve that each recorded plane would have made
and compares it with the same curve laid at other moments of the same recording. One faint plane says little. Ten
that are all a bit louder than chance say a lot, and at a wrong place there is nothing along those curves.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from .everywhere import passing
from .settle import ROWS, _closest, _curve, _far, _paths, _sound, _stretch
from .terrain import elevation
from .tracks import EARTH_R

C = 340.0
OTHER = 48  # moments that each curve is compared with
APART_S = 45.0  # s, how far from the real moment the nearest of them is
MOST = 60  # planes per place
PIECE_S = 150.0  # s, how finely quiet stretches are cut up
REACH = 12000.0  # m
# What share of planes is louder than chance, close by, and how far away that has halved: jets and all others. From the
# building recordings, where 238 planes passed within 12 km of a known place.
HEARD, HALF = 0.75, np.array([5000.0, 3500.0, 5000.0, 5000.0])
LOUD = 0.4  # how slowly ln(chance) falls off for a plane that is heard; it falls off with 1 for one that isn't
CAP = 6.0  # -ln(chance) that is still believed: chance sounds are now and then louder than their tail says
TAIL = 0.25  # share of the comparison taken as the tail that is drawn on beyond its loudest


@njit(cache=True)
def _above(sound, other):
    """ln of the chance that the comparison curves are this loud, following their tail beyond the loudest one."""
    x = np.sort(other)
    n = len(x)
    k = int(n * (1 - TAIL))
    edge = x[k]
    if sound <= edge:
        return np.log(((x >= sound).sum() + 0.5) / (n + 0.5))
    scale = max((x[k:] - edge).mean(), 5.0)
    return np.log(TAIL) - (sound - edge) / scale


@njit(cache=True, parallel=True)
def _listen(z, first, path, zargs, places, who, length):
    n, m = who.shape
    out = np.full((n, m, 5), np.nan)
    last = z.shape[1] - 1
    for q in prange(n):
        lat, lon, start = places[q]
        ground = elevation(np.degrees(lat), np.degrees(lon), *zargs)
        shift, gain = np.empty(ROWS), np.empty(ROWS)
        for j in range(m):
            if who[q, j] < 0:
                break
            line = _stretch(who[q, j], first, path, lat, lon, ground)
            if not len(line[0]):
                continue
            k = _closest(line, 0.0, 0.0)
            if k < 0:
                continue
            far = _far(line, k, 0.0, 0.0)
            at = line[0][k] + far / C - start
            r0, count = _curve(line, start, 0.0, 0.0, shift, gain)
            if count < 8 or r0 < 0 or r0 + count > len(z):
                continue
            here = max([_sound(z, r0 + d, count, shift, gain, 0, last) for d in (-1, 0, 1)])
            room = len(z) - count - 2
            other = np.empty(OTHER)
            got = 0
            for i in range(OTHER):
                r = 1 + int((i + 0.5) / OTHER * room)
                if abs(r - r0) * 0.5 < APART_S:
                    continue
                other[got] = max([_sound(z, r + d, count, shift, gain, 0, last) for d in (-1, 0, 1)])
                got += 1
            if got < OTHER // 3:
                continue
            out[q, j, 0], out[q, j, 1] = at, far
            out[q, j, 2], out[q, j, 3] = line[3][k], here
            out[q, j, 4] = _above(here, other[:got])
    return out


def _near(places, nodes, legs, reach, length):
    """The stretches of track around each place while it was recorded, as (first, legs)."""
    cell = reach / EARTH_R  # radians, north to south; wider from west to east
    wide = cell / np.cos(np.abs(places[:, 0]).max(initial=0.0))
    row, col = np.floor(nodes.lat[legs] / cell).astype(np.int64), np.floor(nodes.lon[legs] / wide).astype(np.int64)
    key = (row << 32) + col
    o = np.argsort(key, kind="stable")
    legs, key = legs[o], key[o]
    first, own = [0], []
    for lat, lon, start in places:
        r, c = int(np.floor(lat / cell)), int(np.floor(lon / wide))
        for a in (r - 1, r, r + 1):
            i, j = np.searchsorted(key, ((a << 32) + c - 1, (a << 32) + c + 2))
            part = legs[i:j]
            t = nodes.t[part]
            own.append(np.sort(part[(t > start - 90) & (t < start + length + 60)]))
        first.append(first[-1] + sum(len(x) for x in own[-3:]))
    return np.array(first), np.concatenate(own) if own else np.empty(0, np.int64)


def listen(z, nodes, cls, legs, zargs, places, length):
    """What is heard of every plane around each place (lat, lon, start).

    Returns who (n, MOST), the node of each plane's closest point or -1, and heard (n, MOST, 5): when it is closest,
    how far and how high it is then, the sound along its curve, and ln of the chance of that much sound.
    """
    nd = (nodes.t, nodes.lat, nodes.lon, nodes.z)
    places = np.asarray(places, float).reshape(-1, 3)
    first, own = _near(places, nodes, legs, REACH, length)
    who = passing(places, first, own, nd, nodes.track, cls, np.full(4, REACH), float(length), zargs, MOST)
    n = nodes
    first, path = _paths(who, n.t, n.lat, n.lon, n.z, n.vx, n.vy, n.vz, np.asarray(n.track))
    return who, _listen(np.ascontiguousarray(z, np.int8), first, path, zargs, places, who, float(length))


def evidence(who, heard, cls, matched):
    """ln of how much better a real listener there explains the faint sounds than chance does, for each place.

    matched: (n, m) nodes of the planes that were matched to a heard pass, -1 for none. They are left out, because
    being loud is why they were matched.
    """
    far, x = heard[..., 1], np.minimum(-heard[..., 4], CAP)
    share = HEARD / (1 + (far / HALF[cls[np.maximum(who, 0)]]) ** 2)
    ln = np.log(1 - share + share * LOUD * np.exp((1 - LOUD) * x))
    used = np.zeros(who.shape, bool)
    for j in range(matched.shape[1]):
        used |= (matched[:, j, None] >= 0) & (np.abs(who - matched[:, j, None]) < 12)  # nodes of a minute
    return np.where(np.isfinite(ln) & (who >= 0) & ~used, ln, 0.0).sum(1)


def rearrange(times, side, length, rng):
    """Cut a recording between its heard passes and put the pieces in another order.

    times, side: when each pass was heard and for how long before and after that. Returns the new times, and for each
    half second of the new recording the half second of the old one that it is.
    """
    rows = int(length * 2)
    a, b = np.clip(times - side, 0, length), np.clip(times + side, 0, length)
    cuts = [0.0]
    end = 0.0
    for i in np.argsort(a):
        if a[i] > end:
            quiet = a[i] - end
            pieces = max(int(quiet // PIECE_S), 1)
            cuts += [end + quiet * (k + 1) / pieces for k in range(pieces)]
        elif end == 0.0:
            end = a[i]
        if b[i] > end:
            end = b[i]
            cuts = [c for c in cuts if c <= a[i] or c >= end]
            cuts.append(end)
    if end < length:
        pieces = max(int((length - end) // PIECE_S), 1)
        cuts += [end + (length - end) * (k + 1) / pieces for k in range(pieces)]
    edge = np.unique(np.clip(np.round(np.array(cuts) * 2).astype(np.int64), 0, rows))
    parts = [np.arange(x, y) for x, y in zip(edge[:-1], edge[1:], strict=True)]
    order = np.concatenate([parts[k] for k in rng.permutation(len(parts))]) if parts else np.arange(rows)
    back = np.empty(rows, np.int64)
    back[order] = np.arange(len(order))
    at = np.clip((times * 2).astype(np.int64), 0, rows - 1)
    return times + (back[at] - at) / 2, order
