"""Candidate generation: which spots, start times and aircraft could explain the flyovers.

Nothing is tested on a full grid. Every plausible aircraft position ("tile": one track node and
one side of the track) puts the listener in a strip beside the track; with two or more flyovers
only tiles where a second aircraft also fits, at the right moment, survive.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from .terrain import elevation
from .tracks import EARTH_R, STEP

BIN_T, BIN_DEG = 10.0, 0.1


@njit(cache=True)
def abeam(lat, lon, z, vx, vy, vz, side, g, along, zargs):
    """Listener whose closest approach happens `along` metres past the node, offset g to one side."""
    vh = np.hypot(vx, vy)
    ux, uy = vx / vh, vy / vh
    cl = np.cos(lat)
    z1 = z + along * vz / vh
    a = along
    for _ in range(2):
        x, y = a * ux + side * g * uy, a * uy - side * g * ux
        la, lo = lat + y / EARTH_R, lon + x / EARTH_R / cl
        h = z1 - elevation(np.degrees(la), np.degrees(lo), *zargs)
        a = along + h * vz / vh  # closest approach is square to the climb angle too
    lift = h * vz / vh
    return la, lo, np.sqrt(g * g + h * h + lift * lift), h


@njit(cache=True)
def quad(P, a, b, c):
    return (
        P[0, 0] * a * a + P[1, 1] * b * b + P[2, 2] * c * c
        + 2 * (P[0, 1] * a * b + P[0, 2] * a * c + P[1, 2] * b * c)
    )  # fmt: skip


@njit(cache=True)
def single_tiles(idx, nd, tau, v0, lnd0, P, lnorm, zargs, reach=2.6, ng=9):
    """For one flyover: every tile's evidence, integrated across the strip.

    Returns nodes, and single-precision rows (metre and 0.02 s resolution) of
    ln evidence per second of start time, start, lat, lon, strip width.
    """
    t, lat, lon, z, vx, vy, vz = nd
    sd_d = np.sqrt(np.linalg.inv(P)[2, 2])
    lo_d, hi_d = np.exp(lnd0 - reach * sd_d), np.exp(lnd0 + reach * sd_d)
    who = np.empty(2 * len(idx), np.int32)
    out = np.empty((2 * len(idx), 5), np.float32)
    n = 0
    for i in idx:
        v = np.sqrt(vx[i] ** 2 + vy[i] ** 2 + vz[i] ** 2)
        vh = np.hypot(vx[i], vy[i])
        h0 = z[i] - elevation(np.degrees(lat[i]), np.degrees(lon[i]), *zargs)
        if h0 > hi_d or h0 < 30:
            continue
        g0 = np.sqrt(max(lo_d**2 - h0 * h0, 0.0))
        g1 = np.sqrt(hi_d**2 - h0 * h0)
        dg = (g1 - g0) / ng
        for side in (-1.0, 1.0):
            s, m1, m2, top, tl, to, ts = 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0
            for q in range(ng):
                g = g0 + (q + 0.5) * dg
                la, lo, d, h = abeam(lat[i], lon[i], z[i], vx[i], vy[i], vz[i], side, g, 0.0, zargs)
                w = np.exp(-0.5 * quad(P, 0.0, v - v0, np.log(d) - lnd0))
                s += w
                m1 += w * g
                m2 += w * g * g
                if w > top:
                    top, tl, to, ts = w, la, lo, t[i] + d / 340.0 - tau
            if top < 1e-4:
                continue
            m0 = m1 / s
            width = np.sqrt(max(m2 / s - m0 * m0, 0) + dg * dg / 12)
            who[n] = i
            out[n, 0], out[n, 1], out[n, 2], out[n, 3] = np.log(s * dg * vh) + lnorm, ts, tl, to
            out[n, 4] = width
            n += 1
    return who[:n].copy(), out[:n].copy()


@njit(cache=True)
def _key(t, lat, lon):
    return (int(t // BIN_T) * 1800 + int((np.degrees(lat) + 90) // BIN_DEG)) * 3600 + int(
        (np.degrees(lon) + 180) // BIN_DEG
    )


@njit(cache=True)
def build_index(idx, t, lat, lon):
    keys = np.empty(len(idx), np.int64)
    for a in range(len(idx)):
        keys[a] = _key(t[idx[a]], lat[idx[a]], lon[idx[a]])
    o = np.argsort(keys)
    different = 1
    for a in range(1, len(o)):
        different += keys[o[a]] != keys[o[a - 1]]
    size = 1 << int(np.ceil(np.log2(max(different, 4) * 2)))
    slot = np.full(size, -1, np.int64)
    first = np.zeros(size, np.int64)
    prev = np.int64(-1)
    for a in range(len(o)):
        k = keys[o[a]]
        if k != prev:
            h = ((k ^ (k >> 17)) * 2654435761) & (size - 1)
            while slot[h] != -1:
                h = (h + 1) & (size - 1)
            slot[h], first[h] = k, a
            prev = k
    return idx[o], keys[o], slot, first


@njit(cache=True)
def _find(k, slot, first):
    m = len(slot) - 1
    h = ((k ^ (k >> 17)) * 2654435761) & m
    while slot[h] != -1:
        if slot[h] == k:
            return first[h]
        h = (h + 1) & m
    return -1


@njit(cache=True)
def neighbours(t0, t1, lat, lon, reach_m, index, nd, buf):
    """Indexed nodes with t in [t0, t1] and within reach of a point. Fills buf, returns the count."""
    ids, keys, slot, first = index
    t, nlat, nlon = nd[0], nd[1], nd[2]
    cl = np.cos(lat)
    ry = reach_m / EARTH_R
    rx = ry / cl
    n = 0
    a0, a1 = int((np.degrees(lat - ry) + 90) // BIN_DEG), int((np.degrees(lat + ry) + 90) // BIN_DEG)
    o0, o1 = int((np.degrees(lon - rx) + 180) // BIN_DEG), int((np.degrees(lon + rx) + 180) // BIN_DEG)
    for tb in range(int(t0 // BIN_T), int(t1 // BIN_T) + 1):
        for a in range(a0, a1 + 1):
            for o in range(o0, o1 + 1):
                k = (tb * 1800 + a) * 3600 + o
                p = _find(k, slot, first)
                if p < 0:
                    continue
                while p < len(keys) and keys[p] == k:
                    i = ids[p]
                    p += 1
                    if t0 <= t[i] <= t1 and abs(nlat[i] - lat) <= ry and abs(nlon[i] - lon) <= rx and n < len(buf):
                        buf[n] = i
                        n += 1
    return n


@njit(cache=True)
def closest(i, la, lo, h0, nd):
    t, lat, lon, z, vx, vy, vz = nd
    x = (lon[i] - lo) * EARTH_R * np.cos(la)
    y = (lat[i] - la) * EARTH_R
    h = z[i] - h0
    v2 = vx[i] ** 2 + vy[i] ** 2 + vz[i] ** 2
    s = -(x * vx[i] + y * vy[i] + h * vz[i]) / v2
    d = np.sqrt((x + s * vx[i]) ** 2 + (y + s * vy[i]) ** 2 + (h + s * vz[i]) ** 2)
    return s, d, t[i] + s + d / 340.0, np.sqrt(v2)


@njit(cache=True)
def pairs(idx, nd, a, b, index, zargs, limit=22.0, cap=4000000):
    """Tiles for flyover a that also put a matching aircraft at flyover b.

    a, b: (tau, v, ln d, precision matrix, sd of tca, sd of ln d).
    Rows: node a, node b, side, chi2, start, lat, lon.
    """
    t, lat, lon, z, vx, vy, vz = nd
    ta, va, da, Pa, _, sa = a
    tb, vb, db, Pb, st, sb = b
    hi_a, lo_a = np.exp(da + 3 * sa), np.exp(da - 3 * sa)
    hi_b, lo_b = np.exp(db + 3 * sb), np.exp(db - 3 * sb)
    out = np.empty((cap, 7), np.float64)
    n = 0
    buf = np.empty(4096, np.int64)
    at = np.empty((64, 5))
    for i in idx:
        h0 = z[i] - elevation(np.degrees(lat[i]), np.degrees(lon[i]), *zargs)
        if h0 > hi_a or h0 < 30:
            continue
        v = np.sqrt(vx[i] ** 2 + vy[i] ** 2 + vz[i] ** 2)
        half = 0.5 * STEP * np.hypot(vx[i], vy[i])
        slop = 3 * st + 1.5 * STEP
        dt = tb - ta
        m = neighbours(
            t[i] + lo_a / 340 + dt - hi_b / 340 - slop - STEP, t[i] + hi_a / 340 + dt - lo_b / 340 + slop + STEP,
            lat[i], lon[i], hi_a + hi_b + half, index, nd, buf,
        )  # fmt: skip
        if m == 0:
            continue
        g0 = np.sqrt(max(lo_a**2 - h0 * h0, 0.0))
        g1 = np.sqrt(hi_a**2 - h0 * h0)
        ng = max(int((g1 - g0) / 120), 2)
        ng = min(ng, len(at))
        for side in (-1.0, 1.0):
            for u in range(ng):  # listener positions across the strip, shared by every partner
                g = g0 + (u + 0.5) * (g1 - g0) / ng
                la, lo, d, h = abeam(lat[i], lon[i], z[i], vx[i], vy[i], vz[i], side, g, 0.0, zargs)
                at[u, 0], at[u, 1], at[u, 2], at[u, 3], at[u, 4] = g, la, lo, d, z[i] - h
            for q in range(m):
                j = buf[q]
                best, row = limit, (0.0, 0.0, 0.0)
                for u in range(ng):
                    g, la, lo, d, hh = at[u, 0], at[u, 1], at[u, 2], at[u, 3], at[u, 4]
                    s, d2, arr, v2 = closest(j, la, lo, hh, nd)
                    if abs(s) > 1.5 * STEP or abs(arr - (t[i] + d / 340 - ta) - tb) > slop + STEP:
                        continue
                    if abs(np.log(d2) - db) > 3 * sb + 400 / d2:
                        continue
                    for w in range(-2, 3):
                        along = w * half / 2.5
                        la, lo, d, _ = abeam(lat[i], lon[i], z[i], vx[i], vy[i], vz[i], side, g, along, zargs)
                        start = t[i] + along / (2 * half / STEP) + d / 340 - ta
                        s, d2, arr, v2 = closest(j, la, lo, hh, nd)
                        c2 = quad(Pa, 0.0, v - va, np.log(d) - da)
                        c2 += quad(Pb, arr - start - tb, v2 - vb, np.log(d2) - db)
                        if c2 < best:
                            best, row = c2, (start, la, lo)
                if best < limit and n < cap:
                    out[n] = np.array([i, j, side, best, row[0], row[1], row[2]])
                    n += 1
    return out[:n]


@njit(cache=True)
def third(rows, nd, c, index, zargs, limit=18.0):
    """For each pair hypothesis, the best aircraft for one more flyover, or -1."""
    tc, vc, dc, Pc, st, sc = c
    hi = np.exp(dc + 3.5 * sc) + 400
    who = np.full(len(rows), -1, np.int64)
    val = np.zeros(len(rows))
    buf = np.empty(4096, np.int64)
    for r in range(len(rows)):
        start, la, lo = rows[r, 4], rows[r, 5], rows[r, 6]
        hh = elevation(np.degrees(la), np.degrees(lo), *zargs)
        at = start + tc
        m = neighbours(at - hi / 340 - 4 * st - STEP, at + 4 * st + STEP, la, lo, hi + 500, index, nd, buf)
        best = limit
        for q in range(m):
            s, d, arr, v = closest(buf[q], la, lo, hh, nd)
            if abs(s) > 1.5 * STEP:
                continue
            c2 = quad(Pc, arr - at, v - vc, np.log(d) - dc)
            if c2 < best:
                best, who[r], val[r] = c2, buf[q], c2
    return who, val
