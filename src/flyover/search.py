"""Tiles: where one flyover alone could have been heard.

Every plausible aircraft position ("tile": one track node and one side of the track) puts the listener in a
strip beside the track. Used for recordings with one flyover, and as the diffuse background for the others.
Two or more flyovers are searched in patches.py.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from .terrain import elevation
from .tracks import EARTH_R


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
