"""Exact-curve scoring of one hypothesis: this spot, this start time, these aircraft.

For each flyover the curve the listener would hear is computed from the aircraft's real path
and compared with the measured frequencies. Position, start time, wind, speed of sound, each
plane's f0 and a small timing error per flyover are solved together (Gauss-Newton with
priors), then integrated out with the Laplace approximation.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from .terrain import elevation
from .tracks import EARTH_R

WIND_SD, C_SD, CLOCK_SD = 6.0, 6.0, 0.6  # priors on nuisance terms: m/s, m/s, s
TILE_SD = 1e-3  # start time held fixed when only one flyover is heard


@njit(cache=True)
def _curve(te, px, py, pz, x, y, h0, wx, wy, c, tq, out):
    """ln(frequency ratio) at arrival times tq, listener at (x, y, h0). Returns False if tq is not covered."""
    n = len(te)
    a = c * c - wx * wx - wy * wy
    prev = np.nan
    cur = np.nan
    q = 0
    lastm = np.nan
    lasts = np.nan
    for i in range(n):
        dx, dy, dz = px[i] - x, py[i] - y, pz[i] - h0
        b = dx * wx + dy * wy
        cur = te[i] + (b + np.sqrt(b * b + a * (dx * dx + dy * dy + dz * dz))) / a
        if i > 0:
            if not cur > prev:  # a path this jumpy is not a real flight
                return False
            m = 0.5 * (cur + prev)  # ratio dte/dta is centred on the middle of the step
            s = np.log((te[i] - te[i - 1]) / (cur - prev))
            if i > 1:
                while q < len(tq) and tq[q] <= m:
                    if tq[q] < lastm:
                        return False
                    out[q] = lasts + (s - lasts) * (tq[q] - lastm) / (m - lastm)
                    q += 1
            lastm, lasts = m, s
        prev = cur
    return q == len(tq)


@njit(cache=True)
def _ground(x, y, lat0, lon0, zargs):
    return elevation(np.degrees(lat0 + y / EARTH_R), np.degrees(lon0 + x / EARTH_R / np.cos(lat0)), *zargs)


@njit(cache=True)
def evidence(te, pos, npos, tq, lf, nq, sd, lat0, lon0, start, x, y, free_start, zargs):
    """Laplace log evidence of the frames given the assigned paths.

    te, pos: per event, emission times (relative to `start`) and east/north/up path about (lat0, lon0).
    tq, lf, sd: frame times into the recording, ln frequency, noise of ln frequency.
    Returns ok, ln evidence, x, y, start correction, var x, cov xy, var y, chi2.
    """
    k = len(npos)
    n = 6 + 2 * k  # x, y, start, wind x, wind y, c, then ln f0 and timing per event
    p = np.zeros(n)
    p[0], p[1], p[5] = x, y, 340.0
    prior = np.zeros(n)
    prior[2] = 0.0 if free_start else 1 / TILE_SD**2
    prior[3] = prior[4] = 1 / WIND_SD**2
    prior[5] = 1 / C_SD**2
    for e in range(k):
        prior[7 + 2 * e] = 1 / CLOCK_SD**2
        s = 0.0
        for i in range(nq[e]):
            s += lf[e, i]
        p[6 + 2 * e] = s / nq[e]
    m = tq.shape[1]
    base, pert = np.empty(m), np.empty(m)
    J = np.empty((m, 7))
    step = np.array([10.0, 10.0, 0.2, 1.0, 1.0, 1.0])
    H = np.zeros((n, n))
    fail = (False, -np.inf, x, y, 0.0, 0.0, 0.0, 0.0, 0.0)
    g = np.empty(n)
    chi2 = np.inf
    lam = 1e-3
    best, bestp, bestH = np.inf, p.copy(), H.copy()
    for it in range(14):
        H[:] = 0
        g[:] = 0
        chi2 = 0.0
        ok = True
        for e in range(k):
            ne, q = npos[e], nq[e]
            T, X, Y, Z = te[e, :ne], pos[e, :ne, 0], pos[e, :ne, 1], pos[e, :ne, 2]
            t = tq[e, :q] + p[2] + p[7 + 2 * e]
            if not _curve(
                T, X, Y, Z, p[0], p[1], _ground(p[0], p[1], lat0, lon0, zargs), p[3], p[4], p[5], t, base[:q]
            ):
                ok = False
                break
            for v in range(6):
                d = step[v]
                a = p[:6].copy()
                a[v] += d
                tt = t + d if v == 2 else t
                if not _curve(
                    T, X, Y, Z, a[0], a[1], _ground(a[0], a[1], lat0, lon0, zargs), a[3], a[4], a[5], tt, pert[:q]
                ):
                    a[v] -= 2 * d
                    tt = t - d if v == 2 else t
                    d = -d
                    if not _curve(
                        T, X, Y, Z, a[0], a[1], _ground(a[0], a[1], lat0, lon0, zargs), a[3], a[4], a[5], tt, pert[:q]
                    ):
                        ok = False
                        break
                for i in range(q):
                    J[i, v] = (pert[i] - base[i]) / d
            if not ok:
                break
            w = 1 / sd[e] ** 2
            col = np.array([0, 1, 2, 3, 4, 5, 6 + 2 * e, 7 + 2 * e])
            row = np.empty(8)
            for i in range(q):
                r = lf[e, i] - p[6 + 2 * e] - base[i]
                row[:6] = J[i, :6]
                row[6], row[7] = 1.0, J[i, 2]
                chi2 += w * r * r
                for a1 in range(8):
                    g[col[a1]] += w * r * row[a1]
                    for b1 in range(8):
                        H[col[a1], col[b1]] += w * row[a1] * row[b1]
        if not ok:
            if it == 0:
                return fail
            cost = np.inf
        else:
            cost = chi2
            for v in range(n):
                q0 = p[v] - (340.0 if v == 5 else 0.0)
                cost += prior[v] * q0 * q0
                g[v] -= prior[v] * q0
                H[v, v] += prior[v]
        if np.isnan(cost) or (it == 0 and not cost < best) or not np.isfinite(H.sum()):
            return fail
        if cost < best:
            done = best - cost < 0.02
            best, bestp = cost, p.copy()
            bestH, bestg = H.copy(), g.copy()
            lam = max(lam / 5, 1e-6)
            if done:
                break
        else:
            lam *= 10
            if lam > 1e4:
                break
        A = bestH.copy()
        for v in range(n):
            A[v, v] *= 1 + lam
        dp = np.linalg.solve(A, bestg)
        big = max(np.hypot(dp[0], dp[1]) / 800.0, abs(dp[2]) / 20.0, 1.0)
        p = bestp + dp / big
        if abs(p[5] - 340) > 40 or np.hypot(p[3], p[4]) > 60:
            return fail
    sign, logdet = np.linalg.slogdet(bestH)
    if sign <= 0:
        return fail
    lnp = 0.0
    for v in range(n):
        if prior[v] > 0:
            lnp += 0.5 * np.log(prior[v] / (2 * np.pi))
    if not free_start:  # density per second of start time, integrated over tiles by the caller
        lnp -= 0.5 * np.log(prior[2] / (2 * np.pi))
        logdet -= np.log(prior[2])
        lnp -= 0.5 * np.log(2 * np.pi)
    C = np.linalg.inv(bestH)
    le = -0.5 * best + lnp + 0.5 * n * np.log(2 * np.pi) - 0.5 * logdet
    return True, le, bestp[0], bestp[1], bestp[2], C[0, 0], C[0, 1], C[1, 1], best


def reference(event, sd):
    """ln of the constant that makes the exact-curve and three-number likelihoods comparable.

    sd: frame noise in Hz. It is the straight-pass evidence of the frames under a flat prior on (ln f0, v, ln d, tca).
    """
    info = event.info / sd**2
    f0 = float(np.exp(np.mean(np.log(event.f))))
    info = info * np.outer([f0, 1, 1, 1], [f0, 1, 1, 1])  # d f0 -> d ln f0
    return -0.5 * event.chi2 / sd**2 + 2 * np.log(2 * np.pi) - 0.5 * np.linalg.slogdet(info)[1]
