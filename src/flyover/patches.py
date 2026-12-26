"""Fast candidate search for recordings with two or more flyovers.

Three ideas keep it small:

1. *Look the plane up in the recording, not the recording up in the plane.* At each 5 s track node the sound's
   arrival time and pitch ratio follow directly from published position and velocity, so a node is compared with
   the measured curve without solving for emission times. Turns and climbs are in the track, so a curved pass is
   matched as it is, where a straight-pass fit has to be given wide error bars.
2. *Listener patches.* A node that fits one flyover pins the listener to a small patch: abeam the node, at one
   distance on one side, at one start time. Two flyovers agree only if their patches meet in (start, lat, lon).
   That is a join on listener position, not a scan over offsets for every pair of aircraft.
3. *The spare equation.* Two patches give four measurements (two distances, two times) for three unknowns, so
   one linear combination must vanish. Testing that single number rejects most pairs before any curve is drawn.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit

from .terrain import elevation
from .tracks import EARTH_R, STEP

C = 340.0
AIR_SD = 0.025
WING = 5  # nodes used on each side of the closest one
CLOCK_SD = 0.8  # s, timing error allowed on each flyover
PLACE_SD = 80.0  # m, floor on a patch's width
START_BIN = 15.0  # s, start-time bin of the join; patches further apart than one bin never meet
OCC_BIN = 40.0  # s, start-time bin of the coarse occupancy grid
SLAB = 600.0  # s of start time searched at once
ALONG = 3.4  # s of flight a listener may be from abeam a node (half a step, and some room)
TCA_REACH = 20.0  # s, how far the straight-pass fit may misjudge the closest approach
GRID = 1500.0 / EARTH_R  # ground cell of the join
CELL = 0.25  # s, spacing of the measured-curve table


def curve_table(e, sd_hz, path_noise):
    """The measured curve as ln f on a regular time grid: (first time, values, ln-frequency noise).

    Values are nan where the trace has holes.
    """
    t0, t1 = e.t[0] - 1.0, e.t[-1] + 1.0
    grid = np.arange(t0, t1, CELL)
    dt = e.t[None, :] - grid[:, None]
    w = np.exp(-0.5 * (dt / 0.8) ** 2)
    lf = np.log(e.f)
    s0, s1, s2 = w.sum(1), (w * dt).sum(1), (w * dt * dt).sum(1)
    b0, b1 = (w * lf).sum(1), (w * dt * lf).sum(1)
    with np.errstate(all="ignore"):
        val = (s2 * b0 - s1 * b1) / (s0 * s2 - s1 * s1)
    val[np.abs(dt).min(1) > 1.01] = np.nan
    noise = np.hypot(sd_hz / np.exp(lf.mean()) / 1.5, path_noise)
    return float(t0), val, float(noise)


@njit(cache=True, nogil=True)
def _wing(i, track, t):
    a = b = i
    while a > 0 and i - a < WING and track[a - 1] == track[i] and t[a] - t[a - 1] < STEP + 0.1:
        a -= 1
    while b + 1 < len(t) and b - i < WING and track[b + 1] == track[i] and t[b + 1] - t[b] < STEP + 0.1:
        b += 1
    return a, b


@njit(cache=True, nogil=True)
def _solve(A, b, n):
    """Cholesky solve of a small symmetric system, in place. Returns ln det, or nan if not positive."""
    ld = 0.0
    for j in range(n):
        for k in range(j):
            A[j, j] -= A[j, k] * A[j, k]
        if not A[j, j] > 0:
            return np.nan
        A[j, j] = np.sqrt(A[j, j])
        ld += 2 * np.log(A[j, j])
        for i in range(j + 1, n):
            for k in range(j):
                A[i, j] -= A[i, k] * A[j, k]
            A[i, j] /= A[j, j]
    for i in range(n):
        for k in range(i):
            b[i] -= A[i, k] * b[k]
        b[i] /= A[i, i]
    for i in range(n - 1, -1, -1):
        for k in range(i + 1, n):
            b[i] -= A[k, i] * b[k]
        b[i] /= A[i, i]
    return ld


@njit(cache=True, nogil=True)
def _accumulate(a, b, la, lo, ground, start, air, nd, tab, H, g, off):
    """Add one flyover's normal equations for (east, north, start, air, ln f0 at `off`).

    The unknown pitch is removed from chi2 by the caller through its own column. Residuals are measured minus
    modelled with ln f0 = 0; returns (count, sum of squares), both weighted.
    """
    t, lat, lon, z, vx, vy, vz = nd
    first, val, noise = tab
    w = 1 / noise**2
    cl = np.cos(la)
    m, ss = 0, 0.0
    for j in range(a, b + 1):
        x, y, h = (lon[j] - lo) * EARTH_R * cl, (lat[j] - la) * EARTH_R, z[j] - ground
        r = np.sqrt(x * x + y * y + h * h)
        q = (t[j] + r / C - start - first) / CELL
        if not 0 <= q < len(val) - 1:
            continue
        k = int(q)
        slope = val[k + 1] - val[k]
        if not np.isfinite(slope):
            continue
        rr = (x * vx[j] + y * vy[j] + h * vz[j]) / r  # range rate
        f = 1 / (1 + rr / C)
        s = np.log(f)
        res = val[k] + (q - k) * slope - s
        slope /= CELL
        # derivatives of (model - measured)
        ds = -f / C / r
        jx = ds * (rr * x / r - vx[j]) + slope * x / r / C
        jy = ds * (rr * y / r - vy[j]) + slope * y / r / C
        J = (jx, jy, slope, s, 1.0)
        res -= air * s
        # noise grows where the curve is steep: a node's time is good to about 0.3 s
        u = w / (1 + (0.3 * slope) ** 2 * w)
        for p in range(5):
            P = p if p < 4 else off
            g[P] += u * res * J[p]
            for v in range(5):
                H[P, v if v < 4 else off] += u * J[p] * J[v]
        ss += u * res * res
        m += 1
    return m, ss


@njit(cache=True, nogil=True, fastmath={"nsz", "arcp", "contract", "afn"})
def _strip(a, b, i, off, nx, ny, ground, start, air, nd, tab):
    """Like `_accumulate`, for a listener `off` metres from node i along (nx, ny). Written out for speed.

    Unknowns: off, start, air, ln f0. Returns count, sum of squares, gradient (4) and normal matrix (10, by rows).
    """
    t, lat, lon, z, vx, vy, vz = nd
    first, val, noise = tab
    w = 1 / noise**2
    kx = EARTH_R * np.cos(lat[i])
    m, ss = 0, 0.0
    g0 = g1 = g2 = g3 = 0.0
    h00 = h10 = h11 = h20 = h21 = h22 = h30 = h31 = h32 = h33 = 0.0
    for j in range(a, b + 1):
        x, y, h = (lon[j] - lon[i]) * kx - off * nx, (lat[j] - lat[i]) * EARTH_R - off * ny, z[j] - ground
        r = np.sqrt(x * x + y * y + h * h)
        q = (t[j] + r / C - start - first) / CELL
        if not 0 <= q < len(val) - 1:
            continue
        k = int(q)
        slope = val[k + 1] - val[k]
        if np.isnan(slope):
            continue
        ir = 1 / r
        rr = (x * vx[j] + y * vy[j] + h * vz[j]) * ir
        f = 1 / (1 + rr / C)
        s = np.log(f)
        res = val[k] + (q - k) * slope - s - air * s
        slope /= CELL
        out = (x * nx + y * ny) * ir
        j0 = -f / C * ir * (rr * out - vx[j] * nx - vy[j] * ny) + slope * out / C
        u = w / (1 + (0.3 * slope) ** 2 * w)
        a0, a1, a2 = u * j0, u * slope, u * s
        g0 += a0 * res
        g1 += a1 * res
        g2 += a2 * res
        g3 += u * res
        h00 += a0 * j0
        h10 += a1 * j0
        h11 += a1 * slope
        h20 += a2 * j0
        h21 += a2 * slope
        h22 += a2 * s
        h30 += a0
        h31 += a1
        h32 += a2
        h33 += u
        ss += u * res * res
        m += 1
    return m, ss, (g0, g1, g2, g3), (h00, h10, h11, h20, h21, h22, h30, h31, h32, h33)


@njit(cache=True, nogil=True, fastmath={"nsz", "arcp", "contract", "afn"})
def _normal(a, b, la, lo, ground, start, air, nd, tab):
    """`_accumulate` without the gradient, for (east, north, start) with air and ln f0 integrated out."""
    t, lat, lon, z, vx, vy, vz = nd
    first, val, noise = tab
    w = 1 / noise**2
    kx = EARTH_R * np.cos(la)
    xx = xy = yy = xs = ys = ss = xa = ya = sa = xf = yf = sf = af = ff = 0.0
    aa = 1 / AIR_SD**2
    for j in range(a, b + 1):
        x, y, h = (lon[j] - lo) * kx, (lat[j] - la) * EARTH_R, z[j] - ground
        r = np.sqrt(x * x + y * y + h * h)
        q = (t[j] + r / C - start - first) / CELL
        if not 0 <= q < len(val) - 1:
            continue
        k = int(q)
        slope = (val[k + 1] - val[k]) / CELL
        if np.isnan(slope):
            continue
        ir = 1 / r
        rr = (x * vx[j] + y * vy[j] + h * vz[j]) * ir
        f = 1 / (1 + rr / C)
        s = np.log(f)
        x, y, ds = x * ir, y * ir, -f / C * ir
        jx, jy = ds * (rr * x - vx[j]) + slope * x / C, ds * (rr * y - vy[j]) + slope * y / C
        u = w / (1 + (0.3 * slope) ** 2 * w)
        ux, uy, us, ua = u * jx, u * jy, u * slope, u * s
        xx += ux * jx
        xy += ux * jy
        yy += uy * jy
        xs += us * jx
        ys += us * jy
        ss += us * slope
        xa += ua * jx
        ya += ua * jy
        sa += ua * slope
        aa += ua * s
        xf += ux
        yf += uy
        sf += us
        af += ua
        ff += u
    g = 1 / ff
    aa -= af * af * g
    xa, ya, sa = xa - xf * af * g, ya - yf * af * g, sa - sf * af * g
    g2 = 1 / aa
    return (
        xx - xf * xf * g - xa * xa * g2,
        xy - xf * yf * g - xa * ya * g2,
        yy - yf * yf * g - ya * ya * g2,
        xs - xf * sf * g - xa * sa * g2,
        ys - yf * sf * g - ya * sa * g2,
        ss - sf * sf * g - sa * sa * g2,
    )


@njit(cache=True, nogil=True)
def _inv3(m):
    """Inverse of a symmetric 3 by 3 matrix given as (00, 10, 11, 20, 21, 22)."""
    a, b, c, d, e, f = m
    A, B, D = c * f - e * e, d * e - b * f, b * e - c * d
    g = 1 / (a * A + b * B + d * D)
    return A * g, B * g, (a * f - d * d) * g, D * g, (b * d - a * e) * g, (a * c - b * b) * g


@njit(cache=True, nogil=True)
def _describe(a, b, la, lo, start, air, nx, ny, off, h0, room, nd, tab, zargs, row):
    """Write one patch: how chi2 grows as the listener or the start time moves away from its best value.

    row: lat, lon, start; the information matrix of (east, north, start) as (ee, en, nn, es, ns, ss), with pitch
    and air integrated out and room left for clock and path errors; half-widths of its box east and north, in
    radians; and how far along the track it may be used, in metres.
    """
    ground = elevation(np.degrees(la), np.degrees(lo), *zargs)
    m = _normal(a, b, la, lo, ground, start, air, nd, tab)
    # overhead, distance hardly changes with offset, so the quadratic form says too much or too little there
    wide = min(np.sqrt(off * off + 0.16 * (off * off + h0 * h0)) - off, 1500.0)
    loose, w = 1 / 1500.0**2, 1 / wide**2
    v = _inv3(
        (
            m[0] + w * nx * nx + loose,
            m[1] + w * nx * ny,
            m[2] + w * ny * ny + loose,
            m[3],
            m[4],
            m[5] + 1e-3,
        )
    )
    v = (v[0] + PLACE_SD**2, v[1], v[2] + PLACE_SD**2, v[3], v[4], v[5] + CLOCK_SD**2)
    across = 3.5 * np.sqrt(v[0] * nx * nx + 2 * v[1] * nx * ny + v[2] * ny * ny)
    row[0], row[1], row[2] = la, lo, start
    row[3], row[4], row[5], row[6], row[7], row[8] = _inv3(v)
    row[9] = (room * abs(ny) + across * abs(nx)) / EARTH_R / np.cos(la)
    row[10] = (room * abs(nx) + across * abs(ny)) / EARTH_R
    row[11] = room


@njit(cache=True, nogil=True)
def patches(idx, nd, track, tab, tau, d0, reach_d, limit, zargs, terr):
    """Where the listener can be if this flyover is the aircraft at each node, on either side.

    Rows, see `_describe`: lat, lon, start, information matrix, reach. The position is abeam the node.
    """
    t, lat, lon, z, vx, vy, vz = nd
    who = np.empty(4 * len(idx), np.int32)
    out = np.empty((4 * len(idx), 12))
    n = 0
    A, q = np.zeros((4, 4)), np.zeros(4)
    warm = np.zeros((2, 4))  # last solution on each side: node, offset, start minus node time, air
    warm[:, 0] = -9
    after = np.zeros(4)
    for i in idx:
        h0 = z[i] - terr[i]
        if h0 > reach_d or h0 < 30:
            continue
        a, b = _wing(i, track, t)
        if b - a < 3:
            continue
        vh = np.hypot(vx[i], vy[i])
        ux, uy = vx[i] / vh, vy[i] / vh
        for side in (-1.0, 1.0):
            nx, ny = side * uy, -side * ux
            last = warm[int(side > 0)]
            follow = last[0] == i - 1 and track[i - 1] == track[i]
            mirror = not follow and side > 0 and warm[0, 0] == i  # on a straight leg both sides look alike
            found = False
            after[0] = -9
            for cold in (False, True):  # first from a neighbouring solution, then, if that fails, from scratch
                if follow and not cold:
                    off, start, air = last[1], t[i] + last[2], last[3]
                elif mirror and not cold:
                    off, start, air = warm[0, 1], t[i] + warm[0, 2], warm[0, 3]
                elif cold:
                    off = np.sqrt(max(d0 * d0 - h0 * h0, (0.35 * d0) ** 2))
                    start = t[i] + np.hypot(off, h0) / C - tau
                    air = 0.0
                else:
                    continue
                chi2, prev, good = np.inf, np.inf, False
                for it in range(7):
                    la, lo = lat[i] + off * ny / EARTH_R, lon[i] + off * nx / EARTH_R / np.cos(lat[i])
                    ground = elevation(np.degrees(la), np.degrees(lo), *zargs)
                    m, ss, gg, hh = _strip(a, b, i, off, nx, ny, ground, start, air, nd, tab)
                    if m < 4:
                        good = False
                        break
                    q[0], q[1], q[2], q[3] = gg
                    A[0, 0], A[1, 0], A[1, 1], A[2, 0], A[2, 1], A[2, 2], A[3, 0], A[3, 1], A[3, 2], A[3, 3] = hh
                    A[2, 2] += 1 / AIR_SD**2
                    q[2] -= air / AIR_SD**2
                    A[0, 0] += 1e-8
                    q0, q1, q2, q3 = q
                    if not _solve(A, q, 4) > -1e9:
                        good = False
                        break
                    pred = ss + (air / AIR_SD) ** 2 - (q0 * q[0] + q1 * q[1] + q2 * q[2] + q3 * q[3])
                    good = True
                    chi2 = pred
                    if it >= 1 and pred > (10 if it > 1 else 30) * limit:
                        break
                    step = min(1.0, 0.5 * max(off, 200.0) / (abs(q[0]) + 1e-9), 8.0 / (abs(q[1]) + 1e-9))
                    new = max(off + step * q[0], 0.0)
                    start += step * q[1]
                    air += step * q[2]
                    moved = abs(new - off)
                    off = new
                    if step == 1.0 and moved < 0.03 * max(off, 200.0) and (abs(prev - pred) < 0.3 or abs(q[1]) < 0.3):
                        break
                    prev = pred
                odd = abs(start - (t[i] + np.hypot(off, h0) / C - tau))
                if not good or chi2 > limit or odd > TCA_REACH:
                    continue
                la, lo = lat[i] + off * ny / EARTH_R, lon[i] + off * nx / EARTH_R / np.cos(lat[i])
                if cold and found and abs(out[n - 1, 2] - start) < 1.5 and abs(out[n - 1, 0] - la) < 100 / EARTH_R:
                    break  # the same solution again
                found = True
                who[n] = i
                turn = 0.0  # turn rate, from the neighbours' headings
                if a < i < b:
                    turn = (vx[i + 1] * vy[i - 1] - vy[i + 1] * vx[i - 1]) / (vh * vh) / (2 * STEP)
                # abeam lines of neighbouring nodes close up inside a turn and spread outside it
                spread = 1 - turn * side * off / vh
                room = ALONG * vh * min(max(spread, 0.3), 3.0)
                _describe(a, b, la, lo, start, air, nx, ny, off, h0, room, nd, tab, zargs, out[n])
                n += 1
                if odd < 5:
                    if off > 0:
                        after[0], after[1], after[2], after[3] = i, off, start - t[i], air
                    break  # otherwise the fit may have slid to a side solution, so start afresh too
            last[:] = after
    return who[:n].copy(), out[:n].copy()


@njit(cache=True, nogil=True)
def joint(nodes, la0, lo0, s0, nd, track, tabs, zargs):
    """Fit one listener and start time to several flyovers at once, each on its own aircraft node.

    Unknowns: east, north, start, air, then ln f0 and a clock error for each flyover.
    Returns chi2, lat, lon, start. chi2 is inf if the fit fails.
    """
    k = len(nodes)
    n = 4 + 2 * k
    H, g = np.zeros((n, n)), np.zeros(n)
    sh = np.zeros(k)
    x = y = ds = air = 0.0
    cl = np.cos(la0)
    chi2 = prev = np.inf
    out = (np.inf, la0, lo0, s0)
    h5, g5 = np.zeros((5, 5)), np.zeros(5)
    for it in range(6):
        la, lo = la0 + y / EARTH_R, lo0 + x / EARTH_R / cl
        ground = elevation(np.degrees(la), np.degrees(lo), *zargs)
        H[:] = 0
        g[:] = 0
        ss = 0.0
        for e in range(k):
            a, b = _wing(nodes[e], track, nd[0])
            h5[:] = 0
            g5[:] = 0
            m, s2 = _accumulate(a, b, la, lo, ground, s0 + ds + sh[e], air, nd, tabs[e], h5, g5, 4)
            if m < 4:
                return out
            ss += s2
            f, c = 4 + 2 * e, 5 + 2 * e
            for p in range(4):
                g[p] += g5[p]
                for q in range(4):
                    H[p, q] += h5[p, q]
                H[f, p] += h5[4, p]
                H[c, p] += h5[2, p]
            g[f] += g5[4]
            g[c] += g5[2]
            H[f, f] += h5[4, 4]
            H[c, c] += h5[2, 2] + 1 / CLOCK_SD**2
            H[c, f] += h5[2, 4]
            g[c] -= sh[e] / CLOCK_SD**2
            ss += (sh[e] / CLOCK_SD) ** 2
        for p, sd, val in ((0, 1500.0, x), (1, 1500.0, y), (3, AIR_SD, air)):
            H[p, p] += 1 / sd**2
            g[p] -= val / sd**2
            ss += (val / sd) ** 2
        g0 = g.copy()
        if not _solve(H, g, n) > -1e9:
            return out
        pred = ss - np.dot(g0, g)
        if it >= 1 and pred > 400:
            return out
        r = np.hypot(g[0], g[1])
        step = min(1.0, 600.0 / (r + 1e-9), 6.0 / (abs(g[2]) + 1e-9))
        x += step * g[0]
        y += step * g[1]
        ds += step * g[2]
        air += step * g[3]
        for e in range(k):
            sh[e] += step * g[5 + 2 * e]
        chi2 = pred
        out = (chi2, la0 + y / EARTH_R, lo0 + x / EARTH_R / cl, s0 + ds)
        if step == 1.0 and abs(prev - pred) < 0.3 and r < 30:
            break
        prev = pred
    return out


@njit(cache=True, nogil=True)
def _meet(pa, pb):
    """Combine two patches: chi2 of their disagreement and the (lat, lon, start) they agree on."""
    cl = np.cos(pa[0])
    X, Y, S = (pb[1] - pa[1]) * EARTH_R * cl, (pb[0] - pa[0]) * EARTH_R, pb[2] - pa[2]
    q0 = pb[3] * X + pb[4] * Y + pb[6] * S
    q1 = pb[4] * X + pb[5] * Y + pb[7] * S
    q2 = pb[6] * X + pb[7] * Y + pb[8] * S
    v = _inv3((pa[3] + pb[3], pa[4] + pb[4], pa[5] + pb[5], pa[6] + pb[6], pa[7] + pb[7], pa[8] + pb[8]))
    x = v[0] * q0 + v[1] * q1 + v[3] * q2
    y = v[1] * q0 + v[2] * q1 + v[4] * q2
    s = v[3] * q0 + v[4] * q1 + v[5] * q2
    chi2 = q0 * X + q1 * Y + q2 * S - (q0 * x + q1 * y + q2 * s)
    return chi2, pa[0] + y / EARTH_R, pa[1] + x / EARTH_R / cl, pa[2] + s


@njit(cache=True, nogil=True)
def _off(lat, lon, start, p):
    """chi2 of one patch for a given spot and start time."""
    x, y, s = (lon - p[1]) * EARTH_R * np.cos(lat), (lat - p[0]) * EARTH_R, start - p[2]
    return p[3] * x * x + p[5] * y * y + p[8] * s * s + 2 * (p[4] * x * y + p[6] * x * s + p[7] * y * s)


@njit(cache=True, nogil=True)
def _beyond(lat, lon, i, p, nd):
    """Is this spot further along the track of node i than its patch p covers?"""
    x = (lon - p[1]) * EARTH_R * np.cos(lat)
    y = (lat - p[0]) * EARTH_R
    return abs(x * nd[4][i] + y * nd[5][i]) > p[11] * np.sqrt(nd[4][i] ** 2 + nd[5][i] ** 2)


@njit(cache=True, nogil=True)
def _key(ts, cy, cx):
    return (np.int64(ts) * 40000 + cy) * 80000 + cx


@njit(cache=True, nogil=True)
def _slot(key, mask):
    return ((key ^ (key >> 21)) * 2654435761 >> 7) & mask


@njit(cache=True, nogil=True)
def _table(P):
    """Bucket the patches by start-time bin and every ground cell their box touches."""
    n = 0
    raw, who = np.empty(4 * len(P) + 16, np.int64), np.empty(4 * len(P) + 16, np.int64)
    for r in range(len(P)):
        ts = int(P[r, 2] // START_BIN)
        for cy in range(int((P[r, 0] + 2 - P[r, 10]) / GRID), int((P[r, 0] + 2 + P[r, 10]) / GRID) + 1):
            for cx in range(int((P[r, 1] + 4 - P[r, 9]) / GRID), int((P[r, 1] + 4 + P[r, 9]) / GRID) + 1):
                if n == len(raw):
                    raw, who = np.append(raw, np.empty(n, np.int64)), np.append(who, np.empty(n, np.int64))
                raw[n], who[n] = _key(ts, cy, cx), r
                n += 1
    size = 1 << int(np.ceil(np.log2(max(n, 8) * 2)))
    first = np.zeros(size + 1, np.int64)
    for q in range(n):
        first[_slot(raw[q], size - 1) + 1] += 1
    first = np.cumsum(first)
    fill = first[:-1].copy()
    ids, keys = np.empty(n, np.int64), np.empty(n, np.int64)
    for q in range(n):
        h = _slot(raw[q], size - 1)
        ids[fill[h]], keys[fill[h]] = who[q], raw[q]
        fill[h] += 1
    return first, ids, keys


@njit(cache=True, nogil=True)
def meetings(k, who, P, nd, track, tabs, s0, s1, limit2, limit3, zargs):
    """All pairs (and pairs completed by further flyovers) whose first patch starts in [s0, s1).

    who[j], P[j]: patches of flyover j. Rows: chi2, start, lat, lon, node per flyover (-1 if none).
    """
    out = np.empty((1024, 4 + k))
    n = 0
    tested = 0
    tables = [_table(p) for p in P]
    pick = np.empty(256, np.int64)
    for a in range(k):
        for b in range(a + 1, k):
            A, B = P[a], P[b]
            first, ids, keys = tables[b]
            for r in range(len(A)):
                if not s0 <= A[r, 2] < s1:
                    continue
                i = who[a][r]
                y0, x0 = A[r, 0] + 2 - A[r, 10], A[r, 1] + 4 - A[r, 9]
                y1, x1 = A[r, 0] + 2 + A[r, 10], A[r, 1] + 4 + A[r, 9]
                sb = int(A[r, 2] // START_BIN)
                cells = (int(y1 / GRID) - int(y0 / GRID) + 1) * (int(x1 / GRID) - int(x0 / GRID) + 1)
                for step in range(3 * cells):
                    ts = sb - 1 + step // cells
                    cy = int(y0 / GRID) + (step % cells) // (int(x1 / GRID) - int(x0 / GRID) + 1)
                    cx = int(x0 / GRID) + (step % cells) % (int(x1 / GRID) - int(x0 / GRID) + 1)
                    key = _key(ts, cy, cx)
                    h = _slot(key, len(first) - 2)
                    for p in range(first[h], first[h + 1]):
                        if keys[p] != key:
                            continue
                        u = ids[p]
                        dy, dx = B[u, 0] - A[r, 0], B[u, 1] - A[r, 1]
                        if abs(dy) > A[r, 10] + B[u, 10] or abs(dx) > A[r, 9] + B[u, 9]:
                            continue
                        if abs(A[r, 2] - B[u, 2]) > START_BIN:
                            continue
                        # both boxes may share several cells: count the pair only in the first shared one
                        if cy != int(max(y0, B[u, 0] + 2 - B[u, 10]) / GRID):
                            continue
                        if cx != int(max(x0, B[u, 1] + 4 - B[u, 9]) / GRID):
                            continue
                        j = who[b][u]
                        if track[j] == track[i] and abs(nd[0][j] - nd[0][i]) < 30:
                            continue
                        c2, la, lo, s = _meet(A[r], B[u])
                        if c2 > limit2 or _beyond(la, lo, i, A[r], nd) or _beyond(la, lo, j, B[u], nd):
                            continue
                        nodes = np.array([i, j])
                        tested += 1
                        c2, la, lo, s = joint(nodes, la, lo, s, nd, track, (tabs[a], tabs[b]), zargs)
                        if c2 > limit3:
                            continue
                        row = np.full(4 + k, -1.0)
                        row[0], row[1], row[2], row[3] = c2, s, la, lo
                        row[4 + a], row[4 + b] = i, j
                        for c in range(k):
                            if c == a or c == b:
                                continue
                            Q = P[c]
                            m = 0
                            fc, ic, kc = tables[c]
                            cy, cx = int((la + 2) / GRID), int((lo + 4) / GRID)
                            sc = int(s // START_BIN)
                            for tc in range(sc - 1, sc + 2):
                                hk = _key(tc, cy, cx)
                                hh = _slot(hk, len(fc) - 2)
                                for z in range(fc[hh], fc[hh + 1]):
                                    if kc[z] != hk:
                                        continue
                                    w = ic[z]
                                    f = who[c][w]
                                    if m >= len(pick) or _off(la, lo, s, Q[w]) > 3 * limit2:
                                        continue
                                    if _beyond(la, lo, f, Q[w], nd):
                                        continue
                                    pick[m] = f
                                    m += 1
                            top = limit3 + 12.0
                            for z in range(m):
                                three = np.array([i, j, pick[z]])
                                d2, a3, o3, s3 = joint(three, la, lo, s, nd, track, (tabs[a], tabs[b], tabs[c]), zargs)
                                if d2 < top:
                                    top = d2
                                    row[0], row[1], row[2], row[3] = d2, s3, a3, o3
                                    row[4 + c] = pick[z]
                        if n == len(out):
                            bigger = np.empty((2 * n, 4 + k))
                            bigger[:n] = out
                            out = bigger
                        out[n] = row
                        n += 1
    return out[:n].copy(), tested


@njit(cache=True, nogil=True)
def occupied(idx, start, nd, cell_m, s0, bins, grid):
    """Mark the coarse (start, lat, lon) cells where an aircraft could give this flyover."""
    ny, nx = grid.shape[1], grid.shape[2]
    for r in range(len(idx)):
        a = int((start[r] - s0) // OCC_BIN)
        if 0 <= a < bins:
            i = idx[r]
            grid[a, int((nd[1][i] + 2) * EARTH_R / cell_m) % ny, int((nd[2][i] + 4) * EARTH_R / cell_m) % nx] = True


@njit(cache=True, nogil=True)
def with_partner(idx, start, nd, cell_m, s0, bins, grid):
    """Nodes with an occupied cell of another flyover next to them. The grid wraps, which only keeps more."""
    ny, nx = grid.shape[1], grid.shape[2]
    keep = np.zeros(len(idx), np.bool_)
    for r in range(len(idx)):
        i = idx[r]
        a = int((start[r] - s0) // OCC_BIN)
        y, x = int((nd[1][i] + 2) * EARTH_R / cell_m), int((nd[2][i] + 4) * EARTH_R / cell_m)
        w = int(np.ceil(1 / np.cos(nd[1][i])))
        for ts in range(max(a - 1, 0), min(a + 2, bins)):
            for cy in range(y - 1, y + 2):
                for cx in range(x - w, x + w + 1):
                    if grid[ts, cy % ny, cx % nx]:
                        keep[r] = True
                        break
                if keep[r]:
                    break
            if keep[r]:
                break
    return keep


def search(events, spread, nodes, height, args, noise, t0, t1, allowed=None, threads=4, limits=(25.0, 16.0, 40.0)):
    """Every multi-aircraft hypothesis with a start time in [t0, t1].

    spread: per flyover, (sd of speed, sd of ln distance) of its straight-pass fit.
    height: ground elevation under each node. allowed: optional mask of nodes near the place hint.
    Works through start time in slabs, so memory depends on one slab, not on the window.
    Returns rows of chi2, start, lat, lon, node per flyover, and counts of what each step kept.
    """
    n, k = nodes, len(events)
    nd = (n.t, n.lat, n.lon, n.z, n.vx, n.vy, n.vz)
    speed = np.sqrt(n.vx**2 + n.vy**2 + n.vz**2)
    agl = n.z - height
    tabs = tuple(curve_table(e, sd, 0.003) for e, sd in zip(events, noise, strict=True))
    reach = [min(e.d * np.exp(3 * s[1]), 12000.0) for e, s in zip(events, spread, strict=True)]
    edges = np.arange(t0, t1 + SLAB, SLAB)
    pad = START_BIN + 1.0
    idx, begin = [], []
    for e, s, far in zip(events, spread, reach, strict=True):
        ok = (n.t > t0 + e.tca - far / C - 40) & (n.t < t1 + e.tca + 40) & (agl > 30) & (agl < far)
        ok &= np.abs(speed - e.v) < 3.3 * s[0]
        if allowed is not None:
            ok &= allowed
        i = np.flatnonzero(ok).astype(np.int64)
        i = i[np.argsort((n.t[i] - t0) // SLAB, kind="stable")]  # track order is kept inside a slab
        idx.append(i)
        begin.append(np.searchsorted((n.t[i] - t0) // SLAB, np.arange(-20, len(edges) + 40)))
    cell_m = max(a + b for x, a in enumerate(reach) for b in reach[x + 1 :]) + 1000.0

    def slab(m):
        s0, s1 = edges[m], min(edges[m] + SLAB, t1)
        if s1 <= s0:
            return None
        near, starts = [], []
        for j, e in enumerate(events):
            lo_t, hi_t = s0 - pad + e.tca - reach[j] / C - TCA_REACH, s1 + pad + e.tca + TCA_REACH
            a, b = int((lo_t - t0) // SLAB) + 20, int((hi_t - t0) // SLAB) + 21
            i = idx[j][begin[j][a] : begin[j][b]]
            i = i[(n.t[i] > lo_t) & (n.t[i] < hi_t)]
            near.append(np.sort(i))
            starts.append(n.t[near[j]] + 0.5 * reach[j] / C - e.tca)
        first = min(float(s.min()) if len(s) else s0 for s in starts)
        bins = int((max(float(s.max()) if len(s) else s1 for s in starts) - first) // OCC_BIN) + 1
        grids = []
        for i, s in zip(near, starts, strict=True):
            g = np.zeros((bins, 256, 256), np.bool_)
            occupied(i, s, nd, cell_m, first, bins, g)
            grids.append(g)
        who, P, kept = [], [], 0
        for j, e in enumerate(events):
            other = np.zeros_like(grids[0])
            for q in range(k):
                if q != j:
                    other |= grids[q]
            i = near[j][with_partner(near[j], starts[j], nd, cell_m, first, bins, other)]
            kept += len(i)
            w, p = patches(i, nd, n.track, tabs[j], e.tca, e.d, reach[j], limits[0], args, height)
            who.append(w)
            P.append(p)
        rows, tested = meetings(k, tuple(who), tuple(P), nd, n.track, tabs, s0, s1, limits[1], limits[2], args)
        return rows, np.array([sum(map(len, near)), kept, sum(map(len, P)), tested, len(rows)])

    with ThreadPoolExecutor(threads) as ex:
        got = [g for g in ex.map(slab, range(len(edges))) if g is not None]
    return np.concatenate([g[0] for g in got]), sum(g[1] for g in got)
