"""Put the pieces together: from measured flyovers and soft hints to a ranked probability map."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import get_num_threads, njit, prange

from . import patches as pa
from . import search as se
from .places import distance
from .score import evidence, reference
from .tracks import STEP, path_about
from .turns import in_turn

# How far real passes stray from the straight-pass fit (turns, climbs, wind), as a covariance of
# (tca, v, ln d) for a typical pass. Measured on simulated passes from 23 and 24 December 2026,
# days M0 does not test on. Passes that fit a straight line badly get proportionally more.
SYSTEMATIC = np.array([[1.3**2, 0, 0], [0, 4.0**2, 0.8 * 4.0 * 0.17], [0, 0.8 * 4.0 * 0.17, 0.17**2]])
# "Heard, but missing from ADS-B": one such pass every five hours, any speed over a 100 m/s span,
# any distance over three e-folds.
LN_MISSING = float(np.log(0.2 / 3600 / 100 / 3))
LN_UNKNOWN_TYPE = float(np.log(0.3))
INFLATE = 1.3  # frame noise is widened to cover path and wind errors the model lacks
PATH_NOISE = 0.006  # and by this much of the pitch, for small errors in the published path
BLUR = 40.0  # m, floor on position error
# Expected number of hypotheses scored with exact curves per question, for one flyover and for more.
MAX_EXACT = {True: 4000, False: 60000}


@dataclass
class Answer:
    lat: np.ndarray  # ranked spots
    lon: np.ndarray
    mass: np.ndarray  # posterior probability of each spot
    node: np.ndarray  # aircraft node matched to each flyover, -1 for none
    count: np.ndarray  # how many similar spots each entry stands for (1 unless subsampled)
    area50: float  # km2
    area90: float
    nothing: float  # probability left on "no aircraft in the data explains this"
    confidence: float  # probability within 1 km of the first spot
    level90: float  # probability density (per m2) at the edge of the 90% region


def straight_pass_error(e):
    """Covariance of (tca, v, ln d) including how badly the curve fits a straight pass."""
    misfit = max(e.chi2 / max(len(e.t) - 4, 1) - e.sd**2, 0) / np.mean(e.f) ** 2
    scale = np.clip(misfit / 0.0032**2, 0.6, 6.0)
    seen = min(e.tca - e.t[0], e.t[-1] - e.tca) * e.v / e.d
    if seen < 1:  # cut off before the pitch settles, so speed and distance are poorly tied down
        scale *= 2
    return e.cov + SYSTEMATIC * scale


def _prior(when, where, start, lat, lon, slack=0.0, chunk=1 << 20):
    """Indices of the entries the hints allow, and their ln prior. Works in chunks to save memory."""
    idx, val = [], []
    for a in range(0, len(start), chunk):
        s = start[a : a + chunk].astype(np.float64)
        i = np.flatnonzero(np.abs(s - when.centre) <= when.half + slack)
        s = np.clip(s[i], when.centre - when.half, when.centre + when.half)
        p = when.ln(s) + where.ln(lat[a + i].astype(np.float64), lon[a + i].astype(np.float64))
        ok = np.isfinite(p)
        idx.append(a + i[ok])
        val.append(p[ok])
    return (np.concatenate(idx), np.concatenate(val)) if idx else (np.empty(0, np.int64), np.empty(0))


def _noise(e):
    """Frame noise in Hz, widened for what the model leaves out."""
    return float(np.hypot(INFLATE * e.sd, PATH_NOISE * np.exp(np.mean(np.log(e.f)))))


def _frames(events):
    m = max(len(e.t) for e in events)
    tq, lf = np.zeros((len(events), m)), np.zeros((len(events), m))
    for i, e in enumerate(events):
        tq[i, : len(e.t)], lf[i, : len(e.t)] = e.t, np.log(e.f)
    sd = np.array([_noise(e) / np.exp(np.mean(np.log(e.f))) for e in events])
    return tq, lf, np.array([len(e.t) for e in events]), sd


@in_turn
@njit(parallel=True, cache=True)
def _exact(hyp, start, lat, lon, track, nd, tq, lf, nq, sd, lnk, ln_missing, zargs):
    """Exact-curve log evidence for each row of hyp (node per event, -1 = not in the data)."""
    out = np.full((len(hyp), 7), np.nan)  # ln evidence, x, y, start correction, cov xx, xy, yy
    out[:, 0] = -np.inf
    for r in prange(len(hyp)):
        ev = np.flatnonzero(hyp[r] >= 0)
        te, pos = np.zeros((len(ev), 340)), np.zeros((len(ev), 340, 3))
        npos = np.zeros(len(ev), np.int64)
        base = 0.0
        for a, e in enumerate(ev):
            T, P = path_about(hyp[r, e], track, nd[0], nd[1], nd[2], nd[3], lat[r], lon[r], 28, 20)
            npos[a] = len(T)
            te[a, : len(T)] = T - start[r]
            pos[a, : len(T)] = P
            base += lnk[e]
        if npos.min() < 15:
            continue
        ok, le, x, y, s, cxx, cxy, cyy, _ = evidence(
            te, pos, npos, tq[ev], lf[ev], nq[ev], sd[ev], lat[r], lon[r], start[r], 0.0, 0.0, len(ev) > 1, zargs
        )
        if ok and np.hypot(x, y) < 4000:
            out[r] = np.array([le - base + ln_missing * (hyp.shape[1] - len(ev)), x, y, s, cxx, cxy, cyy])
    return out


class Locator:
    """Holds flight tracks and terrain; build candidates once, then ask with different hints."""

    def __init__(self, nodes, terrain):
        self.nodes, self.terrain = nodes, terrain
        n = nodes
        self.nd = (n.t, n.lat, n.lon, n.z, n.vx, n.vy, n.vz)
        self.speed = np.sqrt(n.vx**2 + n.vy**2 + n.vz**2)
        self.ground = terrain(np.degrees(n.lat), np.degrees(n.lon)).astype(np.float32)

    def candidates(self, events, t0, t1, where=None, threads=None):
        """Every tile (one flyover) or multi-aircraft hypothesis for start times in [t0, t1].

        where: place hint. Aircraft that cannot be heard from inside it are left out from the start, so later
        questions must stay inside the same hint.
        """
        n, k = self.nodes, len(events)
        cov = [straight_pass_error(e) for e in events]
        P = [np.linalg.inv(c) for c in cov]
        par = [
            (e.tca, e.v, float(np.log(e.d)), p, float(np.sqrt(c[0, 0])), float(np.sqrt(c[2, 2])))
            for e, p, c in zip(events, P, cov, strict=True)
        ]
        lnorm = [-1.5 * np.log(2 * np.pi) - 0.5 * np.linalg.slogdet(c)[1] for c in cov]
        far = max(e.d * np.exp(3 * p[5]) for e, p in zip(events, par, strict=True))
        near = np.ones(len(n), bool) if where is None else where.near(n.lat, n.lon, far + 1000.0)
        idx = [
            np.flatnonzero(
                near
                & (np.abs(self.speed - e.v) < 2.7 * np.sqrt(c[1, 1]))
                & (n.t > t0 + e.tca - 30)
                & (n.t < t1 + e.tca + 5)
            )
            for e, c in zip(events, cov, strict=True)
        ]
        self.events, self.k = events, k
        self.tiles = []
        for j in range(k):
            # single-tile integrals leave the timing free, so drop that one normalisation term
            lt = lnorm[j] + 0.5 * np.log(2 * np.pi * cov[j][0, 0])
            thin = 1 if k == 1 else 8  # with several flyovers this is only a diffuse background
            who, r = se.single_tiles(
                idx[j][::thin], self.nd, par[j][0], par[j][1], par[j][2], P[j], lt, self.terrain.args
            )
            r[:, 0] += np.where(n.known[who], 0, LN_UNKNOWN_TYPE).astype(np.float32) + np.float32(np.log(STEP * thin))
            r[:, 4] *= thin
            self.tiles.append((who, r))
        if k == 1:
            who, r = self.tiles[0]
            self.hyp = who[:, None]
            self.lw, self.start, self.lat, self.lon = r[:, 0], r[:, 1], r[:, 2], r[:, 3]
            return self._reset()
        rows, self.counts = pa.search(
            events, [tuple(np.sqrt(np.diag(c)[1:])) for c in cov], n, self.ground,
            self.terrain.args, [_noise(e) for e in events], t0, t1, near, threads or get_num_threads(),
        )  # fmt: skip
        H = rows[:, 4:].astype(np.int64)
        # what the exact score gains on a curve that a straight pass fits badly
        bent = np.array([0.5 * max(e.chi2 / _noise(e) ** 2 - len(e.t), 0) for e in events])
        lw = -0.5 * rows[:, 0] + np.where(H >= 0, np.array(lnorm) + bent, LN_MISSING).sum(1)
        S = np.c_[lw, rows[:, 1:4]]
        if len(H):  # neighbouring nodes of the same passes are one hypothesis
            o = np.argsort(-S[:, 0])
            H, S = H[o], S[o]
            tr = np.where(H >= 0, n.track[H], -1)
            when = np.where(H >= 0, n.t[H] // 60, -1).astype(np.int64)
            spot = np.round(S[:, 2:] * [6371008.8, 6371008.8 * 0.78] / 300).astype(np.int64)
            _, first = np.unique(np.c_[tr, when, spot], axis=0, return_index=True)
            H, S = H[np.sort(first)], S[np.sort(first)]
        self.hyp = H
        self.lw, self.start, self.lat, self.lon = S[:, 0], S[:, 1], S[:, 2], S[:, 3]
        return self._reset()

    def _reset(self):
        n = len(self.hyp)
        self.draw = np.random.default_rng(0).random(n)  # fixed, so narrower hints reuse earlier scores
        self.done = np.zeros(n, bool)
        self.res = np.zeros((n, 7))  # untouched rows cost no memory
        self.at = np.zeros((n, 2))
        return self

    def _exactly(self, i):
        """Exact-curve results for hypotheses i, computed once each. They do not depend on the hints."""
        new = i[~self.done[i]]
        if len(new):
            r, la, lo = self._score(
                self.hyp[new].astype(np.int64),
                *(x[new].astype(np.float64) for x in (self.start, self.lat, self.lon)),
            )
            self.res[new], self.at[new, 0], self.at[new, 1] = r, la, lo
            self.done[new] = True
        return self.res[i], self.at[i, 0], self.at[i, 1]

    def _score(self, hyp, start, lat, lon):
        tq, lf, nq, sd = _frames(self.events)
        lnk = np.array([reference(e, _noise(e)) for e in self.events])
        r = _exact(hyp, start, lat, lon, self.nodes.track, self.nd, tq, lf, nq, sd, lnk, LN_MISSING, self.terrain.args)
        known = np.where(hyp >= 0, self.nodes.known[hyp], True)
        r[:, 0] += LN_UNKNOWN_TYPE * (~known).sum(1)
        r[~np.isfinite(r[:, 0]), 0] = -np.inf
        la = lat + np.nan_to_num(r[:, 2]) / 6371008.8
        lo = lon + np.nan_to_num(r[:, 1]) / 6371008.8 / np.cos(lat)
        return r, la, lo

    def ask(self, when, where, probe=None):
        """Posterior for one pair of hints. probe = (lat, lon): also return the density there."""
        k = self.k
        one = k == 1
        hyp, lw, start, lat, lon = self.hyp, self.lw, self.start, self.lat, self.lon
        use, lp = _prior(when, where, start, lat, lon, when.half * 0.02 + 5)
        near = use[distance(lat[use], lon[use], *probe) < 3000] if probe else None
        a = lw[use] + lp
        # Keep every strong hypothesis; keep weaker ones with a known probability and reweight them.
        q = np.ones(len(use))
        if len(use) > MAX_EXACT[one]:
            r = np.exp(0.5 * (a - a.max())) + 1e-6
            lo_c, hi_c = 0.0, 1e12
            for _ in range(80):
                c = np.sqrt(max(lo_c, 1e-12) * hi_c)
                if np.minimum(1, c * r).sum() > MAX_EXACT[one]:
                    hi_c = c
                else:
                    lo_c = c
            q = np.minimum(1, c * r)
        take = self.draw[use] < q
        use, q = use[take], q[take]
        res, la, lo = self._exactly(use)
        st = start[use] + np.nan_to_num(res[:, 3])
        edge = np.clip(st, when.centre - when.half, when.centre + when.half)
        pt = when.ln(edge) - 0.5 * (st - edge) ** 2
        pp = where.ln(la, lo)
        le = res[:, 0] + pt + pp + (np.log(STEP) if one else 0)
        ok = np.isfinite(le)
        use, q, res, la, lo, le = use[ok], q[ok], res[ok], la[ok], lo[ok], le[ok]
        if not one and len(use):  # different starting tiles that converged to the same spot are one hypothesis
            o = np.argsort(-le, kind="stable")
            tr = np.where(hyp[use] >= 0, self.nodes.track[hyp[use]], -1)
            here = np.c_[tr, np.round(la * 6371008.8 / 200), np.round(lo * np.cos(la) * 6371008.8 / 200)].astype(
                np.int64
            )
            o = np.sort(o[np.unique(here[o], axis=0, return_index=True)[1]])
            use, q, res, la, lo, le = use[o], q[o], res[o], la[o], lo[o], le[o]
        C = res[:, 4:7] + np.array([BLUR**2, 0, BLUR**2])
        # Everything below is relative to `top` to avoid underflow.
        ln_none = LN_MISSING * k
        diffuse = []
        if not one:  # exactly one flyover explained by data, the rest missing
            for who, T in self.tiles:
                f, p = _prior(when, where, T[:, 1], T[:, 2], T[:, 3])
                area = STEP * self.speed[who[f]] * np.sqrt(2 * np.pi) * T[f, 4]
                close = distance(T[f, 2], T[f, 3], *probe) < 400 if probe else np.zeros(len(f), bool)
                diffuse.append((p + T[f, 0] + LN_MISSING * (k - 1), area, close))
        dl = np.concatenate([d[0] for d in diffuse]) if diffuse else np.empty(0)
        da = np.concatenate([d[1] for d in diffuse]) if diffuse else np.empty(0)
        top = max([ln_none, *(x.max() for x in (le, dl) if len(x))])
        w = np.exp(le - top)
        dw = np.exp(dl - top)
        none = np.exp(ln_none - top)
        total = (w / q).sum() + dw.sum() + none
        # Region: list (density, probability, area) elements, take the densest first.
        els = []
        det = np.sqrt(C[:, 0] * C[:, 2] - C[:, 1] ** 2)
        if one:
            i = hyp[use, 0]
            vx, vy = self.nodes.vx[i], self.nodes.vy[i]
            vh = np.hypot(vx, vy)
            nx, ny = vy / vh, -vx / vh
            s = np.sqrt(C[:, 0] * nx**2 + 2 * C[:, 1] * nx * ny + C[:, 2] * ny**2)
            for u in np.arange(-2.75, 2.8, 0.5):
                g = np.exp(-0.5 * u * u) / 2.5066 * 0.5
                els.append((w * g / (0.5 * s * vh * STEP), w * g / q, 0.5 * s * vh * STEP / q))
        else:
            for r0 in np.arange(0, 12, 0.75):
                g = np.exp(-r0 / 2) - np.exp(-(r0 + 0.75) / 2)
                area = np.pi * det * 0.75
                els.append((w * g / area, w * g / q, area / q))
            els.append((dw / da, dw, da))
        els.append((np.array([none / where.area]), np.array([none]), np.array([where.area])))
        den, pr, ar = (np.concatenate([e[j] for e in els]) for j in range(3))
        o = np.argsort(-den)
        cp = np.cumsum(pr[o]) / total
        ca = np.cumsum(ar[o])

        def area(level):
            j = min(np.searchsorted(cp, level), len(cp) - 1)
            before = ca[j - 1] if j else 0.0
            p0 = cp[j - 1] if j else 0.0
            frac = np.clip((level - p0) / max(cp[j] - p0, 1e-12), 0, 1)
            return min(before + frac * ar[o][j], where.area) / 1e6, den[o][j]

        a50, _ = area(0.5)
        a90, lev = area(0.9)
        order = np.argsort(-(w / (self.speed[hyp[use, 0]] if one else 1)))
        conf = 0.0
        if len(order):
            first = order[0]
            conf = float((w / q)[distance(la, lo, la[first], lo[first]) < 1000].sum() / total)
        ans = Answer(
            la[order], lo[order], (w / total)[order], hyp[use][order], (1 / q)[order],
            a50, a90, none / total, conf, lev / total
        )  # fmt: skip
        if probe is None:
            return ans
        # Density at a given point, from every hypothesis near it (not only the sampled ones).
        dens = none / where.area
        if len(near):
            r, nla, nlo = self._exactly(near)
            st = start[near] + np.nan_to_num(r[:, 3])
            edge = np.clip(st, when.centre - when.half, when.centre + when.half)
            l2 = r[:, 0] + when.ln(edge) - 0.5 * (st - edge) ** 2 + where.ln(nla, nlo) + (np.log(STEP) if one else 0)
            g = np.isfinite(l2)
            r, nla, nlo, l2 = r[g], nla[g], nlo[g], l2[g]
            xx, xy, yy = r[:, 4] + BLUR**2, r[:, 5], r[:, 6] + BLUR**2
            if one:  # tiles are STEP seconds apart along the track; smooth over one tile
                i = hyp[near, 0][g]
                xx, xy, yy = (
                    xx + (2 * self.nodes.vx[i]) ** 2,
                    xy + 4 * self.nodes.vx[i] * self.nodes.vy[i],
                    yy + (2 * self.nodes.vy[i]) ** 2,
                )
            dx = (probe[1] - nlo) * 6371008.8 * np.cos(probe[0])
            dy = (probe[0] - nla) * 6371008.8
            D = xx * yy - xy * xy
            m = (yy * dx * dx - 2 * xy * dx * dy + xx * dy * dy) / D
            dens += (np.exp(l2 - top - 0.5 * m) / (2 * np.pi * np.sqrt(D))).sum()
        if len(dl):
            c = np.concatenate([d[2] for d in diffuse])
            dens += (dw / da)[c].max() if c.any() else 0.0
        return ans, dens / total
