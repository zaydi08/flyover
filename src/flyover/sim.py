"""Simulated recordings made from real flight tracks.

A simulated listener is put near a real propeller flight. The curve it would hear is
computed from the real path (turns and climbs included) through a windy, warmer or colder
atmosphere the locator does not know about, noise is added, and the ordinary straight-pass
fit is run on it. The locator only ever sees the fitted numbers.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numba import njit

from .physics import fit_flyby, heard_curve
from .terrain import Terrain, elevation
from .tracks import EARTH_R, STEP, Nodes, path_about

HEAR_MID, HEAR_WIDTH = 3000.0, 500.0  # chance of hearing a pass falls through 1/2 at 3 km


def p_hear(d):
    return 1 / (1 + np.exp((np.asarray(d) - HEAR_MID) / HEAR_WIDTH))


@njit(cache=True)
def find_passes(t, lat, lon, z, vx, vy, vz, lat0, lon0, z0, t0, t1, reach, step):
    """Nodes at which an aircraft makes its closest approach to a listener.

    Returns rows of node index, closest slant distance, arrival time, speed.
    """
    out = np.empty((4096, 4))
    n = 0
    cl = np.cos(lat0)
    for i in range(len(t)):
        if t[i] < t0 or t[i] > t1:
            continue
        y = (lat[i] - lat0) * EARTH_R
        if abs(y) > reach:
            continue
        x = (lon[i] - lon0) * EARTH_R * cl
        if abs(x) > reach:
            continue
        h = z[i] - z0
        v2 = vx[i] ** 2 + vy[i] ** 2 + vz[i] ** 2
        s = -(x * vx[i] + y * vy[i] + h * vz[i]) / v2
        if s <= -step / 2 or s > step / 2:
            continue
        d = np.sqrt((x + s * vx[i]) ** 2 + (y + s * vy[i]) ** 2 + (h + s * vz[i]) ** 2)
        if d < reach and n < len(out):
            out[n, 0], out[n, 1], out[n, 2], out[n, 3] = i, d, t[i] + s + d / 340.0, np.sqrt(v2)
            n += 1
    return out[:n].copy()


@dataclass
class Setting:
    """How rough the simulated world is. 'typical' is used for the headline table."""

    freq_noise: float = 0.3  # Hz per 1 s frame at 1 km, growing with the square root of distance
    wind: float = 6.0  # m/s, scale of a Rayleigh-distributed wind
    temp_c: float = 5.0  # m/s, one-sigma error in the assumed speed of sound
    ground: float = 20.0  # m, one-sigma error in the listener's elevation
    clock: float = 0.5  # s, one-sigma timestamp error of each track
    track: float = 8.0  # m, slowly varying error of each published position


SETTINGS = {
    "good": Setting(0.15, 3.0, 2.0, 10.0, 0.2, 4.0),
    "typical": Setting(),
    "poor": Setting(0.6, 10.0, 8.0, 40.0, 1.0, 15.0),
}


@dataclass
class Event:
    """What the locator is given for one flyover."""

    tca: float  # seconds into the recording
    v: float
    d: float
    cov: np.ndarray  # fit covariance of (tca, v, ln d)
    info: np.ndarray
    chi2: float
    t: np.ndarray  # frames, seconds into the recording
    f: np.ndarray
    sd: float  # frame noise estimated from the frames themselves


@dataclass
class Recording:
    lat: float  # radians
    lon: float
    start: float  # seconds since epoch0
    events: list
    tracks: list
    true_passes: np.ndarray
    redraws: dict = field(default_factory=dict)


def observe(nodes: Nodes, i: int, lat0, lon0, z0, atmosphere, setting: Setting, rng):
    """Fit one pass as heard at the listener; None and the reason if the curve is unusable."""
    c, wind = atmosphere
    te, pos = path_about(i, nodes.track, nodes.t, nodes.lat, nodes.lon, nodes.z, lat0, lon0)
    if len(te) < 15:
        return None, "track gap"
    pos[:, 2] -= z0
    # slowly wandering position error, so the true path is not exactly the published one
    k = np.exp(-0.5 * (np.arange(-20, 21) / 7.0) ** 2)
    k *= setting.track / np.sqrt((k**2).sum())
    pos = pos + np.c_[[np.convolve(rng.normal(size=len(te) + 40), k, "valid") for _ in range(3)]].T
    ta, ratio, r = heard_curve(te, pos, c, wind)
    d = r.min()
    audible = min(6000.0, 1.8 * d + 1000.0)  # the tone sinks into the noise beyond this
    f0 = rng.uniform(70, 200)
    grid = np.arange(np.ceil(ta[0]), ta[-1], 1.0)
    use = np.interp(grid, ta, r) < audible
    grid = grid[use]
    if len(grid) < 12:
        return None, "too short"
    sd = setting.freq_noise * np.sqrt(np.maximum(np.interp(grid, ta, r), 300) / 1000)
    f = f0 * np.interp(grid, ta, ratio) + rng.normal(0, 1, len(grid)) * sd
    fit = fit_flyby(grid, f)
    if fit is None:
        return None, "no fit"
    expected = np.sqrt(np.mean(sd**2))
    if fit.rms > 2 * expected + 0.1 or fit.sd[2] / fit.d > 0.25 or not (20 < fit.v < 200 and 80 < fit.d < 6000):
        return None, "curve not clean"
    shift = rng.normal(0, setting.clock)
    noise = max(float(np.std(np.diff(f, 2))) / np.sqrt(6), 0.1)
    return Event(fit.tca + shift, fit.v, fit.d, fit.cov, fit.info, fit.chi2, grid + shift, f, noise), ""


def draw_recording(nodes, terrain: Terrain, pool, k, rng, setting, t_lo, t_hi, span=3300.0, accept=None):
    """A random listener who hears at least k clean propeller passes within an hour.

    pool: node indices a listener may be put next to. Every rejection is counted.
    """
    redraws: dict = {}

    def no(why):
        redraws[why] = redraws.get(why, 0) + 1

    while True:
        i = int(rng.choice(pool))
        if not t_lo < nodes.t[i] < t_hi:
            continue
        g = rng.uniform(0, 3000) * rng.choice([-1, 1])
        v = np.hypot(nodes.vx[i], nodes.vy[i])
        lat0 = nodes.lat[i] + g * nodes.vx[i] / v / EARTH_R
        lon0 = nodes.lon[i] - g * nodes.vy[i] / v / EARTH_R / np.cos(lat0)
        if accept is not None and not accept(lat0, lon0):
            no("offshore")
            continue
        z0 = elevation(np.degrees(lat0), np.degrees(lon0), *terrain.args) + rng.normal(0, setting.ground)
        p = find_passes(
            nodes.t, nodes.lat, nodes.lon, nodes.z, nodes.vx, nodes.vy, nodes.vz,
            lat0, lon0, z0, nodes.t[i] - span, nodes.t[i] + span, 6000.0, STEP,
        )  # fmt: skip
        p = p[(p[:, 1] > 100) & nodes.known[p[:, 0].astype(int)]] if len(p) else p
        own = np.flatnonzero(nodes.track[p[:, 0].astype(int)] == nodes.track[i]) if len(p) else []
        own = [j for j in own if abs(p[j, 0] - i) <= 3]
        if not own or rng.random() > p_hear(p[own[0], 1]):
            no("not heard")
            continue
        order = [own[0], *[j for j in rng.permutation(len(p)) if j != own[0] and rng.random() < p_hear(p[j, 1])]]
        ang = rng.uniform(0, 2 * np.pi)
        w = rng.rayleigh(setting.wind)
        air = (340.0 + rng.normal(0, setting.temp_c), (w * np.cos(ang), w * np.sin(ang)))
        got, who = [], []
        for j in order:
            at = [e.tca for e in got]
            if at and (min(abs(p[j, 2] - a) for a in at) < 60 or max([*at, p[j, 2]]) - min([*at, p[j, 2]]) > span):
                continue
            e, why = observe(nodes, int(p[j, 0]), lat0, lon0, z0, air, setting, rng)
            if e is None:
                no(why)
                if not got:
                    break
                continue
            got.append(e)
            who.append(j)
            if len(got) == k:
                break
        if len(got) < k:
            no("too few passes")
            continue
        start = min(e.tca for e in got) - rng.uniform(30, 120)
        for e in got:
            e.tca -= start
            e.t = e.t - start
        o = np.argsort([e.tca for e in got])
        rows = p[[who[j] for j in o]]
        tr = [int(nodes.track[int(r[0])]) for r in rows]
        return Recording(float(lat0), float(lon0), float(start), [got[j] for j in o], tr, rows, redraws)
