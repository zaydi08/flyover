"""Flight tracks on a regular time step, ready for simulation and search."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
from numba import njit

EARTH_R = 6371008.8
STEP = 5.0
MAX_GAP = 30.0  # seconds; longer holes in a track are left as holes


@dataclass
class Nodes:
    """One entry per aircraft per STEP seconds. Angles in radians, metres, m/s, seconds since epoch0."""

    t: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    z: np.ndarray
    vx: np.ndarray
    vy: np.ndarray
    vz: np.ndarray
    known: np.ndarray  # True for a known propeller type, False for an unknown type
    track: np.ndarray  # index into icao/type
    icao: np.ndarray
    type: np.ndarray
    epoch0: float

    def __len__(self):
        return len(self.t)

    def take(self, idx):
        f = ("t", "lat", "lon", "z", "vx", "vy", "vz", "known", "track")
        return Nodes(*(getattr(self, k)[idx] for k in f), self.icao, self.type, self.epoch0)


@njit(cache=True)
def _resample(tr, t, lat, lon, z, gs, trk, step, max_gap):
    """Linear interpolation inside gaps up to max_gap, on times that are multiples of step."""
    n = 0
    for i in range(len(t) - 1):
        if tr[i] == tr[i + 1] and 0 < t[i + 1] - t[i] <= max_gap:
            n += int(np.ceil(t[i + 1] / step) - np.ceil(t[i] / step))
    out = np.empty((n, 7))
    who = np.empty(n, np.int32)
    k = 0
    for i in range(len(t) - 1):
        dt = t[i + 1] - t[i]
        if tr[i] != tr[i + 1] or not 0 < dt <= max_gap:
            continue
        mlat = 111195.08
        mlon = mlat * np.cos(np.radians(lat[i]))
        cx, cy = (lon[i + 1] - lon[i]) * mlon / dt, (lat[i + 1] - lat[i]) * mlat / dt
        ok = gs[i] >= 0 and gs[i + 1] >= 0 and trk[i] >= 0 and trk[i + 1] >= 0
        if ok:
            a0, a1 = np.radians(trk[i]), np.radians(trk[i + 1])
            x0, y0, x1, y1 = gs[i] * np.sin(a0), gs[i] * np.cos(a0), gs[i + 1] * np.sin(a1), gs[i + 1] * np.cos(a1)
        for m in range(int(np.ceil(t[i] / step)), int(np.ceil(t[i + 1] / step))):
            w = (m * step - t[i]) / dt
            out[k, 0] = m * step
            out[k, 1] = lat[i] + w * (lat[i + 1] - lat[i])
            out[k, 2] = lon[i] + w * (lon[i + 1] - lon[i])
            out[k, 3] = z[i] + w * (z[i + 1] - z[i])
            out[k, 4] = x0 + w * (x1 - x0) if ok else cx
            out[k, 5] = y0 + w * (y1 - y0) if ok else cy
            out[k, 6] = 0.0
            who[k] = tr[i]
            k += 1
    # climb rate from a +-2 step difference, which averages out the 25 ft altitude steps
    for i in range(n):
        a, b = max(i - 2, 0), min(i + 2, n - 1)
        while who[a] != who[i] or out[i, 0] - out[a, 0] > 2 * step:
            a += 1
        while who[b] != who[i] or out[b, 0] - out[i, 0] > 2 * step:
            b -= 1
        if b > a:
            out[i, 6] = (out[b, 3] - out[a, 3]) / (out[b, 0] - out[a, 0])
    return out, who


def load_nodes(paths, epoch0: float, classes=("P", "U"), step=STEP, times=None, box=None) -> Nodes:
    """Read flight days. To keep memory small, pass what the search needs:

    times: (first, last) in seconds since epoch0. box: (south, north, west, east) in degrees.
    """
    want = pc.field("cls").isin(list(classes))
    if times is not None:
        lo, hi = (int((x + epoch0) * 100) for x in times)
        want &= (pc.field("t") >= lo) & (pc.field("t") <= hi)
    if box is not None:
        s, n, w, e = (int(x * 1e5) for x in box)
        want &= (pc.field("lat") >= s) & (pc.field("lat") <= n) & (pc.field("lon") >= w) & (pc.field("lon") <= e)
    parts, icaos, types, base = [], [], [], 0
    for path in paths:
        tab = pq.read_table(path, filters=want)
        if not len(tab):
            continue
        icao = tab["icao"].combine_chunks()
        typ, cls = tab["type"].combine_chunks(), tab["cls"].combine_chunks()
        code = icao.indices.to_numpy()
        first = np.r_[0, np.flatnonzero(np.diff(code)) + 1]
        tr = np.repeat(np.arange(len(first)), np.diff(np.r_[first, len(code)])).astype(np.int64)

        def col(name, scale):
            return tab[name].to_numpy().astype(float) * scale  # noqa: B023

        t = tab["t"].to_numpy() / 100 - epoch0
        gs, trk = tab["gs"].to_numpy(), tab["trk"].to_numpy()
        out, who = _resample(
            tr, t, col("lat", 1e-5), col("lon", 1e-5), col("z", 1.0),
            np.where(gs < 0, -1, gs * 0.1), np.where(trk < 0, -1, trk * 0.1), step, MAX_GAP,
        )  # fmt: skip
        known = np.array(cls.take(first).to_pylist()) == "P"
        parts.append((out, who + base, known[who]))
        icaos.append(np.array(icao.take(first).to_pylist()))
        types.append(np.array(typ.take(first).to_pylist()))
        base += len(first)
    if not parts:
        raise ValueError("no aircraft in the flight data for this time and place")
    o = np.concatenate([p[0] for p in parts])
    o = o[:, :].T
    speed = np.hypot(o[4], o[5])
    keep = (speed > 15) & (speed < 220)  # taxiing and bad velocities
    return Nodes(
        o[0][keep], np.radians(o[1][keep]), np.radians(o[2][keep]),
        *(o[i][keep].astype(np.float32) for i in range(3, 7)),
        np.concatenate([p[2] for p in parts])[keep], np.concatenate([p[1] for p in parts])[keep],
        np.concatenate(icaos), np.concatenate(types), epoch0,
    )  # fmt: skip


@njit(cache=True)
def path_about(i, track, t, lat, lon, z, lat0, lon0, reach=24, extend=0):
    """The aircraft's path around node i, every second, east/north/up metres about (lat0, lon0).

    Corners left by interpolating 5 s nodes are rounded off with a 5 s running mean.
    `extend` continues the ends in a straight line for that many seconds.
    Returns an empty path if the track has a hole close to the node.
    """
    a = b = i
    while a > 0 and i - a < reach and track[a - 1] == track[i] and t[a] - t[a - 1] < STEP + 0.1:
        a -= 1
    while b + 1 < len(t) and b - i < reach and track[b + 1] == track[i] and t[b + 1] - t[b] < STEP + 0.1:
        b += 1
    s = int(STEP)
    if i - a < 2 or b - i < 2:
        return np.empty(0), np.empty((0, 3))
    n = (b - a) * s + 1
    raw = np.empty((n, 3))
    cl = np.cos(lat0) * EARTH_R
    for k in range(n):
        j = min(a + k // s, b - 1)
        w = (k - (j - a) * s) / s
        raw[k, 0] = (lon[j] + w * (lon[j + 1] - lon[j]) - lon0) * cl
        raw[k, 1] = (lat[j] + w * (lat[j + 1] - lat[j]) - lat0) * EARTH_R
        raw[k, 2] = z[j] + w * (z[j + 1] - z[j])
    m = n - 4
    out = np.empty((m + 2 * extend, 3))
    for k in range(m):
        for q in range(3):
            out[k + extend, q] = (raw[k, q] + raw[k + 1, q] + raw[k + 2, q] + raw[k + 3, q] + raw[k + 4, q]) / 5
    for k in range(extend):
        for q in range(3):
            out[k, q] = out[extend, q] - (extend - k) * (out[extend + 5, q] - out[extend, q]) / 5
            e = extend + m - 1
            out[e + 1 + k, q] = out[e, q] + (k + 1) * (out[e, q] - out[e - 5, q]) / 5
    return t[a] + 2.0 - extend + np.arange(m + 2 * extend), out
