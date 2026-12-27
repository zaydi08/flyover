"""Flight tracks on a regular time step, ready for simulation and search."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from numba import njit

EARTH_R = 6371008.8
STEP = 5.0
MAX_GAP = 30.0  # seconds; longer holes in a track are left as holes
ROWS_AT_ONCE = 2_000_000  # points turned into nodes together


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
    kind: np.ndarray | None = None  # P, J, H or U for each entry of icao

    def __len__(self):
        return len(self.t)

    def take(self, idx):
        f = ("t", "lat", "lon", "z", "vx", "vy", "vz", "known", "track")
        return Nodes(*(getattr(self, k)[idx] for k in f), self.icao, self.type, self.epoch0, self.kind)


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


def load_nodes(paths, epoch0: float, classes=("P", "U"), step=STEP, between=None) -> Nodes:
    """between: only read points within these times, in seconds since epoch0."""
    fields, icaos, types, kinds, base = [[] for _ in range(9)], [], [], [], 0
    for path in paths:
        want = pc.field("cls").isin(list(classes))
        if between:
            a, b = (round((x + epoch0) * 100) for x in between)
            want &= (pc.field("t") >= a) & (pc.field("t") <= b)
        tab = pq.read_table(path, filters=want)
        icao = tab["icao"].combine_chunks()
        typ, cls = tab["type"].combine_chunks(), tab["cls"].combine_chunks()
        code = icao.indices.to_numpy()
        first = np.r_[0, np.flatnonzero(np.diff(code)) + 1][: len(code)]  # none if there are no rows
        kind = np.array(cls.take(first).to_pylist())
        ends = np.r_[first[1:], len(code)]
        # A whole day of the country has tens of millions of points. Taking some aircraft at a time keeps memory low.
        a = 0
        while a < len(first):
            b = max(int(np.searchsorted(ends, first[a] + ROWS_AT_ONCE, "right")), a + 1)
            part = _nodes(
                tab.slice(first[a], ends[b - 1] - first[a]), np.arange(a, b), ends[a:b] - first[a:b], epoch0, step
            )
            who = part.pop()
            for f, x in zip(fields, [*part, (kind == "P")[who], who + np.int32(base)], strict=True):
                f.append(x)
            a = b
        kinds.append(kind)
        icaos.append(np.array(icao.take(first).to_pylist()))
        types.append(np.array(typ.take(first).to_pylist()))
        base += len(first)
        del tab, icao, typ, cls, code
        pa.default_memory_pool().release_unused()  # it would keep hundreds of MB for a next read
    whole = []
    for f in fields:
        whole.append(np.concatenate(f) if f else np.empty(0))
        f.clear()
    return Nodes(*whole, np.concatenate(icaos), np.concatenate(types), epoch0, np.concatenate(kinds))


def _nodes(tab, tracks, counts, epoch0, step):
    """Time, lat, lon, height, velocity and track of every node of the aircraft in a piece of a flight file."""

    def col(name, scale):
        return tab[name].to_numpy().astype(float) * scale

    t = tab["t"].to_numpy() / 100 - epoch0
    gs, trk = tab["gs"].to_numpy(), tab["trk"].to_numpy()
    out, who = _resample(
        np.repeat(tracks, counts).astype(np.int64), t, col("lat", 1e-5), col("lon", 1e-5), col("z", 1.0),
        np.where(gs < 0, -1, gs * 0.1), np.where(trk < 0, -1, trk * 0.1), step, MAX_GAP,
    )  # fmt: skip
    speed = np.hypot(out[:, 4], out[:, 5])
    keep = (speed > 15) & (speed < 220)  # taxiing and bad velocities
    o = out[keep].T
    return [o[0].copy(), np.radians(o[1]), np.radians(o[2]), *(o[i].astype(np.float32) for i in range(3, 7)), who[keep]]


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
