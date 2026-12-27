"""Turn one adsb.lol daily archive into a small Parquet file.

    cat v2026.07.15-planes-readsb-prod-0.tar.a* | python -m flyover.ingest --types types.json \
        --terrain dem_conus.npz --out 2026-07-15.parquet

The archive is read as a stream, so nothing has to be unpacked on disk. Only points
low enough to be heard, inside the terrain grid, are kept. Format reference:
https://github.com/wiedehopf/readsb/blob/dev/README-json.md#trace-jsons
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import tarfile
import zlib
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numba import njit

from .aircraft import classify, load_types
from .terrain import Terrain

FT = 0.3048
KT = 0.514444
# m above ground up to which a plane may be heard. Propellers carry further than jets, and a turboprop climbing away was
# once heard from 5,540 m up. Few of them fly this high, so it adds little to the file.
MAX_AGL_M = {"J": 5500.0}
MAX_AGL_OTHER_M = 10000.0
MAX_SPEED = 400.0  # m/s; anything faster between two points is a position jump
# Height of the WGS84 ellipsoid above mean sea level varies from about -8 to -37 m over the
# contiguous US. One constant is good to ~20 m; see docs/decisions.md.
GEOID_CONUS_M = -30.0
# A point is left out when the straight line between its kept neighbours passes this close to it.
THIN_M, THIN_Z, THIN_GAP = 20.0, 12.0, 25.0
FORMAT = b"3"  # 2: jets included and straight stretches thinned out, 3: propeller planes up to 10 km

_types: dict = {}
_terrain: Terrain | None = None


def _init(types_path, terrain_path):
    global _types, _terrain
    _types = load_types(types_path)
    _terrain = Terrain.load(terrain_path)


def drop_jumps(t, lat, lon):
    """Mask of points reachable from the last accepted one; a jump is dropped, not followed.

    If five points in a row are rejected, the track itself has moved and is re-accepted.
    """
    keep = np.ones(len(t), bool)
    last, rejected = 0, 0
    for i in range(1, len(t)):
        dt = t[i] - t[last]
        dist = 111195 * np.hypot(lat[i] - lat[last], (lon[i] - lon[last]) * np.cos(np.radians(lat[i])))
        if dt <= 0 or (dist > MAX_SPEED * dt + 500 and rejected < 5):
            keep[i] = False
            rejected += dt > 0
        else:
            last, rejected = i, 0
    return keep


@njit(cache=True)
def thin(t, lat, lon, z, across=THIN_M, up=THIN_Z, gap=THIN_GAP):
    """Mask of the points worth keeping: the rest lie on straight lines between them, within the tolerances."""
    n = len(t)
    keep = np.ones(n, np.bool_)
    last = 0
    for i in range(1, n - 1):
        j = i + 1
        fits = t[j] - t[last] <= gap
        m = last + 1
        while fits and m < j:
            w = (t[m] - t[last]) / (t[j] - t[last])
            x = (lon[last] + w * (lon[j] - lon[last]) - lon[m]) * np.cos(np.radians(lat[m]))
            y = lat[last] + w * (lat[j] - lat[last]) - lat[m]
            fits = 111195 * np.hypot(x, y) <= across and abs(z[last] + w * (z[j] - z[last]) - z[m]) <= up
            m += 1
        if fits:
            keep[i] = False
        else:
            last = i
    return keep


def parse_trace(blob: bytes, types: dict, terrain: Terrain):
    """One trace_full JSON file to a dict of columns, or None if nothing in it is useful."""
    if blob[:2] == b"\x1f\x8b":
        blob = zlib.decompress(blob, 31)
    d = json.loads(blob)
    icao = d["icao"]
    if icao.startswith("~"):  # anonymous or TIS-B track files duplicate real aircraft
        return None
    cls = classify(d.get("t"), types)
    if cls == "S":
        return None
    rows = [r for r in d["trace"] if isinstance(r[3], (int, float)) and not r[6] & 1]
    if len(rows) < 3:
        return None
    nan = float("nan")
    t = np.array([r[0] for r in rows], float) + d["timestamp"]
    lat = np.array([r[1] for r in rows], float)
    lon = np.array([r[2] for r in rows], float)
    inside = (
        (lat > terrain.lat0)
        & (lat < terrain.lat0 + terrain.z.shape[0] / terrain.n)
        & (lon > terrain.lon0)
        & (lon < terrain.lon0 + terrain.z.shape[1] / terrain.n)
    )
    if inside.sum() < 3:
        return None
    baro = np.array([nan if r[6] & 8 else r[3] for r in rows], float) * FT
    geom = (
        np.array([r[3] if r[6] & 8 else (r[10] if len(r) > 10 and r[10] is not None else nan) for r in rows], float)
        * FT
    )
    gs = np.array([nan if r[4] is None else r[4] for r in rows], float) * KT
    trk = np.array([nan if r[5] is None else r[5] for r in rows], float)
    both = np.isfinite(baro) & np.isfinite(geom)
    has_geom = np.isfinite(geom)
    if both.any():  # carry the slowly varying geometric-minus-barometric offset across gaps
        geom = np.where(has_geom, geom, baro + np.interp(t, t[both], (geom - baro)[both]))
    z = np.where(np.isfinite(geom), geom - GEOID_CONUS_M, baro)
    ok = inside & np.isfinite(z)
    ok[ok] = z[ok] - terrain(lat[ok], lon[ok]) < MAX_AGL_M.get(cls, MAX_AGL_OTHER_M)
    idx = np.flatnonzero(ok)
    if len(idx) < 3:
        return None
    idx = idx[drop_jumps(t[idx], lat[idx], lon[idx])]
    idx = idx[thin(t[idx], lat[idx], lon[idx], z[idx])]
    return dict(
        icao=icao, type=d.get("t") or "", cls=cls, t=t[idx], lat=lat[idx], lon=lon[idx],
        z=z[idx], gs=gs[idx], trk=trk[idx], geom=both.any() or has_geom.any(),
    )  # fmt: skip


def _work(blobs):
    out, bad = [], 0
    for b in blobs:
        try:
            r = parse_trace(b, _types, _terrain)
        except (ValueError, KeyError, zlib.error):
            bad += 1
            continue
        if r is not None:
            out.append(r)
    return len(blobs), bad, out


def _batches(stream, size=100):
    batch = []
    with tarfile.open(fileobj=stream, mode="r|") as tar:
        for m in tar:
            if m.isfile() and "/traces/" in "/" + m.name:
                batch.append(tar.extractfile(m).read())
                if len(batch) == size:
                    yield batch
                    batch = []
    if batch:
        yield batch


def ingest(stream, types_path, terrain_path, out: Path, workers=4, classes="PHJU") -> dict:
    parts, files, bad = [], 0, 0
    with mp.Pool(workers, _init, (types_path, terrain_path)) as pool:
        for n, b, res in pool.imap_unordered(_work, _batches(stream)):
            files += n
            bad += b
            parts += [r for r in res if r["cls"] in classes]
    if not parts:
        raise SystemExit(f"read {files} aircraft files, but none came low enough inside the terrain grid: no coverage")
    parts.sort(key=lambda r: r["icao"])
    lens = [len(r["t"]) for r in parts]

    def rep(key):
        return pa.array(np.repeat(np.array([r[key] for r in parts]), lens)).dictionary_encode()

    def cat(key):
        return np.concatenate([r[key] for r in parts])

    table = pa.table(
        {
            "icao": rep("icao"), "type": rep("type"), "cls": rep("cls"),
            "t": pa.array(np.round(cat("t") * 100).astype("int64")),  # hundredths of a unix second
            "lat": pa.array(np.round(cat("lat") * 1e5).astype("int32")),
            "lon": pa.array(np.round(cat("lon") * 1e5).astype("int32")),
            "z": pa.array(np.round(cat("z")).astype("int16")),
            "gs": pa.array(np.nan_to_num(np.round(cat("gs") * 10), nan=-1).astype("int16")),
            "trk": pa.array(np.nan_to_num(np.round(cat("trk") * 10), nan=-1).astype("int16")),
        }
    )  # fmt: skip
    pq.write_table(
        table.replace_schema_metadata({b"flyover": FORMAT}), out, compression="zstd", compression_level=9,
        use_dictionary=["icao", "type", "cls"],
        column_encoding={k: "DELTA_BINARY_PACKED" for k in ("t", "lat", "lon", "z", "gs", "trk")},
    )  # fmt: skip
    cls = np.array([r["cls"] for r in parts])
    return dict(
        files=files, unreadable=bad, aircraft=len(parts), points=int(sum(lens)), mb=round(out.stat().st_size / 1e6, 1),
        aircraft_by_class={c: int((cls == c).sum()) for c in "PHJU"},
        share_without_geometric_altitude=round(float(np.mean([not r["geom"] for r in parts])), 3),
    )  # fmt: skip


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--types", required=True)
    p.add_argument("--terrain", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--classes", default="PHJU", help="propeller, helicopter, jet, unknown")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    print(json.dumps(ingest(sys.stdin.buffer, a.types, a.terrain, a.out, a.workers, a.classes)))


if __name__ == "__main__":
    main()
