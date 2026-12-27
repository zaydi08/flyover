"""Get the compiled parts of the search ready before they are needed.

Numba compiles the search the first time it runs and keeps the result on disk. That took about 20 s of the first
search after installing or updating the app. ``start()`` does it in the background while the person is still choosing
a file, by running one tiny made-up search in a process of its own.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

BEGIN = 1_700_000_000  # any moment will do
LAT, LON = 40.0, -90.0
PASSES = ((60.0, 60.0, 900.0), (180.0, 70.0, 1200.0), (300.0, 80.0, 1500.0))  # closest at s, speed m/s, distance m


def _marker() -> Path | None:
    """A file that says this build was compiled here, or None when numba keeps its results beside the source."""
    folder = os.environ.get("NUMBA_CACHE_DIR")
    if not folder:
        return None
    build = os.stat(sys.executable if getattr(sys, "frozen", False) else __file__)
    return Path(folder) / f"ready-{build.st_mtime_ns}-{build.st_size}"


def start():
    """Compile in the background unless that was done before. Returns the process, or None."""
    marker = _marker()
    if marker is None or marker.exists():
        return None
    child = mp.get_context("spawn").Process(target=_run, args=(str(marker),), daemon=True)
    child.start()
    return child


def _run(marker):
    if hasattr(os, "nice"):
        os.nice(10)  # give way to whatever the person is doing
    compile_all()
    compile_listening()
    Path(marker).parent.mkdir(parents=True, exist_ok=True)
    Path(marker).touch()


def compile_all() -> dict:
    """A search among three made-up planes, heard by a made-up listener. Returns its answer."""
    import pyarrow.parquet as pq

    from . import api

    request = {
        "windows": [{"zone": "UTC", "start_utc": _iso(BEGIN - 60), "end_utc": _iso(BEGIN + 60)}],
        "area": {"kind": "circle", "lat": LAT, "lon": LON, "radius_km": 5},
        "prior": "gaussian",
        "tones": np.zeros((720, 600), np.int8),
    }
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "flights.parquet"
        pq.write_table(_flights(), path)
        heard, part, _ = api.pick_flyovers(_flyovers(), [], True, 360.0)
        return api.search(request, heard, part, str(path))


def compile_listening() -> int:
    """Look for planes in made-up sound: one falling tone in noise. Returns how many were found."""
    from .audio import detect, ripple, together, tones
    from .physics import straight_flyby

    found = 0
    for rate, pitch, looks in (
        (4000, 200.0, (detect.find_flyovers,)),
        (12000, 2000.0, (tones.find_whines, together.find_together, ripple.find_ripples)),
    ):
        t = np.arange(90 * rate) / rate
        phase = 2 * np.pi * np.cumsum(straight_flyby(t, pitch, 80.0, 600.0, 45.0)) / rate
        x = (0.3 * np.sin(phase) + np.random.default_rng(0).normal(0, 1, len(t))).astype(np.float32)
        found += sum(len(look(x, rate)) for look in looks)
    return found


def _iso(stamp):
    from datetime import UTC, datetime

    return datetime.fromtimestamp(stamp, UTC).isoformat()


def _flyovers():
    from .physics import straight_flyby

    out, rng = [], np.random.default_rng(0)
    for letter, (at, v, d) in zip("ABC", PASSES, strict=True):
        t = np.arange(at - 40, at + 41.0)
        f = straight_flyby(t, 100.0, v, d, at) + rng.normal(0, 0.05, len(t))  # a perfect curve has no error to fit
        out.append({"flyover": letter, "points": np.c_[t, f, np.full(len(t), 0.1)].tolist(), "kind": "propeller"})
    return out


def _flights():
    """Straight and level planes that pass the listener as in PASSES, each on another heading."""
    import pyarrow as pa

    from .flights import terrain_path
    from .physics import C_STANDARD
    from .terrain import Terrain
    from .tracks import EARTH_R

    height = 400.0
    ground = float(Terrain.load(terrain_path())(LAT, LON)[0])
    rows = []
    for k, (at, v, d) in enumerate(PASSES):
        t = np.arange(-60.0, 480.0, 4.0)
        along, aside = v * (t - at + d / C_STANDARD), np.sqrt(d**2 - height**2)
        turn = np.radians((0, 70, 200)[k])
        east, north = along * np.sin(turn) + aside * np.cos(turn), along * np.cos(turn) - aside * np.sin(turn)
        lat = LAT + np.degrees(north / EARTH_R)
        rows.append((np.full(len(t), k), t, lat, LON + np.degrees(east / EARTH_R / np.cos(np.radians(LAT)))))
    plane, t, lat, lon = (np.concatenate(x) for x in zip(*rows, strict=True))
    n = len(t)

    def names(values, which):
        return pa.DictionaryArray.from_arrays(pa.array(which.astype(np.int32)), pa.array(values))

    same = np.zeros(n)
    unknown = pa.array(np.full(n, -1, np.int16))
    return pa.table(
        {
            "icao": names(["00000a", "00000b", "00000c"], plane), "type": names(["C172"], same),
            "cls": names(["P"], same), "t": np.round((BEGIN + t) * 100).astype(np.int64),
            "lat": np.round(lat * 1e5).astype(np.int32), "lon": np.round(lon * 1e5).astype(np.int32),
            "z": np.full(n, round(ground + height), np.int16), "gs": unknown, "trk": unknown,
        }
    )  # fmt: skip
