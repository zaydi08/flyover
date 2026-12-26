import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from flyover.aircraft import classify
from flyover.ingest import GEOID_CONUS_M, drop_jumps, parse_trace
from flyover.terrain import Terrain
from flyover.tracks import load_nodes

TYPES = {"C172": ["CESSNA 172", "L1P", "L"], "R44": ["R-44", "H1P", "L"], "B738": ["737", "L2J", "M"],
         "PC12": ["PC-12", "L1T", "L"], "GLID": ["Glider", "L0-", "-"]}  # fmt: skip


def test_classes():
    got = [classify(t, TYPES) for t in ("C172", "PC12", "R44", "B738", "GLID", "????", None)]
    assert got == ["P", "P", "H", "J", "S", "U", "U"]


def row(t, lat, lon, alt, geom=None, flags=0):
    return [t, lat, lon, alt, 100.0, 90.0, flags, 0, None, "adsb_icao", geom, 0, None, None]


def trace(rows, icao="a00001"):
    return json.dumps({"icao": icao, "t": "C172", "timestamp": 1000.0, "trace": rows}).encode()


def test_geometric_altitude_offset_is_carried_across_gaps():
    rows = [row(i * 5, 40.0, -90 + i * 0.003, 3000, 3300 if i != 2 else None) for i in range(5)]
    r = parse_trace(trace(rows), TYPES, Terrain.flat())
    assert np.allclose(r["z"], 3300 * 0.3048 - GEOID_CONUS_M)
    assert r["t"][0] == 1000.0


def test_ground_stale_high_and_foreign_points_are_dropped():
    good = [row(i * 5, 40.0, -90 + i * 0.003, 3000, 3000) for i in range(4)]
    bad = [row(20, 40, -89.988, "ground"), row(25, 40, -89.985, 3000, 3000, flags=1), row(30, 40, -89.98, 38000, 38000)]
    assert len(parse_trace(trace(good + bad), TYPES, Terrain.flat())["t"]) == 4
    assert parse_trace(trace([row(i, 35.5, 139.7, 1000) for i in range(5)]), TYPES, Terrain.flat()) is None
    assert parse_trace(trace(good, "~12345"), TYPES, Terrain.flat()) is None


def test_position_jump_is_dropped_but_a_moved_track_is_kept():
    t = np.arange(12) * 5.0
    lat = np.full(12, 40.0)
    lat[3] = 41.0
    assert list(np.flatnonzero(~drop_jumps(t, lat, np.zeros(12)))) == [3]
    lat = np.r_[np.full(3, 40.0), np.full(9, 45.0)]
    assert drop_jumps(t, lat, np.zeros(12))[-1]


def test_loading_only_the_hinted_time_and_place(tmp_path):
    n = 400
    t = np.arange(n) * 5
    pq.write_table(
        pa.table(
            {
                "icao": pa.array(["a"] * n + ["b"] * n).dictionary_encode(),
                "type": pa.array(["C172"] * 2 * n).dictionary_encode(),
                "cls": pa.array(["P"] * 2 * n).dictionary_encode(),
                "t": np.r_[t, t].astype("int64") * 100,
                "lat": np.repeat([4000000, 3000000], n),
                "lon": np.tile(np.round((-90 + t * 60 / 85000) * 1e5).astype("int32"), 2),
                "z": np.full(2 * n, 1000, "int16"),
                "gs": np.full(2 * n, 600, "int16"),
                "trk": np.full(2 * n, 900, "int16"),
            }
        ),
        tmp_path / "day.parquet",
    )
    every = load_nodes([tmp_path / "day.parquet"], 0.0)
    some = load_nodes([tmp_path / "day.parquet"], 0.0, times=(500, 1000), box=(39, 41, -91, -88))
    assert set(some.icao) == {"a"}
    want = (every.t >= 500) & (every.t < 1000) & (every.track == 0)
    assert np.array_equal(some.t, every.t[want])
    assert np.allclose(some.lon, every.lon[want])
    with pytest.raises(ValueError, match="no aircraft"):
        load_nodes([tmp_path / "day.parquet"], 0.0, box=(10, 11, -91, -88))
