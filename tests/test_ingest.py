import json

import numpy as np

from flyover.aircraft import classify
from flyover.ingest import GEOID_CONUS_M, drop_jumps, parse_trace, thin
from flyover.terrain import Terrain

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
    good = [row(i * 5, 40.0 + 0.001 * (i % 2), -90 + i * 0.003, 3000, 3000) for i in range(4)]  # not a straight line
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


def test_thinning_keeps_the_path():
    t = np.arange(0, 600, 4.0)
    x = np.where(t < 300, 80 * t, 80 * 300 + 40 * (t - 300))
    y = np.where(t < 300, 0, 69 * (t - 300))
    lat, lon, z = 40 + y / 111195, -90 + x / 111195 / np.cos(np.radians(40)), 1000 + 2.0 * t
    k = thin(t, lat, lon, z)
    assert k[0] and k[-1] and k.mean() < 0.3
    assert np.diff(t[k]).max() <= 25
    assert np.abs(np.interp(t, t[k], lat[k]) - lat).max() * 111195 <= 20.1
    assert np.abs(np.interp(t, t[k], lon[k]) - lon).max() * 111195 * np.cos(np.radians(40)) <= 20.1
    assert np.abs(np.interp(t, t[k], z[k]) - z).max() <= 12.1
