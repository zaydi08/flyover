"""End-to-end checks in a small made-up sky over flat ground, where the answer is known."""

import numpy as np
import pytest

from flyover.locate import Locator
from flyover.places import PlaceHint, States, TimeHint, distance
from flyover.sim import SETTINGS, find_passes, observe
from flyover.terrain import Terrain
from flyover.tracks import EARTH_R, STEP, Nodes

LAT0, LON0 = np.radians(40.0), np.radians(-90.0)
FLAT = Terrain.flat(200.0)
WORLD = States(np.zeros((26 * States.N, 59 * States.N), np.int16), ["All"])


def sky(n=60, seed=0, minutes=60, size=30e3):
    """n straight flights at random times, places, headings and heights."""
    rng = np.random.default_rng(seed)
    cols = {k: [] for k in ("t", "lat", "lon", "z", "vx", "vy", "vz", "track")}
    for i in range(n):
        t = np.arange(0, 600, STEP) + STEP * rng.integers(0, minutes * 60 // 5)
        v, a = rng.uniform(45, 90), rng.uniform(0, 2 * np.pi)
        x, y = rng.uniform(-size, size, 2)
        s = t - t.mean()
        cols["t"].append(t)
        cols["lat"].append(LAT0 + (y + v * np.cos(a) * s) / EARTH_R)
        cols["lon"].append(LON0 + (x + v * np.sin(a) * s) / EARTH_R / np.cos(LAT0))
        for k, c in (
            ("z", rng.uniform(500, 1800)),
            ("vx", v * np.sin(a)),
            ("vy", v * np.cos(a)),
            ("vz", 0),
            ("track", i),
        ):
            cols[k].append(np.full(len(t), c))
    c = {k: np.concatenate(v) for k, v in cols.items()}
    f4 = {k: c[k].astype(np.float32) for k in ("z", "vx", "vy", "vz")}
    return Nodes(c["t"], c["lat"], c["lon"], f4["z"], f4["vx"], f4["vy"], f4["vz"], np.ones(len(c["t"]), bool),
                 c["track"].astype(np.int32), np.arange(n).astype(str), np.array(["C172"] * n), 0.0,
                 np.array(["P"] * n))  # fmt: skip


def listen(nodes, lat, lon, k, rng):
    p = find_passes(
        nodes.t, nodes.lat, nodes.lon, nodes.z, nodes.vx, nodes.vy, nodes.vz, lat, lon, 200.0, 0, 9e9, 3000.0, STEP
    )
    got = []
    for row in p[np.argsort(p[:, 2])]:
        e, _ = observe(nodes, int(row[0]), lat, lon, 200.0, (340.0, (2.0, 1.0)), SETTINGS["good"], rng)
        if e is not None and (not got or e.tca - got[-1][0].tca > 60):
            got.append((e, int(nodes.track[int(row[0])])))
    if len(got) < k:
        return None
    start = got[0][0].tca - 50
    for e, _ in got[:k]:
        e.tca, e.t = e.tca - start, e.t - start
    return start, [g[0] for g in got[:k]], [g[1] for g in got[:k]]


def cases(k, n):
    rng = np.random.default_rng(3)
    nodes = sky()
    while n:
        lat = LAT0 + rng.uniform(-15e3, 15e3) / EARTH_R
        lon = LON0 + rng.uniform(-15e3, 15e3) / EARTH_R / np.cos(LAT0)
        heard = listen(nodes, lat, lon, k, rng)
        if heard:
            n -= 1
            yield nodes, lat, lon, *heard


@pytest.mark.parametrize("k", [2, 3])
def test_finds_the_listener(k):
    for nodes, lat, lon, start, events, tracks in cases(k, 4):
        loc = Locator(nodes, FLAT).candidates(events, start - 1800, start + 1800)
        a = loc.ask(TimeHint(start + 300, 1800), PlaceHint(WORLD, lat + 0.001, lon, 50e3))
        assert distance(a.lat[0], a.lon[0], lat, lon) < 300
        assert list(nodes.track[a.node[0]]) == tracks
        assert a.area50 < a.area90 < 20
        assert a.nothing < 0.01


def test_single_flyover_leaves_a_strip_but_names_the_plane():
    for nodes, lat, lon, start, events, tracks in cases(1, 3):
        loc = Locator(nodes, FLAT).candidates(events, start - 60, start + 60)
        a, density = loc.ask(TimeHint(start, 60), PlaceHint(WORLD, lat, lon, 50e3), (lat, lon))
        assert nodes.track[a.node[0, 0]] == tracks[0]
        assert density > a.level90


def test_unmatched_flyovers_give_no_answer():
    nodes, lat, lon, start, events, _ = next(cases(2, 1))
    events[0].v = events[1].v = 150.0  # no aircraft in this sky flies that fast
    loc = Locator(nodes, FLAT).candidates(events, start - 1800, start + 1800)
    a = loc.ask(TimeHint(start, 1800), PlaceHint(WORLD, lat, lon, 50e3))
    assert a.nothing > 0.99
    assert a.area90 == pytest.approx(0.9 * np.pi * 50**2, rel=0.01)


def test_pair_search_matches_a_slow_grid():
    """Every spot a 100 m grid says fits both flyovers must be close to a candidate of the fast search."""
    nodes, lat, lon, start, events, _ = next(cases(2, 1))
    loc = Locator(nodes, FLAT).candidates(events, start - 1800, start + 1800)
    from flyover.locate import straight_pass_error

    P = [np.linalg.inv(straight_pass_error(e)) for e in events]
    grid = np.arange(-25e3, 25e3, 100.0)
    found = []
    cols = [nodes.t, nodes.lat, nodes.lon, nodes.z, nodes.vx, nodes.vy, nodes.vz]
    for y in grid[::4]:
        for x in grid[::4]:
            la, lo = LAT0 + y / EARTH_R, LON0 + x / EARTH_R / np.cos(LAT0)
            p = find_passes(*cols, la, lo, 200.0, start - 1900, start + 5400, 4000.0, STEP)
            for a in p:
                da = np.array([0, a[3] - events[0].v, np.log(a[1] / events[0].d)])
                if da @ P[0] @ da > 6 or abs(a[2] - events[0].tca - start) > 1800:
                    continue
                for b in p:
                    db = np.array([b[2] - a[2] - events[1].tca + events[0].tca, b[3] - events[1].v,
                                   np.log(b[1] / events[1].d)])  # fmt: skip
                    if da @ P[0] @ da + db @ P[1] @ db < 6:
                        found.append((la, lo, nodes.track[int(a[0])], nodes.track[int(b[0])]))
    assert found
    tr = nodes.track[loc.hyp]
    for la, lo, a, b in found:
        same = (tr[:, 0] == a) & (tr[:, 1] == b)
        assert (distance(loc.lat[same], loc.lon[same], la, lo) < 1500).any()


def test_hints_are_probabilities():
    t = np.linspace(-7200, 7200, 20001)
    assert np.trapezoid(np.exp(TimeHint(0, 7200).ln(t)), t) == pytest.approx(1, abs=1e-3)
    assert np.trapezoid(np.exp(TimeHint(0, 7200, flat=True).ln(t)), t) == pytest.approx(1, abs=1e-3)
    x, y = np.meshgrid(np.linspace(-6e4, 6e4, 601), np.linspace(-6e4, 6e4, 601))
    p = PlaceHint(WORLD, LAT0, LON0, 5e4)
    v = np.exp(p.ln(LAT0 + y / EARTH_R, LON0 + x / EARTH_R / np.cos(LAT0)))
    assert v.sum() * 200**2 == pytest.approx(1, abs=0.01)


def test_search_does_not_depend_on_where_its_time_slabs_fall():
    nodes, lat, lon, start, events, tracks = next(cases(3, 1))
    best = []
    for shift, threads in ((0, 1), (0, 3), (137, 2), (411, 1)):
        loc = Locator(nodes, FLAT).candidates(events, start - 1800 + shift, start + 1800 + shift, threads=threads)
        a = loc.ask(TimeHint(start, 1200), PlaceHint(WORLD, lat, lon, 50e3))
        best.append((len(loc.hyp), a.lat[0], a.lon[0]))
        assert list(nodes.track[a.node[0]]) == tracks
        assert distance(a.lat[0], a.lon[0], best[0][1], best[0][2]) < 5
    assert best[0][0] == best[1][0]


def test_place_hint_before_the_search_changes_nothing_but_the_work():
    nodes, lat, lon, start, events, tracks = next(cases(2, 1))
    when, where = TimeHint(start, 1800), PlaceHint(WORLD, lat + 0.0005, lon, 8e3)
    full = Locator(nodes, FLAT).candidates(events, start - 1800, start + 1800)
    small = Locator(nodes, FLAT).candidates(events, start - 1800, start + 1800, where)
    a, b = full.ask(when, where), small.ask(when, where)
    assert small.counts[0] < full.counts[0]
    assert distance(a.lat[0], a.lon[0], b.lat[0], b.lon[0]) < 5
    assert b.area90 == pytest.approx(a.area90, rel=0.05)


def test_place_hint_margin():
    grid = np.full((26 * States.N, 59 * States.N), -1, np.int16)
    grid[400:480, 800:900] = 0
    hint = PlaceHint(States(grid, ["Box"]), state=0)
    south, west = np.radians(24 + 400 / States.N), np.radians(-125 + 850 / States.N)
    metres = np.array([-1000.0, 3000.0, 9000.0, 40000.0])  # south of the southern edge
    assert list(hint.near(south - metres / EARTH_R, np.full(4, west), 9500.0)) == [True, True, True, False]
