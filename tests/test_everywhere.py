"""The search that asks every place, in the same made-up sky as test_locate."""

import numpy as np
import pytest
from test_locate import FLAT, WORLD, cases, sky

from flyover.everywhere import REACH, C, Pass, Sky, _solve_place, _strip, arrays, closest, from_event, scatter, verdict
from flyover.places import PlaceHint, TimeHint, distance
from flyover.tracks import EARTH_R


def test_strips_cover_every_cell_once_and_match_direct_geometry():
    n = sky(4, seed=2)
    nd = (n.t, n.lat, n.lon, n.z)
    ny = nx = 40
    d = 500 / EARTH_R
    i0 = np.flatnonzero(n.track == 1)
    mid = i0[len(i0) // 2]
    la0, lo0 = n.lat[mid] - 20 * d, n.lon[mid] - 20 * d
    ground = np.full((ny, nx), 200.0)
    seen = {}
    for i in i0[:-1]:
        out = np.empty((ny * nx, 5))
        m = _strip(i, nd, n.track, la0, lo0, d, d, ny, nx, 6000.0, False, out, FLAT.args, ground)
        for row in out[:m]:
            assert int(row[0]) not in seen
            seen[int(row[0])] = row
    for cell in range(ny * nx):
        la, lo = la0 + (cell // nx + 0.5) * d, lo0 + (cell % nx + 0.5) * d
        _, ta, r, v = closest(mid, la, lo, 200.0, nd, n.track, 200)
        if r < 5900:
            assert seen[cell][1] == pytest.approx(ta, abs=0.5)
            assert seen[cell][2] == pytest.approx(r, rel=0.02)
            assert seen[cell][3] == pytest.approx(v, rel=0.02)
    assert len(seen) > 100
    assert REACH.max() < 20e3 and C == 340


@pytest.mark.parametrize("jets", [False, True])
def test_finds_the_listener(jets):
    for nodes, lat, lon, start, events, tracks in cases(3, 4):
        passes = [from_event(e) for e in events]
        if jets:  # only distance over speed is known
            passes = [Pass(p.tca, p.tca_sd, p.ln_tau, p.ln_tau_sd, "") for p in passes]
        length = max(p.tca for p in passes) + 60
        a = Sky(nodes, FLAT).find(
            passes, length, TimeHint(start + 300, 1800), PlaceHint(WORLD, lat + 0.001, lon, 50e3), 10
        )
        s = a.spots[0]
        assert distance(s.lat, s.lon, lat, lon) < (900 if jets else 500)
        assert s.tracks == tracks
        assert a.score > max(a.shuffled)


def test_scatter_keeps_count_and_gap():
    t = np.array([100.0, 160.0, 900.0])
    for seed in range(20):
        s = np.sort(scatter(t, 1000.0, np.random.default_rng(seed)))
        assert len(s) == 3 and np.diff(s).min() >= 60 - 1e-9 and s[0] >= 0 and s[-1] <= 1000


def test_a_wide_search_looks_closer_at_its_best_places():
    nodes, lat, lon, start, events, tracks = next(cases(3, 1))
    passes = [from_event(e) for e in events]
    length = max(p.tca for p in passes) + 60
    a = Sky(nodes, FLAT).find(passes, length, TimeHint(start + 60, 600), PlaceHint(WORLD, lat, lon, 90e3), 6)
    assert distance(a.spots[0].lat, a.spots[0].lon, lat, lon) < 500
    v = verdict(a)
    assert v["passed"] and v["planes"] == 3 and v["radius"] < 2000
    assert abs(sum(x.mass for x in a.spots) + a.nothing - 1) < 0.02


def test_no_answer_when_the_planes_are_not_in_the_data():
    nodes, lat, lon, start, events, tracks = next(cases(3, 1))
    passes = [from_event(e) for e in events]
    length = max(p.tca for p in passes) + 60
    gone = nodes.take(~np.isin(nodes.track, tracks))
    a = Sky(gone, FLAT).find(passes, length, TimeHint(start + 60, 600), PlaceHint(WORLD, lat, lon, 50e3), 20)
    assert not verdict(a)["passed"]


def test_stops_when_asked():
    nodes, lat, lon, start, events, _ = next(cases(2, 1))
    passes = [from_event(e) for e in events]
    where = PlaceHint(WORLD, lat, lon, 50e3)
    assert Sky(nodes, FLAT).find(passes, 900.0, TimeHint(start, 600), where, stop=lambda: True) is None


def test_errors_of_place_and_start_match_the_curvature():
    nodes, lat, lon, start, events, tracks = next(cases(3, 1))
    passes = [from_event(e) for e in events]
    obs, info, _, _ = arrays(passes, 3600.0)
    nd = (nodes.t, nodes.lat, nodes.lon, nodes.z)
    who = [np.flatnonzero(nodes.track == k) for k in tracks]
    at = []
    for w, p in zip(who, passes, strict=True):
        far = distance(nodes.lat[w], nodes.lon[w], lat, lon)
        at.append(w[np.argmin(far)])
        assert abs(nodes.t[at[-1]] - start - p.tca) < 40
    la, lo, st, cov = _solve_place(lat, lon, start, np.array(at), nd, nodes.track, obs, info, FLAT.args, 3000.0)
    assert distance(la, lo, lat, lon) < 500 and abs(st - start) < 5
    assert 0.1 < cov[2, 2] ** 0.5 < 5 and 10 < cov[0, 0] ** 0.5 < 500
