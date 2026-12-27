"""The fast check of many places gives what exact.py gives one place at a time (made-up sky, made-up tone maps)."""

import numpy as np
import pytest
from test_exact import FLAT, scene  # noqa: F401

from flyover import exact
from flyover.settle import settle
from flyover.tracks import EARTH_R

ALL = (0, 599)


@pytest.fixture(scope="module")
def sky(scene):  # noqa: F811
    """The scene of test_exact as settle() takes it, with the node where each plane is closest."""
    nodes, lat, lon, start, passes, tracks, _, z = scene
    who = []
    for track, p in zip(tracks, passes, strict=True):
        i = np.flatnonzero(nodes.track == track)
        i = i[np.abs(nodes.t[i] - start - p.tca) < 60]
        far = np.hypot((nodes.lat[i] - lat) * EARTH_R, (nodes.lon[i] - lon) * EARTH_R * np.cos(lat))
        who.append(i[np.hypot(far, nodes.z[i]).argmin()])
    tca = np.array([p.tca for p in passes])
    return nodes, lat, lon, start, np.array(who), tca, z


def around(lat, lon, start, n, reach, late, seed=0):
    rng = np.random.default_rng(seed)
    east, north, off = rng.uniform(-reach, reach, n), rng.uniform(-reach, reach, n), rng.uniform(-late, late, n)
    return np.c_[lat + north / EARTH_R, lon + east / (EARTH_R * np.cos(lat)), start + off]


def run(sky, places, clock, bands=None, who=None, z=None, first_row=0):
    nodes, _, _, _, mine, tca, tones = sky
    who = np.tile(mine, (len(places), 1)) if who is None else who
    bands = [ALL] * len(tca) if bands is None else bands
    z = tones if z is None else z
    return settle(z, first_row, nodes, nodes.track, FLAT.args, places, who, tca, bands, clock)


def slowly(sky, place, j, move):
    nodes, _, _, _, who, tca, z = sky
    lat, lon, start = place
    ground = float(FLAT(np.degrees(lat), np.degrees(lon))[0])
    te, pos = exact._path(nodes, nodes.track[who[j]], lat, lon, ground, start + tca[j])
    return exact.collect(z, te, pos, start + move[2], move[0], move[1])


def test_only_the_band_counts(sky):
    _, lat, lon, start, who, _, z = sky
    truth = np.array([[lat, lon, start]])
    _, full = run(sky, truth, 0)
    # test_exact draws plane k's tone 200 + 40 k columns up
    bands = [(200 + 40 * k - 12, 200 + 40 * k + 12) for k in range(len(who))]
    _, tight = run(sky, truth, 0, bands)
    _, empty = run(sky, truth, 0, [(450, 480)] * len(who))
    assert (tight <= full * 1.001).all() and (tight > 0.6 * full).all()
    assert (empty < 0.1 * full).all()


def test_the_first_row_moves_the_tone_map(sky):
    _, lat, lon, start, _, _, z = sky
    places = around(lat, lon, start, 5, 500, 1)
    late = np.vstack([np.zeros((40, z.shape[1]), z.dtype), z])
    a = run(sky, places, 1)
    b = run(sky, places, 1, z=late, first_row=40)
    np.testing.assert_allclose(a[0], b[0])
    np.testing.assert_allclose(a[1], b[1], rtol=1e-3, atol=0.1)


def test_a_place_without_a_plane_gets_no_number_and_keeps_the_others(sky):
    _, lat, lon, start, who, _, _ = sky
    places = around(lat, lon, start, 3, 300, 1)
    some = np.tile(who, (3, 1))
    some[1, 0] = -1
    some[2] = -1
    _, sound = run(sky, places, 1, who=some)
    assert np.isfinite(sound[0]).all()
    assert np.isnan(sound[1, 0]) and np.isfinite(sound[1, 1:]).all()
    assert np.isnan(sound[2]).all()
    best, sound = run(sky, places[:0], 1, who=some[:0])
    assert best.shape == (0, 3) and sound.shape == (0, len(who))


def test_settling_ends_where_the_slow_check_does(sky):
    nodes, lat, lon, start, who, tca, z = sky
    places = around(lat, lon, start, 4, 500, 2, seed=3)
    moved, sound = run(sky, places, 6)
    ground = float(FLAT(np.degrees(lat), np.degrees(lon))[0])
    for p, m, s in zip(places, moved, sound, strict=True):
        paths = [
            exact._path(nodes, nodes.track[i], p[0], p[1], ground, p[2] + t) for i, t in zip(who, tca, strict=True)
        ]
        there, slow = exact._settle(z, paths, p[2], 6)
        assert np.hypot(*(m - there)[:2]) < 60 and abs(m[2] - there[2]) < 0.3
        np.testing.assert_allclose(s, slow, rtol=0.03, atol=1)
