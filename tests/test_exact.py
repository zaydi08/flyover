"""Checking places against the sound, in the made-up sky of test_locate with made-up tone maps."""

import copy

import numpy as np
import pytest
from test_locate import FLAT, WORLD, cases

from flyover import exact
from flyover.audio.together import LOG_STEP, PACKED, STEP_S, find_together, pack, tone_map
from flyover.everywhere import CHECKED_SCORE, Found, Sky, Spot, from_event, verdict
from flyover.places import PlaceHint, TimeHint, distance
from flyover.tracks import EARTH_R


def tones(nodes, tracks, passes, lat, lon, start, length, seed=0, strength=2.5):
    """Noise plus one tone per plane, along the pitch this listener would hear."""
    rng = np.random.default_rng(seed)
    z = np.clip(rng.normal(0, 1, (int(length / STEP_S), 600)), -2, 3)
    for k, (track, p) in enumerate(zip(tracks, passes, strict=True)):
        te, pos = exact._path(nodes, track, lat, lon, float(FLAT(np.degrees(lat), np.degrees(lon))[0]), start + p.tca)
        far = np.sqrt((pos**2).sum(1))
        ta = te + far / exact.C - start
        rows = np.arange(len(z))
        shift = np.interp((rows + 0.5) * STEP_S, ta[1:], -np.log(np.diff(ta) / 0.5))
        near = np.abs((rows + 0.5) * STEP_S - ta[far.argmin()]) < 45
        z[rows[near], np.round(200 + 40 * k + shift[near] / LOG_STEP).astype(int)] = strength
    return pack(z)


@pytest.fixture(scope="module")
def scene():
    nodes, lat, lon, start, events, tracks = next(iter(cases(3, 1)))
    passes = [from_event(e) for e in events]
    length = max(p.tca for p in passes) + 60
    return nodes, lat, lon, start, passes, tracks, length, tones(nodes, tracks, passes, lat, lon, start, length)


def spot(lat, lon, start, tracks, mass, east=0.0, north=0.0):
    return Spot(
        lat + north / EARTH_R, lon + east / EARTH_R / np.cos(lat), start, 0.0, mass, np.eye(3) * 1e4, list(tracks), 0.0
    )


def test_sound_is_strongest_along_the_curve_of_the_true_place(scene):
    nodes, lat, lon, start, passes, tracks, _, z = scene
    ground = float(FLAT(np.degrees(lat), np.degrees(lon))[0])
    te, pos = exact._path(nodes, tracks[0], lat, lon, ground, start + passes[0].tca)
    right = exact.collect(z, te, pos, start, 0.0, 0.0)
    others = [exact.collect(z, te, pos, start, 2500.0 * np.sin(a), 2500.0 * np.cos(a)) for a in range(6)]
    late = exact.collect(z, te, pos, start + 25, 0.0, 0.0)
    assert right > 3 * max(late, np.median(others)) and right > max(others)


def test_check_moves_a_place_onto_the_right_spot_and_prefers_it(scene):
    nodes, lat, lon, start, passes, tracks, _, z = scene
    near = spot(lat, lon, start + 1.5, tracks, 0.3, 350, -250)
    wrong = spot(lat, lon, start, tracks, 0.5, 4000, 5000)
    found = exact.check(Found([wrong, near], 3.0, [0.0] * 5, 0.2), passes, nodes, FLAT, z)
    s = found.spots[0]
    assert s is near and s.mass > 0.9
    assert distance(s.lat, s.lon, lat, lon) < 150
    assert abs(s.start - start) < 1
    assert found.checked > 4 and found.score == 3.0
    assert sum(x.mass for x in found.spots) + found.nothing == pytest.approx(1)


def test_sound_without_the_curves_lowers_the_score(scene):
    nodes, lat, lon, start, passes, tracks, length, z = scene
    # the same curves, heard 40 s too late
    a = spot(lat, lon, start, tracks, 0.9)
    found = exact.check(Found([a], 3.0, [0.0] * 5, 0.1), passes, nodes, FLAT, np.roll(z, 80, axis=0).copy())
    assert found.checked < 3.0


def test_nothing_is_said_without_a_falling_tone(scene):
    nodes, lat, lon, start, passes, tracks, _, z = scene
    flat = [copy.copy(p) for p in passes]
    for p in flat:
        p.ln_v = None
    found = exact.check(Found([spot(lat, lon, start, tracks, 0.9)], 3.0, [0.0] * 5, 0.1), flat, nodes, FLAT, z)
    assert found.checked is None and found.spots[0].mass == 0.9


def test_the_whole_search_gets_closer(scene):
    nodes, lat, lon, start, passes, _, length, z = scene
    found = Sky(nodes, FLAT).find(passes, length, TimeHint(start + 30, 150), PlaceHint(WORLD, lat, lon, 50e3), 10)
    exact.check(found, passes, nodes, FLAT, z, 150)
    s = found.spots[0]
    assert distance(s.lat, s.lon, lat, lon) < 150 and found.checked > found.score


def test_two_planes_are_enough_only_after_a_good_check():
    def judge(planes, checked):
        s = Spot(0.7, -1.7, 0.0, 0.0, 1.0, np.eye(3) * 1e4, [*range(planes), -1], 0.0)
        return verdict(Found([s], 12.0, [0.0, 0.5, 0.2, 0.1, 0.3], 0.0, checked))["passed"]

    assert judge(3, None) and not judge(2, None)
    assert judge(2, CHECKED_SCORE[2]) and not judge(2, CHECKED_SCORE[2] - 0.1)
    assert judge(3, CHECKED_SCORE[3]) and not judge(3, CHECKED_SCORE[3] - 0.1)
    assert not judge(1, 50.0)


def test_the_finder_can_reuse_the_map_and_packing_keeps_it():
    x = np.random.default_rng(1).normal(0, 0.1, 12000 * 60).astype(np.float32)
    z = tone_map(x, 12000)
    before = z.copy()
    assert find_together(x, 12000) == find_together(x, 12000, z=z)
    assert np.array_equal(z, before)
    assert np.abs(pack(z) / PACKED - z).max() <= 0.5 / PACKED + 1e-6
