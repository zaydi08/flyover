"""Tracing tones, fitting exact curves to them and listening for every plane, in the made-up sky of test_locate."""

import copy

import numpy as np
import pytest
from test_locate import FLAT, WORLD, cases

from flyover import curves, listen
from flyover.audio.line import follow, trace
from flyover.audio.together import LOG_STEP, PACKED, STEP_S, pack
from flyover.everywhere import Pass, Sky, from_event, verdict
from flyover.physics import straight_flyby
from flyover.places import PlaceHint, TimeHint, distance
from flyover.tracks import EARTH_R


def velocities(n):
    return tuple(np.asarray(v, float) for v in (n.vx, n.vy, n.vz))


def closest_nodes(nodes, tracks, passes, lat, lon, start):
    out = []
    for track, p in zip(tracks, passes, strict=True):
        i = np.flatnonzero((nodes.track == track) & (np.abs(nodes.t - start - p.tca) < 60))
        out.append(i[distance(nodes.lat[i], nodes.lon[i], lat, lon).argmin()])
    return np.array(out)


def sound(nodes, who, passes, lat, lon, start, length, strength):
    """Noise plus one tone per plane, along the pitch this listener would hear."""
    z = np.clip(np.random.default_rng(0).normal(0, 1, (int(length / STEP_S), 600)), -2, 3)
    ground = float(FLAT(np.degrees(lat), np.degrees(lon))[0])
    nd = (nodes.t, nodes.lat, nodes.lon, nodes.z)
    for k, (i, p) in enumerate(zip(who, passes, strict=True)):
        rows = np.arange(max(int((p.tca - 60) / STEP_S), 0), min(int((p.tca + 60) / STEP_S), len(z)))
        y = np.empty(len(rows))
        curves.heard((rows + 0.5) * STEP_S + start, i, nd, velocities(nodes), nodes.track, lat, lon, ground, y)
        rows, y = rows[np.isfinite(y)], y[np.isfinite(y)]
        z[rows, np.round(200 + 40 * k + y / LOG_STEP).astype(int)] = strength
    return pack(z)


@pytest.fixture(scope="module")
def scene():
    nodes, lat, lon, start, events, tracks = next(iter(cases(3, 1)))
    passes = [from_event(e) for e in events]
    length = max(p.tca for p in passes) + 90
    who = closest_nodes(nodes, tracks, passes, lat, lon, start)
    return nodes, lat, lon, start, passes, tracks, length, who


def flyby(time=100.0, v=80.0, tau=12.0, overtones=(200,), strength=3.0, seed=0):
    z = np.clip(np.random.default_rng(seed).normal(0, 1, (400, 600)), -2, 3)
    rows = np.arange(int((time - 40) / STEP_S), int((time + 40) / STEP_S))
    y = np.log(straight_flyby((rows + 0.5) * STEP_S, 1.0, v, v * tau, time)) / LOG_STEP
    for c in overtones:
        z[rows, np.round(c + y).astype(int)] = strength
    return z


def test_a_tone_is_followed_from_a_rough_first_guess():
    q = follow(flyby(), 102.0, 88.0, 14.0)
    assert q.time_s == pytest.approx(100, abs=0.5)
    assert q.speed == pytest.approx(80, rel=0.05)
    assert q.tau == pytest.approx(12, rel=0.08)
    assert q.rms < 0.003


def test_noise_has_no_line():
    assert follow(flyby(strength=0.0), 100.0, 80.0, 12.0) is None


def test_two_finds_of_one_plane_become_one():
    def found(time, v):
        return Pass(time, 1.0, np.log(12), 0.1, "propeller", np.log(v), np.eye(3) * 0.01, 0.5)

    echo = Pass(30.0, 4.0, np.log(20), 0.3, "jet", confidence=0.4)
    passes, kept = trace([found(101.0, 84.0), echo, found(99.0, 76.0)], pack(flyby(overtones=(200, 350))))
    assert len(passes) == 2 and kept[0] == 1 and kept[1] in (0, 2)
    assert passes[0].line is None and passes[0].confidence == 0.4
    assert passes[1].line is not None and passes[1].tca == pytest.approx(100, abs=0.5)


def test_exact_pitch_matches_a_straight_flight():
    """A plane flying straight and level past a listener sounds as physics.py says."""
    t = np.arange(0.0, 200.0, 5.0)
    lat, lon, v = np.radians(40.0), np.radians(-90.0), 90.0
    x = v * (t - 100.0)
    nd = (t, np.full(len(t), lat + 800 / EARTH_R), lon + x / EARTH_R / np.cos(lat), np.full(len(t), 600.0))
    vel = (np.full(len(t), v), np.zeros(len(t)), np.zeros(len(t)))
    far = np.hypot(800, 600)
    times, out = np.arange(70.0, 140.0), np.empty(70)
    curves.heard(times, 20, nd, vel, np.zeros(len(t), np.int64), lat, lon, 0.0, out)
    want = np.log(straight_flyby(times, 1.0, v, far, 100 + far / curves.C, curves.C))
    assert np.abs(out - want).max() < 3e-4


def lines_of(nodes, who, passes, lat, lon, start):
    ground = float(FLAT(np.degrees(lat), np.degrees(lon))[0])
    nd, out = (nodes.t, nodes.lat, nodes.lon, nodes.z), []
    for i, p in zip(who, passes, strict=True):
        t = np.arange(max(p.tca - 40, 0), p.tca + 40, 2.0)
        y = np.empty(len(t))
        curves.heard(t + start, i, nd, velocities(nodes), nodes.track, lat, lon, ground, y)
        ok = np.isfinite(y)
        out.append((t[ok], y[ok] + 5.0, np.full(ok.sum(), 0.002)))  # the engine's own pitch is unknown
    return out


def test_a_place_moves_to_where_the_lines_fit(scene):
    nodes, lat, lon, start, passes, _, _, who = scene
    jet = np.zeros(3, bool)
    lines, n = curves.pack(lines_of(nodes, who, passes, lat, lon, start), jet)
    rows = np.array([[lat + 700 / EARTH_R, lon - 500 / EARTH_R, start + 2.0]])
    nd = (nodes.t, nodes.lat, nodes.lon, nodes.z)
    args = (nd, velocities(nodes), nodes.track, FLAT.args, 6.0, np.full(3, 0.008))
    o = curves.settle_all(rows, who[None], lines, n, *args)[0]
    assert distance(o[0], o[1], lat, lon) < 30 and abs(o[2] - start) < 0.3
    assert o[9:12].max() < 0.001
    lines[1, 1, : n[1]] = lines[1, 1, : n[1]][::-1]  # a line that rises: no plane sounds like that
    o = curves.settle_all(rows, who[None], lines, n, *args)[0]
    assert o[13] < 0 and distance(o[0], o[1], lat, lon) < 300  # left out, and the others still find the place


def test_a_second_line_that_fits_says_more_than_the_first():
    jet = np.array([False, False])
    one = curves.belief(np.array([[0.003, np.nan]]), np.array([[1.0, np.nan]]), jet)[0]
    two = curves.belief(np.array([[0.003, 0.003]]), np.array([[1.0, 1.0]]), jet)[0]
    poor = curves.belief(np.array([[0.003, 0.01]]), np.array([[1.0, -1.0]]), jet)[0]
    assert poor < one < two and two > 2 * one


def test_rearranged_recordings_keep_every_pass_whole():
    times, side = np.array([100.0, 130.0, 700.0]), np.array([30.0, 30.0, 20.0])
    for seed in range(20):
        new, order = listen.rearrange(times, side, 1000.0, np.random.default_rng(seed))
        assert np.array_equal(np.sort(order), np.arange(2000))
        for t, was, s in zip(new, times, side, strict=True):  # the same sound around each pass as before
            a = int((t - s + 1) * 2)
            assert np.array_equal(
                order[a : a + int(4 * s) - 6], np.arange(int((was - s + 1) * 2), int((was + s - 2) * 2))
            )
        assert new[1] - new[0] == pytest.approx(30)  # they overlap, so they stay together


def test_faint_planes_are_heard_at_the_right_place_only(scene):
    nodes, lat, lon, start, passes, _, length, who = scene
    z = sound(nodes, who, passes, lat, lon, start, length, 1.0)
    chance = listen.by_chance(z)
    places = np.array([[lat, lon, start], [lat + 3000 / EARTH_R, lon, start], [lat, lon, start + 40]])
    heard = listen.listen(z, chance, nodes, FLAT.args, places, np.tile(who, (3, 1)))
    says = listen.evidence(np.tile(who, (3, 1)), heard, np.zeros(len(nodes.t), np.int64), np.full((3, 1), -1))
    assert says[0] > 3 and says[0] > says[1:].max() + 3
    matched = np.tile(who, (3, 1))
    assert not listen.evidence(matched, heard, np.zeros(len(nodes.t), np.int64), matched).any()


def test_noise_is_rarely_called_unlikely():
    z = pack(np.clip(np.random.default_rng(1).normal(0, 1, (7200, 600)), -2, 3))
    chance = listen.by_chance(z)
    assert chance.shape == (len(listen.FAR), len(listen.FAST), listen.OTHER)
    own = np.array([listen._above(x, chance[5, 2]) for x in chance[5, 2]])
    assert np.mean(own < np.log(0.1)) < 0.14  # noise alone mostly collects nothing at all


def test_the_search_uses_the_sound(scene):
    nodes, lat, lon, start, passes, tracks, length, who = scene
    z = sound(nodes, who, passes, lat, lon, start, length, 2.5)
    rough = [copy.copy(p) for p in passes]
    for p in rough:
        p.tca += 2.0
        p.ln_tau += 0.1
    traced, kept = trace(rough, z)
    assert kept == [0, 1, 2] and all(p.line is not None for p in traced)
    hint = TimeHint(start + 60, 150), PlaceHint(WORLD, lat + 0.001, lon, 50e3)
    found = Sky(nodes, FLAT).find(traced, length, *hint, 8, tones=z)
    s = found.spots[0]
    assert s.tracks == tracks and distance(s.lat, s.lon, lat, lon) < 150
    assert found.checked == found.score > max(found.shuffled)
    assert set(verdict(found)) == {"passed", "radius", "luck", "planes"}
    assert PACKED * 3 < 128
