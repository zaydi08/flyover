import numpy as np
import pytest

from flyover import physics as ph

C = 340.0


def test_limits_give_back_speed():
    f = ph.straight_flyby(np.array([-3000.0, 3000.0]), 100.0, 60.0, 800.0, 0.0, C)
    assert C * (f[0] - f[1]) / (f[0] + f[1]) == pytest.approx(60.0, rel=1e-3)


def test_slope_at_closest_approach():
    t = np.array([-0.01, 0.0, 0.01])
    f = ph.straight_flyby(t, 100.0, 60.0, 800.0, 0.0, C)
    assert f[1] == pytest.approx(100.0)
    assert (f[2] - f[0]) / 0.02 == pytest.approx(-100 * 60**2 / (C * 800), rel=1e-3)


def test_track_curve_matches_closed_form_without_wind():
    te = np.arange(-60, 60, 1.0)
    pos = np.c_[60 * te, np.full_like(te, 600.0), np.full_like(te, 800.0)]  # slant 1000 m
    ta, ratio, rng = ph.heard_curve(te, pos, C)
    assert rng.min() == pytest.approx(1000.0)
    got = 100 * ratio
    want = ph.straight_flyby(ta, 100.0, 60.0, 1000.0, 1000 / C, C)
    assert np.allclose(got[1:-1], want[1:-1], atol=0.03)


def test_sound_from_three_km_is_about_nine_seconds_late():
    te = np.arange(-60, 60, 1.0)
    pos = np.c_[60 * te, np.zeros_like(te), np.full_like(te, 3000.0)]
    ta, _, _ = ph.heard_curve(te, pos, C)
    assert ta[60] - te[60] == pytest.approx(3000 / C)


def test_wind_carries_sound():
    te = np.array([0.0, 1.0, 2.0])
    pos = np.tile([1000.0, 0.0, 0.0], (3, 1))
    ta, _, _ = ph.heard_curve(te, pos, C, wind=(-20.0, 0.0))
    assert ta[0] == pytest.approx(1000 / 360)


def test_fit_recovers_known_flyby():
    rng = np.random.default_rng(1)
    t = np.arange(-40, 40, 1.0)
    f = ph.straight_flyby(t, 92.0, 55.0, 700.0, 3.0, C) + rng.normal(0, 0.2, len(t))
    fit = ph.fit_flyby(t, f, C)
    assert fit.v == pytest.approx(55, abs=4 * fit.sd[1])
    assert fit.d == pytest.approx(700, abs=4 * fit.sd[2])
    assert fit.tca == pytest.approx(3, abs=4 * fit.sd[3])
    assert fit.sd[2] < 30


def test_fit_error_bars_are_honest():
    rng = np.random.default_rng(2)
    t = np.arange(-40, 40, 1.0)
    clean = ph.straight_flyby(t, 92.0, 55.0, 700.0, 0.0, C)
    pulls = []
    for _ in range(80):
        fit = ph.fit_flyby(t, clean + rng.normal(0, 0.3, len(t)), C)
        pulls.append([(fit.v - 55) / fit.sd[1], (fit.d - 700) / fit.sd[2], fit.tca / fit.sd[3]])
    assert np.all(np.abs(np.std(pulls, axis=0) - 1) < 0.3)
