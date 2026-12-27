"""The real search on real flights: one hour around Phoenix on 23 December 2026, cut out by packaging/make_sample.py."""

import copy
import io
import json
import urllib.error
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from flyover import api, flights
from flyover.app import inputs

DATA = Path(__file__).parents[1] / "data"
SAVED = json.loads((DATA / "search.json").read_text())
CAIRO = {"kind": "circle", "lat": 30.04, "lon": 31.24, "radius_km": 50}
MAINE = {"kind": "circle", "lat": 46.9, "lon": -69.0, "radius_km": 50}


@pytest.fixture(autouse=True)
def saved_flights(monkeypatch):
    monkeypatch.setenv("FLYOVER_HOME", str(DATA))

    def no_network(*args, **kwargs):
        raise urllib.error.URLError("tests are offline")

    monkeypatch.setattr(flights, "_open", no_network)
    flights._sizes.clear()


def request(**changes):
    return {**copy.deepcopy(SAVED["request"]), **changes}


def window(start, hours, zone="UTC"):
    a = datetime.fromisoformat(start).replace(tzinfo=UTC)
    return {"zone": zone, "start_utc": a.isoformat(), "end_utc": (a + timedelta(hours=hours)).isoformat()}


def run(req, flyovers=None, simulated=True):
    return api.locate(req, flyovers or SAVED["flyovers"], lambda *_: None, simulated)


def km_off(result):
    best = result["spots"][0]
    return inputs.distance_km(best["lat"], best["lon"], *SAVED["true_spot"])


def test_traced_flyovers_find_the_simulated_listener():
    result = run(request())
    assert result["simulated"] and km_off(result) < 0.3
    assert sum(c[2] for c in result["cells"]) + result["spread"] == pytest.approx(1, abs=1e-3)
    matched = [c for c in result["evidence"] if c["matched"]]
    assert len(matched) >= 3 and result["planes"] == len(matched)
    for card in matched:
        assert card["fit_error_hz"] < 3
        assert card["predicted"]["closest_time_s"] == pytest.approx(card["measured"]["closest_time_s"], abs=5)
    assert len(result["chance"]["wrong_date_scores"]) == api.SHUFFLES
    assert result["silence"]["minutes"] > 1
    json.dumps(result)


def test_a_real_file_is_only_located_with_hints_like_the_tested_ones(monkeypatch):
    fits = {"verdict": "located", "reason": None, "chance": {"score": 9, "wrong_date_scores": [1], "passed": True}}
    monkeypatch.setattr(api, "_locate", lambda *_: copy.deepcopy(fits))
    exact = [window("2026-12-23T16:00", 5 / 60)]
    wide = {**request()["area"], "radius_km": 100}
    assert run(request(), simulated=True)["verdict"] == "located"
    assert run(request(windows=exact), simulated=False)["verdict"] == "located"
    assert run(request(windows=[window("2026-12-23T16:00", 10 / 60)]), simulated=False)["verdict"] == "located"
    for loose in ({}, {"windows": exact, "area": wide}, {"windows": exact, "area": {"kind": "country"}}):
        held = run(request(**loose), simulated=False)
        assert held["verdict"] == "possible" and held["reason"] == api.WIDE
    fits["chance"]["score"] = api.WIDE_SCORE + 1
    assert run(request(), simulated=False)["verdict"] == "located"


def test_the_reason_names_what_is_missing():
    found = SimpleNamespace(spots=[1], checked=None)
    why = lambda heard, **x: api._why_not({"planes": 3, "luck": 0.0, **x}, heard, found)  # noqa: E731
    assert "One flyover is not enough" in why(1)
    assert "Only 2 of the 5" in why(5, planes=2)
    assert why(5, luck=0.5) == api.CHANCE
    assert "too far from each other" in why(5)
    found.checked = 9.5  # every plane around was listened for, so fewer can do
    assert why(1, planes=1) == api.CHANCE
    assert "too far from each other" in why(5, planes=2)
    found.checked = 5.5
    assert why(5, planes=2) == api.CHANCE


def test_each_spots_own_time_zone_gives_the_same_answer():
    right = request()["windows"][0]
    shift = timedelta(hours=-3)
    wrong = {
        "zone": "America/New_York",
        **{k: (datetime.fromisoformat(right[k]) + shift).isoformat() for k in ("start_utc", "end_utc", "center_utc")},
    }
    result = run(request(windows=[wrong, right]))
    assert km_off(result) < 0.3


def test_estimate_counts_the_aircraft():
    out = api.estimate(request())
    assert out["n_aircraft"] > 100 and out["problem"] is None and out["download_days"] == []


def test_no_flight_data_is_not_called_weak_evidence():
    abroad = run(request(area=CAIRO))
    assert abroad["verdict"] == "no_flight_data" and "contiguous US" in abroad["reason"]
    assert "contiguous US" in api.estimate(request(area=CAIRO))["problem"]
    alaska = run(request(area={"kind": "states", "states": ["AK"]}))
    assert alaska["verdict"] == "no_flight_data"
    empty = run(request(area=MAINE))
    assert empty["verdict"] == "no_flight_data" and "all day" in empty["reason"]
    quiet = run(request(windows=[window("2026-12-23T02:00", 1)]))
    assert quiet["verdict"] == "no_flight_data" and "widen" in quiet["reason"]


def test_a_day_nobody_published_is_no_flight_data(monkeypatch):
    monkeypatch.setattr(flights, "source", lambda day: {})
    late = request(windows=[window("2026-12-20T02:00", 1)])
    assert run(late)["verdict"] == "no_flight_data"
    assert "No flight data has been published" in api.estimate(late)["problem"]


def test_offline_says_so():
    later = request(windows=[window("2026-12-20T02:00", 1)])
    assert api.estimate(later)["download_bytes"] is None
    with pytest.raises(flights.FlightError, match="internet"):
        run(later)


def test_long_spans_are_refused_before_any_download():
    long = request(windows=[window("2026-12-10T00:00", 24 * 6)])
    assert "Narrow it" in api.estimate(long)["problem"]
    with pytest.raises(flights.FlightError, match="Narrow it"):
        run(long)


def test_flyovers_on_two_sides_of_a_cut_are_not_combined():
    a, b = SAVED["flyovers"][:2]
    between = (a["t_end_s"] + b["t_start_s"]) / 2
    used, part, notes = api.pick_flyovers([a, b], [between], None, 600)
    assert len(used) == 1 and "Cuts separate" in notes[0]
    assert part == (0, between)
    used, part, notes = api.pick_flyovers([a, b], [between], True, 600)  # the person says nothing was cut
    assert len(used) == 2 and not notes and part == (0, 600)
    inside = (b["t_start_s"] + b["t_end_s"]) / 2
    used, _, notes = api.pick_flyovers([a, b], [inside], None, 600)
    assert [x.letter for x in used] == ["A"] and "cut inside" in notes[0]


def test_overlapping_points_are_not_counted_as_extra_evidence():
    t = np.arange(0, 30, 0.25)
    seconds, _, _ = api._each_second(t, t, t)
    assert len(seconds) == 30


def test_only_sound_from_the_searched_stretch_counts_as_silence():
    said = {"t0_s": 0, "dt_s": 5, "jet": [1, 2, None, 4], "propeller": [5, None, None, 8]}
    cut, minutes = api._audible({"audible": said}, (5, 20))
    assert cut["propeller"][2] == 8 and np.isnan(cut["jet"][1]) and minutes == pytest.approx(10 / 60)
    assert api._audible({}, (0, 20)) == (None, 0.0)


def test_the_state_grid_matches_the_outlines():
    grid = api.us_grid()
    for town, state in {"Phoenix, AZ": "AZ", "Austin, TX": "TX", "Boston, MA": "MA", "Detroit, MI": "MI"}.items():
        p = inputs.search_places(town)[0]
        i = int(grid(np.radians(p["lat"]), np.radians(p["lon"])))
        assert grid.names[i] == state
    for i, code in enumerate(grid.names):
        if code != "DC":
            assert grid.area[i] / 1e6 == pytest.approx(inputs.states()[code]["area_km2"], rel=0.35), code


class Body(io.BytesIO):
    def __init__(self, data, status, fail_at=None):
        super().__init__(data)
        self.status, self.fail_at = status, fail_at

    def readinto(self, into):
        if self.fail_at is not None and self.tell() >= self.fail_at:
            raise OSError("connection reset")
        limit = None if self.fail_at is None else self.fail_at - self.tell()
        return super().readinto(memoryview(into)[:limit])


def test_a_dropped_download_resumes_where_it_stopped():
    parts = {"aa": bytes(range(256)) * 20, "ab": b"tail" * 100}
    opened, shares = [], []

    def open_url(url, start=0):
        part = url[-2:]
        opened.append((part, start))
        first = part == "aa" and start == 0
        return Body(parts[part][start:], 206 if start else 200, fail_at=1000 if first else None)

    raw = flights.Download({f"x.{k}": len(p) for k, p in parts.items()}, shares.append, open_url, wait=0)
    assert io.BufferedReader(raw, 700).read() == parts["aa"] + parts["ab"]
    assert opened == [("aa", 0), ("aa", 1000), ("ab", 0)]
    assert shares == sorted(shares) and shares[-1] == 1


def test_a_download_can_be_cancelled_and_gives_up_politely():
    def stop(share):
        raise InterruptedError

    with pytest.raises(InterruptedError):
        flights.Download({"x": 10}, stop).readinto(bytearray(4))

    def broken(url, start=0):
        raise OSError

    with pytest.raises(flights.FlightError, match="download stopped"):
        flights.Download({"x": 10}, lambda s: None, broken, wait=0).readinto(bytearray(4))


def test_a_ready_made_day_is_preferred_and_a_damaged_one_is_not_kept(monkeypatch, tmp_path):
    day = date(2026, 12, 23)
    content = (DATA / "tracks/2026-12-23-10km.parquet").read_bytes()
    monkeypatch.setenv("FLYOVER_HOME", str(tmp_path))
    monkeypatch.setattr(flights, "_size", lambda url: len(content))
    monkeypatch.setattr(flights, "_open", lambda url, start=0: Body(content, 200))
    assert list(flights.source(day)) == [flights.READY.format(day=day)]
    flights._sizes[day] = {"archive": 9}  # found before the ready-made day was published
    flights.fetch(day, lambda share: None)
    assert flights.day_path(day).read_bytes() == content

    flights.day_path(day).unlink()
    monkeypatch.setattr(flights, "_open", lambda url, start=0: Body(b"?" * len(content), 200))
    with pytest.raises(flights.FlightError, match="damaged"):
        flights.fetch(day, lambda share: None)
    assert list(flights.day_path(day).parent.iterdir()) == []


def test_the_archive_is_used_when_no_ready_made_day_exists(monkeypatch):
    sizes = {"aa": 20, "ab": 5}
    monkeypatch.setattr(flights, "_size", lambda url: sizes.get(url[-2:], 0))
    assert list(flights.source(date(2026, 1, 2)).values()) == [20, 5]


def test_a_box_is_judged_by_the_same_fit_as_the_search():
    whole = SAVED["flyovers"][0]["points"]
    assert api.usable(whole) is True
    start = whole[0][0]
    short = [p for p in whole if p[0] < start + 7]
    assert api.usable(short) is False and api.usable([]) is False
    with pytest.raises(flights.FlightError):
        run(request(), [{**SAVED["flyovers"][0], "points": short}])


def test_a_jet_is_judged_by_its_ripple():
    times = np.arange(0, 60, 1.0)
    ripple = [[t, 1000 * np.sqrt(1 + ((t - 30) / 15) ** 2), 5] for t in times]
    assert api.usable(ripple, "jet") is True
    assert api.usable(ripple[:20], "jet") is False  # it stops before the closest point
    a = {"flyover": "A", "kind": "jet", "points": ripple}
    used, _, _ = api.pick_flyovers([a], [], True, 60)
    assert used[0].echo and used[0].tca == pytest.approx(30, abs=0.1)
    assert np.exp(used[0].as_pass(10).ln_tau) == pytest.approx(15, rel=0.01) and used[0].as_pass(10).tca < 21


def test_an_echo_and_a_falling_tone_at_the_same_moment_are_one_plane():
    fall = SAVED["flyovers"][0]
    tca = api.pick_flyovers([fall], [], True)[0][0].tca
    times = np.arange(max(tca - 25, 0), tca + 30, 1.0)
    echo = [[t, 1000 * np.sqrt(1 + ((t - tca) / 15) ** 2), 5] for t in times]
    used, _, notes = api.pick_flyovers([fall, {"flyover": "Z", "kind": "jet", "points": echo}], [], True)
    assert [x.letter for x in used] == [fall["flyover"]] and "the same plane" in notes[0]
