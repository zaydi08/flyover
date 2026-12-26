from datetime import UTC, date, datetime

import pytest

from flyover.app import inputs
from flyover.app.inputs import InputError, build_request

NOW = datetime(2026, 12, 26, tzinfo=UTC)
CHICAGO = {"mode": "near", "lat": 41.85, "lon": -87.65, "radius_km": 50}


def ask(time, place, **zone):
    return build_request({**time, **zone}, place, now=NOW)


def rough(day="2026-12-20", clock="15:00", **more):
    return {"mode": "rough", "date": day, "time": clock, **more}


def test_rough_time_near_a_city_takes_its_zone():
    r = ask(rough(), CHICAGO)
    (w,) = r["windows"]
    assert w["zone"] == "America/Chicago"
    assert w["start_utc"] == "2026-12-20T19:00:00+00:00"
    assert w["end_utc"] == "2026-12-20T23:00:00+00:00"
    assert w["center_utc"] == "2026-12-20T21:00:00+00:00"
    assert (r["hours"], r["prior"]) == (4, "gaussian")


def test_exact_time_allows_for_a_clock_that_was_off():
    r = ask({**rough(), "mode": "exact"}, CHICAGO)
    assert r["hours"] * 60 == pytest.approx(5)


def test_day_is_local_midnight_to_midnight_even_when_clocks_change():
    day = {"mode": "day"}
    assert ask({**day, "date": "2026-12-20"}, CHICAGO)["hours"] == 24
    assert ask({**day, "date": "2026-03-08"}, CHICAGO)["hours"] == 23
    assert ask({**day, "date": "2026-11-01"}, CHICAGO)["hours"] == 25


def test_upload_time_searches_backward_only():
    r = ask({**rough(clock="18:00"), "mode": "upload"}, CHICAGO)
    (w,) = r["windows"]
    assert w["end_utc"] == "2026-12-21T00:00:00+00:00"
    assert (r["hours"], w["center_utc"], r["prior"]) == (6, None, "flat")


def test_several_zones_must_be_asked_about():
    r = ask(rough(), {"mode": "country"})
    assert r["needs_zone"]
    assert r["zone_choices"] == [
        "America/New_York",
        "America/Chicago",
        "America/Denver",
        "America/Los_Angeles",
        "America/Phoenix",
    ]


def test_arizona_and_denver_differ_in_summer():
    r = ask(rough("2026-07-01"), {"mode": "state", "states": ["AZ"]})
    assert r["needs_zone"]
    assert r["zone_choices"] == ["America/Denver", "America/Phoenix"]


def test_zones_that_agree_that_day_need_no_question():
    r = ask(rough("2026-12-20"), {"mode": "state", "states": ["AZ"]})
    assert not r["needs_zone"] and len(r["windows"]) == 1


def test_unknown_zone_tests_each_local_time():
    r = ask(rough(), {"mode": "state", "states": ["TN"]}, zone="each")
    starts = {w["zone"]: w["start_utc"] for w in r["windows"]}
    assert starts == {
        "America/New_York": "2026-12-20T18:00:00+00:00",
        "America/Chicago": "2026-12-20T19:00:00+00:00",
    }
    assert r["hours"] == 4


def test_utc_and_named_zones_are_accepted():
    r = ask(rough(), {"mode": "country"}, zone="UTC")
    assert r["windows"][0]["center_utc"] == "2026-12-20T15:00:00+00:00"


def test_unknown_place_needs_a_real_zone_and_warns():
    place = {"mode": "unknown"}
    assert ask(rough(), place)["needs_zone"]
    with pytest.raises(InputError):
        ask(rough(), place, zone="each")
    assert ask(rough(), place, zone="UTC")["warnings"]


def test_repeated_autumn_hour_covers_both_readings():
    r = ask(rough("2026-11-01", "01:30", half_width_min=10), CHICAGO)
    assert r["hours"] * 60 == pytest.approx(80)
    assert "twice" in r["warnings"][0]


@pytest.mark.parametrize(
    "time, field",
    [
        (rough("2026-03-08", "02:30"), "time"),  # skipped when clocks go forward
        (rough("2027-01-05"), "date"),  # future
        (rough(""), "date"),
        (rough(clock=""), "time"),
        (rough(half_width_min=721), "width"),
        (rough(half_width_min="nan"), "width"),
        ({"mode": "guess"}, "time"),
    ],
)
def test_bad_times_point_at_the_field(time, field):
    with pytest.raises(InputError) as e:
        ask(time, CHICAGO)
    assert e.value.field == field


@pytest.mark.parametrize(
    "place, field",
    [
        ({"mode": "near"}, "place"),
        ({"mode": "near", "lat": 95, "lon": 0}, "place"),
        ({**CHICAGO, "radius_km": 0}, "radius"),
        ({"mode": "state", "states": []}, "state"),
        ({"mode": "state", "states": ["ZZ"]}, "state"),
    ],
)
def test_bad_places_point_at_the_field(place, field):
    with pytest.raises(InputError) as e:
        ask(rough(), place)
    assert e.value.field == field


def test_circle_crossing_a_zone_line_offers_both():
    # Chattanooga keeps Eastern Time, a few km from Central Time counties.
    r = ask(rough(), {"mode": "near", "lat": 35.05, "lon": -85.31, "radius_km": 80})
    assert set(r["zone_choices"]) == {"America/New_York", "America/Chicago"}


def test_country_leaves_out_alaska_and_hawaii_by_default():
    base, _ = inputs.build_area({"mode": "country"})
    full, _ = inputs.build_area({"mode": "country", "alaska": True, "hawaii": True})
    assert "AK" not in base["states"] and "HI" not in base["states"]
    assert len(full["states"]) == 51
    # Census land area is 7.65 million km2; the simplified shapes include some water.
    assert base["area_km2"] == pytest.approx(7.65e6, rel=0.05)


def test_circle_area():
    area, _ = inputs.build_area(CHICAGO)
    assert area["area_km2"] == pytest.approx(7854, rel=0.001)


def test_every_state_has_zones():
    assert set(inputs.STATE_ZONES) == set(inputs.states())


def test_place_search():
    assert inputs.search_places("Chicago")[0]["label"] == "Chicago, IL"
    assert inputs.search_places("springfield, il")[0]["label"] == "Springfield, IL"
    assert inputs.search_places("Springfield, Illinois")[0]["label"] == "Springfield, IL"
    assert inputs.search_places("zurich")[0]["name"] == "Zürich"
    assert inputs.search_places("41.9, -87.6")[0]["lat"] == 41.9
    assert inputs.search_places("x") == []


def test_biggest_saving_names_one_detail():
    r = ask(rough(), CHICAGO)
    assert inputs.biggest_saving(r) == {"detail": "time", "factor": pytest.approx(48)}
    r = ask(rough(), {"mode": "country"}, zone="UTC")
    assert inputs.biggest_saving(r)["detail"] == "place"
    exact = ask({**rough(), "mode": "exact"}, CHICAGO)
    assert inputs.biggest_saving(exact) is None


def test_distinct_zones_merges_equal_clocks():
    names = ["America/New_York", "America/Detroit"]
    assert inputs.distinct_zones(names, date(2026, 7, 1)) == ["America/New_York"]
