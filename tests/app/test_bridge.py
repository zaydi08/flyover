import threading
import time

import pytest

from flyover.app import bridge as module
from flyover.app.bridge import SAMPLES, Bridge

ROUGH = {"mode": "rough", "date": "2026-06-14", "time": "15:00"}
DAYTON = {"mode": "near", "lat": 39.76, "lon": -84.19, "radius_km": 50}


@pytest.fixture
def no_parts(monkeypatch):
    monkeypatch.setattr(module, "load_audio", lambda: None)
    monkeypatch.setattr(module, "load_engine", lambda: None)


@pytest.mark.parametrize("permission", [None, False, "true", 1])
def test_nothing_opens_without_permission(permission, tmp_path):
    f = tmp_path / "a.wav"
    f.write_bytes(b"")
    b = Bridge(pick_file=lambda: pytest.fail("the picker must not open"))
    assert not b.open_path(str(f), permission)["ok"]
    assert not b.choose_file(permission)["ok"]


def test_links_and_other_files_are_refused(no_parts, tmp_path):
    b = Bridge()
    assert not b.open_path("https://example.com/video.mp4", True)["ok"]
    assert not b.open_path(str(tmp_path / "notes.txt"), True)["ok"]


@pytest.mark.parametrize("name", SAMPLES)
def test_samples_run_from_start_to_result(name, no_parts):
    b = Bridge()
    opened = b.open_sample(name)
    assert opened["ok"] and opened["recording"]["sample"]
    checked = b.check_hints(opened["time"], opened["place"])
    assert checked["ok"] and not checked["request"]["needs_zone"]
    gram = b.spectrogram(None, None, 2000)
    assert gram["rows"] * gram["cols"] * 4 // 3 <= len(gram["image"]) + 4
    for box in opened["boxes"]:
        assert b.trace(box)["trace"]["ok"]
    result = b.locate(opened["time"], opened["place"], opened["boxes"], [], None)["result"]
    assert result["simulated"] is True
    assert sum(c[2] for c in result["cells"]) + result["spread"] == pytest.approx(1, abs=0.01)
    half, most = (r["area_km2"] for r in result["regions"])
    assert most is None or half <= most  # None: the cells don't hold that much belief
    assert result["spots"][0]["near"]["label"][-4:-2] == ", "
    assert (result["verdict"] == "located") == (result["reason"] is None)


def test_an_empty_box_says_so(no_parts):
    b = Bridge()
    b.open_sample(SAMPLES[0])
    trace = b.trace({"id": "x", "t_start_s": 0, "t_end_s": 5, "f_low_hz": 700, "f_high_hz": 720})["trace"]
    assert not trace["ok"] and trace["error"]


def test_bad_hints_name_their_field():
    r = Bridge().check_hints({**ROUGH, "time": ""}, DAYTON)
    assert (r["ok"], r["field"]) == (False, "time")


def test_without_an_engine_no_result_is_invented(no_parts):
    b = Bridge()
    assert b.check_hints(ROUGH, DAYTON)["estimate"] is None
    r = b.locate(ROUGH, DAYTON, [{"id": "a"}], [], None)
    assert not r["ok"] and "result" not in r


class Engine:
    def __init__(self, act):
        self.act = act

    def locate(self, request, flyovers, progress):
        return self.act(progress)


def wait_for(b, state):
    for _ in range(200):
        r = b.progress()
        if r["state"] == state:
            return r
        time.sleep(0.01)
    raise AssertionError(r)


def test_engine_results_get_regions(monkeypatch):
    act = lambda progress: {"cell_m": 200, "cells": [[1, 2, 0.7], [1, 3, 0.1]], "spread": 0.2}  # noqa: E731
    monkeypatch.setattr(module, "load_engine", lambda: Engine(act))
    b = Bridge()
    assert b.locate(ROUGH, DAYTON, [{"id": "a"}], [], None)["state"] == "running"
    assert [r["level"] for r in wait_for(b, "done")["result"]["regions"]] == [0.5, 0.9]


def test_a_search_can_be_cancelled(monkeypatch):
    begun = threading.Event()

    def act(progress):
        while True:
            begun.set()
            progress(0.5)
            time.sleep(0.005)

    monkeypatch.setattr(module, "load_engine", lambda: Engine(act))
    b = Bridge()
    b.locate(ROUGH, DAYTON, [{"id": "a"}], [], None)
    begun.wait(2)
    b.cancel()
    wait_for(b, "cancelled")


def test_an_engine_crash_is_reported(monkeypatch):
    def act(progress):
        raise RuntimeError("boom")

    monkeypatch.setattr(module, "load_engine", lambda: Engine(act))
    b = Bridge()
    b.locate(ROUGH, DAYTON, [{"id": "a"}], [], None)
    assert "error" in wait_for(b, "failed")


def test_closing_forgets_the_recording(no_parts):
    b = Bridge()
    b.open_sample(SAMPLES[0])
    b.close_recording()
    assert not b.spectrogram(None, None, 100)["ok"]


@pytest.mark.parametrize("fits", [True, False])
def test_a_traced_box_the_search_cannot_use_says_so(monkeypatch, fits):
    class Session:
        def trace(self, box):
            return {"id": "a", "ok": True, "points": [{"t_s": 1, "f_hz": 90, "sigma_hz": 1}], "warnings": []}

    engine = Engine(None)
    engine.usable = lambda points, kind: fits
    monkeypatch.setattr(module, "load_engine", lambda: engine)
    b = Bridge()
    b._session = Session()
    trace = b.trace({"id": "a"})["trace"]
    assert trace["ok"] is fits and ("Can't be used" in trace.get("error", "")) is not fits


def test_the_sound_that_could_be_heard_goes_to_the_search(monkeypatch):
    class Session:
        duration_s = 60

        def audible(self):
            return {"t0_s": 0, "dt_s": 5, "jet": [1], "propeller": [2]}

    seen = {}

    class Keeps(Engine):
        def locate(self, request, flyovers, progress):
            seen.update(request)
            return {"cell_m": 200, "cells": [], "spread": 1}

    monkeypatch.setattr(module, "load_engine", lambda: Keeps(None))
    b = Bridge()
    b._session = Session()
    b.locate(ROUGH, DAYTON, [{"id": "a", "kind": "jet"}], [], None)
    wait_for(b, "done")
    assert seen["audible"]["jet"] == [1]
