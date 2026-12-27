"""Drive the real screens in a browser. Skipped where Playwright isn't installed.

FLYOVER_CHROMIUM can point at a browser to use instead of Playwright's own.
"""

import base64
import json
import math
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import urllib.request
import wave
from pathlib import Path

import pytest

from flyover import __version__

playwright = pytest.importorskip("playwright.sync_api")


@pytest.fixture(scope="module")
def address():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    # The saved flights cover one hour around Phoenix on 23 December 2026, so nothing is downloaded.
    server = subprocess.Popen(
        [sys.executable, "-m", "flyover.app", "--dev", str(port)],
        stdout=subprocess.PIPE,
        env={**os.environ, "FLYOVER_HOME": str(Path(__file__).parents[1] / "data")},
    )
    server.stdout.readline()
    for _ in range(50):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/").close()
            break
        except OSError:
            import time

            time.sleep(0.1)
    yield f"http://127.0.0.1:{port}/"
    server.terminate()
    server.wait()


@pytest.fixture(scope="module")
def browser():
    with playwright.sync_playwright() as p:
        b = p.chromium.launch(
            executable_path=os.environ.get("FLYOVER_CHROMIUM"), args=["--use-gl=swiftshader", "--ignore-gpu-blocklist"]
        )
        yield b
        b.close()


@pytest.fixture
def page(browser, address):
    page = browser.new_page(viewport={"width": 1240, "height": 790})
    page.set_default_timeout(4000)
    # No internet in tests: this also checks that the bundled outlines stand in for the street map.
    page.route("https://**", lambda route: route.abort())
    crashes = []
    page.on("pageerror", lambda e: crashes.append(str(e)))
    page.goto(address)
    page.wait_for_selector("#samples button")
    yield page
    page.close()
    assert not crashes


SIX = "Six flyovers, time known to 30 minutes"


def sample(page, title=SIX):
    page.locator("#samples").get_by_text(title, exact=True).click()
    page.wait_for_selector("#to-flyovers:enabled")


def flyovers(page):
    sample(page)
    page.click("#to-flyovers")
    page.wait_for_function("document.querySelectorAll('#boxes tbody tr').length === 6")
    page.wait_for_function(
        "[...document.querySelectorAll('#boxes td')].filter(e => e.textContent === 'Curve found').length === 6"
    )
    page.wait_for_timeout(100)


def drag(page, a, b):
    r = page.locator("#gram").bounding_box()
    page.mouse.move(r["x"] + a[0], r["y"] + a[1])
    page.mouse.down()
    page.mouse.move(r["x"] + (a[0] + b[0]) / 2, r["y"] + (a[1] + b[1]) / 2)
    page.mouse.move(r["x"] + b[0], r["y"] + b[1])
    page.mouse.up()


def choose(page, name, value):
    page.check(f"input[name={name}][value='{value}']")


def rows(page):
    return page.locator("#boxes tbody tr")


def test_a_file_needs_permission_first(page):
    assert page.locator("#choose").is_disabled()
    page.check("#permission")
    assert page.locator("#choose").is_enabled()


@pytest.mark.parametrize(
    "title, heading",
    [
        (SIX, "Within about"),
        ("Ten flyovers, time known to 2 hours", "Within about"),
        ("One flyover, time known to 2 hours", "Not enough evidence"),
    ],
)
def test_samples_reach_a_labelled_result(page, title, heading):
    sample(page, title)
    page.click("#to-flyovers")
    page.click("#locate")
    page.wait_for_selector(".pin")
    assert page.locator("#findings h2").inner_text().startswith(heading)
    assert page.locator("#findings .tag").inner_text() == "Simulated"
    assert page.locator("#sample-note").is_visible()
    choose(page, "region", "0.5")
    page.locator(".pin.first").click(force=True)


def test_draw_move_resize_and_remove_a_box(page):
    flyovers(page)
    drag(page, (500, 60), (620, 120))
    assert rows(page).count() == 7
    assert page.locator("#boxes tr.selected select").input_value() == "G"
    start = page.locator("#boxes tr.selected input").first
    before = float(start.input_value())
    drag(page, (560, 90), (600, 90))  # the middle moves the whole box
    moved = float(start.input_value())
    assert moved > before + 5
    drag(page, (540, 60), (520, 60))  # a corner resizes it
    assert float(start.input_value()) < moved - 3
    page.locator("#gram").press("Delete")
    assert rows(page).count() == 6


def test_a_box_over_the_same_moments_joins_that_plane(page):
    flyovers(page)
    edges = [float(x.input_value()) for x in rows(page).first.locator("input").all()[:2]]
    width = page.locator("#gram").bounding_box()["width"]
    left, right = (52 + t / 1073 * (width - 52) for t in edges)  # the recording is 1073 s long
    drag(page, (left + 3, 200), (right - 3, 255))
    assert rows(page).count() == 7
    assert page.locator("#boxes tr.selected select").input_value() == "A"


def test_typing_box_edges_and_a_bad_box(page):
    flyovers(page)
    first = rows(page).first.locator("input")
    first.nth(0).click()  # selects the box, which redraws the table
    first.nth(0).fill("20")
    first.nth(0).press("Tab")
    page.wait_for_function("!document.querySelector('#boxes').textContent.includes('Tracing')")  # it redraws the table
    first.nth(1).fill("24")
    first.nth(1).press("Tab")
    page.wait_for_selector("#boxes .bad")
    assert "No falling tone" in page.locator("#boxes .bad").inner_text()


def test_marking_and_removing_a_cut(page):
    flyovers(page)
    page.click("#add-cut")
    r = page.locator("#gram").bounding_box()
    page.mouse.click(r["x"] + 400, r["y"] + 100)
    assert page.locator("#cuts li").count() == 1
    assert rows(page).count() == 6
    page.locator("#cuts button").click()
    assert page.locator("#cuts li").count() == 0


def test_zoom_and_pan_stay_inside_the_recording(page):
    flyovers(page)
    for _ in range(12):
        page.click("#zoom-in")
    r = page.locator("#gram").bounding_box()
    page.mouse.move(r["x"] + 400, r["y"] + 100)
    page.mouse.wheel(5000, 0)
    page.wait_for_timeout(100)
    assert page.locator("#readout").is_visible()
    page.click("#zoom-fit")


def test_a_wide_area_asks_for_the_time_zone(page):
    sample(page)
    choose(page, "place-mode", "country")
    page.wait_for_selector("#zone-row:visible")
    assert page.locator("#to-flyovers").is_disabled()
    page.select_option("#zone", "each")
    page.wait_for_selector("#to-flyovers:enabled")
    page.select_option("#zone", "UTC")
    page.wait_for_selector("#to-flyovers:enabled")
    choose(page, "place-mode", "unknown")
    page.wait_for_function("document.querySelector('#size-area').textContent === 'Everywhere covered'")


def test_a_zone_that_no_longer_fits_is_dropped(page):
    sample(page)
    choose(page, "place-mode", "country")
    page.wait_for_selector("#zone-row:visible")
    page.select_option("#zone", "America/New_York")
    page.wait_for_selector("#to-flyovers:enabled")
    choose(page, "place-mode", "near")
    page.wait_for_selector("#zone-row", state="hidden")
    page.wait_for_selector("#to-flyovers:enabled")


def test_place_search_by_keyboard(page):
    sample(page)
    page.fill("#place", "springfield, il")
    page.wait_for_selector("#place-list li")
    page.press("#place", "Enter")
    assert page.input_value("#place") == "Springfield, IL"
    page.wait_for_selector("#to-flyovers:enabled")
    assert "Springfield, IL" in page.locator("#sum-hints").inner_text()


def test_states_can_be_added_and_removed(page):
    sample(page)
    choose(page, "place-mode", "state")
    page.select_option("#state", "IL")
    page.wait_for_selector("#to-flyovers:enabled")
    page.get_by_role("button", name="Remove Illinois").click()
    page.wait_for_selector("#to-flyovers:disabled")


def test_a_future_date_is_explained_next_to_the_field(page):
    sample(page)
    page.fill("#date", "2099-01-01")
    page.wait_for_function("document.querySelector('[data-error~=date]').textContent.includes('future')")


def test_the_self_test_sees_heat_on_the_map(page):
    report = page.evaluate("window.flyoverSmoke()")
    assert report["ok"], report["map"]
    assert report["map"]["errors"] == []


def test_a_half_ready_app_window_is_waited_for(browser, address):
    """pywebview first sets an empty api object, and adds the methods and fires its event a moment later."""
    page = browser.new_page()
    page.add_init_script("""
        window.pywebview = { api: {} };
        setTimeout(() => {
            window.pywebview.api.start = async () => ({
                ok: true, states: [], samples: [{ id: 'x', title: 'From the app' }], has_engine: false });
            window.dispatchEvent(new CustomEvent('pywebviewready'));
        }, 400);
    """)
    page.route("**/api/start", lambda route: route.fulfill(status=405))  # the app's own server has no such page
    page.goto(address)
    page.get_by_text("From the app").wait_for(timeout=3000)
    assert page.locator("#notice").is_hidden()
    page.close()


def test_a_real_file_opens_and_offers_a_forecast(page, tmp_path):
    pytest.importorskip("flyover.audio")
    if not shutil.which("ffmpeg"):
        pytest.skip("needs ffmpeg")
    path = tmp_path / "tone.wav"
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, 8000, 0, "NONE", ""))
        w.writeframes(b"".join(struct.pack("<h", int(9000 * math.sin(i * 0.12))) for i in range(8000 * 30)))
    report = page.evaluate("path => window.flyoverSmoke(path)", str(path))
    assert report["ok"], report["map"]
    assert report["file"]["seconds"] == pytest.approx(30, abs=0.1)
    page.fill("#date", "2026-12-23")
    page.fill("#time", "15:00")
    page.fill("#place", "Phoenix, AZ")
    page.locator("#place-list li").first.click()
    page.wait_for_selector("#to-flyovers:enabled")
    page.click("#to-flyovers")
    assert page.locator("#locate").is_disabled()  # nothing is boxed, so there is nothing to search


ANSWER = {
    "simulated": False, "cell_m": 500, "cells": [], "spread": 1, "spots": [], "evidence": [], "chance": None,
    "edge_warnings": [], "regions": [],
}  # fmt: skip


@pytest.mark.parametrize(
    "verdict, heading",
    [("no_flight_data", "No flight data here"), ("not_enough_evidence", "Not enough evidence")],
)
def test_missing_data_and_weak_evidence_read_differently(page, verdict, heading):
    sample(page)
    page.click("#to-flyovers")
    result = {**ANSWER, "verdict": verdict, "reason": "Because."}
    page.route("**/api/locate", lambda r: r.fulfill(json={"ok": True, "state": "done", "result": result}))
    page.click("#locate")
    page.wait_for_selector("#findings h2")
    assert page.locator("#findings h2").inner_text() == heading
    assert page.locator("#findings .tag").inner_text() == "Unproven"


@pytest.mark.parametrize("chance", [None, {"score": 9, "wrong_date_scores": [8, 12], "passed": False}])
def test_a_real_file_shows_no_percentages_until_wrong_dates_are_beaten(page, chance):
    sample(page)
    page.click("#to-flyovers")
    spot = {"lat": 33.4, "lon": -112.1, "probability": 0.97, "near": {"km": 4, "label": "Phoenix, AZ"}}
    result = {**ANSWER, "verdict": "located", "reason": None, "spots": [spot], "spread": 0.03, "chance": chance}
    page.route("**/api/locate", lambda r: r.fulfill(json={"ok": True, "state": "done", "result": result}))
    page.click("#locate")
    page.wait_for_selector("#doubt")
    assert page.locator("#findings h2").inner_text() == "Not enough evidence"
    assert "%" not in page.locator("#findings").inner_text() and page.locator("#region-filter").is_hidden()


def test_a_match_from_a_wide_search_is_possible_not_confirmed(page):
    sample(page)
    page.click("#to-flyovers")
    spot = {"lat": 33.4, "lon": -112.1, "probability": 0.97, "near": {"km": 4, "label": "Phoenix, AZ"}, "near_m": 3300}
    chance = {"score": 9, "wrong_date_scores": [1, 2], "passed": True}
    result = {**ANSWER, "verdict": "possible", "reason": "Too wide.", "spots": [spot], "chance": chance}
    page.route("**/api/locate", lambda r: r.fulfill(json={"ok": True, "state": "done", "result": result}))
    page.click("#locate")
    page.wait_for_selector("#doubt")
    assert page.locator("#findings h2").inner_text() == "Possible, not confirmed"
    text = page.locator("#findings").inner_text()
    assert "%" not in text and "within 3.3 km" in text


def test_every_place_has_coordinates_to_copy(page):
    sample(page, "One flyover, time known to 2 hours")
    page.click("#to-flyovers")
    page.click("#locate")
    page.wait_for_selector(".pin")
    places = page.locator(".coordinates")
    assert places.count() == page.locator(".spots li").count() > 0
    text = places.first.locator("code").inner_text()
    assert re.fullmatch(r"-?\d+\.\d{4}, -?\d+\.\d{4}", text)
    page.evaluate("""document.addEventListener('copy', () => {
        window.copied = String(getSelection()) || document.activeElement.value;
    })""")
    page.evaluate("() => { navigator.clipboard.writeText = () => Promise.reject(new Error('refused')); }")
    places.first.get_by_text("Copy").click()
    assert page.evaluate("window.copied") == text
    assert places.first.locator("button").inner_text() == "Copied"


def test_suggested_planes_wait_for_a_yes(page, tmp_path):
    if not shutil.which("ffmpeg"):
        pytest.skip("needs ffmpeg")
    path = tmp_path / "quiet.wav"
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, 8000, 0, "NONE", ""))
        w.writeframes(bytes(2 * 8000 * 60))
    edges = {"t_start_s": 10, "t_end_s": 40, "f_low_hz": 90, "f_high_hz": 140}
    finds = [{"time_s": 25, "confidence": c, "box": edges} for c in ("likely", "possible")]
    page.route("**/api/suggest", lambda r: r.fulfill(json={"ok": True, "finds": finds}))
    page.check("#permission")
    page.evaluate("path => window.flyoverDrop(path)", str(path))
    page.fill("#date", "2026-12-23")
    page.fill("#time", "15:00")
    page.fill("#place", "Phoenix, AZ")
    page.locator("#place-list li").first.click()
    page.wait_for_selector("#to-flyovers:enabled")
    page.click("#to-flyovers")
    assert page.locator("#finds li").count() == 2 and rows(page).count() == 0
    page.locator("#finds li").first.get_by_text("Add").click()
    assert page.locator("#finds li").count() == 1 and rows(page).count() == 1
    assert "false" not in page.locator("#finds").inner_text()
    page.locator("#finds li button").last.click()
    assert page.locator("#finds li").count() == 0 and rows(page).count() == 1
    assert page.locator("#finds").inner_text() == ""  # not "no plane was found"


@pytest.mark.parametrize("button, left", [("Add all 3", 0), ("Add only the 2 likely ones", 1)])
def test_finds_can_be_added_at_once(page, tmp_path, button, left):
    if not shutil.which("ffmpeg"):
        pytest.skip("needs ffmpeg")
    path = tmp_path / "quiet.wav"
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, 8000, 0, "NONE", ""))
        w.writeframes(bytes(2 * 8000 * 120))
    finds = [
        {
            "time_s": t,
            "confidence": c,
            "box": {"t_start_s": t - 10, "t_end_s": t + 10, "f_low_hz": 90, "f_high_hz": 140},
        }
        for t, c in ((20, "likely"), (50, "possible"), (90, "likely"))
    ]
    page.route("**/api/suggest", lambda r: r.fulfill(json={"ok": True, "finds": finds}))
    page.check("#permission")
    page.evaluate("path => window.flyoverDrop(path)", str(path))
    page.fill("#date", "2026-12-23")
    page.fill("#time", "15:00")
    page.fill("#place", "Phoenix, AZ")
    page.locator("#place-list li").first.click()
    page.wait_for_selector("#to-flyovers:enabled")
    page.click("#to-flyovers")
    page.get_by_text(button).click()
    assert page.locator("#finds li").count() == left and rows(page).count() == 3 - left


def test_a_box_that_cannot_be_used_keeps_the_search_off(page, tmp_path):
    if not shutil.which("ffmpeg"):
        pytest.skip("needs ffmpeg")
    path = tmp_path / "quiet.wav"
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, 8000, 0, "NONE", ""))
        w.writeframes(bytes(2 * 8000 * 60))
    answers = {"trace": {"ok": False, "points": [], "error": "Can't be used: too faint.", "warnings": []}}
    page.route("**/api/trace", lambda r: r.fulfill(json={"ok": True, **answers}))
    page.check("#permission")
    page.evaluate("path => window.flyoverDrop(path)", str(path))
    page.fill("#date", "2026-12-23")
    page.fill("#time", "15:00")
    page.fill("#place", "Phoenix, AZ")
    page.locator("#place-list li").first.click()
    page.wait_for_selector("#to-flyovers:enabled")
    page.click("#to-flyovers")
    drag(page, (200, 60), (500, 120))
    page.wait_for_selector("#boxes .bad")
    assert page.locator("#locate").is_disabled()
    why = page.locator("#locate-why").inner_text()
    assert "None of these boxes can be used" in why and "GB" not in why

    answers["trace"] = {"ok": True, "points": [[5, 100, 1], [55, 90, 1]], "warnings": []}
    page.locator("#boxes button").click()
    drag(page, (200, 60), (500, 120))
    page.wait_for_selector("#boxes td:has-text('Curve found')")
    assert "None of these" not in page.locator("#locate-why").inner_text()
    page.click("#add-cut")
    r = page.locator("#gram").bounding_box()
    page.mouse.click(r["x"] + 400, r["y"] + 100)
    page.wait_for_selector("#boxes .bad")  # a cut inside the box
    assert "None of these" in page.locator("#locate-why").inner_text()
    page.select_option("#unedited", "yes")
    assert page.locator("#boxes .bad").count() == 0


def test_jets_have_their_own_picture_and_boxes(page, tmp_path):
    if not shutil.which("ffmpeg"):
        pytest.skip("needs ffmpeg")
    path = tmp_path / "quiet.wav"
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, 8000, 0, "NONE", ""))
        w.writeframes(bytes(2 * 8000 * 60))
    asked, posted = [], []
    gram = {
        "image": base64.b64encode(bytes(400)).decode(),
        "rows": 20,
        "cols": 20,
        "t0_s": 0,
        "dt_s": 3,
        "duration_s": 60,
    }

    def picture(route):
        band = json.loads(route.request.post_data)[3]
        asked.append(band)
        low, high = {"propeller": (20, 1000), "jet": (200, 5000)}[band]
        route.fulfill(json={"ok": True, **gram, "f0_hz": low, "df_hz": (high - low) / 20})

    def traced(route):
        box = json.loads(route.request.post_data)[0]
        posted.append(box)
        points = [[box["t_start_s"], box["f_high_hz"], 1], [box["t_end_s"], box["f_low_hz"], 1]]
        route.fulfill(json={"ok": True, "trace": {"ok": True, "points": points, "warnings": []}})

    edges = {"t_start_s": 10, "t_end_s": 40, "f_low_hz": 2000, "f_high_hz": 3500}
    recording = {"name": "a.wav", "sample": False, "duration_s": 60, "jets": True}
    page.route("**/api/open_path", lambda r: r.fulfill(json={"ok": True, "recording": recording}))
    page.route("**/api/spectrogram", picture)
    page.route("**/api/trace", traced)
    page.route("**/api/cuts", lambda r: r.fulfill(json={"ok": True, "cuts": [], "maybe": []}))
    finds = [{"time_s": 25, "confidence": "likely", "kind": "jet", "box": edges}]
    page.route("**/api/suggest", lambda r: r.fulfill(json={"ok": True, "finds": finds}))
    page.check("#permission")
    page.evaluate("path => window.flyoverDrop(path)", str(path))
    page.fill("#date", "2026-12-23")
    page.fill("#time", "15:00")
    page.fill("#place", "Phoenix, AZ")
    page.locator("#place-list li").first.click()
    page.wait_for_selector("#to-flyovers:enabled")
    page.click("#to-flyovers")
    drag(page, (200, 60), (500, 120))
    assert "Likely, probably a jet, at" in page.locator("#finds li").inner_text()
    page.locator("#finds li").get_by_text("Add").click()
    page.wait_for_function("document.querySelectorAll('#boxes tbody tr').length === 2")
    assert page.locator("input[name=band][value=jet]").is_checked() and asked[-1] == "jet"
    assert [b["kind"] for b in posted] == ["propeller", "jet"]
    assert (posted[1]["f_low_hz"], posted[1]["f_high_hz"]) == (2000, 3500)
    assert posted[1]["flyover"] == "B"  # the same moments, but another kind of plane
    low = page.locator("#boxes tr:not(.selected) input").nth(2)
    low.click()  # a box in the other band brings its picture back, and keeps its own pitch limits
    page.wait_for_function("document.querySelector('input[name=band][value=propeller]').checked")
    assert posted[0]["f_high_hz"] <= 1000
    # Zooming while the other picture is on its way must not leave the wrong one on screen.
    page.click("#zoom-in")
    choose(page, "band", "jet")
    page.click("#zoom-in")
    page.wait_for_timeout(600)
    r = page.locator("#gram").bounding_box()
    page.mouse.move(r["x"] + 300, r["y"] + 20)
    assert int(page.locator("#readout").inner_text().split()[-2]) > 1000


def test_the_version_is_on_screen(page):
    page.wait_for_selector("#version:not(:empty)")
    assert page.locator("#version").inner_text() == f"Version {__version__.removesuffix('.0')}"
