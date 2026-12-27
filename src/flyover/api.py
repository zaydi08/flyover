"""What the app calls to size up a search and to run it.

``estimate(request)`` says how big the search is and which flight days it needs. ``locate(request, flyovers,
progress)`` fetches missing days, runs the search in a process of its own, and returns the answer as plain data.
"""

from __future__ import annotations

import multiprocessing as mp
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import flights
from .app import inputs
from .flights import FlightError

CHANCE = "The same sounds at shuffled times fit past flights about as well, so this could be a chance match."
NEAR = 1000.0  # m
MARGIN_KM = 25.0  # flights kept around the area, enough for the whole audible part of a pass
MAX_FLYOVERS = 40  # bounds the run time; the tested search used every find it was given
SAME_PASS = 15.0  # s, a ground echo this close to a falling tone is the same plane
CLOCK = 150.0  # s, how far off a recorder's own clock can be: real ones were up to 2 minutes wrong
SHUFFLES = 20
LONG_H, LONG_SHUFFLES = 2, 8  # h of possible starts over which fewer copies are searched, to save time
# A search this near, with a start known to 5 minutes, needs no more than everywhere.verdict() asks. A wider one gives
# chance more places and times to match, so it is only called located with a score over WIDE_SCORE. On the building
# recordings no wrong day scored over 5 with a start known to 2.5 minutes. With only a date one reached 9.7.
TESTED_KM = 50
TESTED_S = 300
WIDE_SCORE = 10.0
WIDE = (
    "The planes match, but in a search this wide that takes a stronger match than this one. "
    "To confirm it, give a start time known to 5 minutes and an area of 50 km or less."
)
# Chance that a find is a plane in the flight data, by how it was heard and how sure the detector was. The same
# numbers as in experiments/eclipse_passes.py, which the search was tested with.
CONFIDENCE = {"fall": {"likely": 0.9, "possible": 0.5}, "echo": {"likely": 0.4, "possible": 0.2}}
MAX_CELLS = 4000
COVERED = (24.0, -125.0, 50.0, -66.0)  # south, west, north, east of the elevation grid
OUTSIDE = "Flyover only has flight data for the contiguous US so far, and this area is outside it."
R = 6371008.8


def available() -> bool:
    return flights.terrain_path() is not None


# ---------------------------------------------------------------- where and when


def _rows(polygons, n=40):
    """Even-odd fill of lon/lat polygons on the search's 0.025 degree grid (row 0 is the south)."""
    inside = np.zeros((26 * n, 59 * n), bool)
    centers = -125 + (np.arange(59 * n) + 0.5) / n
    for polygon in polygons:
        a = np.concatenate([np.array(ring)[:-1] for ring in polygon])
        b = np.concatenate([np.array(ring)[1:] for ring in polygon])
        low, high = np.minimum(a[:, 1], b[:, 1]).min(), np.maximum(a[:, 1], b[:, 1]).max()
        for i in range(max(0, int((low - 24) * n) - 1), min(26 * n, int((high - 24) * n) + 2)):
            y = 24 + (i + 0.5) / n
            hit = (a[:, 1] > y) != (b[:, 1] > y)
            x = np.sort(a[hit, 0] + (y - a[hit, 1]) / (b[hit, 1] - a[hit, 1]) * (b[hit, 0] - a[hit, 0]))
            inside[i] ^= np.searchsorted(x, centers) % 2 == 1
    return inside


@lru_cache(1)
def us_grid():
    from .places import States

    codes = [c for c in inputs.states() if c not in ("AK", "HI")]
    grid = np.full((26 * States.N, 59 * States.N), -1, np.int16)
    for i, code in enumerate(codes):
        grid[_rows(inputs.states()[code]["polygons"], States.N)] = i
    return States(grid, codes)


class Where:
    """The person's area as a prior: a soft circle, or states taken together. ``part`` keeps only some grid cells."""

    def __init__(self, area, part=None):
        from .places import PlaceHint

        self.states, self.part, self.circle = us_grid(), part, None
        self.lat = self.lon = self.radius = 0.0  # a radius of 0 tells the search to look everywhere ``ln`` allows
        if area["kind"] == "circle":
            self.circle = PlaceHint(None, np.radians(area["lat"]), np.radians(area["lon"]), area["radius_km"] * 1000)
            self.lat, self.lon, self.radius = self.circle.lat, self.circle.lon, self.circle.radius
            self.area = self.circle.area
            return
        codes = area.get("states") or self.states.names
        self.wanted = np.array([c in codes for c in self.states.names] + [False])  # the last is "outside"
        self.area = float(self.states.area[self.wanted[:-1]].sum())

    def ln(self, lat, lon):
        if self.circle:
            p = self.circle.ln(lat, lon)
        else:
            p = np.where(self.wanted[self.states(lat, lon)], -np.log(self.area), -np.inf)
        if self.part is None:
            return p
        i = np.clip(np.floor((np.degrees(lat) - 24) * self.states.N).astype(int), 0, self.part.shape[0] - 1)
        j = np.clip(np.floor((np.degrees(lon) + 125) * self.states.N).astype(int), 0, self.part.shape[1] - 1)
        return np.where(self.part[i, j], p, -np.inf)

    def any(self):
        ii, jj = np.nonzero(self.states.grid >= 0)
        n = self.states.N
        return bool(np.isfinite(self.ln(*np.radians([24 + (ii + 0.5) / n, -125 + (jj + 0.5) / n]))).any())


def zone_grid(windows):
    """For each grid cell, which window its local time gives. Used when the zone is "each spot's own"."""
    from scipy.spatial import cKDTree

    starts = {}
    for i, w in enumerate(windows):  # zones that agree on the clock share a window
        starts.setdefault(w["start_utc"], i)
    first = [starts[w["start_utc"]] for w in windows]
    by_zone = {w["zone"]: first[i] for i, w in enumerate(windows)}
    towns = [p for p in inputs._places() if p["zone"] in by_zone]
    states = us_grid()
    out = np.full(states.grid.shape, -1, np.int16)
    ii, jj = np.indices(out.shape)
    lat, lon = 24 + (ii + 0.5) / states.N, -125 + (jj + 0.5) / states.N
    at = np.array([[p["lat"], p["lon"] * np.cos(np.radians(p["lat"]))] for p in towns])
    _, near = cKDTree(at).query(np.c_[lat.ravel(), (lon * np.cos(np.radians(lat))).ravel()], workers=-1)
    out[:] = np.array([by_zone[p["zone"]] for p in towns])[near].reshape(out.shape)
    for i, code in enumerate(states.names):  # legal zones by state beat the nearest town
        legal = {by_zone[z] for z in inputs.STATE_ZONES[code] if z in by_zone}
        if len(legal) == 1:
            out[states.grid == i] = legal.pop()
    return out, sorted(set(first))


def _box(area):
    """(south, west, north, east) of the area plus a margin, or None if none of it has flight data."""
    if area["kind"] == "circle":
        lat, lon, r = area["lat"], area["lon"], area["radius_km"]
        dlat = r / 111.2
        dlon = dlat / max(0.1, np.cos(np.radians(min(85.0, abs(lat) + dlat))))
        south, west, north, east = lat - dlat, lon - dlon, lat + dlat, lon + dlon
        g = us_grid()
        ii, jj = np.nonzero(g.grid >= 0)
        la, lo = np.radians(24 + (ii + 0.5) / g.N), np.radians(-125 + (jj + 0.5) / g.N)
        x = (lo - np.radians(lon)) * np.cos((la + np.radians(lat)) / 2)
        if not (np.hypot(la - np.radians(lat), x) * R / 1000 <= r + 3).any():
            return None
    elif area["kind"] == "states":
        rings = [
            np.array(ring)
            for c in area["states"]
            if c not in ("AK", "HI")
            for polygon in inputs.states()[c]["polygons"]
            for ring in polygon
        ]
        if not rings:
            return None
        points = np.concatenate(rings)
        (west, south), (east, north) = points.min(0), points.max(0)
    else:
        south, west, north, east = COVERED
    dlat = MARGIN_KM / 111.2
    dlon = dlat / np.cos(np.radians(max(abs(south), abs(north), 24) if north < 80 else 80))
    return (
        max(south - dlat, COVERED[0]), max(west - dlon, COVERED[1]),
        min(north + dlat, COVERED[2]), min(east + dlon, COVERED[3]),
    )  # fmt: skip


def _span(request):
    """First and last moment any part of the recording could have been made."""
    starts = [_start(w) for w in request["windows"]]
    first, last = min(a for a, _ in starts), max(b for _, b in starts)
    return first, last + timedelta(seconds=request.get("duration_s") or 0)


def _start(window):
    """Earliest and latest start, with room for a clock that was wrong."""
    a, b = (datetime.fromisoformat(window[k]) for k in ("start_utc", "end_utc"))
    short = max(timedelta(seconds=CLOCK) - (b - a) / 2, timedelta(0))
    return a - short, b + short


# ---------------------------------------------------------------- before the search


def estimate(request) -> dict:
    """Flight days needed, how much must be downloaded, and how many aircraft would be searched."""
    out = {"n_aircraft": None, "run_seconds": None, "download_bytes": 0, "download_days": [], "problem": None}
    box = _box(request["area"])
    if box is None:
        return {**out, "problem": OUTSIDE}
    start, end = _span(request)
    days = flights.days_between(start, end)
    if len(days) > flights.MAX_DAYS:
        return {**out, "problem": _too_long(days)}
    missing = [d for d in days if not flights.day_path(d).exists()]
    if not missing:
        n, rows = _count(tuple(days), start, end, box)
        return {**out, "n_aircraft": n, "run_seconds": _run_seconds(rows)}
    try:
        sizes = {d: sum(flights.source(d).values()) for d in missing}
    except OSError:
        return {**out, "download_days": [flights.day_name(d) for d in missing], "download_bytes": None}
    absent = [d for d in missing if not sizes[d]]
    if len(absent) == len(days):
        out["problem"] = _unpublished(absent)
    out["download_days"] = [flights.day_name(d) for d in missing if sizes[d]]
    out["download_bytes"] = sum(sizes.values())
    return out


@lru_cache(16)
def _count(days, start, end, box):
    table = flights.cut_out(days, start, end, box)
    return flights.count_aircraft(table), table.num_rows


def _run_seconds(rows):
    """Rough. On a 4-core machine: 4 s for 32,000 positions, 23 s for 2.9 million, 44 s for 6.9 million."""
    return 5 + rows / 170_000


def _too_long(days):
    return (
        f"This time span touches {len(days)} days of flights, and each day can be a download of 2 to 4 GB. "
        f"Narrow it to {flights.MAX_DAYS} days or fewer."
    )


def _unpublished(days):
    names = " and ".join(flights.day_name(d) for d in days)
    late = (datetime.now(UTC).date() - max(days)).days <= 2
    more = " A day usually appears the morning after, so try again later." if late else ""
    return f"No flight data has been published for {names}.{more}"


def _no_data(reason, warnings=()):
    return {
        "simulated": False, "verdict": "no_flight_data", "reason": reason, "cell_m": NEAR, "cells": [], "spread": 1.0,
        "spots": [], "evidence": [], "chance": None, "edge_warnings": list(warnings),
    }  # fmt: skip


# ---------------------------------------------------------------- flyovers


def _each_second(t, f, s):
    """Average the traced points over whole seconds.

    Traced points overlap, so neighbours repeat each other. The search was calibrated on one independent
    reading per second, and counting every point as fresh evidence makes it far too sure of itself.
    """
    at = np.floor(t).astype(int)
    bins, where = np.unique(at, return_inverse=True)
    n = np.bincount(where)
    t, f, s = (np.bincount(where, x) / n for x in (t, f, s))
    return t, f, s


def _event(points, kind):
    """The measured flyover, or None if the curve can't tell how far away the plane was.

    A falling tone gives an Event. A jet's ground echo gives a Ripple, with only the closest time and
    distance / speed.
    """
    from .audio.extract import AudioError
    from .audio.measure import curve_to_event
    from .audio.trace import Curve

    t, f, s = np.array(points, float).T
    if len(t) > 1 and np.median(np.diff(t)) < 0.95:
        t, f, s = _each_second(t, f, s)
    try:
        return curve_to_event(Curve(True, times=t, freqs=f, sigmas=s), kind)
    except AudioError:
        return None


def usable(points, kind="propeller") -> bool:
    """Whether the search could use this traced curve, so that a box can be refused as soon as it is drawn."""
    return bool(points) and _event(points, kind) is not None


@dataclass
class Heard:
    """One flyover ready for the search."""

    letter: str
    event: object  # Event or Ripple
    kind: str
    confidence: str | None  # the detector's, None for a box drawn by hand
    points: list  # the curve as drawn, [s, Hz]

    @property
    def echo(self):
        return hasattr(self.event, "tau")

    @property
    def tca(self):
        return self.event.time_s if self.echo else self.event.tca

    @property
    def rank(self):
        """Sorts the most useful first: falling tones by how well they pin the distance, then echoes."""
        return (1, -self.event.score) if self.echo else (0, self.event.cov[2, 2])

    def as_pass(self, offset):
        from .audio.measure import to_pass

        out = to_pass(self.event, self.kind, self.confidence)
        out.tca -= offset
        return out


def pick_flyovers(flyovers, cuts, unedited, duration=None):
    """Fit every box and choose the flyovers to search with.

    Returns (list of Heard, (start, end) of the stretch of recording they are in, warnings).
    """
    best, failed, notes = {}, {}, []
    cuts = [] if unedited else sorted(cuts)
    for box in flyovers:
        letter, t = box["flyover"], [p[0] for p in box["points"]]
        if any(t[0] < c < t[-1] for c in cuts):
            failed.setdefault(letter, "it has a cut inside it")
            continue
        kind = box.get("kind") or "propeller"
        event = _event(box["points"], kind)
        if event is None:
            failed.setdefault(letter, "its curve is too short or too faint to measure")
            continue
        # The same plane may be boxed at several harmonics. Keep the one that pins its distance best.
        one = Heard(letter, event, kind, box.get("confidence"), [p[:2] for p in box["points"]])
        if letter not in best or one.rank < best[letter].rank:
            best[letter] = one
    for letter, why in failed.items():
        if letter not in best:
            notes.append(f"Flyover {letter} was left out because {why}.")
    if not best:
        raise FlightError(" ".join(notes) + " Box a longer or clearer flyover and try again.")
    falls = [x for x in best.values() if not x.echo]
    for x in [x for x in best.values() if x.echo]:
        twin = next((y for y in falls if abs(y.tca - x.tca) < SAME_PASS), None)
        if twin:
            del best[x.letter]
            notes.append(f"Flyovers {twin.letter} and {x.letter} are the same plane, so it was counted once.")
    # The time between two flyovers means nothing if something was cut out between them.
    parts: dict = {}
    for x in best.values():
        parts.setdefault(int(np.searchsorted(cuts, x.tca)), []).append(x)
    at = max(parts, key=lambda k: len(parts[k]))
    used = parts[at]
    if len(parts) > 1:
        kept = " and ".join(x.letter for x in used)
        notes.append(f"Cuts separate the flyovers, so only {kept} could be used. Remove a cut that is not real.")
    if len(used) > MAX_FLYOVERS:
        used = sorted(used, key=lambda x: x.rank)[:MAX_FLYOVERS]
        notes.append(f"Only the {MAX_FLYOVERS} clearest flyovers were used.")
    end = max(duration or 0.0, *(x.points[-1][0] for x in used))
    edges = [0.0, *cuts, end]
    return sorted(used, key=lambda x: x.tca), (edges[at], max(edges[at + 1], used[-1].tca)), notes


# ---------------------------------------------------------------- the search


def locate(request, flyovers, progress, simulated=False) -> dict:
    """Run the whole search. ``progress(share, stage)`` may raise InterruptedError to cancel."""
    result = _locate(request, flyovers, progress)
    result["simulated"] = simulated
    strong = result["verdict"] == "located" and result["chance"]["score"] >= WIDE_SCORE
    if result["verdict"] == "located" and not (simulated or strong or tested(request)):
        result |= {"verdict": "possible", "reason": WIDE}
    return result


def tested(request) -> bool:
    """Whether the hints are narrow enough to trust an ordinary match (docs/decisions-app.md)."""
    area = request["area"]
    near = area["kind"] == "circle" and area["radius_km"] <= TESTED_KM
    starts = [_start(w) for w in request["windows"]]
    span = max(b for _, b in starts) - min(a for a, _ in starts)
    return near and span.total_seconds() <= 2 * TESTED_S + 1


def _locate(request, flyovers, progress) -> dict:
    heard, part, notes = pick_flyovers(
        flyovers, request.get("cuts") or [], request.get("unedited"), request.get("duration_s")
    )
    box = _box(request["area"])
    if box is None:
        return _no_data(OUTSIDE)
    start, end = _span(request)
    days = flights.days_between(start, end)
    if len(days) > flights.MAX_DAYS:
        raise FlightError(_too_long(days))

    missing = [d for d in days if not flights.day_path(d).exists()]
    if missing:
        progress(0.0, "Looking up flight data")
        try:
            absent = [d for d in missing if not flights.source(d)]
        except OSError as e:
            raise FlightError("The flight data could not be reached. Check the internet connection.") from e
        if len(absent) == len(days):
            return _no_data(_unpublished(absent))
        if absent:
            notes.append(_unpublished(absent) + " That part of the time span was not searched.")
        for day in [d for d in missing if d not in absent]:
            stage = f"Downloading flights for {flights.day_name(day)}"
            flights.fetch(day, lambda share, stage=stage: progress(share, stage))
        days = [d for d in days if d not in absent]

    progress(0.0, "Reading flights")
    table = flights.cut_out(days, start - timedelta(minutes=2), end + timedelta(minutes=2), box)
    if not table.num_rows:
        day_start = datetime.combine(days[0], datetime.min.time(), UTC)
        whole = flights.cut_out(days, day_start, day_start + timedelta(days=len(days) + 1), box, heard_only=False)
        return _no_data(
            "Planes are tracked in this area, but no plane was recorded flying low during this time span. "
            "Check the time, or widen it."
            if whole.num_rows
            else "No low aircraft was recorded in this area all day, so there is nothing to compare the sound with.",
            notes,
        )
    with tempfile.TemporaryDirectory() as folder:
        import pyarrow.parquet as pq

        path = Path(folder) / "flights.parquet"
        pq.write_table(table, path)
        del table
        result = _apart(request, heard, part, str(path), progress)
    result["edge_warnings"] = notes + result["edge_warnings"]
    return result


def _apart(request, heard, part, path, progress):
    """Search in a separate process, so that it can be stopped at once and gives its memory back."""
    ctx = mp.get_context("spawn")
    ours, theirs = ctx.Pipe(duplex=False)
    child = ctx.Process(target=_child, args=(theirs, request, heard, part, path), daemon=True)
    child.start()
    theirs.close()
    share, stage, answer = 0.0, "Comparing with past flights", None
    try:
        while answer is None:
            if ours.poll(0.25):
                try:
                    said = ours.recv()
                except EOFError:
                    break
                if isinstance(said, float):
                    share = said
                else:
                    answer = said
            progress(share, stage)
    finally:
        child.kill() if answer is None else child.join(5)
        ours.close()
    if answer is None:
        raise FlightError("The search stopped, most likely because it ran out of memory. Narrow the time or the place.")
    if isinstance(answer, str):
        raise RuntimeError(answer)
    return answer


def _child(pipe, request, heard, part, path):
    import traceback

    try:
        pipe.send(search(request, heard, part, path, lambda share: pipe.send(float(share))))
    except Exception:
        pipe.send(traceback.format_exc())


def _audible(request, part):
    """The measure of what could be heard, for the stretch of recording that is searched."""
    said = request.get("audible")
    if not said:
        return None, 0.0
    a, b = (round(x / said["dt_s"]) for x in part)
    cut = {k: [np.nan if x is None else x for x in said[k][a:b]] for k in ("jet", "propeller")}
    known = np.isfinite(np.array([cut["jet"], cut["propeller"]])).any(0).sum() if cut["jet"] else 0
    return cut, float(known * said["dt_s"] / 60)


def search(request, heard, part, path, progress=None) -> dict:
    """The search itself, on flights already cut out to ``path``."""
    from .audio.line import trace
    from .audio.together import STEP_S
    from .everywhere import Found, Sky, verdict
    from .places import TimeHint
    from .terrain import Terrain
    from .tracks import load_nodes

    windows = request["windows"]
    stamps = [[x.timestamp() for x in _start(w)] for w in windows]
    epoch0 = np.floor(min(s[0] for s in stamps) / 86400) * 86400
    nodes = load_nodes([path], epoch0, classes=flights.HEARD)
    if not len(nodes):
        return _no_data("The aircraft recorded here have too few positions to follow. Try a wider time or place.")
    terrain = Terrain.load(flights.terrain_path())
    sky = Sky(nodes, terrain)
    # Times below count from the start of the stretch, which is the whole recording unless it was cut.
    spans = [(a - epoch0 + part[0], b - epoch0 + part[0]) for a, b in stamps]
    passes, same = [x.as_pass(part[0]) for x in heard], []
    if (tones := request.get("tones")) is not None:
        tones = tones[round(part[0] / STEP_S) : round(part[1] / STEP_S)]
        passes, kept = trace(passes, tones)
        same = [x.letter for i, x in enumerate(heard) if i not in kept]
        heard = [heard[i] for i in kept]
    audible, minutes = _audible(request, part)

    zones, used = zone_grid(windows) if len(windows) > 1 else (None, [0])
    areas = {i: Where(request["area"], None if zones is None else zones == i) for i in used}
    used = [i for i in used if len(used) == 1 or areas[i].any()]  # a zone may lie wholly outside the area
    hours = max(b - a for a, b in spans) / 3600
    shuffles = SHUFFLES if hours <= LONG_H else LONG_SHUFFLES  # each copy costs about as much as the search
    answers = []
    for k, i in enumerate(used):
        a, b = spans[i]
        answers.append(
            sky.find(
                passes, part[1] - part[0], TimeHint((a + b) / 2, (b - a) / 2, flat=request["prior"] == "flat"),
                areas[i], shuffles, audible=audible, tones=tones,
                progress=progress and (lambda x, k=k: progress((k + x) / len(used))),
            )
        )  # fmt: skip
    # Scores are ln(1 + belief against "nothing explains this"), and that 1 is shared by every zone.
    scores = np.array([[a.score, *a.shuffled] for a in answers])
    total = np.log1p(np.expm1(np.minimum(scores, 600)).sum(0))
    after = np.minimum([a.score if a.checked is None else a.checked for a in answers], 600)
    whole = float(np.log1p(np.expm1(after).sum()))
    spots, spanned = [], []
    for a, score, i in zip(answers, after, used, strict=True):
        for s in a.spots:
            s.mass *= float(np.exp(score - whole))
            spots.append(s)
            spanned.append(spans[i])
    order = sorted(range(len(spots)), key=lambda k: -spots[k].mass)
    found = Found([spots[k] for k in order], float(total[0]), total[1:].tolist())
    if any(a.checked is not None for a in answers):
        found.checked = whole
    judged = verdict(found)

    lat, lon, share = _blobs(found.spots)
    radius = judged["radius"] if np.isfinite(judged["radius"]) else None
    out = {
        "simulated": False, "edge_warnings": [], "evidence": [], "spots": _spots(found.spots, lat, lon, share, radius),
        **_cells(lat, lon, share, 100),
        "radius_m": radius, "planes": judged["planes"],
        "chance": {"score": found.score, "wrong_date_scores": found.shuffled, "passed": judged["passed"]},
        "silence": {"minutes": minutes} if minutes else None,
        "verdict": "located" if judged["passed"] else "not_enough_evidence", "reason": None,
    }  # fmt: skip
    if same:
        name = f"Flyover {same[0]} was" if len(same) == 1 else f"Flyovers {_and(same)} were"
        out["edge_warnings"].append(f"{name} left out: another flyover is the same plane.")
    if not judged["passed"]:
        out["reason"] = _why_not(judged, len(heard), found)
    if found.spots:
        first = found.spots[0]
        out["evidence"] = _evidence(nodes, terrain, heard, first, part[0])
        lost = [c["flyover_id"] for c in out["evidence"] if not c["matched"]]
        if lost:
            name = f"Flyover {lost[0]} matches" if len(lost) == 1 else f"Flyovers {_and(lost)} match"
            out["edge_warnings"].append(f"{name} no plane in the flight data. Small planes are often missing from it.")
        out["edge_warnings"] += _edges(request, out["spots"][0], first.start, spanned[order[0]])
    return out


def _and(words):
    return " and ".join([", ".join(words[:-1]), words[-1]] if len(words) > 1 else words)


def _why_not(judged, heard, found):
    from .everywhere import CHECKED_SCORE, MAX_LUCK, MIN_PLANES

    planes, needed = judged["planes"], MIN_PLANES if found.checked is None else min(CHECKED_SCORE)
    if heard < needed:
        some = "One flyover is" if heard == 1 else "Two flyovers are"
        return f"{some} not enough: with fewer than {needed} planes, a chance match can't be told from a real one."
    if not found.spots or planes == 0:
        return "The planes in the flight data do not explain what was heard."
    if planes < needed:
        return f"Only {planes} of the {heard} flyovers match past flights, and it takes at least {needed}."
    if judged["luck"] >= MAX_LUCK or (found.checked is not None and found.checked < CHECKED_SCORE[min(planes, 3)]):
        return CHANCE
    return "The planes match, but places too far from each other fit about as well."


def _metres(lat, lon, lat0, lon0):
    return R * np.hypot(lat - lat0, (lon - lon0) * np.cos((lat + lat0) / 2))


def _blobs(spots):
    """Each spot is a bell-shaped blob. Spread its belief over points, for the map and for sums."""
    from .everywhere import FLOOR_SD

    if not spots:
        return np.empty(0), np.empty(0), np.empty(0)
    rings, turns = 12, 24
    r = np.sqrt(-2 * np.log(1 - (np.arange(rings) + 0.5) / rings))  # each ring holds the same share of the bell
    a = 2 * np.pi * (np.arange(turns) + 0.5 * (np.arange(rings)[:, None] % 2)) / turns
    unit = np.stack([(r[:, None] * np.cos(a)).ravel(), (r[:, None] * np.sin(a)).ravel()])
    lat, lon, share = [], [], []
    for s in spots:
        east, north = np.linalg.cholesky(np.asarray(s.cov)[:2, :2] + FLOOR_SD**2 * np.eye(2)) @ unit
        lat.append(s.lat + north / R)
        lon.append(s.lon + east / (R * np.cos(s.lat)))
        share.append(np.full(unit.shape[1], s.mass / unit.shape[1]))
    return np.concatenate(lat), np.concatenate(lon), np.concatenate(share)


def _spots(spots, lat, lon, share, radius, most=5):
    """Up to five separate places, the best first, each with all the belief within ``near_m`` of it."""
    near = float(np.clip(radius or NEAR, NEAR, 10 * NEAR))
    left, out = share.copy(), []
    for s in spots:
        if any(_metres(s.lat, s.lon, a, b) < 2 * near for a, b, _ in out):
            continue
        close = _metres(lat, lon, s.lat, s.lon) <= near
        out.append((s.lat, s.lon, float(left[close].sum())))
        left[close] = 0
        if len(out) == most:
            break
    out = out[:1] + sorted((x for x in out[1:] if x[2] >= 0.005), key=lambda x: -x[2])
    return [
        {"lat": float(np.degrees(a)), "lon": float(np.degrees(b)), "probability": min(p, 1.0), "near_m": near}
        for a, b, p in out
    ]


def _cells(lat, lon, share, size):
    """Belief summed on a square grid, made coarser until the map can draw it smoothly."""
    if not len(lat):
        return {"cell_m": size, "cells": [], "spread": 1.0}
    while True:
        row = np.floor(lat * R / size).astype(np.int64)
        middle = (row + 0.5) * size / R
        width = size / (R * np.cos(middle))
        col = np.floor(lon / width).astype(np.int64)
        keys, at = np.unique(np.c_[row, col], axis=0, return_inverse=True)
        p = np.bincount(at.ravel(), share)
        if (p > 5e-4 * p.max()).sum() <= MAX_CELLS or size >= 8000:
            break
        size *= 2
    top = np.argsort(-p)[:MAX_CELLS]
    top = top[p[top] > 5e-4 * p.max()]  # fainter cells are invisible on the map
    la = (keys[top, 0] + 0.5) * size / R
    lo = (keys[top, 1] + 0.5) * size / (R * np.cos(la))
    cells = np.c_[np.degrees(la).round(6), np.degrees(lo).round(6), p[top]].tolist()
    return {"cell_m": size, "cells": cells, "spread": max(0.0, 1 - float(p[top].sum()))}


def _evidence(nodes, terrain, heard, spot, offset):
    """Each flyover as heard, next to what its matched aircraft would sound like from this spot."""
    from .physics import heard_curve
    from .tracks import path_about

    n, begin = nodes, spot.start - offset
    ground = float(terrain(np.degrees(spot.lat), np.degrees(spot.lon))[0])
    cards = []
    for x, track in zip(heard, spot.tracks, strict=True):
        event = x.event
        card = {
            "flyover_id": x.letter, "matched": False, "echo": x.echo, "measured_curve": np.round(x.points, 2).tolist(),
            "measured": {"closest_time_s": float(x.tca)}
            | ({"tau_s": float(event.tau)} if x.echo else {"speed_ms": float(event.v), "distance_m": float(event.d)}),
        }  # fmt: skip
        cards.append(card)
        if track < 0:
            continue
        mine = np.flatnonzero((n.track == track) & (np.abs(n.t - begin - x.tca) < 90))
        if not len(mine):
            continue
        i = int(mine[np.argmin(_metres(n.lat[mine], n.lon[mine], spot.lat, spot.lon))])
        t, pos = path_about(i, n.track, n.t, n.lat, n.lon, n.z, spot.lat, spot.lon, 28, 20)
        if len(t) < 15:
            continue
        pos[:, 2] -= ground
        ta, ratio, far = heard_curve(t, pos)[:3]
        k = int(np.argmin(far))
        speed = float(np.linalg.norm(np.gradient(pos, t, axis=0), axis=1)[k])
        closest = float(ta[k] - begin)
        at, pitch = np.array(x.points, float).T
        if x.echo:  # the band sinks and climbs with the distance
            low = np.exp(np.mean(np.log(pitch) - 0.5 * np.log1p(((at - x.tca) / event.tau) ** 2)))
            curve = low * np.sqrt(1 + ((at - closest) / (far[k] / speed)) ** 2)
        else:  # the engine's own pitch is unknown, so only the shape is compared
            shape = np.log(np.interp(at + begin, ta, ratio))
            curve = np.exp(shape + np.mean(np.log(pitch) - shape))
            card["fit_error_hz"] = round(float(np.sqrt(np.mean((curve - pitch) ** 2))), 2)
        card |= {
            "matched": True, "icao": str(n.icao[track]), "type": str(n.type[track]) or None,
            "altitude_m": round(float(pos[k, 2])), "predicted_curve": np.c_[at, curve].round(2).tolist(),
            "predicted": {
                "speed_ms": speed, "distance_m": float(far[k]), "tau_s": float(far[k]) / speed,
                "closest_time_s": closest,
            },
        }  # fmt: skip
    return cards


def _edges(request, spot, begin, span):
    """Warn when the best answer leans on the edge of a hint, because the truth may lie past it."""
    out, area = [], request["area"]
    if area["kind"] == "circle":
        far = inputs.distance_km(spot["lat"], spot["lon"], area["lat"], area["lon"])
        if far > 0.9 * area["radius_km"]:
            out.append("The best spot is at the edge of your circle. The real one may be outside it.")
    a, b = span
    if b - a > 2 * CLOCK + 1 and min(begin - a, b - begin) < 0.05 * (b - a):
        out.append("The best start time is at the edge of your time span. The real one may be outside it.")
    return out
