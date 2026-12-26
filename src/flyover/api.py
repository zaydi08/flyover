"""What the app calls to size up a search and to run it.

``estimate(request)`` says how big the search is and which flight days it needs. ``locate(request, flyovers,
progress)`` fetches missing days, runs the search in a process of its own, and returns the answer as plain data.
"""

from __future__ import annotations

import multiprocessing as mp
import tempfile
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import flights
from .app import inputs
from .flights import FlightError

# The spot is reported as located when at least this much of the probability lies within NEAR of it.
# "More likely than not" is a plain-language choice. A single flyover has nothing to cross-check it, so it must
# be nearly certain: of 24 simulated ones, a wrong spot reached 91% once (docs/decisions-app.md).
LOCATED = {1: 0.95, 2: 0.5, 3: 0.5}
UNCHECKED = (
    "This answer has not been compared with the same sounds at shuffled times, so a chance match cannot be ruled out."
)
CHANCE = "The same sounds at shuffled times fit past flights about as well, so this could be a chance match."
NEAR = 1000.0  # m
MARGIN_KM = 25.0  # flights kept around the area, enough for the whole audible part of a pass
MAX_FLYOVERS = 3  # the most M0 tests, and each extra one makes the search much bigger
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
        if area["kind"] == "circle":
            self.circle = PlaceHint(None, np.radians(area["lat"]), np.radians(area["lon"]), area["radius_km"] * 1000)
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
    start = min(datetime.fromisoformat(w["start_utc"]) for w in request["windows"])
    end = max(datetime.fromisoformat(w["end_utc"]) for w in request["windows"])
    return start, end + timedelta(seconds=request.get("duration_s") or 0)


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
    """Rough. Simulated searches on a 4-core machine took 1 to 36 s for 0.1 to 9 million positions."""
    return 3 + rows / 250_000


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

    A jet gives a Ripple, with the closest time and distance / speed, and no speed or distance of its own.
    """
    from .audio.extract import AudioError
    from .audio.measure import curve_to_event
    from .audio.trace import Curve

    t, f, s = _each_second(*np.array(points, float).T)
    try:
        return curve_to_event(Curve(True, times=t, freqs=f, sigmas=s), kind)
    except AudioError:
        return None


def usable(points, kind="propeller") -> bool:
    """Whether the search could use this traced curve, so that a box can be refused as soon as it is drawn."""
    return bool(points) and _event(points, kind) is not None


def pick_flyovers(flyovers, cuts, unedited):
    """Fit every box and choose the flyovers to search with. Returns (list of (letter, event), warnings)."""
    best, failed, notes = {}, {}, []
    cuts = [] if unedited else sorted(cuts)
    for box in flyovers:
        letter, t = box["flyover"], [p[0] for p in box["points"]]
        if box.get("kind") == "jet":
            failed.setdefault(letter, "it was found as a jet, which this search cannot use yet")
            continue
        if any(t[0] < c < t[-1] for c in cuts):
            failed.setdefault(letter, "it has a cut inside it")
            continue
        event = _event(box["points"], "propeller")
        if event is None:
            failed.setdefault(letter, "its curve is too short or too faint to measure")
            continue
        # The same plane may be boxed at several harmonics. Keep the one that pins its distance best.
        if letter not in best or event.cov[2, 2] < best[letter].cov[2, 2]:
            best[letter] = event
    for letter, why in failed.items():
        if letter not in best:
            notes.append(f"Flyover {letter} was left out because {why}.")
    if not best:
        raise FlightError(" ".join(notes) + " Box a longer or clearer flyover and try again.")
    # The time between two flyovers means nothing if something was cut out between them.
    parts: dict = {}
    for letter, event in best.items():
        parts.setdefault(int(np.searchsorted(cuts, event.tca)), []).append((letter, event))
    used = max(parts.values(), key=len)
    if len(parts) > 1:
        kept = " and ".join(letter for letter, _ in used)
        notes.append(f"Cuts separate the flyovers, so only {kept} could be used. Remove a cut that is not real.")
    if len(used) > MAX_FLYOVERS:
        used = sorted(used, key=lambda x: x[1].cov[2, 2])[:MAX_FLYOVERS]
        notes.append(f"Only the {MAX_FLYOVERS} clearest flyovers were used.")
    return sorted(used, key=lambda x: x[1].tca), notes


# ---------------------------------------------------------------- the search


def locate(request, flyovers, progress, simulated=False) -> dict:
    """Run the whole search. ``progress(share, stage)`` may raise InterruptedError to cancel.

    Only made-up recordings may pass ``simulated``. A real one is held to ``hold_back``.
    """
    result = _locate(request, flyovers, progress)
    result["simulated"] = simulated
    return result if simulated else hold_back(result)


def hold_back(result) -> dict:
    """Never call a real recording located unless the same sounds at shuffled times fit clearly worse.

    On real recordings the probability alone was wrong: 97% for a spot 1,376 km away (docs/decisions-app.md).
    The search reports the comparison as ``chance``: score, wrong_date_scores and passed.
    """
    chance = result["chance"]
    if result["verdict"] == "located" and not (chance and chance.get("passed") is True):
        result |= {"verdict": "not_enough_evidence", "reason": CHANCE if chance else UNCHECKED}
    return result


def _locate(request, flyovers, progress) -> dict:
    chosen, notes = pick_flyovers(flyovers, request.get("cuts") or [], request.get("unedited"))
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
            "Planes are tracked in this area, but no propeller plane was recorded flying low during this time span. "
            "Check the time, or widen it."
            if whole.num_rows
            else "No low aircraft was recorded in this area all day, so there is nothing to compare the sound with.",
            notes,
        )
    with tempfile.TemporaryDirectory() as folder:
        import pyarrow.parquet as pq

        path = Path(folder) / "flights.parquet"
        pq.write_table(table, path)
        guess = _run_seconds(table.num_rows)
        del table
        result = _apart(request, [e for _, e in chosen], [x for x, _ in chosen], str(path), guess, progress)
    result["edge_warnings"] = notes + result["edge_warnings"]
    return result


def _apart(request, events, letters, path, guess, progress):
    """Search in a separate process, so that it can be stopped at once and gives its memory back."""
    ctx = mp.get_context("spawn")
    ours, theirs = ctx.Pipe(duplex=False)
    child = ctx.Process(target=_child, args=(theirs, request, events, letters, path), daemon=True)
    child.start()
    theirs.close()
    began, answer = datetime.now(), None
    try:
        while answer is None:
            if ours.poll(0.25):
                try:
                    answer = ours.recv()
                except EOFError:
                    break
            seconds = (datetime.now() - began).total_seconds()
            progress(1 - np.exp(-1.5 * seconds / (guess or 60)), "Comparing with past flights")
    finally:
        child.kill() if answer is None else child.join(5)
        ours.close()
    if answer is None:
        raise FlightError("The search stopped, most likely because it ran out of memory. Narrow the time or the place.")
    if isinstance(answer, str):
        raise RuntimeError(answer)
    return answer


def _child(pipe, request, events, letters, path):
    import traceback

    try:
        pipe.send(search(request, events, letters, path))
    except Exception:
        pipe.send(traceback.format_exc())


def search(request, events, letters, path) -> dict:
    """The search itself, on flights already cut out to ``path``."""
    from .locate import Locator
    from .places import TimeHint
    from .terrain import Terrain
    from .tracks import load_nodes

    windows = request["windows"]
    stamps = [[datetime.fromisoformat(w[k]).timestamp() for k in ("start_utc", "end_utc")] for w in windows]
    epoch0 = np.floor(min(s[0] for s in stamps) / 86400) * 86400
    nodes = load_nodes([path], epoch0)
    if not len(nodes):
        return _no_data("The aircraft recorded here have too few positions to follow. Try a wider time or place.")
    terrain = Terrain.load(flights.terrain_path())
    loc = Locator(nodes, terrain)
    spans = [(a - epoch0, b - epoch0) for a, b in stamps]
    loc.candidates(events, min(a for a, _ in spans), max(b for _, b in spans))

    zones, used = zone_grid(windows) if len(windows) > 1 else (None, [0])
    lat, lon, share, node, which, answers = [], [], [], [], [], []
    for i in used:
        a, b = spans[i]
        where = Where(request["area"], None if zones is None else zones == i)
        answer = loc.ask(TimeHint((a + b) / 2, (b - a) / 2, flat=request["prior"] == "flat"), where)
        answers.append(answer)
        # Belief relative to "nothing in the data explains this", which is the same for every zone.
        weight = 1 / max(answer.nothing, 1e-300)
        lat.append(answer.lat)
        lon.append(answer.lon)
        node.append(answer.node)
        share.append(answer.mass * answer.count * weight)
        which.append(np.full(len(answer.lat), i))
    total = sum(1 / max(a.nothing, 1e-300) - 1 for a in answers) + 1
    lat, lon, node, which = (np.concatenate(x) for x in (lat, lon, node, which))
    share = np.concatenate(share) / total
    nothing = 1 / total

    spots, first = _spots(lat, lon, share)
    out = {
        "simulated": False, "chance": None, "edge_warnings": [], "evidence": [], "spots": spots,
        **_cells(lat, lon, share, 500 if len(events) == 1 else 250),
        "area50_km2": answers[0].area50 if len(used) == 1 else None,
        "area90_km2": answers[0].area90 if len(used) == 1 else None,
    }  # fmt: skip
    matched = int((node[first] >= 0).sum()) if spots else 0
    located = matched > 0 and spots[0]["probability"] >= LOCATED[matched]
    out["verdict"], out["reason"] = ("located" if located else "not_enough_evidence"), None
    if not located:
        best = f"{spots[0]['probability']:.0%}" if spots and spots[0]["probability"] >= 0.01 else "under 1%"
        out["reason"] = (
            "The planes in the flight data do not explain what was heard."
            if nothing > 0.5 or not spots
            else f"The best spot is {best} likely, but it rests on one flyover, with nothing to confirm it."
            if matched == 1 and spots[0]["probability"] >= 0.5
            else f"Even the best spot is only {best} likely, because other places fit too."
        )
    if spots:
        spot = np.radians([spots[0]["lat"], spots[0]["lon"]])
        cards, begin = _evidence(nodes, terrain, events, letters, node[first], *spot)
        out["evidence"] = cards
        lost = [x for x, i in zip(letters, node[first], strict=True) if i < 0]
        if lost:
            name = f"Flyover {lost[0]} matches" if len(lost) == 1 else f"Flyovers {' and '.join(lost)} match"
            out["edge_warnings"].append(f"{name} no plane in the flight data, which makes the best spot less certain.")
        out["edge_warnings"] += _edges(request, spots[0], begin, spans[which[first]])
    return out


def _metres(lat, lon, lat0, lon0):
    return R * np.hypot(lat - lat0, (lon - lon0) * np.cos((lat + lat0) / 2))


def _spots(lat, lon, share, most=5):
    """Up to five separate spots, each with all the belief within NEAR, and the row of the best one."""
    left, found = share.copy(), []
    for _ in range(3 * most):
        if not len(left) or left.max() <= 0:
            break
        i = int(np.argmax(left))
        close = _metres(lat, lon, lat[i], lon[i]) < NEAR
        found.append((float(left[close].sum()), i))
        left[close] = 0
    found = sorted((x for x in found if x[0] >= 0.005), reverse=True)[:most]
    spots = [
        {"lat": float(np.degrees(lat[i])), "lon": float(np.degrees(lon[i])), "probability": min(p, 1.0)}
        for p, i in found
    ]
    return spots, (found[0][1] if found else None)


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
        if len(p) <= MAX_CELLS or size >= 8000:
            break
        size *= 2
    top = np.argsort(-p)[:MAX_CELLS]
    top = top[p[top] > 5e-4 * p.max()]  # fainter cells are invisible on the map
    la = (keys[top, 0] + 0.5) * size / R
    lo = (keys[top, 1] + 0.5) * size / (R * np.cos(la))
    cells = np.c_[np.degrees(la).round(6), np.degrees(lo).round(6), p[top]].tolist()
    return {"cell_m": size, "cells": cells, "spread": max(0.0, 1 - float(p[top].sum()))}


def _evidence(nodes, terrain, events, letters, matched, lat, lon):
    """Each flyover as heard, next to what its matched aircraft would sound like from this spot."""
    from .physics import heard_curve
    from .tracks import path_about

    ground = float(terrain(np.degrees(lat), np.degrees(lon))[0])
    heard, begins = {}, []
    for k, (event, i) in enumerate(zip(events, matched, strict=True)):
        if i < 0:
            continue
        n = nodes
        t, pos = path_about(int(i), n.track, n.t, n.lat, n.lon, n.z, lat, lon, 28, 20)
        if len(t) < 15:
            continue
        pos[:, 2] -= ground
        heard[k] = (*heard_curve(t, pos), t, pos)
        begins.append(heard[k][0][np.argmin(heard[k][2])] - event.tca)

    def misfit(k, begin):
        """Expected pitch at the measured times, with the engine's own pitch left free."""
        event, (ta, ratio, *_) = events[k], heard[k]
        shape = np.log(np.interp(event.t + begin, ta, ratio))
        curve = np.exp(shape + np.mean(np.log(event.f) - shape))
        return curve, float(np.sqrt(np.mean((curve - event.f) ** 2)))

    begin = None
    if heard:  # one start time for the whole recording
        tries = np.median(begins) + np.arange(-6, 6.01, 0.1)
        begin = float(min(tries, key=lambda b: sum(misfit(k, b)[1] ** 2 for k in heard)))
    cards = []
    for k, (event, letter) in enumerate(zip(events, letters, strict=True)):
        card = {
            "flyover_id": letter, "matched": k in heard,
            "measured": {"speed_ms": float(event.v), "distance_m": float(event.d), "closest_time_s": float(event.tca)},
            "measured_curve": np.c_[event.t, event.f].round(2).tolist(),
        }  # fmt: skip
        if k in heard:
            ta, _, far, t, pos = heard[k]
            j, i = int(np.argmin(far)), int(matched[k])
            curve, error = misfit(k, begin)
            speed = np.linalg.norm(np.gradient(pos, t, axis=0), axis=1)[j]
            card |= {
                "icao": str(nodes.icao[nodes.track[i]]), "type": str(nodes.type[nodes.track[i]]) or None,
                "altitude_m": round(float(pos[j, 2])), "fit_error_hz": round(error, 2),
                "predicted": {
                    "speed_ms": float(speed), "distance_m": float(far[j]), "closest_time_s": float(ta[j] - begin),
                },
                "predicted_curve": np.c_[event.t, curve].round(2).tolist(),
            }  # fmt: skip
        cards.append(card)
    return cards, begin


def _edges(request, spot, begin, span):
    """Warn when the best answer leans on the edge of a hint, because the truth may lie past it."""
    out, area = [], request["area"]
    if area["kind"] == "circle":
        far = inputs.distance_km(spot["lat"], spot["lon"], area["lat"], area["lon"])
        if far > 0.9 * area["radius_km"]:
            out.append("The best spot is at the edge of your circle. The real one may be outside it.")
    if begin is not None:
        a, b = span
        if min(begin - a, b - begin) < 0.05 * (b - a):
            out.append("The best start time is at the edge of your time span. The real one may be outside it.")
    return out
