"""Turn the rough time and rough place a person types into a search request.

Everything here is a soft hint for the engine. The window says where to look,
and ``prior`` says how belief falls away from the center of that window.
"""

import json
import math
import unicodedata
from datetime import UTC, date, datetime, time, timedelta
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

DATA = Path(__file__).parent / "web" / "geo"
R_KM = 6371.0088

EXACT_HALF_MIN = 2.5  # real recorder clocks were up to 2 minutes off
ROUGH_MIN_HALF_MIN, ROUGH_MAX_HALF_MIN = 1, 12 * 60
UPLOAD_DEFAULT_HOURS, UPLOAD_MAX_HOURS = 6, 14 * 24
RADIUS_MIN_KM, RADIUS_MAX_KM = 1, 1000

ET, CT, MT, PT = "America/New_York", "America/Chicago", "America/Denver", "America/Los_Angeles"
PHX = "America/Phoenix"

# Legal time zones by state, main zone first. The place list alone would miss
# thinly populated corners such as the Mountain Time counties of Kansas.
STATE_ZONES = {
    "AK": ["America/Anchorage", "America/Adak"], "HI": ["Pacific/Honolulu"],
    "AZ": [PHX, MT], "ID": [MT, PT], "OR": [PT, MT], "NV": [PT, MT],
    "ND": [CT, MT], "SD": [CT, MT], "NE": [CT, MT], "KS": [CT, MT], "TX": [CT, MT],
    "FL": [ET, CT], "IN": [ET, CT], "KY": [ET, CT], "MI": [ET, CT], "TN": [CT, ET],
    **dict.fromkeys(["CA", "WA"], [PT]),
    **dict.fromkeys(["CO", "MT", "NM", "UT", "WY"], [MT]),
    **dict.fromkeys(["AL", "AR", "IA", "IL", "LA", "MN", "MO", "MS", "OK", "WI"], [CT]),
    **dict.fromkeys(
        ["CT", "DC", "DE", "GA", "MA", "MD", "ME", "NC", "NH", "NJ", "NY", "OH", "PA",
         "RI", "SC", "VA", "VT", "WV"], [ET]),
}  # fmt: skip


class InputError(ValueError):
    """Something the person can fix in the form. ``field`` says where."""

    def __init__(self, field, message):
        super().__init__(message)
        self.field = field


# ---------------------------------------------------------------- places


@lru_cache(1)
def states():
    return {s["code"]: s for s in json.loads((DATA / "states.json").read_text("utf-8"))}


def _fold(text):
    text = unicodedata.normalize("NFKD", text)
    return "".join(c for c in text if not unicodedata.combining(c)).casefold().strip()


@lru_cache(1)
def _places():
    raw = json.loads((DATA / "places.json").read_text("utf-8"))
    names = states()
    out = []
    for name, admin, country, lat, lon, zone in raw["cities"]:
        region = names[admin]["name"] if admin in names else ""
        out.append(
            {
                "name": name,
                "label": f"{name}, {admin}" if region else f"{name}, {country}",
                "lat": lat,
                "lon": lon,
                "zone": raw["zones"][zone],
                "_key": _fold(name),
                "_where": _fold(f"{admin} {region} {country}"),
            }
        )
    return out


def search_places(query, limit=8):
    """Find cities by name, biggest first. Also accepts "40.1, -88.2"."""
    coords = parse_coordinates(query)
    if coords:
        lat, lon = coords
        return [{"name": query.strip(), "label": f"{lat:.4f}, {lon:.4f}", "lat": lat, "lon": lon}]
    name, _, where = _fold(query).partition(",")
    name, where = name.strip(), where.strip()
    if len(name) < 2:
        return []
    exact, prefix = [], []
    for place in _places():
        if where and not any(w.startswith(where) for w in _where_options(place)):
            continue
        if place["_key"] == name:
            exact.append(place)
        elif place["_key"].startswith(name):
            prefix.append(place)
    found = (exact + prefix)[:limit]
    return [{k: v for k, v in p.items() if not k.startswith("_")} for p in found]


def _where_options(place):
    return [place["_where"], *place["_where"].split()]


def parse_coordinates(text):
    parts = text.replace(",", " ").split()
    if len(parts) != 2:
        return None
    try:
        lat, lon = map(float, parts)
    except ValueError:
        return None
    return (lat, lon) if abs(lat) <= 90 and abs(lon) <= 180 else None


def distance_km(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * R_KM * math.asin(min(1, math.sqrt(a)))


def nearest_place(lat, lon):
    place = min(_places(), key=lambda p: distance_km(lat, lon, p["lat"], p["lon"]))
    return {"label": place["label"], "km": round(distance_km(lat, lon, place["lat"], place["lon"]), 1)}


def zones_near(lat, lon, radius_km):
    """Zones of the towns inside the circle, plus the zone of the nearest town."""
    inside, nearest = {}, (math.inf, None)
    for place in _places():
        d = distance_km(lat, lon, place["lat"], place["lon"])
        if d < nearest[0]:
            nearest = (d, place["zone"])
        if d <= radius_km:
            inside.setdefault(place["zone"], None)
    return list(dict.fromkeys([nearest[1], *inside]))


def build_area(spec):
    """Return (area for the engine, possible time zones or None if anywhere)."""
    mode = spec.get("mode")
    if mode == "near":
        lat, lon = spec.get("lat"), spec.get("lon")
        if lat is None or lon is None:
            raise InputError("place", "Pick a place from the list, or type coordinates.")
        lat, lon = _number(lat, "place"), _number(lon, "place")
        if abs(lat) > 90 or abs(lon) > 180:
            raise InputError("place", "Those coordinates are not on Earth.")
        radius = _number(spec.get("radius_km", 50), "radius")
        if not RADIUS_MIN_KM <= radius <= RADIUS_MAX_KM:
            raise InputError("radius", f"Choose a radius from {RADIUS_MIN_KM} to {RADIUS_MAX_KM} km.")
        area = {
            "kind": "circle",
            "lat": lat,
            "lon": lon,
            "radius_km": radius,
            "label": spec.get("label") or f"{lat:.3f}, {lon:.3f}",
            "area_km2": 2 * math.pi * R_KM**2 * (1 - math.cos(radius / R_KM)),
        }
        return area, zones_near(lat, lon, radius)
    if mode == "state":
        codes = list(dict.fromkeys(spec.get("states") or []))
        if not codes:
            raise InputError("state", "Pick at least one state.")
        if any(c not in states() for c in codes):
            raise InputError("state", "That state is not in the list.")
        return _states_area(codes, ", ".join(states()[c]["name"] for c in codes))
    if mode == "country":
        skip = set()
        if not spec.get("alaska"):
            skip.add("AK")
        if not spec.get("hawaii"):
            skip.add("HI")
        codes = [c for c in states() if c not in skip]
        extra = [n for c, n in (("AK", "Alaska"), ("HI", "Hawaii")) if c not in skip]
        return _states_area(codes, " + ".join(["Contiguous US", *extra]))
    if mode == "unknown":
        area = {"kind": "unknown", "label": "Everywhere with flight coverage", "area_km2": None}
        return area, None
    raise InputError("place", "Choose how well you know the place.")


def _states_area(codes, label):
    area = {
        "kind": "states",
        "states": codes,
        "label": label,
        "area_km2": sum(states()[c]["area_km2"] for c in codes),
    }
    return area, list(dict.fromkeys(z for c in codes for z in STATE_ZONES[c]))


# ---------------------------------------------------------------- times


def _number(value, field):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise InputError(field, "Type a number.") from None
    if not math.isfinite(number):
        raise InputError(field, "Type a number.")
    return number


def _parse(spec):
    try:
        day = date.fromisoformat(spec.get("date") or "")
    except ValueError:
        raise InputError("date", "Pick a date.") from None
    if not 2000 <= day.year <= 2100:
        raise InputError("date", "Check the year.")
    if spec.get("mode") == "day":
        return day, None
    try:
        return day, time.fromisoformat(spec.get("time") or "")
    except ValueError:
        raise InputError("time", "Pick a time.") from None


def _zone(name):
    try:
        return ZoneInfo(name)
    except (KeyError, ValueError, OSError):
        raise InputError("zone", "That time zone is not known.") from None


def _to_utc(day, clock, zone_name):
    """Every instant this wall-clock time can mean. Two in autumn, none in spring."""
    zone = _zone(zone_name)
    found = []
    for fold in (0, 1):
        local = datetime.combine(day, clock, zone).replace(fold=fold)
        utc = local.astimezone(UTC)
        back = utc.astimezone(zone)
        if back.replace(tzinfo=None) == local.replace(tzinfo=None) and utc not in found:
            found.append(utc)
    return found


def _zone_rank(name):
    familiar = [ET, CT, MT, PT, PHX]
    return familiar.index(name) if name in familiar else len(familiar)


def distinct_zones(zones, day):
    """Keep one zone per set of clock readings that day (Detroit equals New York)."""
    seen = {}
    for name in zones:
        zone = _zone(name)
        key = tuple(datetime.combine(day, time(h), zone).utcoffset() for h in (0, 6, 12, 18, 23))
        seen.setdefault(key, name)
    return list(seen.values())


def _window(spec, day, clock, zone_name):
    """Window in one zone: (start, end, center or None, warning or None)."""
    mode, warning = spec["mode"], None
    if mode == "day":
        zone = _zone(zone_name)
        start = datetime.combine(day, time(0), zone).astimezone(UTC)
        end = datetime.combine(day + timedelta(days=1), time(0), zone).astimezone(UTC)
        return start, end, None, None
    instants = _to_utc(day, clock, zone_name)
    if not instants:
        raise InputError("time", "That time was skipped when the clocks went forward. Check the time.")
    if len(instants) == 2:
        warning = "That time happened twice when the clocks went back, so both are searched."
    if mode == "upload":
        hours = _number(spec.get("oldest_hours", UPLOAD_DEFAULT_HOURS), "oldest")
        if not 0 < hours <= UPLOAD_MAX_HOURS:
            raise InputError("oldest", f"Choose up to {UPLOAD_MAX_HOURS} hours before the upload.")
        return instants[0] - timedelta(hours=hours), instants[-1], None, warning
    if mode == "exact":
        half = EXACT_HALF_MIN
    else:
        half = _number(spec.get("half_width_min", 120), "width")
        if not ROUGH_MIN_HALF_MIN <= half <= ROUGH_MAX_HALF_MIN:
            raise InputError("width", "Choose from 1 minute to 12 hours either side.")
    middle = instants[0] + (instants[-1] - instants[0]) / 2
    pad = timedelta(minutes=half)
    return instants[0] - pad, instants[-1] + pad, middle, warning


PRIORS = {"rough": "gaussian", "exact": "gaussian", "day": "flat", "upload": "flat"}


def build_request(time_spec, place_spec, now=None):
    """Check both hints and return the search request.

    When the area has several time zones and none was chosen, the result has
    ``needs_zone`` and no window, because "3 PM" does not mean anything yet.
    """
    now = now or datetime.now(UTC)
    if time_spec.get("mode") not in PRIORS:
        raise InputError("time", "Choose how well you know the time.")
    area, zones = build_area(place_spec)
    day, clock = _parse(time_spec)
    choices = sorted(zones, key=_zone_rank) if zones else None
    several = not choices or len(distinct_zones(choices, day)) > 1
    choice = time_spec.get("zone") or None

    if choice == "each":
        if not choices:
            raise InputError("zone", "Pick a time zone. The place is unknown, so any could apply.")
        used = choices  # every zone by name, so the engine can look up each spot's own
    elif choice:
        used = [choice]
    elif not several:
        used = choices[:1]
    else:
        return {"needs_zone": True, "several_zones": True, "zone_choices": choices, "area": area, "warnings": []}

    windows = [(z, *_window(time_spec, day, clock, z)) for z in used]
    warnings = list(dict.fromkeys(w[4] for w in windows if w[4]))
    if min(w[1] for w in windows) >= now:
        raise InputError("date", "That is in the future, so there are no flights to compare yet.")
    if area["kind"] == "unknown":
        warnings.append("With no place at all, many spots can fit by chance. Even a country helps a lot.")
    return {
        "needs_zone": False,
        "several_zones": several,
        "zone_choices": choices,
        "area": area,
        # More than one window means: test each spot using its own local time.
        "windows": [
            {
                "zone": z,
                "start_utc": s.isoformat(),
                "end_utc": e.isoformat(),
                "center_utc": c.isoformat() if c else None,
            }
            for z, s, e, c, _ in windows
        ],
        "prior": PRIORS[time_spec["mode"]],
        "hours": max((e - s).total_seconds() for _, s, e, _, _ in windows) / 3600,
        "warnings": warnings,
    }


def biggest_saving(request):
    """Which single better detail would shrink the search most, and by how much."""
    exact_hours = 2 * EXACT_HALF_MIN / 60
    options = []
    if request["hours"] > exact_hours * 1.01:
        options.append(("time", request["hours"] / exact_hours))
    circle = math.pi * 50**2
    area = request["area"]["area_km2"]
    if area is None:
        # Nobody knows the covered area exactly. Land on Earth is a fair stand-in.
        area = 149e6
    if area > circle * 1.01:
        options.append(("place", area / circle))
    if not options:
        return None
    detail, factor = max(options, key=lambda o: o[1])
    return {"detail": detail, "factor": factor}
