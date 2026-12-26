"""What the M0 simulations say about hints like these, to warn before a hopeless search."""

import json
from functools import lru_cache
from pathlib import Path

TABLE = Path(__file__).parents[1] / "m0_verdicts.json"
# Upper limits, narrowest first. Anything in between uses the next wider row of the table.
TIMES = ((1, "1 min"), (30, "30 min"), (120, "2 h"), (360, "6 h"))
PLACES = ((8_000, "50 km"), (400_000, "state"), (8_500_000, "contiguous US"))


@lru_cache(1)
def table():
    try:
        return json.loads(TABLE.read_text("utf-8"))
    except FileNotFoundError:
        return None


def _row(limits, value):
    return next((name for limit, name in limits if value <= limit * 1.001), None)


def outlook(request, data=None):
    """Verdict by number of flyovers, or None when there is no table.

    ``beyond`` means the hints are wider than anything tested, so the verdicts are for the
    widest row and the truth can only be worse.
    """
    data = data or table()
    if not data:
        return None
    area = request["area"]["area_km2"]
    time, place = _row(TIMES, request["hours"] * 30), _row(PLACES, area) if area is not None else None
    beyond = time is None or place is None
    time, place = time or TIMES[-1][1], place or PLACES[-1][1]
    verdicts = {c["flyovers"]: c["verdict"] for c in data["cells"] if (c["time"], c["place"]) == (time, place)}
    if not verdicts:
        return None
    return {"simulated": data["simulated"], "beyond": beyond, "verdicts": sorted(verdicts.items())}
