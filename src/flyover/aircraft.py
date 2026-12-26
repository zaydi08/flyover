"""Sort ICAO type designators into the sound classes the search cares about.

The type table is icao_aircraft_types2.js from wiedehopf/tar1090-db. It maps a
designator to [name, description, wake category]; the description is the ICAO
form such as L1P (landplane, one engine, piston) or H1T (helicopter, turbine).
"""

from __future__ import annotations

import json
from pathlib import Path

JET, PROP, HELI, UNKNOWN, SILENT = "J", "P", "H", "U", "S"


def classify(type_code: str | None, table: dict) -> str:
    entry = table.get(type_code or "")
    if not entry or len(entry[1]) != 3:
        return UNKNOWN
    airframe, engines, engine = entry[1]
    if airframe in "HG":  # helicopters and gyrocopters: rotor tones
        return HELI
    if engine in "PT":
        return PROP
    if engine == "J":
        return JET
    if engines == "0":
        return SILENT
    return UNKNOWN


def load_types(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())
