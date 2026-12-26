"""Build the bundled place data. Run once by a developer, never by the app.

    pip install geonamescache
    npm pack us-atlas@3.0.1 && tar xzf us-atlas-3.0.1.tgz
    python packaging/build_data.py package/states-10m.json

Cities: GeoNames (CC BY 4.0). State shapes: US Census Bureau via us-atlas (ISC).
"""

import json
import math
import sys
from pathlib import Path

import geonamescache

OUT = Path(__file__).resolve().parents[1] / "src/flyover/app/web/geo"
TERRITORIES = {"60", "66", "69", "72", "78"}
R_KM = 6371.0088


def ring_area_km2(ring):
    """Signed area of a lon/lat ring on a sphere."""
    total = 0.0
    for (x1, y1), (x2, y2) in zip(ring, ring[1:], strict=False):
        dx = math.radians((x2 - x1 + 180) % 360 - 180)
        total += dx * (2 + math.sin(math.radians(y1)) + math.sin(math.radians(y2)))
    return total * R_KM**2 / 2


def decode_states(topo):
    sx, sy = topo["transform"]["scale"]
    tx, ty = topo["transform"]["translate"]
    arcs = []
    for arc in topo["arcs"]:
        x = y = 0
        points = []
        for dx, dy in arc:
            x, y = x + dx, y + dy
            points.append((x * sx + tx, y * sy + ty))
        arcs.append(points)

    def ring(indexes):
        points = []
        for i in indexes:
            arc = arcs[i] if i >= 0 else arcs[~i][::-1]
            points += arc[1:] if points else arc
        return points

    for geometry in topo["objects"]["states"]["geometries"]:
        if geometry["id"] in TERRITORIES:
            continue
        polygons = geometry["arcs"]
        if geometry["type"] == "Polygon":
            polygons = [polygons]
        yield geometry["properties"]["name"], [[ring(r) for r in p] for p in polygons]


def main(path):
    codes = {s["name"]: c for c, s in geonamescache.GeonamesCache().get_us_states().items()}
    states = []
    for name, polygons in decode_states(json.loads(Path(path).read_text())):
        area = sum(abs(ring_area_km2(p[0])) - sum(abs(ring_area_km2(hole)) for hole in p[1:]) for p in polygons)
        rounded = [[[[round(x, 3), round(y, 3)] for x, y in r] for r in p] for p in polygons]
        states.append({"code": codes[name], "name": name, "area_km2": round(area), "polygons": rounded})
    states.sort(key=lambda s: s["name"])
    assert len(states) == 51
    (OUT / "states.json").write_text(json.dumps(states, separators=(",", ":")))

    big = geonamescache.GeonamesCache(min_city_population=15000).get_cities()
    small = geonamescache.GeonamesCache(min_city_population=5000).get_cities()
    rows = {**big, **{k: c for k, c in small.items() if c["countrycode"] == "US"}}.values()
    zones = sorted({c["timezone"] for c in rows})
    index = {z: i for i, z in enumerate(zones)}
    cities = [
        [
            c["name"],
            c["admin1code"] if c["countrycode"] == "US" else "",
            c["countrycode"],
            round(c["latitude"], 3),
            round(c["longitude"], 3),
            index[c["timezone"]],
        ]
        for c in sorted(rows, key=lambda c: (-c["population"], c["geonameid"]))
    ]
    (OUT / "places.json").write_text(
        json.dumps({"zones": zones, "cities": cities}, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main(sys.argv[1])
