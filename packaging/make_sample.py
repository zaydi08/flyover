"""Make the app's sample recordings: real flights, a simulated listener, and the app's own answer.

    FLYOVER_HOME=DIR python packaging/make_sample.py

DIR must hold dem_conus.npz and tracks/2026-12-23-10km.parquet. For each sample a random listener is put near real
propeller flights of that day (a day used for tuning, never for testing). The sound those planes would make
there is synthesized with wind, hum and voices over it, saved as a sound file, and then handled exactly like a
file a person opens: the app's own tracing measures the boxes and its own search finds the spot.
The answer is stored as it came out, right or wrong. It shows what the app does, and does not measure accuracy.
"""

import gzip
import json
import math
import tempfile
import wave
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pyarrow.parquet as pq
from scipy.interpolate import CubicSpline

from flyover import api, flights
from flyover.app import inputs
from flyover.audio import AudioSession
from flyover.audio.synth import coloured_noise, noise_density
from flyover.physics import heard_curve
from flyover.sim import SETTINGS, draw_recording, find_passes
from flyover.terrain import Terrain, elevation
from flyover.tracks import STEP, load_nodes, path_about

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "src/flyover/app/web/sample"
DAY = date(2026, 12, 23)
EPOCH = datetime(2026, 12, 23, tzinfo=UTC).timestamp()
RATE = 4000
HARMONICS = ((1, 0.6), (2, 1.0), (3, 0.7), (4, 0.4))
LONGEST = 20 * 60
WORDS = "No One Two Three Four Five Six Seven Eight Nine Ten Eleven Twelve Thirteen Fourteen Fifteen Sixteen".split()


def listener(nodes, others, terrain, pool, k, rng):
    """Somewhere in the US that hears k clean propeller passes within 20 minutes, and no jet or helicopter.

    The sample's sound has propeller planes only, so a jet missing from it would count as silence against the spot.
    """
    grid = api.us_grid()
    while True:
        rec = draw_recording(
            nodes, terrain, pool, k, rng, SETTINGS["typical"], 15 * 3600, 21 * 3600, span=LONGEST - 200,
            accept=lambda a, b: grid(a, b) >= 0,
        )  # fmt: skip
        n, ground = others, elevation(np.degrees(rec.lat), np.degrees(rec.lon), *terrain.args)
        loud = find_passes(
            n.t, n.lat, n.lon, n.z, n.vx, n.vy, n.vz, rec.lat, rec.lon, ground,
            rec.start - 60, rec.start + LONGEST, 7000.0, STEP,
        )  # fmt: skip
        if not len(loud) and inputs.nearest_place(*np.degrees([rec.lat, rec.lon]))["km"] < 30:
            return rec


def record(nodes, terrain, rec, rng):
    """The sound at the listener, and the true curve (time, pitch) of every plane in it."""
    seconds = min(LONGEST, rec.events[-1].tca + rng.uniform(70, 110))
    t = np.arange(int(seconds * RATE)) / RATE
    sound = coloured_noise(len(t), RATE, rng)
    level = {f: math.sqrt(2 * noise_density(sound, RATE, f) * 10) for f in (120, 240, 360)}
    out = sound + sum(a * np.sin(2 * np.pi * f * t) for f, a in level.items())
    ground = elevation(np.degrees(rec.lat), np.degrees(rec.lon), *terrain.args)
    wind, c = rng.normal(0, 4, 2), 340 + rng.normal(0, 5)
    n = nodes
    found = find_passes(
        n.t, n.lat, n.lon, n.z, n.vx, n.vy, n.vz, rec.lat, rec.lon, ground,
        rec.start - 60, rec.start + seconds + 60, 5000.0, STEP,
    )  # fmt: skip
    curves = []
    for i, _, arrive, _ in found:
        te, pos = path_about(int(i), n.track, n.t, n.lat, n.lon, n.z, rec.lat, rec.lon, 40, 20)
        if len(te) < 15:
            continue
        pos[:, 2] -= ground
        ta, ratio, far = heard_curve(te, pos, c, wind)
        ta = ta - rec.start
        inside = (t > ta[0]) & (t < ta[-1])
        if not inside.any():
            continue
        f0 = rng.uniform(75, 115)
        emitted = CubicSpline(ta, te - te[0])(t[inside])
        fade = np.minimum(1, np.minimum(t[inside] - ta[0], ta[-1] - t[inside]) / 5)
        loud = 10 ** (26 / 20) * (1000 / np.interp(t[inside], ta, far)) * fade
        for h, a in HARMONICS:
            base = math.sqrt(2 * noise_density(sound, RATE, h * f0))
            out[inside] += a * base * loud * np.sin(2 * np.pi * h * f0 * emitted + rng.uniform(0, 6))
        curves.append((arrive - rec.start, ta, f0 * ratio, far))
    return out, curves, seconds


def box(ident, curve, seconds):
    """What a person would drag around the second harmonic of one plane, or None if it is barely in the recording."""
    _, ta, pitch, far = curve
    seen = (far < 1.7 * far.min() + 600) & (ta > 1) & (ta < seconds - 1)
    if seen.sum() < 2 or np.ptp(ta[seen]) < 5:
        return None
    ta, pitch = ta[seen], 2 * pitch[seen]
    return {
        "id": f"s{ident}", "flyover": ident,
        "t_start_s": round(float(ta[0]), 1), "t_end_s": round(float(ta[-1]), 1),
        "f_low_hz": round(float(pitch.min()) - 6, 1), "f_high_hz": round(float(pitch.max()) + 6, 1),
    }  # fmt: skip


def case(seed, k, half_min, nodes, others, terrain, pool):
    """One simulated recording: (request, flyovers as the app sends them, true spot, what the sample file stores)."""
    rng = np.random.default_rng([seed, k])
    rec = listener(nodes, others, terrain, pool, k, rng)
    sound, curves, seconds = record(nodes, terrain, rec, rng)
    spot = [float(x) for x in np.degrees([rec.lat, rec.lon])]
    town = inputs.nearest_place(*spot)["label"]
    place = {"mode": "near", **inputs.search_places(town)[0], "radius_km": 50}
    zone = ZoneInfo(place["zone"])
    # The person remembers the time wrongly, by up to the width they gave, to the nearest 5 minutes.
    guess = EPOCH + rec.start + np.clip(rng.normal(0, 0.5), -0.95, 0.95) * half_min * 60
    guess = datetime.fromtimestamp(round(guess / 300) * 300, zone)
    time = {
        "mode": "rough", "date": f"{guess:%Y-%m-%d}", "time": f"{guess:%H:%M}", "half_width_min": half_min,
        "zone": place["zone"],
    }  # fmt: skip

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "sample.wav"
        with wave.open(str(path), "wb") as w:
            w.setparams((1, 2, RATE, 0, "NONE", ""))
            w.writeframes((sound / np.abs(sound).max() * 32000).astype("<i2").tobytes())
        session = AudioSession(str(path))
        picture = session.spectrogram(fmin_hz=20, fmax_hz=800, max_cols=1800, max_rows=400)
        image = picture.pop("image")
        boxes, traces, flyovers = [], {}, []
        # Every plane that can be traced is boxed, as a careful person would. One left out would count as silence.
        for curve in sorted(curves, key=lambda c: c[0]):
            if len(boxes) == api.MAX_FLYOVERS:
                break
            drawn = box("ABCDEFGHIJKLMNOP"[len(boxes)], curve, seconds)
            if drawn is None:
                continue
            found = session.trace(drawn)
            points = [[p["t_s"], p["f_hz"], p["sigma_hz"]] for p in found["points"]]
            if not found["ok"] or not api.usable(points):
                continue
            boxes.append(drawn)
            traces[drawn["flyover"]] = [[round(t, 2), round(f, 2)] for t, f, _ in points]
            flyovers.append({**drawn, "points": points})
        if len(boxes) < k:
            raise LookupError(f"only {len(boxes)} of {k} flyovers could be traced")
    request = {**inputs.build_request(time, place), "duration_s": seconds, "cuts": [], "unedited": True}
    request["audible"] = session.audible()
    stored = {
        "duration_s": round(seconds, 1), "boxes": boxes, "traces": traces, "time": time, "place": place,
        "spectrogram": {**picture, "rows": image.shape[0], "cols": image.shape[1], "cuts": []},
    }  # fmt: skip
    return request, flyovers, spot, stored, image


def make(name, k, half_min, *sky):
    """The first seed whose planes can all be traced, whatever the search then says."""
    for seed in range(1, 100):
        try:
            request, flyovers, spot, stored, image = case(seed, k, half_min, *sky)
            break
        except LookupError as e:
            print(f"{name}, seed {seed}: {e}")
    n, width = len(flyovers), f"{half_min} minutes" if half_min < 60 else f"{half_min // 60} hours"
    title = f"{WORDS[n]} flyover{'s' if n > 1 else ''}, time known to {width}"
    result = api.locate(request, flyovers, lambda *_: None, simulated=True)
    result["true_spot"] = {"lat": round(spot[0], 5), "lon": round(spot[1], 5)}
    result["cells"] = [[round(a, 5), round(b, 5), float(f"{p:.4g}")] for a, b, p in result["cells"]]
    sample = {"title": title, **stored, "n_aircraft": api.estimate(request)["n_aircraft"], "result": result}
    (OUT / f"{name}.gram.gz").write_bytes(gzip.compress((image & 0xF0).tobytes(), 9, mtime=0))
    (OUT / f"{name}.json").write_text(json.dumps(sample, separators=(",", ":")))
    best = result["spots"][0]
    if name == "many-flyovers":
        keep_for_tests(request, flyovers, spot)
    print(
        f"{name}: {result['verdict']}, near {stored['place']['label']}, {stored['duration_s']:.0f} s long, first spot "
        f"{inputs.distance_km(best['lat'], best['lon'], *spot):.2f} km from the truth at {best['probability']:.1%}, "
        f"radius {result['radius_m']} m, {result['planes']} planes matched, {sample['n_aircraft']} aircraft, "
        f"score {result['chance']['score']:.1f}, shuffled at most {max(result['chance']['wrong_date_scores']):.1f}, "
        f"gaps between curves {[e.get('fit_error_hz') for e in result['evidence']]} Hz"
    )


def keep_for_tests(request, flyovers, spot):
    """The search behind one sample, with only the flights it needs, for the tests and the packaged app's check."""
    (HERE / "tests/data/tracks").mkdir(parents=True, exist_ok=True)
    start, end = api._span(request)
    slack = timedelta(minutes=5)
    table = flights.cut_out([DAY], start - slack, end + slack, api._box(request["area"]), heard_only=False)
    pq.write_table(table, HERE / f"tests/data/tracks/{DAY}-10km.parquet", compression="zstd", compression_level=19)
    grid = Terrain.load(flights.terrain_path())
    south, west = (math.floor(x - 1) for x in spot)
    i, j, size = (south - int(grid.lat0)) * grid.n, (west - int(grid.lon0)) * grid.n, 4 * grid.n
    part = grid.z[i : i + size, j : j + size].astype("int16")
    np.savez_compressed(HERE / "tests/data/dem_conus.npz", z=part, la0=south, lo0=west, n=grid.n)
    (HERE / "tests/data/search.json").write_text(
        json.dumps({"request": request, "flyovers": flyovers, "true_spot": spot}, separators=(",", ":"))
    )


def main():
    nodes = load_nodes([flights.day_path(DAY)], EPOCH)
    others = load_nodes([flights.day_path(DAY)], EPOCH, classes="JH")
    terrain = Terrain.load(flights.terrain_path())
    height = nodes.z - terrain(np.degrees(nodes.lat), np.degrees(nodes.lon))
    pool = np.flatnonzero(nodes.known & (height > 150) & (height < 3500))
    sky = nodes, others, terrain, pool
    make("many-flyovers", 5, 30, *sky)
    make("few-flyovers", 3, 120, *sky)
    make("one-flyover", 1, 120, *sky)


if __name__ == "__main__":
    assert timedelta(hours=21) + timedelta(seconds=LONGEST) + timedelta(hours=2, minutes=5) < timedelta(days=1)
    main()
