"""How the search does on real public recordings whose places are known.

    python experiments/real.py --passes DIR --flights DIR --data DIR --truth truth.json --split tune --out FILE

passes: one JSON of measured flyovers per recording (sound only), and split.json. The true places are read here to
make the "within 50 km" hint and to score the answer. The search itself is never given them.
--sound DIR also checks the best places against the sound itself (exact.py), as the app does. DIR holds the hours of
sound that eclipse_passes.py listened to. --join treats all hours of one recording as one long recording.
--shift moves every recording by whole hours, so that nothing can truly match: any place named then is wrong.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from flyover import exact
from flyover.api import us_grid
from flyover.audio.measure import to_pass
from flyover.audio.together import pack, tone_map
from flyover.everywhere import Pass, Sky, verdict
from flyover.physics import fit_flyby
from flyover.places import PlaceHint, TimeHint, distance
from flyover.sim import Event
from flyover.terrain import Terrain
from flyover.tracks import EARTH_R, load_nodes


def join(paths):
    """The hours of one recording as one."""
    hours = [json.loads(p.read_text()) for p in paths]
    whole = hours[0] | {"passes": [], "length_s": sum(h["length_s"] for h in hours)}
    whole["audible"] = hours[0]["audible"] | {
        k: [x for h in hours for x in h["audible"][k]] for k in ("jet", "propeller")
    }
    first = datetime.fromisoformat(hours[0]["start_utc"])
    for h in hours:
        late = (datetime.fromisoformat(h["start_utc"]) - first).total_seconds()
        whole["passes"] += [p | {"tca": p["tca"] + late, "t": [t + late for t in p["t"]]} for p in h["passes"]]
    return whole


def tones(paths, length):
    """The sound as exact.check() wants it."""
    x = np.concatenate([np.load(p, mmap_mode="r")[: int(length / len(paths) * 12000)] for p in paths])
    return pack(tone_map(np.asarray(x, np.float32), 12000))


def read(d):
    passes = []
    for p in d["passes"]:
        if p.get("shape") == "fall":
            t, f = np.array(p["t"]), np.exp(p["y"])
            fit = fit_flyby(t, f)
            if fit is None:
                continue
            noise = max(float(np.std(np.diff(f, 2))) / np.sqrt(6), 0.1)
            e = Event(fit.tca, fit.v, fit.d, fit.cov, fit.info, fit.chi2, t, f, noise)
            passes.append(to_pass(e, p["kind"], "likely" if p["confidence"] > 0.7 else "possible"))
        else:
            passes.append(
                Pass(p["tca"], p["tca_sd"], p["ln_tau"], p["ln_tau_sd"], p["kind"], confidence=p["confidence"])
            )
    return datetime.fromisoformat(d["start_utc"]).astimezone(UTC), d["length_s"], passes, d.get("audible")


def sky_for(flights, start, length, half, terrain):
    """Flights from every UTC day the window touches."""
    a, b = start - timedelta(seconds=half + 120), start + timedelta(seconds=half + length + 120)
    days = [f"{a:%F}"] + ([f"{b:%F}"] if b.date() != a.date() else [])
    files = [flights / f"{d}.parquet" for d in days if (flights / f"{d}.parquet").exists()]
    if len(files) < len(days):
        return None, 0.0
    epoch0 = datetime(a.year, a.month, a.day, tzinfo=UTC).timestamp()
    t0, t1 = a.timestamp() - epoch0, b.timestamp() - epoch0
    return Sky(load_nodes(files, epoch0, classes="PJHU", between=(t0, t1)), terrain), epoch0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("passes", "flights", "data", "truth"):
        p.add_argument(f"--{k}", type=Path, required=True)
    p.add_argument("--split", default="tune")
    p.add_argument("--only", nargs="*")
    p.add_argument("--minutes", type=float, nargs="+", default=[2.5])
    p.add_argument("--places", nargs="+", default=["50 km", "contiguous US"])
    p.add_argument("--shift", type=float, nargs="+", default=[0.0], help="hours")
    p.add_argument("--shuffles", type=int, default=10)
    p.add_argument("--audible", type=int, default=1)
    p.add_argument("--quiet", type=float, default=1.0)
    p.add_argument("--sound", type=Path)
    p.add_argument("--join", action="store_true")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    split = json.loads((a.passes / "split.json").read_text())[a.split]
    truth = json.loads(a.truth.read_text())
    terrain = Terrain.load(a.data / "aux" / "dem_conus.npz")
    states = us_grid()
    hours = [[f] for f in sorted(a.passes.glob("*_*.json"))]
    if a.join:
        hours = [[f for [f] in hours if f.name.startswith(rec)] for rec in sorted({f.name[:8] for [f] in hours})]
    for files in hours:
        rec = files[0].name.split("_")[0]
        if rec not in split or (a.only and rec not in a.only):
            continue
        start, length, passes, audible = read(join(files))
        z = tones([a.sound / f"{f.stem}.npy" for f in files], length) if a.sound else None
        la, lo = np.radians(truth[rec])
        for shift in a.shift:
            # the runs with --sound also move the middle of the 50 km circle for every shift
            rng = np.random.default_rng([int(rec), 1, 0, int(shift) + 99] if a.sound else int(rec))
            ang, r = rng.uniform(0, 2 * np.pi), 5e4 * np.sqrt(rng.uniform(0, 0.5))
            near = PlaceHint(states, la + r * np.sin(ang) / EARTH_R, lo + r * np.cos(ang) / EARTH_R / np.cos(la), 5e4)
            s = start + timedelta(hours=shift)
            sky, epoch0 = sky_for(a.flights, s, length, max(a.minutes) * 60, terrain)
            for minutes in a.minutes if sky else []:
                for place in a.places:
                    t = time.time()
                    when = TimeHint(s.timestamp() - epoch0, minutes * 60)
                    got = sky.find(
                        passes,
                        length,
                        when,
                        near if place == "50 km" else PlaceHint(states),
                        a.shuffles,
                        audible=audible if a.audible else None,
                        quiet=a.quiet,
                    )
                    if z is not None:
                        exact.check(got, passes, sky.nodes, terrain, z, minutes * 60)
                    v = verdict(got)
                    km = np.array([distance(x.lat, x.lon, la, lo) / 1000 for x in got.spots])
                    share = np.array([x.mass for x in got.spots])
                    row = dict(
                        recording=rec, heard=len(passes), minutes=minutes, place=place, shift=shift, said=v["passed"],
                        km=round(float(km[0]), 3 if a.sound else 2) if len(km) else None,
                        luck=round(v["luck"], 4), planes=v["planes"],
                        radius=round(v["radius"] / 1000, 2), score=round(got.score, 2),
                        hours=round(length / 3600, 1), checked=None if got.checked is None else round(got.checked, 2),
                        clock=round(float(got.spots[0].start - when.centre), 1) if len(km) else None,
                        shuffled=[round(x, 1) for x in sorted(got.shuffled)],
                        true_mass=round(float(share[km < 1].sum()), 3),
                        seconds=round(time.time() - t, 1),
                    )  # fmt: skip
                    if a.out:
                        with a.out.open("a") as o:
                            o.write(json.dumps(row) + "\n")
                    print(
                        {k: v for k, v in row.items() if k != "shuffled"}, "luck best", max(row["shuffled"]), flush=True
                    )


if __name__ == "__main__":
    main()
