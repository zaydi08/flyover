"""M0: does the method work with rough inputs?

Real flight tracks, simulated listeners. For 1, 2 and 3 flyovers and every pair of time and
place hints, how often does the true spot come first, and how big is the 90% region?

    python experiments/m0.py --data DIR --days 2026-07-15 2026-07-16 --trials 100 --out results/m0/raw.jsonl
"""

from __future__ import annotations

import os

os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import argparse
import json
import multiprocessing as mp
import multiprocessing.connection
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from flyover.locate import Locator
from flyover.places import PlaceHint, States, TimeHint, distance
from flyover.sim import SETTINGS, draw_recording
from flyover.terrain import Terrain
from flyover.tracks import EARTH_R, load_nodes

TIMES = {"1 min": 60.0, "30 min": 1800.0, "2 h": 7200.0, "6 h": 21600.0}
PLACES = ["50 km", "state", "contiguous US"]
NEAR = 1000.0  # m; a spot within this of the truth counts as the true spot
W: dict = {}


def bell(rng):
    while abs(x := rng.normal(0, 0.5)) > 1:
        pass
    return x


def setup(data: Path, days):
    epoch0 = datetime.fromisoformat(days[0]).replace(tzinfo=UTC).timestamp()
    nodes = load_nodes([data / "tracks" / f"{d}.parquet" for d in days], epoch0)
    terrain = Terrain.load(data / "aux" / "dem_conus.npz")
    states = States.from_geojson(data / "aux" / "states.json")
    agl = nodes.z - terrain(np.degrees(nodes.lat), np.degrees(nodes.lon))
    W.update(
        nodes=nodes, terrain=terrain, states=states, loc=Locator(nodes, terrain),
        pool=np.flatnonzero(nodes.known & (agl > 150) & (agl < 3500)), t_max=86400.0 * len(days),
    )  # fmt: skip


def rank_truth(ans, rec, k):
    """(rank of the true spot, distance of the first spot). Rank is None if the truth was never a candidate."""
    if not len(ans.lat):
        return None, None
    far = distance(ans.lat, ans.lon, rec.lat, rec.lon)
    near = far <= NEAR
    if not near.any():
        return None, float(far[0])
    first = int(np.argmax(near))
    w = ans.count[:first].copy()
    if k == 1:  # tiles sit 5 s apart along a track; about NEAR / (5 v) of them make one spot
        w *= np.minimum(1, 5 * W["loc"].speed[ans.node[:first, 0]] / NEAR)
    return 1 + float(w.sum()), float(far[0])


def trial(args):
    k, seed, setting, missing = args
    rng = np.random.default_rng([seed, k])
    t0 = time.time()
    n, st = W["nodes"], W["states"]
    margin = 2 * 21600.0
    rec = draw_recording(
        n, W["terrain"], W["pool"], k, rng, SETTINGS[setting], margin, W["t_max"] - margin,
        accept=lambda a, b: st(a, b) >= 0,
    )  # fmt: skip
    u = bell(rng)
    ang, r = rng.uniform(0, 2 * np.pi), 2.0
    while r > 1:
        r = rng.rayleigh(0.5)
    where = {
        "50 km": PlaceHint(st, rec.lat + r * 5e4 * np.sin(ang) / EARTH_R,
                           rec.lon + r * 5e4 * np.cos(ang) / EARTH_R / np.cos(rec.lat), 5e4),
        "state": PlaceHint(st, state=int(st(rec.lat, rec.lon))),
        "contiguous US": PlaceHint(st),
    }  # fmt: skip
    loc = W["loc"]
    hidden = [i for i in rec.tracks if rng.random() < missing]
    if hidden:  # these aircraft are not in the flight data the locator sees
        loc = Locator(n.take(~np.isin(n.track, hidden)), W["terrain"])
    wide = max(TIMES.values())
    c = rec.start + u * wide
    loc.candidates(rec.events, c - wide, c + wide)
    rows = []
    for tn, half in TIMES.items():
        when = TimeHint(rec.start + u * half, half)
        for pn in PLACES:
            ans, dens = loc.ask(when, where[pn], (rec.lat, rec.lon))
            rank, err = rank_truth(ans, rec, k)
            right = bool(len(ans.lat)) and any(
                a >= 0 and loc.nodes.track[a] == b for a, b in zip(ans.node[0], rec.tracks, strict=True)
            )
            rows.append(
                dict(flyovers=k, time=tn, place=pn, seed=seed, setting=setting, missing=missing, hidden=len(hidden),
                     rank=rank, first_km=None if err is None else round(err / 1000, 3),
                     area50=round(float(ans.area50), 4),
                     area90=round(float(ans.area90), 4), in90=bool(dens >= ans.level90), nothing=float(ans.nothing),
                     top=round(ans.confidence, 4), right_plane=right)
            )  # fmt: skip
    info = dict(
        seconds=round(time.time() - t0, 1), redraws=rec.redraws, slant=[round(float(p[1])) for p in rec.true_passes]
    )
    return rows, info


def work(job, out):
    rows, info = trial(job)
    text = "".join(json.dumps({**r, **{"redraws": info["redraws"], "slant": info["slant"]}}) + "\n" for r in rows)
    fd = os.open(out, os.O_WRONLY | os.O_APPEND | os.O_CREAT)
    os.write(fd, text.encode())
    os.close(fd)
    print(job[:2], info["seconds"], "s", flush=True)


def run(a):
    """One process per recording, so memory is returned. Finished recordings are skipped on a rerun."""
    for t in set(TIMES) - set(a.times):
        del TIMES[t]
    setup(a.data, a.days)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if a.out.exists():
        done = {(r["flyovers"], r["seed"]) for r in map(json.loads, a.out.open())}
    jobs = [(k, s, a.setting, a.missing) for s in range(a.first, a.first + a.trials) for k in a.flyovers]
    jobs = [j for j in jobs if j[:2] not in done]
    ctx = mp.get_context("fork")
    retry, live = [], {}

    def drain(limit):
        while len(live) > limit:
            mp.connection.wait([p.sentinel for p in live])
            for p in [p for p in live if not p.is_alive()]:
                p.join()
                j = live.pop(p)
                if p.exitcode:
                    retry.append(j)

    for j in jobs:
        drain(a.workers - 1)
        p = ctx.Process(target=work, args=(j, a.out))
        p.start()
        live[p] = j
    drain(0)
    again, retry = retry, []
    for j in again:  # anything that died, most likely for lack of memory, gets the machine to itself
        print("again", j[:2], flush=True)
        p = ctx.Process(target=work, args=(j, a.out))
        p.start()
        live[p] = j
        drain(0)
    if retry:
        raise SystemExit(f"these recordings failed twice: {[j[:2] for j in retry]}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--days", nargs="+", required=True)
    p.add_argument("--trials", type=int, default=100)
    p.add_argument("--first", type=int, default=0, help="first seed")
    p.add_argument("--flyovers", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--times", nargs="+", default=list(TIMES), choices=list(TIMES))
    p.add_argument("--setting", default="typical", choices=list(SETTINGS))
    p.add_argument("--missing", type=float, default=0.0, help="chance that each heard aircraft is absent from the data")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())


if __name__ == "__main__":
    main()
