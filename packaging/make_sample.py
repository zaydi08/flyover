"""Make the app's sample recordings. Everything in them is simulated.

    python packaging/make_sample.py

The aircraft are invented straight paths and the listener is a random point near Dayton,
Ohio. The spot is then found with a small self-contained search over every simulated
aircraft, without telling it the answer. It exists so the screens can show honest output
before the real engine is connected, and is not a measure of how well Flyover works.
"""

import gzip
import json
import sys
from pathlib import Path

import numpy as np
from numba import njit, prange

from flyover.physics import heard_curve

OUT = Path(__file__).resolve().parents[1] / "src/flyover/app/web/sample"
LAT0, LON0, RADIUS = 39.76, -84.19, 50_000.0
C, REACH, CELL = 340.0, 4000.0, 200.0
SD_T, SD_V, SD_LND = 2.5, 3.0, 0.14
# Heard but not in the flight data: one pass per five hours, any speed or distance.
MISS = 1 / 18000 / 30 / 1.5


def to_latlon(x, y):
    lat = LAT0 + y / 111_195
    return lat, LON0 + x / (111_195 * np.cos(np.radians(LAT0)))


def make_planes(rng, n, half_s):
    """Straight, level paths: point (x, y), velocity, height, and the time at that point."""
    r, a = RADIUS * np.sqrt(rng.random(n)), rng.uniform(0, 2 * np.pi, n)
    head, speed = rng.uniform(0, 2 * np.pi, n), rng.uniform(45, 75, n)
    return np.c_[
        r * np.cos(a), r * np.sin(a), speed * np.cos(head), speed * np.sin(head),
        rng.uniform(300, 1200, n), rng.uniform(-half_s, half_s, n),
    ]  # fmt: skip


def passes(planes, x, y):
    """Closest distance, arrival time and speed of every plane at one listener."""
    px, py, vx, vy, h, t = planes.T
    v = np.hypot(vx, vy)
    s = -((px - x) * vx + (py - y) * vy) / v**2
    d = np.sqrt((px - x + s * vx) ** 2 + (py - y + s * vy) ** 2 + h**2)
    return d, t + s + d / C, v


@njit(parallel=True)
def search(planes, events, half_s, gaussian, n):
    """Belief per cell: sum over which plane made each sound and over the clock."""
    k, m = len(events), int(2 * half_s) + 1
    prior = np.empty(m)
    for i in range(m):
        o = i - half_s
        prior[i] = np.exp(-2 * (o / half_s) ** 2) if gaussian else 1.0
    prior /= prior.sum()
    out = np.zeros((n, n))
    norm = 1 / ((2 * np.pi) ** 1.5 * SD_T * SD_V * SD_LND)
    for a in prange(n):
        like = np.full((k, m), MISS)
        spans = np.empty((4096, 2), np.int64)
        for b in range(n):
            x, y = (b - n // 2) * CELL, (a - n // 2) * CELL
            if x * x + y * y > RADIUS**2:
                continue
            used = 0
            for p in range(len(planes)):
                px, py, vx, vy, h, t0 = planes[p]
                v2 = vx * vx + vy * vy
                s = -((px - x) * vx + (py - y) * vy) / v2
                d = np.sqrt((px - x + s * vx) ** 2 + (py - y + s * vy) ** 2 + h * h)
                if d > REACH:
                    continue
                v, arrive = np.sqrt(v2), t0 + s + d / C
                hear = 1 / (1 + np.exp((d - 3000) / 500))
                for j in range(k):
                    z = ((v - events[j, 1]) / SD_V) ** 2 + (np.log(d / events[j, 2]) / SD_LND) ** 2
                    if z > 25:
                        continue
                    # offset = true start time of the recording this match would imply
                    mid = arrive - events[j, 0] + half_s
                    lo, hi = max(0, int(mid - 5 * SD_T)), min(m, int(mid + 5 * SD_T) + 1)
                    if hi <= lo or used == len(spans):
                        continue
                    spans[used, 0], spans[used, 1] = lo, hi
                    used += 1
                    for i in range(lo, hi):
                        like[j, i] += hear * norm * np.exp(-0.5 * (z + ((i - mid) / SD_T) ** 2))
            total = 1.0  # nothing in the data matches; only offsets a match touched can add
            for u in range(used):
                for i in range(spans[u, 0], spans[u, 1]):
                    q = 1.0
                    for j in range(k):
                        q *= like[j, i] / MISS
                        like[j, i] = MISS
                    total += prior[i] * (q - 1)
            out[a, b] = total * np.exp(-2 * (x * x + y * y) / RADIUS**2)
    return out


def curve(plane, x, y, f0):
    # Sample the path around its closest approach, which can be long after its starting point.
    along = -((plane[0] - x) * plane[2] + (plane[1] - y) * plane[3]) / (plane[2] ** 2 + plane[3] ** 2)
    te = plane[5] + along + np.arange(-300.0, 300.0, 0.5)
    pos = np.c_[
        plane[0] + (te - plane[5]) * plane[2] - x,
        plane[1] + (te - plane[5]) * plane[3] - y,
        np.full(len(te), plane[4]),
    ]
    ta, ratio, r = heard_curve(te, pos, C, np.zeros(3))
    return ta, f0 * ratio, r


def score(cells):
    """Best cell compared with 'no plane in the data matches anything'."""
    return float(np.log10(max(cells.max(), 1e-12)))


def make(name, title, seed, n_events, n_planes, half_s, duration, mode):
    rng = np.random.default_rng(seed)
    n = 2 * int(RADIUS / CELL) + 1
    planes = make_planes(rng, n_planes, half_s + duration)
    # Pick a listener and start time that hears the wanted number of planes.
    while True:
        r, a = 0.5 * RADIUS * np.sqrt(rng.random()), rng.uniform(0, 2 * np.pi)
        x, y = r * np.cos(a), r * np.sin(a)
        start = np.clip(rng.normal(0, half_s / 2), -half_s, half_s)
        d, arrive, v = passes(planes, x, y)
        heard = np.flatnonzero((d < 2500) & (arrive > start + 45) & (arrive < start + duration - 45))
        gaps = np.diff(np.sort(arrive[heard]))
        if len(heard) == n_events and (gaps > 100).all():
            break
    heard = heard[np.argsort(arrive[heard])]
    events = np.c_[
        arrive[heard] - start + rng.normal(0, SD_T, n_events),
        v[heard] + rng.normal(0, SD_V, n_events),
        d[heard] * np.exp(rng.normal(0, SD_LND, n_events)),
    ]

    belief = search(planes, events, half_s, True, n)
    ii = np.arange(n) - n // 2
    xx, yy = np.meshgrid(ii * CELL, ii * CELL)
    base = np.exp(-2 * (xx**2 + yy**2) / RADIUS**2) * (np.hypot(xx, yy) <= RADIUS)
    total = belief.sum()
    lift = belief - base  # what the aircraft add beyond "unexplained sounds"
    p = np.clip(lift, 0, None) / total
    spread = float(base.sum() / total)

    # The same search with every plane at a random other time and place in the area.
    nulls = []
    for _ in range(60):
        nulls.append(score(search(make_planes(rng, n_planes, half_s + duration), events, half_s, True, n)))
    real = score(belief)
    beaten = float(np.mean(np.array(nulls) < real))

    spots, left = [], p.copy()
    while len(spots) < 5:
        a, b = np.unravel_index(left.argmax(), left.shape)
        near = np.hypot(xx - xx[a, b], yy - yy[a, b]) <= 1000
        mass = float(left[near].sum())
        if mass < 0.005:
            break
        lat, lon = to_latlon(xx[a, b], yy[a, b])
        spots.append({"lat": round(lat, 5), "lon": round(lon, 5), "probability": round(mass, 4)})
        left[near] = 0

    spots.sort(key=lambda s: -s["probability"])
    a, b = np.unravel_index(p.argmax(), p.shape)
    bx, by = xx[a, b], yy[a, b]
    bd, barr, bv = passes(planes, bx, by)
    z = (((bv[:, None] - events[:, 1]) / SD_V) ** 2 + (np.log(bd[:, None] / events[:, 2]) / SD_LND) ** 2) + 1e9 * (
        bd[:, None] > REACH
    )
    offsets = barr[:, None] - events[:, 0]
    best = None
    for o in offsets[z < 25]:
        q = z + ((offsets - o) / SD_T) ** 2
        pick = q.argmin(0)
        cost = np.minimum(q[pick, range(n_events)], 30).sum()
        if best is None or cost < best[0]:
            best = (cost, pick, q[pick, range(n_events)] < 30, o)
    evidence, boxes, traces, paths = [], [], {}, []
    f0s = rng.uniform(72, 110, n_events)
    for j in range(n_events):
        ta, f, r = curve(planes[heard[j]], x, y, f0s[j])
        t_rec = ta - start
        ok = (t_rec > 0) & (t_rec < duration) & (r < 1.7 * d[heard[j]] + 600)
        grid = np.arange(np.ceil(t_rec[ok].min()), t_rec[ok].max(), 1.0)
        fund = np.interp(grid, t_rec, f)
        paths.append((grid, fund, np.interp(grid, t_rec, r) / d[heard[j]]))
        h = 2
        seen = h * fund + rng.normal(0, 0.35, len(grid))
        ident = "ABC"[j]
        traces[ident] = [[round(float(t), 1), round(float(q), 2)] for t, q in zip(grid, seen, strict=True)]
        boxes.append(
            {
                "id": f"s{j}", "flyover": ident,
                "t_start_s": round(float(grid[0]) - 2, 1), "t_end_s": round(float(grid[-1]) + 2, 1),
                "f_low_hz": round(float(seen.min()) - 9, 1), "f_high_hz": round(float(seen.max()) + 9, 1),
            }
        )  # fmt: skip
        row = {
            "flyover_id": ident, "matched": False,
            "measured": {
                "speed_ms": round(float(events[j, 1]), 1), "distance_m": round(float(events[j, 2])),
                "closest_time_s": round(float(events[j, 0]), 1),
            },
            "measured_curve": traces[ident],
        }  # fmt: skip
        if best is not None and best[2][j]:
            q = best[1][j]
            ta2, f2, _ = curve(planes[q], bx, by, 1.0)
            pred = np.interp(grid, ta2 - best[3], f2)
            scale = float((seen * pred).sum() / (pred**2).sum())
            pred = scale * pred
            row |= {
                "matched": True, "icao": None, "callsign": f"SIM {q + 1:02d}", "type": "Simulated propeller plane",
                "category": "propeller", "altitude_m": round(float(planes[q, 4])),
                "predicted": {
                    "speed_ms": round(float(bv[q]), 1), "distance_m": round(float(bd[q])),
                    "closest_time_s": round(float(barr[q] - best[3]), 1),
                },
                "fit_error_hz": round(float(np.sqrt(np.mean((seen - pred) ** 2))), 2),
                "predicted_curve": [
                    [round(float(t), 1), round(float(v_), 2)] for t, v_ in zip(grid, pred, strict=True)
                ],
            }  # fmt: skip
        evidence.append(row)

    # Leave out the faintest cells, which together hold 3% of the belief, to keep the file small.
    order = np.sort(p.ravel())[::-1]
    floor = order[np.searchsorted(np.cumsum(order), 0.97 * order.sum())]
    keep = np.argwhere(p >= floor)
    spread += float(p[p < floor].sum())
    cells = [
        [
            round(float(to_latlon(0, yy[i, j])[0]), 5),
            round(float(to_latlon(xx[i, j], 0)[1]), 5),
            float(f"{p[i, j]:.4g}"),
        ]
        for i, j in keep
    ]
    located = beaten >= 0.95 and spread < 0.5
    lat, lon = to_latlon(x, y)
    result = {
        "simulated": True,
        "verdict": "located" if located else "not_enough_evidence",
        "reason": None if located else (
            f"Searches of made-up skies scored as well or better {round((1 - beaten) * 60)} times out of 60, "
            "so this match could easily be chance."
        ),
        "cell_m": CELL, "cells": cells, "spread": round(spread, 5), "spots": spots, "evidence": evidence,
        "chance": {"score": round(real, 3), "wrong_date_scores": [round(s, 3) for s in nulls]},
        "edge_warnings": [], "true_spot": {"lat": round(lat, 5), "lon": round(lon, 5)},
    }  # fmt: skip
    image, spec = draw(rng, paths, duration)
    (OUT / f"{name}.gram.gz").write_bytes(gzip.compress(image.tobytes(), 9, mtime=0))
    minutes = round(half_s / 60)
    (OUT / f"{name}.json").write_text(
        json.dumps(
            {
                "title": title,
                "duration_s": duration,
                "spectrogram": spec,
                "boxes": boxes,
                "traces": traces,
                "n_aircraft": n_planes,
                "time": {"mode": mode, "date": "2026-06-14", "time": "15:00", "half_width_min": minutes},
                "place": {
                    "mode": "near",
                    "label": "Dayton, OH",
                    "lat": LAT0,
                    "lon": LON0,
                    "radius_km": RADIUS / 1000,
                },
                "result": result,
            },
            separators=(",", ":"),
        )  # fmt: skip
    )
    miss_km = np.hypot(bx - x, by - y) / 1000
    print(f"{name}: {result['verdict']}, first spot {miss_km:.2f} km from truth,"
          f" top spots {[s['probability'] for s in spots]},"
          f" spread {spread:.3f}, beat {beaten:.0%} of made-up skies, {len(cells)} cells")  # fmt: skip


def draw(rng, paths, duration, rows=400, fmax=800.0):
    """A noise-normalized spectrogram: hum, wind, a few voices and the planes."""
    dt = 0.5
    cols = int(duration / dt)
    t = (np.arange(cols) + 0.5) * dt
    df = fmax / rows
    f = (np.arange(rows) + 0.5) * df
    power = np.ones((rows, cols))
    for hum, level in ((120, 5), (240, 3), (360, 1.2)):
        power += level * np.exp(-0.5 * ((f - hum) / 1.6) ** 2)[:, None]
    for _ in range(int(duration / 45)):
        at, long, pitch = rng.uniform(0, duration), rng.uniform(1, 4), rng.uniform(110, 230)
        env = np.exp(-0.5 * ((t - at) / long) ** 2)
        for h in range(1, 7):
            wobble = h * pitch * (1 + 0.05 * np.sin(1.3 * t + h))
            power += 7 / h * env * np.exp(-0.5 * ((f[:, None] - wobble) / 5) ** 2)
    for grid, fund, rel in paths:
        on = (t >= grid[0]) & (t <= grid[-1])
        ff, rr = np.interp(t, grid, fund), np.interp(t, grid, rel)
        for h, level in ((1, 5), (2, 9), (3, 6), (4, 4), (5, 2.5), (6, 1.5)):
            line = np.exp(-0.5 * ((f[:, None] - h * ff) / 1.9) ** 2)
            power += on * level / rr**2.5 * line
    power *= rng.gamma(4, 1 / 4, power.shape)
    db = 10 * np.log10(power)
    image = np.clip((db + 6) / 18 * 255, 0, 255).astype(np.uint8) & 0xF0
    spec = {
        "rows": rows,
        "cols": cols,
        "t0_s": 0,
        "dt_s": dt,
        "f0_hz": 0,
        "df_hz": df,
        "duration_s": duration,
        "cuts": [],
    }
    return image, spec


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = {
        "three-flyovers": ("Three flyovers, time known to 2 hours", 4, 3, 120, 7200, 900, "rough"),
        "two-flyovers": ("Two flyovers, time known to 2 hours", 5, 2, 240, 7200, 600, "rough"),
        "two-flyovers-30-min": ("Two flyovers, time known to 30 minutes", 6, 2, 60, 1800, 600, "rough"),
    }
    for job in sys.argv[1:] or jobs:
        make(job, *jobs[job])
