"""Turn raw M0 trials into docs/m0.md and src/flyover/m0_verdicts.json.

python experiments/m0_table.py results/m0/typical*.jsonl
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

TIMES = ["1 min", "30 min", "2 h", "6 h"]
PLACES = ["50 km", "state", "contiguous US"]
ROOT = Path(__file__).resolve().parents[1]


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    m, h = (p + z * z / 2 / n) / d, z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d
    return m - h, m + h


def verdict(first, area):
    """Thresholds fixed in docs/decisions.md before the run."""
    if first >= 0.8 and area <= 10:
        return "works"
    return "shaky" if first >= 0.4 else "fails"


def size(a):
    if a < 0.1:
        return "under 0.1"
    return f"{a:.1f}" if a < 10 else f"{a:,.0f}" if a < 1000 else f"{round(a, -3 if a >= 1e5 else -2):,.0f}"


def summarise(rows):
    first = sum(r["rank"] is not None and r["rank"] < 1.5 for r in rows)
    n = len(rows)
    area = float(np.median([r["area90"] for r in rows]))
    lo, hi = wilson(first, n)
    return dict(
        n=n, first=first / n, first_low=lo, first_high=hi, median_area90_km2=area,
        in90=float(np.mean([r["in90"] for r in rows])), right_plane=float(np.mean([r["right_plane"] for r in rows])),
        verdict=verdict(first / n, area),
    )  # fmt: skip


def load(paths):
    g = defaultdict(list)
    for p in paths:
        for line in open(p):
            r = json.loads(line)
            g[r["flyovers"], r["time"], r["place"]].append(r)
    return {k: summarise(v) for k, v in g.items()}


def table(res):
    out = ["| Flyovers | Time | Place | True spot first (95% range) | Right plane first | 90% region, km² (median) "
           "| Truth inside 90% region | Trials | Verdict |", "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for k in (1, 2, 3):
        for t in TIMES:
            for p in PLACES:
                if (s := res.get((k, t, p))) is None:
                    continue
                out.append(
                    f"| {k} | ± {t} | {p} | {s['first']:.0%} ({s['first_low']:.0%} to {s['first_high']:.0%}) "
                    f"| {s['right_plane']:.0%} | {size(s['median_area90_km2'])} | {s['in90']:.0%} | {s['n']} "
                    f"| {s['verdict']} |"
                )
    return "\n".join(out)


def grid(res):
    out = []
    for k in (1, 2, 3):
        out += [f"| {k} flyover{'s' * (k > 1)} | " + " | ".join(PLACES) + " |", "|---|---|---|---|"]
        for t in TIMES:
            cells = [res.get((k, t, p)) for p in PLACES]
            out.append(
                f"| ± {t} | " + " | ".join(f"{c['verdict']}, {c['first']:.0%}" if c else "" for c in cells) + " |"
            )
        out.append("")
    return "\n".join(out)


def main():
    paths = sys.argv[1:] or sorted((ROOT / "results/m0").glob("typical*.jsonl"))
    res = load(paths)
    print(grid(res))
    print(table(res))
    (ROOT / "results/m0/table.md").write_text(
        "Simulated listeners, real flight tracks. Made by `experiments/m0_table.py`.\n\n" + table(res) + "\n"
    )
    (ROOT / "src/flyover/m0_verdicts.json").write_text(
        json.dumps(
            dict(
                simulated=True, cells=[dict(flyovers=k, time=t, place=p, **s) for (k, t, p), s in sorted(res.items())]
            ),
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
