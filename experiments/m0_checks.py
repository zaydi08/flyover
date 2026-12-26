"""Stress checks beside M0: noisier recordings, and planes that are absent from the flight data."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "results/m0/checks"


def main():
    out = [
        "Simulated listeners, real flight tracks, time ± 30 min, 25 recordings per flyover count.",
        "Made by `experiments/m0_checks.py`.",
        "",
        "| Check | Flyovers | Planes absent | Place | True spot first | Truth in 90% region | Confidence | Trials |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for f in ("poor-audio", "missing-planes"):
        g = defaultdict(list)
        for line in (ROOT / f"{f}.jsonl").open():
            r = json.loads(line)
            g[r["flyovers"], r["hidden"], r["place"]].append(
                (r["rank"] is not None and r["rank"] < 1.5, r["in90"], r["top"])
            )
        for (k, h, p), v in sorted(g.items()):
            a, b, c = np.mean(np.array(v, float), axis=0)
            out.append(f"| {f.replace('-', ' ')} | {k} | {h} | {p} | {a:.0%} | {b:.0%} | {c:.0%} | {len(v)} |")
    text = "\n".join(out) + "\n"
    (ROOT / "table.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
