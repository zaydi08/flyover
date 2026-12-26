"""How well does automatic plane detection work on REAL recordings it was not set up on?

    python experiments/detect_bench.py --data DIR   # audio.zip, env/env_audio/*.wav and the CSV files

Data: AeroSonicDB (zenodo.org/records/8371595, CC BY-NC: test with it, never ship it).
Limits were set on street recordings 1-3 and on clips from the dataset's training half. This reports
street recordings 4-6 and clips from its test half, minus any that were looked at by eye before.
"""

import argparse
import csv
import os
import tempfile
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import numpy as np

from flyover.audio import AudioSession


def find(path):
    return [(p["time_s"], p["confidence"]) for p in AudioSession(path).find_flyovers()]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    a = ap.parse_args()
    seen = {r["filename"] for r in csv.DictReader(open(Path(__file__).parent / "real_boxes.csv"))}
    rows = [r for r in csv.DictReader(open(a.data / "sample_meta.csv")) if r["class"] == "1"]
    rows = [r for r in rows if r["train-test"] == "test" and r["filename"] not in seen]
    kinds = {"Turboprop": "Turboprop", "Piston": "Piston propeller", "Turbofan": "Jet"}
    labels = np.array(list(csv.reader(open(a.data / "environment_class_mappings.csv")))[1:])
    print("REAL recordings, none used for tuning.\n")
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(a.data / "audio.zip") as z:
        where = {Path(n).name: n for n in z.namelist()}
        for r in rows:
            (Path(tmp) / r["filename"]).write_bytes(z.read(where[r["filename"]]))
        with ProcessPoolExecutor(4) as ex:
            streets = ex.map(find, [a.data / f"env/env_audio/{i}_AUDIO.wav" for i in (4, 5, 6)])
            clips = list(ex.map(find, [Path(tmp) / r["filename"] for r in rows]))
            streets = list(streets)
    print("| Clips with one aircraft | Clips | Found, likely | Found, likely or possible |\n|---|---|---|---|")
    for key, name in kinds.items():
        got = [c for r, c in zip(rows, clips, strict=True) if r["engtype"] == key]
        likely = sum(any(q == "likely" for _, q in c) for c in got)
        print(f"| {name} | {len(got)} | {likely} ({likely / len(got):.0%}) | {sum(map(bool, got))} |")
    print("\n| Street recording, 1 hour | Labelled aircraft | Of those, found | Right | Wrong | Unclear |")
    print("|---|---|---|---|---|---|")
    for confidence in (("likely",), ("likely", "possible")):
        total = np.zeros(5, int)
        for i, got in zip((4, 5, 6), streets, strict=True):
            col = labels[:, i - 1]
            times = [t for t, q in got if q in confidence]
            at = [col[min(int(t // 5), len(col) - 1)] for t in times]
            edge = np.flatnonzero(np.diff(np.r_[0, col == "1", 0]))
            events = list(zip(edge[::2] * 5, edge[1::2] * 5, strict=True))
            hit = sum(any(s - 10 <= t <= e + 10 for t in times) for s, e in events)
            row = np.array([len(events), hit, at.count("1"), at.count("0"), at.count("ignore")])
            total += row
            print(f"| {i}, {' or '.join(confidence)} | " + " | ".join(map(str, row)) + " |")
        print(f"| All, {' or '.join(confidence)} | " + " | ".join(map(str, total)) + " |")


if __name__ == "__main__":
    main()
