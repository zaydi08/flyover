"""How well does automatic plane detection work on REAL recordings it was not set up on?

    python experiments/detect_bench.py --data DIR   # audio.zip, env/env_audio/*.wav and the CSV files

Data: AeroSonicDB (zenodo.org/records/8371595, CC BY-NC: test with it, never ship it).
Limits were set on Adelaide street recordings 1-3 and 5, 40 propeller clips from the dataset's training
half, the first Barcelona file and the TUT 2017 development set. This reports recordings outside those.

Optional extra streets, which have no aircraft labels, so every find has to be looked at:
    --streets FILE_OR_DIR ...   e.g. BCN File-2.wav (zenodo.org/records/3956503),
                                TUT 2017 and 2016 evaluation audio (records/1040179, records/996424)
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


def find_timed(path):
    s = AudioSession(path)
    return len(s.recording.samples) / s.recording.rate, [(p["time_s"], p["confidence"]) for p in s.find_flyovers()]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--streets", type=Path, nargs="*", default=[])
    a = ap.parse_args()
    seen = {r["filename"] for r in csv.DictReader(open(Path(__file__).parent / "real_boxes.csv"))}
    rows = [r for r in csv.DictReader(open(a.data / "sample_meta.csv")) if r["class"] == "1"]
    kinds = {"Turboprop": "Turboprop", "Piston": "Piston propeller", "Turbofan": "Jet"}
    tuned = {r["filename"] for r in csv.DictReader(open(Path(__file__).parent / "detect_tuning_clips.csv"))}
    tuned |= {r["filename"] for r in csv.DictReader(open(Path(__file__).parent / "detect_viewed_clips.csv"))}
    # Clips from the training half that were never used, then the test half, which an earlier version was also run on.
    new = [r for r in rows if r["train-test"] == "train" and r["engtype"] != "Turbofan"]
    rows = [r for r in new if r["filename"] not in seen | tuned] + [
        r for r in rows if r["train-test"] == "test" and r["filename"] not in seen
    ]
    labels = np.array(list(csv.reader(open(a.data / "environment_class_mappings.csv")))[1:])
    print("REAL recordings, none used for tuning.\n")
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(a.data / "audio.zip") as z:
        where = {Path(n).name: n for n in z.namelist()}
        for r in rows:
            (Path(tmp) / r["filename"]).write_bytes(z.read(where[r["filename"]]))
        with ProcessPoolExecutor(4) as ex:
            streets = ex.map(find, [a.data / f"env/env_audio/{i}_AUDIO.wav" for i in (4, 6)])
            clips = list(ex.map(find, [Path(tmp) / r["filename"] for r in rows]))
            streets = list(streets)
            extra = [f for p in a.streets for f in ([p] if p.is_file() else sorted(p.rglob("*.wav")))]
            quiet = list(zip(extra, ex.map(find_timed, extra), strict=True))
    print("| Clips with one aircraft | Clips | Found, likely | Found, likely or possible |\n|---|---|---|---|")
    for half, note in (("train", "never run before"), ("test", "second run")):
        for key, name in kinds.items():
            got = [c for r, c in zip(rows, clips, strict=True) if (r["engtype"], r["train-test"]) == (key, half)]
            if got:
                likely = sum(any(q == "likely" for _, q in c) for c in got)
                share = f"{likely} ({likely / len(got):.0%})"
                print(f"| {name}, {note} | {len(got)} | {share} | {sum(map(bool, got))} |")
    print("\n| Street recording, 1 hour | Labelled aircraft | Of those, found | Right | Wrong | Unclear |")
    print("|---|---|---|---|---|---|")
    for confidence in (("likely",), ("likely", "possible")):
        total = np.zeros(5, int)
        for i, got in zip((4, 6), streets, strict=True):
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
    if quiet:
        print(f"\nStreets without aircraft labels: {sum(d for _, (d, _) in quiet) / 3600:.1f} hours")
        for f, (_, got) in quiet:
            for t, q in got:
                print(f"- {f.name} at {t:.0f} s, {q}")


if __name__ == "__main__":
    main()
