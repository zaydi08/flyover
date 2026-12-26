"""Trace REAL propeller planes from AeroSonicDB, using the hand-drawn boxes in real_boxes.csv.

    python experiments/real_traces.py --data DIR   # DIR holds sample_meta.csv and audio.zip

Clips are 24 drawn at random (seed 2026) from the 151 propeller clips. Boxes were drawn from the
spectrogram alone, before looking at aircraft type or altitude. Clip 7 shows no clear flyover, so
it has no box. There is no true speed or distance here. The checks are whether two harmonics of the
same plane agree, and whether the distance fits the reported altitude. CC BY-NC data: never ship it.
"""

import argparse
import csv
import tempfile
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from flyover.audio import AudioError, AudioSession, Box
from flyover.physics import fit_flyby

HERE = Path(__file__).parent
SITE_ELEVATION = {"0": 98.0, "2": 3.0}  # m, Copernicus GLO-90


def trace(job):
    wav, boxes = job
    s, out = AudioSession(wav), []
    for b in boxes:
        c = s.curve(b)
        if not c.ok:
            out.append((c.error, None, None))
            continue
        # Point-to-point scatter, scaled to one point a second and a 100 Hz tone.
        jitter = float(np.std(np.diff(c.freqs, 2)) / np.sqrt(6))
        jitter *= np.sqrt(np.median(np.diff(c.times))) * 100 / np.median(c.freqs)
        try:
            s.event(b)
            out.append(("measured", fit_flyby(c.times, c.freqs), jitter))
        except AudioError:
            out.append(("traced, distance unclear", None, jitter))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    a = p.parse_args()
    rows = list(csv.DictReader(open(HERE / "real_boxes.csv")))
    meta = {r["filename"]: r for r in csv.DictReader(open(a.data / "sample_meta.csv"))}
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(a.data / "audio.zip") as z:
        where = {Path(n).name: n for n in z.namelist()}
        jobs = []
        for r in rows:
            wav = Path(tmp) / r["filename"]
            wav.write_bytes(z.read(where[r["filename"]]))
            boxes = [Box(*(float(r[k]) for k in ("t0", "t1", "a_low", "a_high")))]
            if r["b_t0"]:
                boxes.append(Box(*(float(r[k]) for k in ("b_t0", "b_t1", "b_low", "b_high"))))
            jobs.append((str(wav), boxes))
        with ProcessPoolExecutor(4) as ex:
            got = list(ex.map(trace, jobs))
    print("REAL recordings (AeroSonicDB), hand-drawn boxes.\n")
    print("| Clip | Aircraft | Speed, tone A / B | Distance, tone A / B | Height above site |\n|---|---|---|---|---|")
    dv, dd, dt, ratio, jit, boxes = [], [], [], [], [], []
    for r, res in zip(rows, got, strict=True):
        m = meta[r["filename"]]
        height = float(m["altitude"]) * 0.3048 - SITE_ELEVATION[m["location"]]
        fits = [f for _, f, _ in res]
        boxes += [s for s, _, _ in res]
        jit += [j for _, _, j in res if j is not None]
        if len(fits) == 2 and all(fits):
            x, y = fits
            dv.append(abs(x.v - y.v) / ((x.v + y.v) / 2))
            dd.append(abs(x.d - y.d) / ((x.d + y.d) / 2))
            dt.append(abs(x.tca - y.tca))
        if height > 300:
            ratio += [f.d / height for f in fits if f]

        def show(key, fits=fits):
            return " / ".join("-" if f is None else f"{getattr(f, key):.0f}" for f in fits)

        print(f"| {r['clip']} | {m['typedesig']} | {show('v')} m/s | {show('d')} m | {height:.0f} m |")
    traced = sum(not s.startswith(("No ", "The ", "This ")) for s in boxes)
    print(f"\nBoxes: {len(boxes)}. Traced: {traced}. Speed and distance measured: {boxes.count('measured')}.")
    print("Not traced:", [s for s in boxes if s.startswith(("No ", "The ", "This "))])
    print(f"Pairs of tones from one plane: {len(dv)}. Median disagreement: speed {np.median(dv):.1%}, "
          f"distance {np.median(dd):.1%}, closest time {np.median(dt):.2f} s. "
          f"Worst: speed {max(dv):.0%}, distance {max(dd):.0%}, time {max(dt):.1f} s.")  # fmt: skip
    q = np.percentile(ratio, [10, 50, 90])
    print(f"Distance divided by reported height: median {q[1]:.2f}, 10th to 90th percentile {q[0]:.2f} to {q[2]:.2f}, "
          f"below 1 (impossible if both were exact) in {np.mean(np.array(ratio) < 1):.0%}.")  # fmt: skip
    print(
        f"Pitch jitter, 100 Hz tone, 1 s points: median {np.median(jit):.2f} Hz, "
        f"90th percentile {np.percentile(jit, 90):.2f} Hz."
    )


if __name__ == "__main__":
    main()
