"""Check the cut detector on REAL hour-long street recordings from AeroSonicDB.

    python experiments/real_audio.py --audio DIR   # DIR holds 1_AUDIO.wav to 6_AUDIO.wav

The dataset (zenodo.org/records/8371595) is CC BY-NC: test with it, never ship it.
Recordings 1, 2, 3 and 5 were used for tuning, 4 and 6 only for reporting. Every excerpt gets a second version with
5 to 30 s removed, so both false alarms and misses are measured on the same real sound.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from flyover.audio import cuts as C
from flyover.audio.extract import load


def check(job):
    path, splices = job
    r = load(path)
    levels = C.band_levels(C.stream_samples(path, C.CUT_RATE))
    alone = C.merge(C.background_steps(levels) + C.hum_breaks(r.samples, r.rate))
    hits = 0
    for k in range(splices):
        rng = np.random.default_rng([int(path.name[0]), k])
        a, cut, gone = rng.uniform(0, 3400), rng.uniform(30, 60), rng.uniform(5, 30)

        def edit(x, rate, a=a, cut=cut, gone=gone):
            ends = [int(t * rate) for t in (a, a + cut, a + cut + gone, a + 150)]
            return np.concatenate([x[ends[0] : ends[1]], x[ends[2] : ends[3]]])

        found = C.background_steps(edit(levels, C.CUT_RATE / C.FRAME))
        found += C.hum_breaks(edit(r.samples, r.rate), r.rate)
        hits += any(abs(c.time_s - cut) < 1 for c in found)
    return path.name, len(alone), hits


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audio", type=Path, required=True)
    p.add_argument("--splices", type=int, default=30)
    a = p.parse_args()
    files = [a.audio / f"{i}_AUDIO.wav" for i in range(1, 7)]
    print("REAL recordings, one hour each. Cuts are artificial.\n")
    print("| Recording | Used for | False cuts in the unedited hour | Added cuts found |\n|---|---|---|---|")
    with ProcessPoolExecutor(3) as ex:
        for name, alone, hits in ex.map(check, [(f, a.splices) for f in files]):
            use = "tuning" if name[0] in "1235" else "held out"
            print(f"| {name[0]} | {use} | {alone} | {hits} of {a.splices} |", flush=True)
