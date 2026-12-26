"""How loud can a room be before a plane is lost? PART SIMULATED.

    python experiments/indoor_bench.py --data DIR   # the folder detect_bench.py uses

Real propeller clips recorded outdoors are placed in 120 s of simulated room noise with 50 Hz mains
harmonics and a fan tone. "Extra noise" is how much the room raises the background around the plane.
The clips are the ones the detector was tuned on, so real results may be worse.
"""

import argparse
import csv
import os
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import numpy as np

from flyover.audio import extract
from flyover.audio.detect import find_flyovers
from flyover.audio.spectrogram import steady_lines

RATE = 4000
LENGTH = 120 * RATE
BAND = slice(40, 800)  # Hz, where the levels are matched
TONES = ((50, 0.6), (100, 1.0), (150, 0.4), (200, 0.6), (300, 0.4), (148.3, 0.7), (296.6, 0.4))


def background(x):
    """Typical power in each 1 Hz band."""
    frames = np.lib.stride_tricks.sliding_window_view(x, RATE)[:: RATE // 2]
    return np.median(np.abs(np.fft.rfft(frames * np.hanning(RATE), axis=1)) ** 2, axis=0)


def room(clip, extra_db, rng):
    """The clip in the middle of a noisier room."""
    power = background(clip)
    shape = np.convolve(np.pad(np.sqrt(power), 12, "edge"), np.ones(25) / 25, "valid")
    freqs = np.fft.rfftfreq(LENGTH, 1 / RATE)
    y = np.fft.irfft(np.fft.rfft(rng.normal(size=LENGTH)) * np.interp(freqs, np.arange(len(shape)), shape), LENGTH)
    level = np.median(power[BAND])
    y *= np.sqrt(level / np.median(background(y)[BAND])) * 10 ** (extra_db / 20)
    at = (LENGTH - len(clip)) // 2
    y[at : at + len(clip)] += clip
    t = np.arange(LENGTH) / RATE
    turns = np.cumsum(1 + 2e-4 * np.sin(2 * np.pi * t / 37)) / RATE  # mains drifts a little
    tone = np.sqrt(level) * 10 ** (extra_db / 20) / 100
    for f, a in TONES:
        y += tone * a * np.sin(2 * np.pi * f * turns + rng.uniform(0, 6))
    return y.astype(np.float32), at / RATE


def trial(job):
    path, extra_db = job
    clip = extract.load(path).samples.astype(float)
    y, start = room(clip, extra_db, np.random.default_rng(zlib.crc32(path.name.encode())))
    found = [p.time_s for p in find_flyovers(y, RATE, steady_lines(y, RATE))]
    right = [t for t in found if start - 5 <= t <= start + len(clip) / RATE + 5]
    return bool(right), len(found) - len(right)


def main():
    import tempfile

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    a = ap.parse_args()
    names = [r["filename"] for r in csv.DictReader(open(Path(__file__).parent / "detect_tuning_clips.csv"))]
    levels = (0, 6, 12, 18, 24)
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(a.data / "audio.zip") as z:
        where = {Path(n).name: n for n in z.namelist()}
        for n in names:
            (Path(tmp) / n).write_bytes(z.read(where[n]))
        with ProcessPoolExecutor(4) as ex:
            results = list(ex.map(trial, [(Path(tmp) / n, db) for db in levels for n in names]))
    print("PART SIMULATED: real planes in simulated rooms.\n")
    print("| Extra noise | Planes found | Wrong finds |\n|---|---|---|")
    for i, db in enumerate(levels):
        part = results[i * len(names) : (i + 1) * len(names)]
        print(f"| {db} dB | {sum(r for r, _ in part)} of {len(names)} | {sum(w for _, w in part)} |")


if __name__ == "__main__":
    main()
