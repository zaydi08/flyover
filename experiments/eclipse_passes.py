"""Planes heard in public one-hour recordings, written out for the search to be tested on.

    python experiments/eclipse_passes.py SOUND_DIR OUT_DIR

SOUND_DIR holds {record}_{UTC start}.npy, one hour each at 12 kHz, cut from the Eclipse Soundscapes
recordings on Zenodo (April 2024, CC BY 4.0). Real sound. No position is read or written here.
"""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import numpy as np

from flyover.audio import AudioError, AudioSession, Box
from flyover.audio import ripple as rp
from flyover.audio.extract import Recording


def listen(path):
    record, day, clock = path.stem.split("_")
    s = AudioSession.__new__(AudioSession)
    s.recording = Recording(np.load(path).astype(np.float32), 12000, None)
    s._cuts = None
    passes = []
    for f in s.find_flyovers():
        b = f["box"]
        box = Box(b["t_start_s"], b["t_end_s"], b["f_low_hz"], b["f_high_hz"])
        if f["kind"] == "jet":
            p = rp.measure(s.recording.samples, 12000, f["time_s"] - 5, f["time_s"] + 5)
            if p is None:
                continue
            row = {"tca": p.time_s, "tca_sd": rp.TIME_SD, "ln_tau": np.log(p.tau), "ln_tau_sd": rp.LN_TAU_SD}
            row |= {
                "score": p.score,
                "confidence": 0.8 if p.confidence == "likely" else 0.5,
                "t": [],
                "y": [],
                "sd": [],
            }
        else:
            curve = s.curve(box)
            try:
                e = s.event(box)
            except AudioError:
                continue
            to_tau = np.array([0, -1 / e.v, 1])
            row = {"tca": e.tca, "tca_sd": np.sqrt(e.cov[0, 0]), "ln_tau": np.log(e.d / e.v)}
            row |= {"ln_tau_sd": np.sqrt(to_tau @ e.cov @ to_tau), "v": e.v, "d": e.d}
            row |= {"confidence": 0.9 if f["confidence"] == "likely" else 0.5}
            row |= {"t": curve.times.tolist(), "y": np.log(curve.freqs).tolist()}
            row |= {"sd": (curve.sigmas / curve.freqs).tolist()}
        passes.append({"kind": f["kind"], **{k: float(v) if np.isscalar(v) else v for k, v in row.items()}})
    start = f"{day[:4]}-{day[4:6]}-{day[6:]}T{clock[:2]}:{clock[2:4]}:{clock[4:]}+00:00"
    seconds = s.duration_s
    return path.stem, {
        "record": record,
        "start_utc": start,
        "length_s": seconds,
        "passes": passes,
        "audible": s.audible(),
    }


if __name__ == "__main__":
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        for name, found in pool.map(listen, sorted(Path(sys.argv[1]).glob("*.npy"))):
            (out / f"{name}.json").write_text(json.dumps(found))
            kinds = [p["kind"] for p in found["passes"]]
            print(name, "jets", kinds.count("jet"), "propeller", kinds.count("propeller"), flush=True)
