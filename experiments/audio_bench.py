"""Measure the audio tools on SIMULATED sound with known answers.

    python experiments/audio_bench.py            # report seeds
    python experiments/audio_bench.py --tuning   # the seeds used to set constants

Prints Markdown tables. The numbers say how the maths behaves on clean Doppler
tones in wind-like noise. They are not a promise about real recordings.
"""

import argparse
import os
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from flyover.audio import Box, trace_box
from flyover.audio import cuts as C
from flyover.audio.synth import Pass, add_pass, coloured_noise, noise_density
from flyover.physics import fit_flyby

RATE = 4000
SNRS = (0, 3, 6, 9, 12, 15, 20)
MIN = 60


def random_pass(rng):
    return Pass(rng.uniform(70, 250), rng.uniform(45, 90), np.exp(rng.uniform(np.log(300), np.log(2500))), 60.0)


def one_trace(job):
    seed, snr = job
    rng = np.random.default_rng([seed, 1])
    p = random_pass(rng)
    noise = coloured_noise(RATE * 120, RATE, rng, rng.uniform(0.5, 2))
    x = noise if snr is None else add_pass(noise, RATE, p, snr, phase=rng.uniform(0, 6))
    mid = p.tca + p.d / p.c
    half = float(np.clip(4 * p.d / p.v, 15, 40)) * rng.uniform(0.8, 1.2)
    a, b = max(mid - half, 0), min(mid + half, 120)
    hi, lo = p.frequency(np.array([a, b]))
    c = trace_box(x, RATE, Box(a, b, lo - rng.uniform(2, 8), hi + rng.uniform(2, 8)))
    if not c.ok:
        return snr, None
    err = c.freqs - p.frequency(c.times)
    fit = fit_flyby(c.times, c.freqs)
    good = None if fit is None else (abs(fit.v / p.v - 1), abs(fit.d / p.d - 1), abs(fit.tca - mid))
    return snr, (err, c.sigmas, good, c.window_s)


def trace_table(pool, base, n):
    jobs = [(base + i, s) for s in (None, *SNRS) for i in range(n)]
    got = {}
    for snr, r in pool.map(one_trace, jobs, chunksize=4):
        got.setdefault(snr, []).append(r)
    false = sum(r is not None for r in got.pop(None))
    print(f"\n### Box tracing (simulated, {n} passes per row)\n")
    print(
        "| Tone above noise in 1 Hz | Traced | Median pitch error | Within 1 sigma | Within 2 sigma | Beyond 5 sigma"
        " | Median speed error | Median distance error | Median closest-time error |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    for snr, rows in got.items():
        ok = [r for r in rows if r]
        if not ok:
            print(f"| {snr} dB | 0% | | | | | | | |")
            continue
        e, s = np.concatenate([r[0] for r in ok]), np.concatenate([r[1] for r in ok])
        q = np.abs(e) / s
        fits = np.array([r[2] for r in ok if r[2]]).reshape(-1, 3)
        v, d, t = np.median(fits, axis=0) if len(fits) else [np.nan] * 3
        print(
            f"| {snr} dB | {len(ok) / n:.0%} | {np.median(np.abs(e)):.2f} Hz | {np.mean(q < 1):.0%} | "
            f"{np.mean(q < 2):.0%} | {np.mean(q > 5):.1%} | {v:.1%} | {d:.1%} | {t:.2f} s |"
        )
    print(f"\nBoxes drawn on noise alone: {false} of {n} gave a curve.")


def background(rng, seconds, rate):
    """Noise with slow gusts and speech-like bursts."""
    n = int(seconds * rate)
    x = coloured_noise(n, rate, rng, rng.uniform(0.8, 1.6))
    knots = np.arange(0, seconds + 4, 4.0)
    x = x * 10 ** (np.interp(np.arange(n) / rate, knots, rng.normal(0, 2, len(knots))) / 20)
    voice = coloured_noise(n, rate, rng, 0.5)
    env = np.zeros(n)
    t = rng.exponential(3)
    while t < seconds:  # words of 0.1-0.4 s in bursts
        for _ in range(rng.integers(2, 10)):
            a, k = int(t * rate), int(rng.uniform(0.1, 0.4) * rate)
            env[a : a + k] = rng.uniform(1, 4)
            t += k / rate + rng.uniform(0.05, 0.25)
        t += rng.exponential(8)
    return (x + voice * env).astype(np.float32)


def through_aac(x, rate):
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "a.m4a")
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "f32le",
                "-ar",
                str(rate),
                "-ac",
                "1",
                "-i",
                "pipe:0",
                "-c:a",
                "aac",
                "-b:a",
                "96k",
                out,
            ],
            input=(x * 0.05).astype("<f4").tobytes(),
            check=True,
        )
        from flyover.audio.extract import load, stream_samples

        return list(stream_samples(out, C.CUT_RATE)), load(out).samples


def one_cut(job):
    seed, step_db, hum = job
    rng = np.random.default_rng([seed, 2])
    rate = C.CUT_RATE
    x = background(rng, 120, rate)
    cut = None
    if step_db is not None:  # remove 5-30 s from the middle, then change the level
        cut = rng.uniform(30, 60)
    t = np.arange(len(x)) / rate
    if hum:
        amp = np.sqrt(2 * noise_density(x, rate, 60) * 10 ** (12 / 10))
        x = x + amp * np.sin(2 * np.pi * 60 * t + 0.1 * np.sin(2 * np.pi * t / 40))
    if cut:
        a, b = int(cut * rate), int((cut + rng.uniform(5, 30)) * rate)
        x = np.concatenate([x[:a], x[b:] * 10 ** (step_db / 20)])
    blocks, low = through_aac(x.astype(np.float32), rate)
    found = [c.time_s for c in C.merge(C.background_steps(C.band_levels(blocks)) + C.hum_breaks(low, RATE))]
    hit = cut is not None and any(abs(f - cut) < 1 for f in found)
    return step_db, hum, hit, len(found) - hit, len(x) / rate


def cut_table(pool, base, n):
    jobs = [(base + i, s, h) for h in (False, True) for s in (None, 0, 3, 6, 10) for i in range(n)]
    got = {}
    for s, h, hit, extra, sec in pool.map(one_cut, jobs, chunksize=2):
        got.setdefault((s, h), []).append((hit, extra, sec))
    print(f"\n### Cut detection (simulated backgrounds through AAC, {n} recordings per cell)\n")
    print("| Level change at the cut | Found, no mains hum | Found, with mains hum |\n|---|---|---|")
    for s in (0, 3, 6, 10):
        print(f"| {s} dB | " + " | ".join(f"{np.mean([r[0] for r in got[s, h]]):.0%}" for h in (False, True)) + " |")
    clean = got[None, False] + got[None, True]
    hours = sum(r[2] for r in clean) / 3600
    print(f"\nUnedited recordings: {sum(r[1] for r in clean)} false cuts in {hours:.1f} hours.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tuning", action="store_true")
    ap.add_argument("-n", type=int, default=100)
    ap.add_argument("--only", choices=("trace", "cuts"))
    a = ap.parse_args()
    seed0 = 1_000_000 if a.tuning else 0
    print(f"SIMULATED results, {'tuning' if a.tuning else 'report'} seeds.")
    with ProcessPoolExecutor() as ex:
        if a.only != "cuts":
            trace_table(ex, seed0, a.n)
        if a.only != "trace":
            cut_table(ex, seed0, max(a.n // 2, 1))
