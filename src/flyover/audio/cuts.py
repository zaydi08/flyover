"""Find places where a recording was edited.

A cut breaks the timing between flyovers, which the locator relies on. No
method finds every cut: joining two similar quiet backgrounds can leave no
trace. So an empty list means "none found", never "unedited".
"""

from __future__ import annotations

import itertools
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from .extract import _PROTOCOLS, CUT_RATE, Gap, _tool, _url, find_gaps, stream_samples
from .spectrogram import CORES

FRAME = 320  # samples at CUT_RATE, 20 ms
BANDS = 24
SIDE_S = 4.0
NEAR_S = 0.8
MIN_STEP_DB = 8.0
HUM_SIDE = 80  # tenths of a second
HUM_NEAR = 15  # tenths of a second
MIN_SKIP_RAD = 0.6
WANDER, MAINS = 0.1, 0.07  # Hz from 50 or 60: how far to look, and the most that is still mains and not some machine
MIN_SKIP_GAIN = 25.0
MERGE_S = 1.0


@dataclass
class Cut:
    time_s: float
    confidence: str  # "likely" or "possible"
    reasons: list[str]


def band_levels(blocks) -> np.ndarray:
    """Level in dB of each band in each 20 ms frame, from a stream of samples."""
    edges = np.geomspace(60, 7000, BANDS + 1)
    freqs = np.fft.rfftfreq(FRAME, 1 / CUT_RATE)
    member = np.searchsorted(edges, freqs, side="right") - 1
    used = [b for b in range(BANDS) if (member == b).any()]
    win = np.hanning(FRAME).astype(np.float32)
    rest, out = np.zeros(0, np.float32), []
    for block in blocks:
        x = np.concatenate([rest, block])
        n = len(x) // FRAME
        rest = x[n * FRAME :]
        p = np.abs(np.fft.rfft(x[: n * FRAME].reshape(n, FRAME) * win)) ** 2
        out.append(np.stack([p[:, member == b].mean(axis=1) for b in used], axis=1))
    levels = np.concatenate(out) if out else np.zeros((0, len(used)))
    return 10 * np.log10(levels + 1e-10)


def background_steps(levels: np.ndarray) -> list[Cut]:
    """Sudden lasting changes in the background.

    Compares the quietest moments (5th percentile) on each side, so speech and
    bangs, which leave gaps, mostly don't count. The change must show both over
    four seconds and within 0.8 s, which rejects wind that builds slowly.
    """
    dt = FRAME / CUT_RATE
    side, near = int(SIDE_S / dt), int(NEAR_S / dt)
    if len(levels) < 2 * side + 1:
        return []
    live = levels.max(axis=0) > levels.max() - 80  # bands the file really contains
    levels = levels[:, live].astype(np.float32)

    def floor(start: np.ndarray, width: int) -> np.ndarray:
        view = np.lib.stride_tricks.sliding_window_view(levels, width, axis=0)[start]
        k = int(0.05 * width)
        return np.partition(view, k, axis=-1)[..., k]

    centres = np.arange(side, len(levels) - side, 3)
    step = np.empty(len(centres))
    for a in range(0, len(centres), 1000):
        c = centres[a : a + 1000]
        lasting = floor(c, side) - floor(c - side, side)
        sudden = floor(c, near) - floor(c - near, near)
        size = np.maximum(np.linalg.norm(lasting, axis=1), 1e-9)
        same_way = (lasting * sudden).sum(axis=1) / size
        step[a : a + 1000] = np.minimum(size, np.maximum(same_way, 0)) / np.sqrt(levels.shape[1])
    cuts = []
    while step.max() > MIN_STEP_DB:
        best = centres[step == step.max()].mean()
        cuts.append(Cut(float(best * dt), "possible", ["The background sound changes suddenly."]))
        step[np.abs(centres - best) < side] = 0
    return cuts


def _hum_skips(x: np.ndarray, rate: int, f: int, k: int) -> tuple[float, np.ndarray]:
    """How strong the hum at ``f`` Hz (the k-th tone of the mains) is, and how much a skip explains at each moment."""
    step = rate // 10
    n, side = len(x) // step, HUM_SIDE
    z = np.empty(n, complex)
    for a in range(0, n, 600):  # a minute at a time
        b = min(a + 600, n)
        t = np.arange(a * step, b * step) / rate
        z[a:b] = (x[a * step : b * step] * np.exp(-2j * np.pi * f * t)).reshape(b - a, step).mean(axis=1)
    size = np.abs(z)
    z *= np.minimum(1, 2 * np.median(size) / np.maximum(size, 1e-12))  # tame bangs and speech
    whole = np.zeros(n - 2 * side + 1)  # best unbroken wave
    split = np.zeros_like(whole)  # best wave with a skip
    turn, sudden = np.zeros_like(whole), np.zeros_like(whole)
    weaker, louder = np.zeros_like(whole), np.zeros_like(whole)
    off = np.zeros_like(whole)
    for df in np.arange(-WANDER * k, WANDER * k + 0.005, 0.01):
        run = np.concatenate([[0], np.cumsum(z * np.exp(-0.2j * np.pi * df * np.arange(n)))])
        before = run[side : n - side + 1] - run[: n - 2 * side + 1]
        after = run[2 * side :] - run[side : n - side + 1]
        whole = np.maximum(whole, np.abs(before + after) ** 2)
        both = (np.abs(before) + np.abs(after)) ** 2
        better = both > split
        split = np.where(better, both, split)
        off = np.where(better, abs(df), off)
        turn = np.where(better, np.angle(after * np.conj(before)), turn)
        weaker = np.where(better, np.minimum(np.abs(before), np.abs(after)), weaker)
        louder = np.where(better, np.maximum(np.abs(before), np.abs(after)), louder)
        # Four 1.5 s pieces around the moment: how far the wave turns between each.
        q = [run[side + j * HUM_NEAR : n - side + 1 + j * HUM_NEAR] for j in range(-2, 3)]
        q = [late - early for early, late in itertools.pairwise(q)]
        steps = [np.angle(late * np.conj(early)) for early, late in itertools.pairwise(q)]
        sudden = np.where(better, steps[1] - (steps[0] + steps[2]) / 2, sudden)
    power = np.concatenate([[0], np.cumsum(np.abs(z) ** 2)])
    noise = (power[2 * side :] - power[: n - 2 * side + 1] - split / (2 * side)) / (2 * side) + 1e-15
    gain = (split - whole) / (2 * side) / noise
    clear = (np.abs(turn) > MIN_SKIP_RAD) & (weaker**2 / side / noise > 10)
    # A cut moves the wave at once and leaves its strength alone. A drifting grid
    # turns it smoothly, and a machine switching on or off changes its strength.
    clear &= np.abs(np.angle(np.exp(1j * sudden))) > MIN_SKIP_RAD
    clear &= np.abs(np.angle(np.exp(1j * (turn - sudden)))) < 0.8
    clear &= louder < 1.5 * weaker
    clear &= off <= MAINS * k
    return float(np.median(split / (2 * side) / noise)), np.where(clear, gain, 0)


def hum_breaks(x: np.ndarray, rate: int) -> list[Cut]:
    """Skips in mains hum, which runs unbroken through a real recording.

    Around each moment, compares one steady wave against the same wave with a
    skip in it, over eight seconds either side.
    """
    side = HUM_SIDE
    if len(x) // (rate // 10) < 2 * side:
        return []
    tones = [(50, 1), (50, 2), (50, 3), (60, 1), (60, 2), (60, 3), (60, 4)]
    with ThreadPoolExecutor(CORES) as pool:
        found = list(pool.map(lambda tone: _hum_skips(x, rate, tone[0] * tone[1], tone[1]), tones))
    best = max(range(len(tones)), key=lambda i: found[i][0])
    f, gain = tones[best][0] * tones[best][1], found[best][1]
    cuts = []
    while gain.max() > MIN_SKIP_GAIN:
        i = int(gain.argmax())
        cuts.append(Cut((i + side) * 0.1, "likely", [f"The {f} Hz mains hum skips."]))
        gain[max(i - side, 0) : i + side] = 0
    return cuts


def _picture_jumps(path, threshold: float, before=(), start: float = 0.0) -> list[float]:
    """Times where a picture differs from the one before it by more than ``threshold``."""
    cmd = [
        _tool("ffmpeg"), "-v", "info", "-nostdin", *_PROTOCOLS, *before, "-i", _url(path), "-an", "-vf",
        f"scale=160:-2,select='gt(scene,{threshold})',showinfo", "-f", "null", "-",
    ]  # fmt: skip
    run = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    return [start + float(t) for t in re.findall(r"Parsed_showinfo.*?pts_time:\s*([\d.]+)", run.stderr)]


def _key_pictures(path) -> list[float]:
    """Times of the pictures stored whole, usually one a second. The others only describe changes to them."""
    cmd = [
        _tool("ffprobe"), "-v", "error", *_PROTOCOLS, "-select_streams", "v:0",
        "-show_entries", "packet=pts_time,flags", "-of", "csv=p=0", _url(path),
    ]  # fmt: skip
    rows = (r.split(",") for r in subprocess.run(cmd, capture_output=True, text=True).stdout.splitlines())
    return sorted(float(r[0]) for r in rows if len(r) >= 2 and r[1].startswith("K") and r[0] != "N/A")


def scene_changes(path, threshold: float = 0.4) -> list[Cut]:
    """Moments where the picture changes completely.

    Decoding every picture of a phone's 4K video takes minutes. So only the whole pictures are compared
    first, and every picture is decoded only where two of those differ. Something shown and gone again
    between two whole pictures is missed.
    """
    keys = _key_pictures(path)
    if len(keys) < 2 or max(np.diff(keys)) > 3:  # too far apart to say much about what happens between them
        return [Cut(t, "possible", ["The picture changes suddenly."]) for t in _picture_jumps(path, threshold)]
    times = []
    for t in _picture_jumps(path, threshold / 2, ["-skip_frame", "nokey"]):
        i = min(range(len(keys)), key=lambda i: abs(keys[i] - t))
        first = keys[max(i - 1, 0)]
        span = ["-ss", f"{first:.3f}", "-t", f"{keys[i] - first + 0.2:.3f}"]
        times += _picture_jumps(path, threshold, span, first)
    return [Cut(t, "possible", ["The picture changes suddenly."]) for t in sorted({round(t, 2) for t in times})]


def gap_cuts(gaps: list[Gap]) -> list[Cut]:
    return [Cut(g.time_s, "likely", [f"The file's own clock jumps by {abs(g.length_s):.1f} s."]) for g in gaps]


def silence_cuts(levels: np.ndarray, min_s: float = 0.1) -> list[Cut]:
    """Stretches of exact digital silence, which microphones never produce."""
    dt = FRAME / CUT_RATE
    dead = np.concatenate([[False], levels.max(axis=1) < -95, [False]])
    on, off = np.flatnonzero(np.diff(dead.astype(int)) == 1), np.flatnonzero(np.diff(dead.astype(int)) == -1)
    return [
        Cut(a * dt, "likely", [f"The sound is completely silent for {(b - a) * dt:.1f} s."])
        for a, b in zip(on, off, strict=True)
        if (b - a) * dt >= min_s and a > 0 and b < len(levels)
    ]


def merge(cuts: list[Cut]) -> list[Cut]:
    """Join evidence for the same moment. Two independent signs make a cut likely."""
    out: list[Cut] = []
    for c in sorted(cuts, key=lambda c: c.time_s):
        if out and c.time_s - out[-1].time_s < MERGE_S:
            last = out[-1]
            new = [r for r in c.reasons if r not in last.reasons]
            if new or c.confidence == "likely":
                last.confidence = "likely"
            last.reasons += new
        else:
            out.append(Cut(c.time_s, c.confidence, list(c.reasons)))
    return out


def find_cuts(path, x: np.ndarray, rate: int, info) -> list[Cut]:
    with ThreadPoolExecutor(4) as pool:  # reading the file again is mostly waiting for ffmpeg
        gaps = pool.submit(find_gaps, path)
        levels = pool.submit(lambda: band_levels(stream_samples(path, CUT_RATE, offset_s=info.audio_offset_s)))
        pictures = pool.submit(scene_changes, path) if info.has_video else None
        hum = hum_breaks(x, rate)
        cuts = gap_cuts(gaps.result()) + silence_cuts(levels.result()) + background_steps(levels.result()) + hum
        if pictures:
            cuts += pictures.result()
    return merge(cuts)
