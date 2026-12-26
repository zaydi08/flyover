"""Read the sound out of any audio or video file without disturbing its timing.

The timing between flyovers is the strongest evidence the locator has, so the
decoded samples must sit where the file's own timestamps put them. Gaps in the
timestamps are filled with silence (never closed up) and are reported.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ANALYSIS_RATE = 4000  # Hz. Everything below 1 kHz, with room for the filter.
CUT_RATE = 16000  # Hz. Cuts show up best across a wide band.
GAP_S = 0.1  # Timestamp jumps longer than this are reported.

# Local files only: a playlist inside an upload must not make ffmpeg fetch a URL.
_PROTOCOLS = ["-protocol_whitelist", "file,pipe"]


class AudioError(Exception):
    """The file can't be used. The message is written for the user."""


def _tool(name: str) -> str:
    override = os.environ.get(f"FLYOVER_{name.upper()}")
    found = override or shutil.which(name)
    if not found:
        raise AudioError(f"{name} was not found. Install ffmpeg or set FLYOVER_{name.upper()}.")
    return found


def _url(path: str | os.PathLike) -> str:
    p = Path(path).resolve()
    if not p.is_file():
        raise AudioError(f"No such file: {path}")
    return f"file:{p}"


def _float(value, default=None):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class MediaInfo:
    duration_s: float
    sample_rate: int
    channels: int
    codec: str
    has_video: bool
    audio_offset_s: float  # how long after the start of the file the sound starts
    # Suggestions for the user to confirm, never facts.
    metadata_time: str | None
    metadata_location: tuple[float, float] | None


@dataclass(frozen=True)
class Gap:
    time_s: float
    length_s: float  # negative when the timestamps jump backwards


@dataclass
class Recording:
    """Mono samples. Sample ``i`` is ``i / rate`` seconds after the file starts."""

    samples: np.ndarray
    rate: int
    info: MediaInfo | None = None

    @property
    def duration_s(self) -> float:
        return len(self.samples) / self.rate


def _parse_location(tags: dict) -> tuple[float, float] | None:
    """ISO 6709 degrees, for example +41.8781-087.6298+180.000/"""
    text = tags.get("com.apple.quicktime.location.iso6709") or tags.get("location") or ""
    m = re.match(r"([+-]\d{1,2}(?:\.\d+)?)([+-]\d{1,3}(?:\.\d+)?)(?![\d.])", text)
    if not m:
        return None
    lat, lon = float(m[1]), float(m[2])
    if abs(lat) > 90 or abs(lon) > 180 or (lat == 0 and lon == 0):
        return None
    return lat, lon


def probe(path: str | os.PathLike) -> MediaInfo:
    cmd = [_tool("ffprobe"), "-v", "error", *_PROTOCOLS, "-of", "json", "-show_format", "-show_streams", _url(path)]
    run = subprocess.run(cmd, capture_output=True, text=True)
    if run.returncode:
        raise AudioError("This file could not be read as audio or video.")
    data = json.loads(run.stdout)
    streams = data.get("streams", [])
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if audio is None:
        raise AudioError("This file has no sound in it.")
    fmt = data.get("format", {})
    tags = {k.lower(): v for s in (audio, fmt) for k, v in s.get("tags", {}).items()}
    # Apple's own tag keeps the time zone, so it beats the generic one.
    when = tags.get("com.apple.quicktime.creationdate") or tags.get("creation_time")
    has_video = any(
        s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic") for s in streams
    )
    start = _float(fmt.get("start_time"), 0.0)
    return MediaInfo(
        duration_s=_float(fmt.get("duration"), _float(audio.get("duration"), 0.0)),
        sample_rate=int(audio.get("sample_rate", 0)),
        channels=int(audio.get("channels", 0)),
        codec=audio.get("codec_name", "unknown"),
        has_video=has_video,
        audio_offset_s=_float(audio.get("start_time"), start) - start,
        metadata_time=when,
        metadata_location=_parse_location(tags),
    )


def find_gaps(path: str | os.PathLike, threshold_s: float = GAP_S) -> list[Gap]:
    """Jumps in the audio timestamps, measured from the start of the file."""
    info = probe(path)
    cmd = [
        _tool("ffprobe"),
        "-v",
        "error",
        *_PROTOCOLS,
        "-select_streams",
        "a:0",
        "-show_entries",
        "packet=pts_time,duration_time",
        "-of",
        "csv=p=0",
        _url(path),
    ]
    run = subprocess.run(cmd, capture_output=True, text=True)
    rows = [r.split(",") for r in run.stdout.splitlines()]
    pairs = [(_float(r[0]), _float(r[1])) for r in rows if len(r) >= 2]
    pairs = [p for p in pairs if p[0] is not None and p[1] is not None]
    if len(pairs) < 2:
        return []
    pts, dur = np.array(pairs).T
    order = np.argsort(pts, kind="stable")
    pts, dur = pts[order], dur[order]
    jump = pts[1:] - (pts[:-1] + dur[:-1])
    origin = pts[0] - info.audio_offset_s
    return [Gap(float(pts[i] + dur[i] - origin), float(jump[i])) for i in np.flatnonzero(np.abs(jump) > threshold_s)]


def stream_samples(path, rate: int, block_s: float = 30.0, offset_s: float | None = None):
    """Yield float32 blocks. Only one block is ever in memory."""
    if offset_s is None:
        offset_s = probe(path).audio_offset_s
    # async=1 fills timestamp gaps with silence and never stretches the sound.
    cmd = [
        _tool("ffmpeg"),
        "-v",
        "error",
        "-nostdin",
        *_PROTOCOLS,
        "-i",
        _url(path),
        "-map",
        "0:a:0",
        "-vn",
        "-ac",
        "1",
        "-af",
        f"aresample={rate}:async=1",
        "-f",
        "f32le",
        "pipe:1",
    ]
    lead = int(round(offset_s * rate))
    if lead > 0:
        yield np.zeros(lead, np.float32)
    skip = max(-lead, 0) * 4
    size = int(block_s * rate) * 4
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    got = 0
    try:
        while skip:
            data = proc.stdout.read(min(skip, size))
            if not data:
                break
            skip -= len(data)
        while data := proc.stdout.read(size):
            got += len(data)
            yield np.frombuffer(data[: len(data) // 4 * 4], dtype="<f4")
        if proc.wait() and not got:
            raise AudioError("The sound in this file could not be decoded.")
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.stdout.close()
        proc.wait()


def load(path: str | os.PathLike, rate: int = ANALYSIS_RATE) -> Recording:
    info = probe(path)
    blocks = list(stream_samples(path, rate, offset_s=info.audio_offset_s))
    samples = np.concatenate(blocks) if blocks else np.zeros(0, np.float32)
    if not len(samples):
        raise AudioError("The sound in this file could not be decoded.")
    return Recording(samples, rate, info)
