"""The calls the app makes. Everything but the image is plain JSON data."""

from __future__ import annotations

import threading
from functools import cached_property

import numpy as np

from . import cuts as _cuts
from . import spectrogram as _spec
from .extract import AudioError, load
from .measure import curve_to_event
from .trace import Box, Curve, trace_box


class AudioSession:
    def __init__(self, path):
        self.path = path
        self.recording = load(path)
        self._cuts, self._looking = None, threading.Lock()

    @property
    def duration_s(self) -> float:
        return self.recording.duration_s

    def _find_cuts(self) -> list[_cuts.Cut]:
        with self._looking:  # a second caller waits for the first one's answer
            if self._cuts is None:
                r = self.recording
                self._cuts = _cuts.find_cuts(self.path, r.samples, r.rate, r.info)
        return self._cuts

    @cached_property
    def _lines(self) -> np.ndarray:
        return _spec.steady_lines(self.recording.samples, self.recording.rate)

    def info(self) -> dict:
        i = self.recording.info
        return {
            "duration_s": self.duration_s,
            "has_video": i.has_video,
            "codec": i.codec,
            "sample_rate": i.sample_rate,
            "metadata_time": i.metadata_time,
            "metadata_location": list(i.metadata_location) if i.metadata_location else None,
        }

    def cuts(self) -> list[dict]:
        """Slower than the rest, so call it in the background after opening a file."""
        return [{"time_s": c.time_s, "confidence": c.confidence, "reasons": c.reasons} for c in self._find_cuts()]

    def spectrogram(
        self,
        t0_s: float | None = None,
        t1_s: float | None = None,
        fmin_hz: float = _spec.FMIN,
        fmax_hz: float = _spec.FMAX,
        max_cols: int = 2000,
        max_rows: int = 800,
    ) -> dict:
        """uint8 image, rows low to high pitch. t0_s and f0_hz are outer edges.

        cuts is None until cuts() has run, so the picture never waits for it.
        """
        t0 = max(t0_s or 0.0, 0.0)
        t1 = min(self.duration_s if t1_s is None else t1_s, self.duration_s)
        r = self.recording
        fmin, fmax = max(fmin_hz, 10.0), min(fmax_hz, r.rate / 2 * 0.9)
        if t1 <= t0 or fmax <= fmin:
            raise AudioError("That part of the spectrogram is empty.")
        cols = int(np.clip((t1 - t0) / 0.05, 1, max_cols))
        rows = int(np.clip((fmax - fmin) / 0.25, 1, max_rows))
        return {
            "image": _spec.image(r.samples, r.rate, t0, t1, fmin, fmax, cols, rows),
            "t0_s": t0,
            "dt_s": (t1 - t0) / cols,
            "f0_hz": fmin,
            "df_hz": (fmax - fmin) / rows,
            "duration_s": self.duration_s,
            "cuts": None if self._cuts is None else [c.time_s for c in self._cuts],
        }

    def curve(self, box: Box) -> Curve:
        """Arrays for the curve fitter: arrival time, pitch and 1-sigma error.

        Warns about cuts inside the box once cuts() has run. It never waits for that, which can take minutes.
        """
        curve = trace_box(self.recording.samples, self.recording.rate, box, self._lines)
        inside = [c.time_s for c in self._cuts or () if box.t0 < c.time_s < box.t1]
        if curve.ok and inside:
            at = ", ".join(f"{t:.1f} s" for t in inside)
            curve.warnings.append(f"There may be a cut inside this box (at {at}).")
        return curve

    def event(self, box: Box):
        """The flyover in this box, measured and ready for the search."""
        return curve_to_event(self.curve(box))

    def find_flyovers(self) -> list[dict]:
        """Planes found without help. Slower than the rest, so call it in the background.

        Show every one for the user to accept, never send them straight to the search. An empty
        list does not mean there is no plane: about two thirds of small piston planes that a person
        could hear were missed, so keep the hand-drawn box within reach.
        """
        from .detect import find_flyovers  # loads the compiler, so not before it is needed

        r = self.recording
        return [
            {
                "time_s": p.time_s,
                "confidence": p.confidence,
                "box": {
                    "id": f"auto-{n}",
                    "t_start_s": p.boxes[0].t0,
                    "t_end_s": p.boxes[0].t1,
                    "f_low_hz": p.boxes[0].f0,
                    "f_high_hz": p.boxes[0].f1,
                },
            }
            for n, p in enumerate(find_flyovers(r.samples, r.rate, self._lines), 1)
        ]

    def trace(self, box: dict) -> dict:
        c = self.curve(
            Box(float(box["t_start_s"]), float(box["t_end_s"]), float(box["f_low_hz"]), float(box["f_high_hz"]))
        )
        return {
            "id": box.get("id"),
            "ok": c.ok,
            "error": c.error,
            "warnings": c.warnings,
            "points": [
                {"t_s": float(t), "f_hz": float(f), "sigma_hz": float(s)}
                for t, f, s in zip(c.times, c.freqs, c.sigmas, strict=True)
            ],
        }
