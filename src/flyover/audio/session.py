"""The calls the app makes. Everything but the image is plain JSON data."""

from __future__ import annotations

import threading

import numpy as np
from scipy.signal import resample_poly

from . import audible as _audible
from . import cuts as _cuts
from . import ripple as _ripple
from . import spectrogram as _spec
from . import together as _together
from . import tones as _tones
from .extract import AudioError, load
from .measure import curve_to_event
from .trace import Box, Curve, trace_box

LOW_RATE = 4000  # Hz, for propeller tones. All below 1 kHz, and much faster than the full rate.
JET_HZ = 700.0  # a box that starts above this is taken as a jet, if it doesn't say
JET_BAND_HZ = 1000.0  # where the traced band is drawn when the plane is closest


def _measures(curve: Curve) -> bool:
    try:
        curve_to_event(curve, "jet")
    except AudioError:
        return False
    return True


class _once:
    """A cached property that is worked out by one thread while the others wait for its answer."""

    def __init__(self, work):
        self.work, self.name = work, work.__name__

    def __get__(self, session, owner=None):
        with session._working:
            if self.name not in session.__dict__:
                session.__dict__[self.name] = self.work(session)
            return session.__dict__[self.name]


class AudioSession:
    def __init__(self, path):
        self.path = path
        self.recording = load(path)
        self._cuts, self._looking = None, threading.Lock()
        self._working = threading.RLock()  # one piece of shared work can need another

    @property
    def duration_s(self) -> float:
        return self.recording.duration_s

    def _find_cuts(self) -> list[_cuts.Cut]:
        with self._looking:  # a second caller waits for the first one's answer
            if self._cuts is None:
                r = self.recording
                self._cuts = _cuts.find_cuts(self.path, r.samples, r.rate, r.info)
        return self._cuts

    @_once
    def _low(self) -> np.ndarray:
        r = self.recording
        if r.rate == LOW_RATE:
            return r.samples
        # A few minutes at a time, so memory stays flat. Each piece is a whole number of steps.
        step, g = 300 * r.rate, np.gcd(r.rate, LOW_RATE)
        edge = r.rate  # overlap, cut off again, so the filter has no seams
        out = []
        for a in range(0, len(r.samples), step):
            lead = min(a, edge)
            y = resample_poly(r.samples[a - lead : a + step + edge], LOW_RATE // g, r.rate // g)
            skip = lead * LOW_RATE // r.rate
            n = int(np.ceil(min(step, len(r.samples) - a) * LOW_RATE / r.rate))
            out.append(y[skip : skip + n])
        return np.concatenate(out).astype(np.float32) if out else np.zeros(0, np.float32)

    @_once
    def _lines(self) -> np.ndarray:
        return _spec.steady_lines(self._low, LOW_RATE)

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
        found = self._together_in(box) if "_together" in self.__dict__ else None
        curve = found or trace_box(self._low, LOW_RATE, box, self._lines)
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
        could hear were missed, and so were most jets beyond 3 km.

        "kind" says how the plane was found: "propeller" from thin low tones, "jet" from broad tones
        above 500 Hz or from the ripple of its ground echo. Loud propeller planes can be found
        those ways too, so "jet" is not proof of one.
        """
        from .detect import find_flyovers  # loads the compiler, so not before it is needed

        r = self.recording
        found = [
            (p.time_s, p.confidence, "propeller", p.boxes[0], p.distance / p.speed)
            for p in find_flyovers(self._low, LOW_RATE, self._lines)
        ]
        # The same plane can be found several ways. Propeller tones say most, then a jet's, then all its
        # tones together, then the ripple.
        for p in self._whines:
            if _measures(p.curve) and all(abs(p.time_s - t) > max(tau, 10) for t, _, _, _, tau in found):
                found.append((p.time_s, p.confidence, "jet", self._whine_box(p), p.tau))
        for p in self._together:
            if all(abs(p.time_s - t) > max(min(tau, 25), 10) for t, _, _, _, tau in found):
                kind = "jet" if p.f0 > JET_HZ else "propeller"
                found.append((p.time_s, p.confidence, kind, self._whine_box(p), p.tau))
        tones = list(found)
        for p in _ripple.find_ripples(r.samples, r.rate):
            if all(abs(p.time_s - t) > max(1.5 * tau, 20) for t, _, _, _, tau in tones):
                found.append((p.time_s, p.confidence, "jet", self._ripple_box(p), p.tau))
        found.sort(key=lambda f: f[0])
        return [
            {
                "time_s": time,
                "confidence": confidence,
                "kind": kind,
                "box": {
                    "id": f"auto-{n}",
                    "kind": kind,
                    "t_start_s": box.t0,
                    "t_end_s": box.t1,
                    "f_low_hz": box.f0,
                    "f_high_hz": box.f1,
                },
            }
            for n, (time, confidence, kind, box, _) in enumerate(found, 1)
        ]

    @_once
    def _whines(self) -> list[_tones.Whine]:
        return _tones.find_whines(self.recording.samples, self.recording.rate)

    @_once
    def _together(self) -> list[_together.Together]:
        r = self.recording
        return _together.find_together(r.samples, r.rate, z=self._tone_map)

    @_once
    def _tone_map(self) -> np.ndarray | None:
        r = self.recording
        return _together.tone_map(r.samples, r.rate) if _together.can_look(r.samples, r.rate) else None

    def tones(self) -> np.ndarray | None:
        """How much every pitch stands out, each half second: what line.py traces tones in and listen.py listens to."""
        return None if self._tone_map is None else _together.pack(self._tone_map)

    def _together_in(self, box: Box) -> Curve | None:
        """A plane found by all its tones together, if this is the box drawn around it."""
        for p in self._together:
            own = self._whine_box(p)
            if np.allclose([own.t0, own.t1, own.f0, own.f1], [box.t0, box.t1, box.f0, box.f1], rtol=1e-3, atol=0.01):
                return p.curve
        return None

    def _whine_box(self, p: _tones.Whine | _together.Together) -> Box:
        c = p.curve
        a, b = max(c.times[0] - 2, 0.0), min(c.times[-1] + 2, self.duration_s)
        return Box(float(a), float(b), float(c.freqs.min() * 0.95), float(c.freqs.max() * 1.05))

    def _ripple_box(self, p: _ripple.Ripple) -> Box:
        side = _ripple.REACH_TAU * p.tau
        a, b = max(p.time_s - side, 0.0), min(p.time_s + side, self.duration_s)
        top = float(p.band(np.array([a, b]), JET_BAND_HZ).max())
        return Box(a, b, JET_BAND_HZ * 0.95, top * 1.05)

    def jet_curve(self, box: Box) -> Curve:
        """The falling tone of a jet's engines, or else one band of the ripple through its roar.

        For the ripple only the box's times matter, not its pitches.
        """
        r = self.recording
        if (found := self._together_in(box)) is not None:
            return found
        for w in self._whines:
            if box.t0 <= w.time_s <= box.t1 and box.f0 <= w.f0 <= box.f1 and _measures(w.curve):
                return w.curve
        p = _ripple.measure(r.samples, r.rate, box.t0, box.t1)
        if p is None:
            return Curve(False, "No jet pattern in this box.")
        a, b = max(box.t0, 0.0), min(box.t1, self.duration_s)
        t = np.linspace(a, b, max(int(b - a), 8))
        warnings = [] if p.score >= _ripple.POSSIBLE else ["The jet pattern in this box is faint."]
        f = p.band(t, JET_BAND_HZ)
        return Curve(True, None, warnings, t, f, 0.05 * f, p.score, _ripple.STEP_S)

    def audible(self) -> dict:
        """How far off a jet or a propeller plane could have been found, in metres, every 5 s.

        About half the planes passing at that slant distance are found, more when closer.
        """
        return _audible.audible(self.recording.samples, self.recording.rate)

    def trace(self, box: dict) -> dict:
        kind = box.get("kind") or ("jet" if float(box["f_low_hz"]) > JET_HZ else "propeller")
        area = Box(float(box["t_start_s"]), float(box["t_end_s"]), float(box["f_low_hz"]), float(box["f_high_hz"]))
        c = self.jet_curve(area) if kind == "jet" else self.curve(area)
        return {
            "id": box.get("id"),
            "kind": kind,
            "ok": c.ok,
            "error": c.error,
            "warnings": c.warnings,
            "points": [
                {"t_s": float(t), "f_hz": float(f), "sigma_hz": float(s)}
                for t, f, s in zip(c.times, c.freqs, c.sigmas, strict=True)
            ],
        }
