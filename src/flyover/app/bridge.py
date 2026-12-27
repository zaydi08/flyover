"""What the window can ask Python to do. Every method takes and returns plain JSON.

The page calls these through pywebview, or over HTTP on this computer in ``--dev`` mode.
A result always has ``ok``; when it is false, ``error`` is a sentence to show the person
and ``field`` names the input it belongs to, if any.
"""

from __future__ import annotations

import base64
import functools
import gzip
import json
import logging
import threading
from pathlib import Path

from .. import __version__
from . import inputs
from .regions import add_regions

WEB = Path(__file__).parent / "web"
SAMPLES = ("many-flyovers", "few-flyovers", "one-flyover")
EXTENSIONS = (
    "mp4", "mov", "m4v", "mkv", "webm", "avi", "mts", "3gp",
    "wav", "mp3", "m4a", "aac", "flac", "ogg", "opus", "aif", "aiff", "caf",
)  # fmt: skip

WRITTEN_FOR_PEOPLE = ("AudioError", "FlightError")  # named, so the parts that define them load only when needed

log = logging.getLogger("flyover.app")


class Refused(Exception):
    """A request the app will not carry out, with a sentence that says why."""


def answer(method):
    @functools.wraps(method)
    def wrapped(self, *args):
        try:
            return {"ok": True, **(method(self, *args) or {})}
        except inputs.InputError as e:
            return {"ok": False, "error": str(e), "field": e.field}
        except Refused as e:
            return {"ok": False, "error": str(e)}
        except Exception as e:
            if type(e).__name__ in WRITTEN_FOR_PEOPLE:
                return {"ok": False, "error": str(e)}
            log.exception("%s failed", method.__name__)
            return {"ok": False, "error": f"Something went wrong inside Flyover ({type(e).__name__})."}

    return wrapped


def load_audio():
    """The audio tools, or None while they are not part of this build."""
    try:
        from flyover.audio import AudioSession
    except ImportError:
        return None
    return AudioSession


BANDS = {"propeller": (20, 1000), "jet": (200, 5000)}  # Hz, as in web/spectrogram.js
TOO_WEAK = "Can't be used: this line is too short or too faint to measure. Box a longer, clearer one."


def load_engine():
    """The locator (``estimate`` and ``locate``), or None while it is not in this build."""
    try:
        from flyover import api
    except ImportError:
        return None
    return api if api.available() else None


def hears_jets(session):
    """Whether the sound was loaded finely enough to show the pitches where jets are heard."""
    rate = getattr(getattr(session, "recording", None), "rate", 0)
    return rate * 0.45 >= BANDS["jet"][1]


def finished(result):
    """Add what the screen needs: region sizes and a town to describe each spot by."""
    spots = [{**s, "near": inputs.nearest_place(s["lat"], s["lon"])} for s in result.get("spots", [])]
    return {**add_regions(result), "spots": spots}


def pack_image(image, meta):
    return {**meta, "image": base64.b64encode(image).decode("ascii")}


class Bridge:
    def __init__(self, pick_file=None):
        # Names starting with _ stay invisible to the page.
        self._pick_file = pick_file
        self._lock = threading.Lock()
        self._session = None
        self._sample = None
        self._job = None

    # ------------------------------------------------------------ recording

    @answer
    def start(self):
        states = [{"code": s["code"], "name": s["name"]} for s in inputs.states().values()]
        samples = [{"id": i, "title": self._read_sample(i)["title"]} for i in SAMPLES]
        return {
            "version": __version__.removesuffix(".0"),
            "states": states,
            "samples": samples,
            "has_audio": load_audio() is not None,
            "has_engine": load_engine() is not None,
        }

    @answer
    def choose_file(self, permission):
        self._need_permission(permission)
        path = self._pick_file() if self._pick_file else None
        return {"path": path} if path else {"cancelled": True}

    @answer
    def open_path(self, path, permission):
        self._need_permission(permission)
        return self._open(path)

    def _need_permission(self, permission):
        if permission is not True:
            raise Refused("Confirm first that you made this recording or have permission to analyze it.")

    def _open(self, path):
        path = Path(path)
        if path.suffix.lower().lstrip(".") not in EXTENSIONS:
            raise Refused(f"{path.name} is not a video or audio file Flyover can read.")
        if not path.is_file():
            raise Refused(f"{path.name} could not be found.")
        audio = load_audio()
        if audio is None:
            raise Refused("This early build cannot read recordings yet. Open a sample to see how it will work.")
        session = audio(str(path))
        info = session.info()
        with self._lock:
            self._session, self._sample = session, None
        return {"recording": {"name": path.name, "sample": False, "jets": hears_jets(session), **info}}

    def _read_sample(self, name):
        if name not in SAMPLES:
            raise Refused("There is no sample with that name.")
        return json.loads((WEB / "sample" / f"{name}.json").read_text("utf-8"))

    @answer
    def open_sample(self, name):
        sample = self._read_sample(name)
        with self._lock:
            self._session, self._sample = None, {**sample, "id": name}
        return {
            "recording": {"name": sample["title"], "sample": True, "duration_s": sample["duration_s"]},
            "time": sample["time"],
            "place": sample["place"],
            "boxes": sample["boxes"],
        }

    @answer
    def close_recording(self):
        """Forget the recording. The file itself is only ever read in place."""
        with self._lock:
            session, self._session, self._sample = self._session, None, None
        if hasattr(session, "close"):
            session.close()

    # ------------------------------------------------------------ hints

    @answer
    def search_places(self, query):
        return {"places": inputs.search_places(str(query))}

    @answer
    def check_hints(self, time, place):
        request = inputs.build_request(time, place)
        if request["needs_zone"]:
            return {"request": request, "estimate": None, "saving": None}
        estimate = None
        engine = load_engine()
        if self._sample:
            estimate = {"n_aircraft": self._sample["n_aircraft"], "run_seconds": None, "simulated": True}
        elif engine:
            estimate = engine.estimate({**request, "duration_s": self._duration()})
        return {
            "request": request,
            "estimate": estimate,
            "saving": inputs.biggest_saving(request),
            "tested": engine.tested(request) if engine else None,
        }

    @answer
    def state_shapes(self, codes):
        known = inputs.states()
        return {"shapes": {c: known[c]["polygons"] for c in (codes or known) if c in known}}

    # ------------------------------------------------------------ sound

    @answer
    def spectrogram(self, t0, t1, columns, band="propeller"):
        if self._sample:
            image = gzip.decompress((WEB / "sample" / f"{self._sample['id']}.gram.gz").read_bytes())
            return pack_image(image, self._sample["spectrogram"])
        low, high = BANDS[band]
        s = self._need_session().spectrogram(t0_s=t0, t1_s=t1, fmin_hz=low, fmax_hz=high, max_cols=int(columns))
        image = s.pop("image")
        return pack_image(image.tobytes(), {**s, "rows": image.shape[0], "cols": image.shape[1]})

    @answer
    def cuts(self):
        """Likely edits, in seconds. Slow on long files, so the page asks after showing the picture."""
        if self._sample:
            return {"cuts": [], "maybe": []}
        found = self._need_session().cuts()
        # One weak sign is usually wind or a passing car, so only stronger finds may separate flyovers.
        return {
            "cuts": [c["time_s"] for c in found if c["confidence"] == "likely"],
            "maybe": [c["time_s"] for c in found if c["confidence"] != "likely"],
        }

    @answer
    def suggest(self):
        """Stretches that may be a passing plane, for the person to accept or dismiss. Slow on long files."""
        find = getattr(self._session, "find_flyovers", None)
        return {"finds": find() if find else []}

    @answer
    def trace(self, box):
        if not self._sample:
            result = self._need_session().trace(box)
            points = [[p["t_s"], p["f_hz"], p["sigma_hz"]] for p in result["points"]]
            engine = load_engine()
            if result["ok"] and engine and not engine.usable(points, result.get("kind", "propeller")):
                result |= {"ok": False, "error": TOO_WEAK}
            return {"trace": {**result, "points": points}}
        middle = (box["f_low_hz"] + box["f_high_hz"]) / 2
        found = []
        for points in self._sample["traces"].values():
            for harmonic in range(1, 7):  # stored curves are the second harmonic
                inside = [
                    [t, round(f * harmonic / 2, 2)]
                    for t, f in points
                    if box["t_start_s"] <= t <= box["t_end_s"]
                    and box["f_low_hz"] <= f * harmonic / 2 <= box["f_high_hz"]
                ]
                if len(inside) >= 15:
                    mean = sum(f for _, f in inside) / len(inside)
                    found.append((abs(mean - middle), inside))
        if found:
            return {"trace": {"id": box["id"], "ok": True, "points": min(found)[1], "warnings": []}}
        error = "No falling tone found in this box. Drag it around a line that slopes down."
        return {"trace": {"id": box["id"], "ok": False, "points": [], "error": error, "warnings": []}}

    def _duration(self):
        return self._session.duration_s if self._session else 0

    def _need_session(self):
        if self._session is None:
            raise Refused("Open a recording first.")
        return self._session

    # ------------------------------------------------------------ locating

    @answer
    def locate(self, time, place, flyovers, cuts, unedited):
        """Start a search. ``flyovers`` are boxes, each with its traced points [s, Hz, sigma Hz].

        ``unedited`` is True, False or None when the person isn't sure.
        """
        request = {**inputs.build_request(time, place), "cuts": cuts, "unedited": unedited}
        request["duration_s"] = self._duration()
        if request["needs_zone"]:
            raise inputs.InputError("zone", "Choose a time zone first.")
        if self._sample:
            return {"state": "done", "result": finished(self._sample["result"])}
        engine = load_engine()
        if engine is None:
            raise Refused("The search is still being built, so this recording cannot be located yet.")
        if not flyovers:
            raise Refused("Box at least one flyover first.")
        session = self._session
        job = {"state": "running", "progress": 0.0, "cancel": threading.Event()}

        def report(share, stage="Searching past flights"):
            job["progress"], job["stage"] = float(share), stage
            if job["cancel"].is_set():
                raise InterruptedError

        def work():
            try:
                measure = getattr(session, "audible", None)
                if measure:  # how loud a plane had to be, so that silence can count
                    report(0.0, "Measuring what could be heard")
                    request["audible"] = measure()
                tones = getattr(session, "tones", None)
                if tones:  # the sound itself, to check the best places against
                    request["tones"] = tones()
                job["result"] = finished(engine.locate(request, flyovers, report))
                job["state"] = "done"
            except InterruptedError:
                job["state"] = "cancelled"
            except Exception as e:
                known = type(e).__name__ in WRITTEN_FOR_PEOPLE
                if not known:
                    log.exception("locate failed")
                job["error"] = str(e) if known else "The search stopped because of an error inside Flyover."
                job["state"] = "failed"

        with self._lock:
            if self._job and self._job["state"] == "running":
                self._job["cancel"].set()
            self._job = job
        threading.Thread(target=work, daemon=True).start()
        return {"state": "running", "progress": 0.0}

    @answer
    def progress(self):
        if not self._job:
            raise Refused("No search is running.")
        return {k: v for k, v in self._job.items() if k != "cancel"}

    @answer
    def cancel(self):
        if self._job:
            self._job["cancel"].set()
