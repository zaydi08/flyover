"""Open the Flyover window.

python -m flyover.app                 the desktop app
python -m flyover.app --dev [port]    the same screens in a browser on this computer
python -m flyover.app --smoke [file]  open the window, walk a sample (and a file) through, and quit
python -m flyover.app --search FILE   run one saved search without a window, print the answer, and quit
python -m flyover.app --warm          compile the search ahead, as the window does when it opens, and quit
"""

import base64
import json
import logging
import mimetypes
import os
import sys
import threading
import time
from pathlib import Path

from .. import warm
from .bridge import EXTENSIONS, WEB, Bridge

mimetypes.add_type("text/javascript", ".mjs")  # some Windows registries lack it


def run_app(smoke=False, smoke_file=None):
    import webview

    bridge = Bridge(pick_file=lambda: pick())
    window = webview.create_window(
        "Flyover", str(WEB / "index.html"), js_api=bridge, width=1240, height=820, min_size=(960, 640)
    )

    def pick():
        kinds = (f"Video or audio ({';'.join('*.' + e for e in EXTENSIONS)})",)
        found = window.create_file_dialog(webview.FileDialog.OPEN, file_types=kinds)
        return found[0] if found else None

    def on_drop(event):
        files = event["dataTransfer"].get("files") or []
        path = files[0].get("pywebviewFullPath") if files else None
        if path:
            window.evaluate_js(f"window.flyoverDrop({json.dumps(path)})")

    def on_loaded():
        from webview.dom import DOMEventHandler

        window.dom.document.events.dragover += DOMEventHandler(lambda e: None, True, True)
        window.dom.document.events.drop += DOMEventHandler(on_drop, True, True)

    outcome = {}

    def check():
        """Walk the sample to its result inside the real window."""
        done = window.events.loaded.wait(30)
        report = {"loaded": done}

        def finish(value):
            report["page"] = value
            picture = value.get("map", {}).pop("picture", None) if isinstance(value, dict) else None
            if picture and os.environ.get("FLYOVER_SMOKE_MAP"):
                with open(os.environ["FLYOVER_SMOKE_MAP"], "wb") as f:
                    f.write(base64.b64decode(picture.split(",")[1]))
            answered.set()

        answered = threading.Event()
        # The window can report that it loaded before the page's script has run, so wait for the script.
        walk = f"window.flyoverSmoke ? done(window.flyoverSmoke({json.dumps(smoke_file)})) : setTimeout(go, 100)"
        window.evaluate_js(f"new Promise((done) => {{ const go = () => {{ {walk}; }}; go(); }})", finish)
        if not answered.wait(60):
            told = threading.Event()

            def tell(step):
                report["stuck_at"] = step
                told.set()

            window.evaluate_js("Promise.resolve(window.flyoverSmokeStep ?? 'the page script')", tell)
            told.wait(5)
        outcome.update(report)
        time.sleep(float(os.environ.get("FLYOVER_SMOKE_HOLD", 0)))  # leaves time for a screenshot
        window.destroy()

    window.events.loaded += on_loaded
    if not smoke:
        warm.start()
    webview.start(check if smoke else None)
    if smoke:
        print(json.dumps(outcome))
        page = outcome.get("page") or {}
        sys.exit(0 if isinstance(page, dict) and page.get("ok") else 1)


def run_dev(port):
    from socketserver import ThreadingMixIn
    from wsgiref.simple_server import WSGIServer

    from bottle import Bottle, abort, request, response, static_file

    class Server(ThreadingMixIn, WSGIServer):  # like the app's window, a slow call must not hold up the others
        daemon_threads = True

    app, bridge = Bottle(), Bridge()

    @app.post("/api/<name>")
    def call(name):
        # Only this page may call in: other websites cannot send this header here.
        if name.startswith("_") or not hasattr(Bridge, name) or request.get_header("X-Flyover") != "1":
            abort(404)
        response.content_type = "application/json"
        return json.dumps(getattr(bridge, name)(*json.loads(request.body.read())))

    @app.get("/")
    @app.get("/<path:path>")
    def page(path="index.html"):
        return static_file(path, root=str(WEB), headers={"Cache-Control": "no-store"})

    print(f"Flyover on http://127.0.0.1:{port}", flush=True)
    app.run(host="127.0.0.1", port=port, quiet=True, server_class=Server)


def use_bundled_tools():
    """Point the audio code at the ffmpeg inside the packaged app."""
    for name in ("ffmpeg", "ffprobe"):
        tool = Path(getattr(sys, "_MEIPASS", "")) / "bin" / name
        if getattr(sys, "frozen", False) and tool.is_file():
            os.environ.setdefault(f"FLYOVER_{name.upper()}", str(tool))
    if getattr(sys, "frozen", False):  # keeps the compiled search between runs; the app itself is read-only
        from flyover.flights import home

        os.environ.setdefault("NUMBA_CACHE_DIR", str(home() / "compiled"))


def run_search(path):
    """Check that the search works in this build. FLYOVER_HOME says where the flight days are."""
    from flyover import api

    saved = json.loads(Path(path).read_text("utf-8"))
    began = time.time()
    result = api.locate(saved["request"], saved["flyovers"], lambda *_: None, simulated=True)
    seconds = round(time.time() - began, 1)
    print(json.dumps({"verdict": result["verdict"], "spots": result["spots"], "seconds": seconds}))
    sys.exit(0 if result["verdict"] == "located" else 1)


def main():
    use_bundled_tools()
    logging.basicConfig(level=logging.WARNING)
    args = sys.argv[1:]
    if args[:1] == ["--search"]:
        run_search(args[1])
    elif args[:1] == ["--warm"]:
        child = warm.start()
        if child:
            child.join()
            sys.exit(child.exitcode)
    elif args[:1] == ["--dev"]:
        run_dev(int(args[1]) if len(args) > 1 else 8765)
    else:
        smoke = args[:1] == ["--smoke"]
        run_app(smoke, args[1] if smoke and len(args) > 1 else None)


if __name__ == "__main__":
    main()
