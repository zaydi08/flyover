"""Compiling ahead of the first search."""

import os
import subprocess
import sys
from pathlib import Path

from flyover import warm

DATA = Path(__file__).parent / "data"


def test_the_made_up_search_finds_its_listener(monkeypatch):
    monkeypatch.setenv("FLYOVER_HOME", str(DATA))
    result = warm.compile_all()
    best = result["spots"][0]
    assert abs(best["lat"] - warm.LAT) < 0.003 and abs(best["lon"] - warm.LON) < 0.003
    assert sum(c["matched"] for c in result["evidence"]) == 3


def test_the_made_up_sound_has_a_plane_every_finder_can_follow():
    assert warm.compile_listening() >= 2


def test_it_compiles_all_that_a_real_search_needs(tmp_path):
    env = {**os.environ, "FLYOVER_HOME": str(DATA), "NUMBA_CACHE_DIR": str(tmp_path)}
    run = lambda code: subprocess.run([sys.executable, "-c", code], env=env, check=True)  # noqa: E731
    run("from flyover import warm\nif __name__ == '__main__': warm._run(str(warm._marker()))")
    before = {p.name for p in tmp_path.rglob("*.nbc")}
    assert before
    saved = str(DATA / "search.json")
    run(
        "import json\nfrom flyover import api\n"
        f"s = json.load(open({saved!r}))\n"
        "if __name__ == '__main__': api.locate(s['request'], s['flyovers'], lambda *_: None, True)"
    )
    run("from flyover import warm\nwarm.compile_listening()")
    assert {p.name for p in tmp_path.rglob("*.nbc")} == before


def test_it_runs_once_per_build(monkeypatch, tmp_path):
    monkeypatch.delenv("NUMBA_CACHE_DIR", raising=False)
    assert warm.start() is None  # run from source, numba keeps its results itself
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(tmp_path))
    warm._marker().touch()
    assert warm.start() is None
