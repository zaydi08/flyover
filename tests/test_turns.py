"""Measuring several planes at once, with numba's own thread pool. It is the only one in the Mac app, and it ends the
process when two threads use it together, so this runs in a process of its own."""

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
MANY = """
import sys, threading, wave
import numpy as np
from flyover import api, warm
from flyover.audio import AudioSession

rate = 12000
with wave.open(sys.argv[1], "wb") as w:
    w.setparams((1, 2, rate, 0, "NONE", ""))
    w.writeframes((np.random.default_rng(0).normal(0, 3000, 90 * rate)).astype("<i2").tobytes())
session, answers = AudioSession(sys.argv[1]), []
boxes = [{"kind": "jet", "t_start_s": 10 + i, "t_end_s": 70 + i, "f_low_hz": 950, "f_high_hz": 2000} for i in range(11)]
work = [lambda b=b: session.trace(b) for b in boxes] + [session.find_flyovers, warm.compile_all]
threads = [threading.Thread(target=lambda w=w: answers.append(w())) for w in work]
[t.start() for t in threads]
[t.join() for t in threads]
import numba
print(numba.threading_layer(), len(answers))
"""


def test_eleven_planes_a_search_and_the_finder_at_once(tmp_path):
    env = {**os.environ, "FLYOVER_HOME": str(ROOT / "tests/data"), "NUMBA_THREADING_LAYER": "workqueue"}
    run = subprocess.run([sys.executable, "-c", MANY, str(tmp_path / "a.wav")], env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[:2000]
    assert run.stdout.split() == ["workqueue", "13"]


def test_all_code_that_uses_every_core_takes_its_turn():
    found = 0
    for path in (ROOT / "src/flyover").rglob("*.py"):
        for before in re.findall(r"^(.*)\n@njit\(.*parallel=True.*\)$", path.read_text(), re.M):
            assert before == "@in_turn", path
            found += 1
    assert found >= 11
