"""python -m flyover.audio info|cuts|find_flyovers|trace FILE"""

import argparse
import json
import sys

from .extract import AudioError
from .session import AudioSession


def main() -> int:
    p = argparse.ArgumentParser(prog="python -m flyover.audio")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("info", "cuts", "find_flyovers"):
        sub.add_parser(name).add_argument("file")
    t = sub.add_parser("trace", help="trace the curve inside a box")
    t.add_argument("file")
    for name in ("t_start_s", "t_end_s", "f_low_hz", "f_high_hz"):
        t.add_argument(name, type=float)
    a = p.parse_args()
    try:
        s = AudioSession(a.file)
        out = s.trace(vars(a)) if a.cmd == "trace" else getattr(s, a.cmd)()
    except AudioError as e:
        print(e, file=sys.stderr)
        return 1
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
