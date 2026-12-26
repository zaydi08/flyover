"""Tables for results/real from the rows experiments/real.py wrote.

python experiments/real_table.py results/real/*.jsonl > results/real/table.md
"""

import json
import sys
from collections import defaultdict
from pathlib import Path


def kind(r):
    if not r["said"]:
        return "no answer"
    if r["shift"]:  # the flights are from another time, so no place can be right
        return "wrong"
    return "right" if r["km"] <= max(1.0, r["radius"]) else "wrong"


def main():
    print("# Real recordings\n")
    print(
        "One-hour public recordings (Eclipse Soundscapes, April 2024) at known places. Right: the true place is inside"
    )
    print("the stated radius, or within 1 km. With flights from a wrong time, every named place is wrong.\n")
    for path in map(Path, sys.argv[1:]):
        rows = [json.loads(x) for x in path.open()]
        print(f"## {path.stem}\n\n| Place hint | Start time | Flights | Recordings | Right | Wrong | No answer |")
        print("|---|---|---|---|---|---|---|")
        groups = defaultdict(list)
        for r in rows:
            groups[r["place"], r["minutes"], bool(r["shift"])].append(kind(r))
        for (place, minutes, shifted), k in sorted(groups.items()):
            n = [k.count(x) for x in ("right", "wrong", "no answer")]
            when = "wrong time" if shifted else "right time"
            print(f"| {place} | ± {minutes:g} min | {when} | {len(k)} | {n[0]} | {n[1]} | {n[2]} |")
        named = [r for r in rows if r["said"]]
        if named:
            print(
                "\n| Recording | Place hint | Start time | Shifted by | Error | Stated radius | Planes matched | Luck |"
            )
            print("|---|---|---|---|---|---|---|---|")
            for r in named:
                print(f"| [{r['recording']}](https://zenodo.org/records/{r['recording']}) | {r['place']} | "
                      f"± {r['minutes']:g} min | {r['shift']:g} h | {r['km']} km | {r['radius']} km | "
                      f"{r['planes']} of {r['heard']} | {r['luck']} |")  # fmt: skip
        print()


if __name__ == "__main__":
    main()
