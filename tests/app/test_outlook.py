import pytest

from flyover.app.outlook import outlook

VERDICT = {("1 min", "50 km"): "works", ("2 h", "state"): "shaky", ("6 h", "contiguous US"): "fails"}
TABLE = {
    "simulated": True,
    "cells": [
        {"flyovers": n, "time": t, "place": p, "verdict": VERDICT.get((t, p), f"{t}/{p}")}
        for n in (2, 1)
        for t in ("1 min", "30 min", "2 h", "6 h")
        for p in ("50 km", "state", "contiguous US")
    ],
}


def ask(hours, area):
    return outlook({"hours": hours, "area": {"area_km2": area}}, TABLE)


@pytest.mark.parametrize(
    "hours, area, verdict",
    [
        (2 / 60, 7854, "works"),
        (4, 145_728, "shaky"),
        (3, 60_000, "shaky"),  # between rows: the wider one counts
        (12, 7_800_000, "fails"),
    ],
)
def test_hints_map_to_the_next_wider_row(hours, area, verdict):
    r = ask(hours, area)
    assert r["verdicts"] == [(1, verdict), (2, verdict)]
    assert not r["beyond"]


@pytest.mark.parametrize("hours, area", [(24, 7854), (4, None), (4, 9_300_000)])
def test_wider_than_tested_is_said(hours, area):
    assert ask(hours, area)["beyond"]


def test_no_table_means_no_claim(monkeypatch):
    monkeypatch.setattr("flyover.app.outlook.table", lambda: None)
    assert outlook({"hours": 4, "area": {"area_km2": 7854}}) is None
