from datetime import date

import pytest

from flyover import flights

DAY = date(2024, 4, 6)


@pytest.mark.parametrize(
    ("there", "want"),
    [
        ({".parquet": 5, ".tar.aa": 7}, [".parquet"]),
        ({".tar": 9}, [".tar"]),  # days under 2 GB are one file
        ({".tar.aa": 7, ".tar.ab": 3}, [".tar.aa", ".tar.ab"]),
        ({}, []),
    ],
)
def test_source_finds_every_way_a_day_is_published(monkeypatch, there, want):
    monkeypatch.setattr(flights, "_sizes", {})
    monkeypatch.setattr(flights, "_size", lambda url: next((n for end, n in there.items() if url.endswith(end)), 0))
    got = flights.source(DAY)
    assert [any(u.endswith(w) for u in got) for w in want] == [True] * len(want)
    assert len(got) == len(want)
