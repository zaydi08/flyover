import pytest

from flyover.app.regions import add_regions, credible_levels


def test_levels_accumulate_from_the_most_likely():
    assert credible_levels([0.1, 0.6, 0.3]) == pytest.approx([0.9, 0.0, 0.6])


def test_equal_cells_share_a_level():
    assert credible_levels([0.25] * 4) == [0, 0, 0, 0]


def test_unnormalised_scores_work():
    assert credible_levels([1, 6, 3]) == pytest.approx([0.9, 0.0, 0.6])


@pytest.mark.parametrize("bad", [[], [0, 0], [1, -1, 3]])
def test_bad_probabilities_are_refused(bad):
    with pytest.raises(ValueError):
        credible_levels(bad)


def test_regions_hold_at_least_their_share():
    p = [0.4, 0.3, 0.15, 0.1, 0.05]
    r = add_regions({"cell_m": 200, "cells": [[0, i, v] for i, v in enumerate(p)]})
    for _region, share in zip(r["regions"], (0.5, 0.9), strict=True):
        inside = sum(c[2] for c in r["cells"] if c[3] < share)
        assert inside >= share
    assert [x["area_km2"] for x in r["regions"]] == pytest.approx([0.08, 0.16])


def test_no_cells_means_no_regions():
    assert add_regions({"cell_m": 200, "cells": []})["regions"] == []


def test_spread_belief_can_leave_no_90_percent_region():
    r = add_regions({"cell_m": 1000, "cells": [[0, 0, 0.6], [0, 1, 0.1]], "spread": 0.3})
    assert [x["area_km2"] for x in r["regions"]] == [1, None]


def test_engine_areas_win():
    r = add_regions({"cell_m": 1000, "cells": [[0, 0, 1.0]], "area50_km2": 3, "area90_km2": 8})
    assert [x["area_km2"] for x in r["regions"]] == [3, 8]
