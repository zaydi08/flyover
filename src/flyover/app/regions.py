"""Turn candidate-cell probabilities into the 50% and 90% regions on the map."""

LEVELS = (0.5, 0.9)


def credible_levels(probabilities, spread=0.0):
    """For each cell, the smallest region (as a share of belief) that includes it.

    Cells are taken from most to least likely. Equal cells share one level, so
    the regions do not depend on the order the engine listed them in.

    ``spread`` is belief that lies thinly over the whole area rather than in any cell. It
    counts toward the total, so weak evidence can leave no 90% region among the cells.
    """
    total = sum(probabilities) + spread
    if not probabilities or sum(probabilities) <= 0 or min(probabilities) < 0:
        raise ValueError("cell probabilities must be non-negative and not all zero")
    order = sorted(range(len(probabilities)), key=lambda i: -probabilities[i])
    levels, running, i = [0.0] * len(order), 0.0, 0
    while i < len(order):
        j = i
        while j < len(order) and probabilities[order[j]] == probabilities[order[i]]:
            j += 1
        before = running / total
        running += sum(probabilities[k] for k in order[i:j])
        for k in order[i:j]:
            levels[k] = before
        i = j
    return levels


def add_regions(result):
    """Attach a level to every cell, and the size of each region.

    A region's ``area_km2`` is None when the cells do not hold that much belief. The
    engine's own sizes win when it gives them, because it may only list a sample of cells.
    """
    cells, spread = result.get("cells") or [], result.get("spread") or 0.0
    if not cells:
        return {**result, "regions": []}
    probabilities = [c[2] for c in cells]
    levels = credible_levels(probabilities, spread)
    held = sum(probabilities) / (sum(probabilities) + spread)
    cell_km2 = (result["cell_m"] / 1000) ** 2
    regions = []
    for q in LEVELS:
        # A cell belongs to a region while the belief ahead of it is below that level.
        counted = sum(1 for v in levels if v < q) * cell_km2 if held >= q else None
        given = result.get(f"area{round(q * 100)}_km2")
        regions.append({"level": q, "area_km2": counted if given is None else given})
    return {
        **result,
        "cells": [[*c[:3], round(v, 5)] for c, v in zip(cells, levels, strict=True)],
        "regions": regions,
    }
