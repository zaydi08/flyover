"""Soft hints about where and when: priors over location and start time."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from .tracks import EARTH_R

SKIP = {"Alaska", "Hawaii", "Puerto Rico"}


class States:
    """State index on a 0.025 degree grid over the contiguous US; -1 is outside."""

    N = 40

    def __init__(self, grid, names):
        self.grid, self.names = grid, list(names)
        lat = np.radians(24 + (np.arange(grid.shape[0]) + 0.5) / self.N)
        cell = (EARTH_R * np.radians(1 / self.N)) ** 2 * np.cos(lat)
        self.area = np.array([(cell[:, None] * (grid == i)).sum() for i in range(len(self.names))])

    @classmethod
    def from_geojson(cls, path):
        from rasterio.features import rasterize
        from rasterio.transform import from_origin

        feats = [f for f in json.load(open(path))["features"] if f["properties"]["name"] not in SKIP]
        n = cls.N
        g = rasterize(
            [(f["geometry"], i) for i, f in enumerate(feats)], out_shape=(26 * n, 59 * n), fill=-1,
            transform=from_origin(-125, 50, 1 / n, 1 / n), dtype="int16",
        )[::-1]  # fmt: skip
        return cls(g, [f["properties"]["name"] for f in feats])

    def __call__(self, lat, lon):
        i = np.floor((np.degrees(lat) - 24) * self.N).astype(int)
        j = np.floor((np.degrees(lon) + 125) * self.N).astype(int)
        ok = (i >= 0) & (i < self.grid.shape[0]) & (j >= 0) & (j < self.grid.shape[1])
        return np.where(ok, self.grid[np.clip(i, 0, self.grid.shape[0] - 1), np.clip(j, 0, self.grid.shape[1] - 1)], -1)


def distance(lat, lon, lat0, lon0):
    return EARTH_R * np.hypot(lat - lat0, (lon - lon0) * np.cos((np.asarray(lat) + lat0) / 2))


@dataclass
class TimeHint:
    """Start time near `centre`, give or take `half` seconds: a bell curve cut off at the edges.

    With flat=True every moment in the window is equally likely, for "sometime that day" and upload dates.
    """

    centre: float
    half: float
    flat: bool = False

    def ln(self, start):
        x = (np.asarray(start) - self.centre) / self.half
        if self.flat:
            return np.where(np.abs(x) <= 1, -np.log(2 * self.half), -np.inf)
        # a normal with sd half/2, cut at +-2 sd (which holds 0.9545)
        return np.where(np.abs(x) <= 1, -2 * x * x - np.log(self.half / 2 * np.sqrt(2 * np.pi) * 0.954500), -np.inf)


@dataclass
class PlaceHint:
    """Either a soft circle or everything in a set of states."""

    states: States
    lat: float = 0.0
    lon: float = 0.0
    radius: float = 0.0
    state: int | None = None

    @property
    def area(self):
        if self.radius:
            return np.pi * self.radius**2
        return self.states.area[self.state] if self.state is not None else self.states.area.sum()

    def ln(self, lat, lon):
        if self.radius:
            x = distance(lat, lon, self.lat, self.lon) / self.radius
            norm = np.log(2 * np.pi * (self.radius / 2) ** 2 * (1 - np.exp(-2)))
            return np.where(x <= 1, -2 * x * x - norm, -np.inf)
        s = self.states(lat, lon)
        ok = s >= 0 if self.state is None else s == self.state
        return np.where(ok, -np.log(self.area), -np.inf)

    def near(self, lat, lon, margin):
        """Mask of points within `margin` metres of anywhere the hint allows, or a little further."""
        if self.radius:
            return distance(lat, lon, self.lat, self.lon) <= self.radius + margin
        inside = self.states.grid >= 0 if self.state is None else self.states.grid == self.state
        n = self.states.N
        dy = int(np.ceil(margin / 111e3 * n)) + 1
        dx = int(np.ceil(margin / 111e3 * n / np.cos(np.radians(50)))) + 1
        inside = np.pad(inside, ((dy, dy), (dx, dx)))
        for axis, reach in ((0, dy), (1, dx)):  # widen the outline by `reach` cells each way
            inside = np.any([np.roll(inside, d, axis) for d in range(-reach, reach + 1)], axis=0)
        inside = inside[dy:-dy, dx:-dx]
        i = np.clip(((np.degrees(lat) - 24) * n).astype(int), 0, inside.shape[0] - 1)
        j = np.clip(((np.degrees(lon) + 125) * n).astype(int), 0, inside.shape[1] - 1)
        return inside[i, j]
