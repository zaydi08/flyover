"""Ground elevation on a coarse regular grid (Copernicus GLO-90 averaged to 30 arc-seconds)."""

from __future__ import annotations

import numpy as np
from numba import njit


class Terrain:
    def __init__(self, z, lat0: float, lon0: float, n: int):
        self.z = np.asarray(z, dtype=np.float32)
        self.lat0, self.lon0, self.n = float(lat0), float(lon0), int(n)

    @classmethod
    def load(cls, path):
        f = np.load(path)
        return cls(f["z"], f["la0"], f["lo0"], f["n"])

    @classmethod
    def flat(cls, height: float = 0.0):
        return cls(np.full((26, 59), height, np.float32), 24, -125, 1)

    @property
    def args(self):
        return self.z, self.lat0, self.lon0, self.n

    def __call__(self, lat, lon):
        return elevations(np.atleast_1d(lat).astype(float), np.atleast_1d(lon).astype(float), *self.args)


@njit(cache=True)
def elevation(lat, lon, z, lat0, lon0, n):
    """Bilinear lookup in degrees; clamps at the edge of the grid."""
    a = min(max((lat - lat0) * n - 0.5, 0.0), z.shape[0] - 1.001)
    b = min(max((lon - lon0) * n - 0.5, 0.0), z.shape[1] - 1.001)
    i, j = int(a), int(b)
    a -= i
    b -= j
    return (z[i, j] * (1 - b) + z[i, j + 1] * b) * (1 - a) + (z[i + 1, j] * (1 - b) + z[i + 1, j + 1] * b) * a


@njit(cache=True)
def elevations(lat, lon, z, lat0, lon0, n):
    out = np.empty(len(lat))
    for k in range(len(lat)):
        out[k] = elevation(lat[k], lon[k], z, lat0, lon0, n)
    return out
