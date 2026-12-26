"""Download and prepare everything M0 needs: terrain, aircraft types, state outlines, flight days.

Flight days are streamed straight into Parquet; the 3 to 4 GB archives are never written to disk.
"""

from __future__ import annotations

import argparse
import gzip
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

TYPES = "https://raw.githubusercontent.com/wiedehopf/tar1090-db/master/db/icao_aircraft_types2.js"
STATES = "https://raw.githubusercontent.com/PublicaMundi/MappingAPI/master/data/geojson/us-states.json"
DAY = "https://github.com/adsblol/globe_history_{y}/releases/download/{t}/{t}.{s}"
DEM = "https://copernicus-dem-90m.s3.amazonaws.com/{n}/{n}.tif"


def open_url(url: str, tries=6):
    """urlopen that waits out busy servers. A 404 is raised straight away."""
    for n in range(tries):
        try:
            return urllib.request.urlopen(url, timeout=120)
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or n == tries - 1:
                raise
        except urllib.error.URLError:
            if n == tries - 1:
                raise
        time.sleep(5 * 2**n)


def get(url: str) -> bytes:
    with open_url(url) as r:
        return r.read()


def terrain(out: Path, n=120, lat=(24, 50), lon=(-125, -66)):
    import rasterio
    from rasterio.enums import Resampling

    os.environ["GDAL_DISABLE_READDIR_ON_OPEN"] = "EMPTY_DIR"
    z = np.zeros(((lat[1] - lat[0]) * n, (lon[1] - lon[0]) * n), "float32")

    def tile(a):
        name = f"Copernicus_DSM_COG_30_N{a[0]:02d}_00_W{-a[1]:03d}_00_DEM"
        for attempt in range(3):
            try:
                with rasterio.open(DEM.format(n=name)) as r:
                    return a, r.read(1, out_shape=(n, n), resampling=Resampling.average)
            except rasterio.errors.RasterioIOError as e:
                if "404" in str(e):  # tiles that are all sea do not exist
                    return a, None
                if attempt == 2:
                    raise

    with ThreadPoolExecutor(24) as ex:
        for (la, lo), t in ex.map(tile, [(a, o) for a in range(*lat) for o in range(*lon)]):
            if t is not None:
                i, j = (la - lat[0]) * n, (lo - lon[0]) * n
                z[i : i + n, j : j + n] = t[::-1]
    np.savez_compressed(out, z=np.round(z).astype("int16"), la0=lat[0], lo0=lon[0], n=n)


def day(d: str, data: Path, classes: str):
    out = data / "tracks" / f"{d}.parquet"
    if out.exists():
        return
    tag = f"v{d.replace('-', '.')}-planes-readsb-prod-0"
    cmd = [sys.executable, "-m", "flyover.ingest", "--types", str(data / "aux/types.json"),
           "--terrain", str(data / "aux/dem_conus.npz"), "--out", str(out), "--classes", classes]  # fmt: skip
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    found = False
    for s in ("tar.aa", "tar.ab", "tar.ac", "tar.ad", "tar"):
        if s == "tar" and found:  # only days under 2 GB are a single file
            break
        try:
            r = open_url(DAY.format(y=d[:4], t=tag, s=s))
        except urllib.error.HTTPError as e:
            if e.code != 404 or s == "tar":
                p.kill()
                raise
            continue
        found = True
        left = int(r.headers["Content-Length"])
        while chunk := r.read(1 << 20):
            p.stdin.write(chunk)
            left -= len(chunk)
        if left:  # a dropped connection looks like a normal end of file
            p.kill()
            raise SystemExit(f"download of {tag}.{s} stopped {left} bytes early")
    p.stdin.close()
    if p.wait():
        raise SystemExit(f"could not read {d}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--days", nargs="+", required=True)
    p.add_argument("--classes", default="PHJU", help="aircraft classes to keep: propeller, helicopter, jet, unknown")
    a = p.parse_args()
    (a.data / "aux").mkdir(parents=True, exist_ok=True)
    (a.data / "tracks").mkdir(exist_ok=True)
    types = get(TYPES)
    (a.data / "aux/types.json").write_bytes(gzip.decompress(types) if types[:2] == b"\x1f\x8b" else types)
    (a.data / "aux/states.json").write_bytes(get(STATES))
    if not (a.data / "aux/dem_conus.npz").exists():
        terrain(a.data / "aux/dem_conus.npz")
    for d in a.days:
        day(d, a.data, a.classes)


if __name__ == "__main__":
    main()
