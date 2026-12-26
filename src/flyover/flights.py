"""Flight days on this computer: which ones a search needs, fetching them, and cutting out the part to search.

Days come from adsb.lol's free daily archives on GitHub (ODbL). An archive is read as a stream and only
points low enough to be heard are kept, so the 2 to 4 GB download is never written to disk.
"""

from __future__ import annotations

import gzip
import http.client
import io
import os
import ssl
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np

ARCHIVE = "https://github.com/adsblol/globe_history_{y}/releases/download/{tag}/{tag}.tar.{part}"
TYPES = "https://raw.githubusercontent.com/wiedehopf/tar1090-db/master/db/icao_aircraft_types2.js"
PARTS = ("aa", "ab", "ac", "ad", "ae")
MAX_DAYS = 3
HEARD = ("P", "U")  # propeller planes and unknown types, the ones the search uses

_sizes: dict = {}


class FlightError(Exception):
    """Something about the flight data the person should know. The message is written for them."""


def home() -> Path:
    if "FLYOVER_HOME" in os.environ:
        return Path(os.environ["FLYOVER_HOME"])
    if sys.platform == "darwin":
        return Path.home() / "Library/Application Support/Flyover"
    if sys.platform == "win32":
        return Path(os.environ["LOCALAPPDATA"]) / "Flyover"
    return Path.home() / ".local/share/flyover"


def terrain_path() -> Path | None:
    """The elevation grid: inside the packaged app, or in the data folder of a checkout."""
    for p in (Path(__file__).parent / "dem_conus.npz", home() / "dem_conus.npz"):
        if p.is_file():
            return p
    return None


def day_path(day: date) -> Path:
    return home() / "tracks" / f"{day}.parquet"


def day_name(day: date) -> str:
    return f"{day:%B} {day.day}, {day.year}"


def days_between(start: datetime, end: datetime) -> list[date]:
    first, last = start.astimezone(UTC).date(), (end - timedelta(seconds=1)).astimezone(UTC).date()
    return [first + timedelta(days=i) for i in range((last - first).days + 1)]


# ---------------------------------------------------------------- network


def _open(url, method="GET", start=0, timeout=30):
    context = ssl.create_default_context()
    if getattr(sys, "frozen", False):  # the packaged app has no system certificate folder to use
        import certifi

        context.load_verify_locations(certifi.where())
    headers = {"User-Agent": "flyover"} | ({"Range": f"bytes={start}-"} if start else {})
    request = urllib.request.Request(url, method=method, headers=headers)
    return urllib.request.urlopen(request, timeout=timeout, context=context)


def _url(day, part):
    return ARCHIVE.format(y=day.year, tag=f"v{day:%Y.%m.%d}-planes-readsb-prod-0", part=part)


def _size(url):
    """Bytes at this address, or 0 when there is nothing there."""
    try:
        with _open(url, "HEAD", timeout=10) as r:
            return int(r.headers["Content-Length"])
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return 0
        raise


def archive_sizes(day: date) -> list[int]:
    """Size of each part of a day's archive. Empty when adsb.lol has not published that day."""
    if day not in _sizes:
        with ThreadPoolExecutor(len(PARTS)) as pool:
            sizes = list(pool.map(lambda p: _size(_url(day, p)), PARTS))
        sizes = sizes[: sizes.index(0)] if 0 in sizes else sizes
        if not sizes:
            return []  # not remembered, because it may be published later
        _sizes[day] = sizes
    return _sizes[day]


class Download(io.RawIOBase):
    """The parts of an archive as one readable stream that survives dropped connections."""

    def __init__(self, day, sizes, tick, open_url=_open, wait=2.0):
        self.day, self.sizes, self.tick, self.open_url, self.wait = day, sizes, tick, open_url, wait
        self.part = self.at = self.done = 0
        self.body = None

    def readable(self):
        return True

    def readinto(self, into):
        failures = 0
        while self.part < len(self.sizes):
            self.tick(self.done / sum(self.sizes))
            if self.at >= self.sizes[self.part]:
                self.part, self.at = self.part + 1, 0
                self._drop()
                continue
            try:
                if self.body is None:
                    self.body = self.open_url(_url(self.day, PARTS[self.part]), start=self.at)
                    if self.at and self.body.status != 206:
                        raise OSError("the server cannot resume")
                n = self.body.readinto(memoryview(into)[: self.sizes[self.part] - self.at])
                if not n:
                    raise OSError("the connection closed early")
            except (OSError, http.client.HTTPException) as e:
                self._drop()
                failures += 1
                if failures == 6:
                    raise FlightError(
                        "The flight data download stopped. Check the internet connection and try again."
                    ) from e
                time.sleep(self.wait * failures)
                continue
            self.at += n
            self.done += n
            return n
        return 0

    def _drop(self):
        if self.body is not None:
            self.body.close()
        self.body = None

    def close(self):
        self._drop()
        super().close()


def fetch(day: date, tick):
    """Download one day and keep the useful part. ``tick(share)`` may raise to cancel."""
    from .aircraft import load_types
    from .ingest import ingest

    out = day_path(day)
    out.parent.mkdir(parents=True, exist_ok=True)
    types, part = home() / "types.json", out.with_suffix(".part")
    try:
        sizes = archive_sizes(day)
        with _open(TYPES) as r:
            table = r.read()
    except OSError as e:
        raise FlightError("The flight data could not be reached. Check the internet connection.") from e
    if not sizes:
        raise FlightError(f"There is no flight data for {day_name(day)}.")
    types.write_bytes(gzip.decompress(table) if table[:2] == b"\x1f\x8b" else table)
    load_types(types)  # a broken table must fail here, not over and over in every worker
    stream = io.BufferedReader(Download(day, sizes, tick), 1 << 20)
    try:
        ingest(stream, types, terrain_path(), part, workers=max(2, min(4, (os.cpu_count() or 2) - 1)))
        part.replace(out)
    except SystemExit as e:  # how ingest says that nothing useful was in the archive
        raise FlightError(f"The flight data for {day_name(day)} has no low aircraft over the US.") from e
    finally:
        stream.close()
        part.unlink(missing_ok=True)


# ---------------------------------------------------------------- the part to search


def cut_out(days, start: datetime, end: datetime, box, heard_only=True):
    """Rows of the saved days inside a time span and a (south, west, north, east) box, one track per aircraft."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    south, west, north, east = (round(x * 1e5) for x in box)
    t, lat, lon = pc.field("t"), pc.field("lat"), pc.field("lon")
    keep = (t >= int(start.timestamp() * 100)) & (t <= int(end.timestamp() * 100))
    keep &= (lat >= south) & (lat <= north) & (lon >= west) & (lon <= east)
    if heard_only:
        keep &= pc.field("cls").isin(HEARD)
    table = pa.concat_tables([pq.read_table(day_path(d), filters=keep) for d in days]).unify_dictionaries()
    table = table.combine_chunks()
    if table.num_rows and len(days) > 1:  # join each flight across midnight
        order = np.lexsort((table["t"].to_numpy(), table["icao"].combine_chunks().indices.to_numpy()))
        table = table.take(pa.array(order))
    return table


def count_aircraft(table) -> int:
    import pyarrow.compute as pc

    return pc.count_distinct(table["icao"].combine_chunks().indices).as_py() if table.num_rows else 0
