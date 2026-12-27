import pyarrow.parquet as pq

from flyover.tracks import load_nodes
from flyover.warm import BEGIN, _flights


def test_a_time_without_flights_gives_no_aircraft(tmp_path):
    path = tmp_path / "flights.parquet"
    pq.write_table(_flights(), path)
    assert len(load_nodes([path], BEGIN)) > 0
    assert len(load_nodes([path], BEGIN, between=(-5000, -4000))) == 0
