"""The yearly USGS cache (io.usgs, cache_dir): a second request is served from the cache, a year with no
data is cached as empty, and a year that has not ended is fetched again."""
import os
import sys
import types

import numpy as np
import pandas as pd
import pytest

from model_selection.io import usgs


@pytest.fixture
def fake_api(monkeypatch):
    """Hourly values over 2000-2003 and from the start of the current year; nothing in 2001. Records each
    call's window."""
    calls = []
    now = pd.Timestamp.now(tz="UTC").floor("h")
    times = pd.date_range("2000-01-01", "2004-01-01", freq="h", tz="UTC", inclusive="left").append(
        pd.date_range(pd.Timestamp(year=now.year, month=1, day=1, tz="UTC"), now, freq="h"))
    record = pd.Series(np.arange(len(times), dtype=float), index=times)
    record = record[record.index.year != 2001]

    def fetch(_module, _loc, _param, c_start, c_end):
        calls.append((c_start, c_end))
        s = record[(record.index >= c_start) & (record.index <= c_end)]
        return s if len(s) else None

    monkeypatch.setattr(usgs, "_fetch_usgs_chunk", fetch)
    monkeypatch.setitem(sys.modules, "dataretrieval", types.SimpleNamespace(waterdata=None))
    monkeypatch.setenv("API_USGS_PAT", "test")
    return calls, record


def test_a_second_request_is_served_from_the_cache(fake_api, tmp_path):
    calls, record = fake_api
    first = usgs.pull_usgs_obs("01139000", "2000-06-01", "2003-06-01", cache_dir=str(tmp_path))
    n = len(calls)
    second = usgs.pull_usgs_obs("01139000", "2000-06-01", "2003-06-01", cache_dir=str(tmp_path))
    assert n > 0 and len(calls) == n
    pd.testing.assert_series_equal(first, second)
    expected = record[(record.index >= "2000-06-01") & (record.index <= "2003-06-01")]
    np.testing.assert_array_equal(first.to_numpy(), expected.to_numpy())
    assert sorted(os.listdir(tmp_path / "01139000")) == [f"00060_{y}.parquet" for y in (2000, 2001, 2002, 2003)]


def test_a_year_without_data_is_cached_as_empty(fake_api, tmp_path):
    calls, _ = fake_api
    usgs.pull_usgs_obs("01139000", "2001-01-01", "2002-12-31", cache_dir=str(tmp_path))
    n = len(calls)
    with pytest.raises(ValueError, match="No rows"):
        usgs.pull_usgs_obs("01139000", "2001-02-01", "2001-03-01", cache_dir=str(tmp_path))
    assert len(calls) == n


def test_the_current_year_is_fetched_again(fake_api, tmp_path):
    calls, _ = fake_api
    year = pd.Timestamp.now(tz="UTC").year
    start = f"{year}-01-01"
    usgs.pull_usgs_obs("01139000", start, pd.Timestamp.now(tz="UTC"), cache_dir=str(tmp_path))
    n = len(calls)
    usgs.pull_usgs_obs("01139000", start, pd.Timestamp.now(tz="UTC"), cache_dir=str(tmp_path))
    assert len(calls) > n
    assert not (tmp_path / "01139000" / f"00060_{year}.parquet").exists()
