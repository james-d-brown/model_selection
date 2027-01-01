"""The real-record runs (study record) read the benchmark file as the constructions' runs read their records: the
observations and the five members, every day kept. A small file written here stands in for the benchmark data."""
import numpy as np
import pandas as pd
import pytest

xr = pytest.importorskip("xarray")
from validation.fully_synthetic import study as S
from validation.fully_synthetic.construction import Construction


def test_record_data_reads_the_observations_and_the_members(tmp_path):
    g = "01139000"
    names = Construction(g).names
    idx = pd.date_range("2000-10-01", periods=40, freq="D")
    rng = np.random.default_rng(0)
    df = pd.DataFrame({n: rng.gamma(2.0, 1.0, len(idx)) for n in names + ["extra_model"]}, index=idx)
    df.loc[idx[5], "QObs"] = np.nan                       # a missing day stays missing
    df.index.name = "time"
    xr.Dataset.from_dataframe(df).to_netcdf(tmp_path / f"{g}_benchmark_models.nc")
    d = S.record_data(str(tmp_path), g)
    assert sorted(d.formulations) == sorted(n for n in names if n != "QObs")
    assert len(d.obs) == 40 and d.obs.isna().sum() == 1
    assert np.allclose(d.formulations["mHm_basin"].to_numpy(), df["mHm_basin"].to_numpy())
