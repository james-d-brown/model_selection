"""
Choose, for each calibration basin, the best of the CAMELS SAC-SMA/Snow-17
calibration runs (Newman et al., 2015) and extract its files.

Reads a CAMELS model-output archive in place
(basin_timeseries_v1p2_modelOutput_nldas.zip, the forcing of the true flows,
or the daymet or maurer archive). For each basin in the list and
each of its calibration runs (<gauge>_<run>_model_output.txt), scores the
simulated flow (MOD_RUN) against the observed flow (OBS_RUN, missing values
negative) by the Nash-Sutcliffe efficiency over the calibration period
(1 October 1980 to 30 September 1995) and the validation period (1 October
1995 to 30 September 2010), as in the CAMELS summary plots. The best run is
the one with the highest calibration-period score, the period it was fitted
to. Its parameters, simulated output and soil states are written to OUT, with
the basin's CAMELS summary plot; OUT/runs.csv lists every run's scores.

Usage, from the repository root:
  python -m validation.select_runs --archive basin_timeseries_v1p2_modelOutput_nldas.zip \
      --basins scripts/validation/final_basins.csv --out sacsma_runs_nldas
"""
from __future__ import annotations

import argparse
import io
import os
import re
import zipfile

import numpy as np
import pandas as pd

CAL = ("1980-10-01", "1995-09-30")
VAL = ("1995-10-01", "2010-09-30")


def nse(o, s):
    m = np.isfinite(o) & np.isfinite(s)
    o, s = o[m], s[m]
    return float(1 - ((s - o) ** 2).sum() / ((o - o.mean()) ** 2).sum()) if o.size > 365 else np.nan


def score(text):
    d = pd.read_csv(io.StringIO(text), sep=r"\s+")
    date = pd.to_datetime(dict(year=d.YR, month=d.MNTH, day=d.DY))
    obs = d.OBS_RUN.where(d.OBS_RUN >= 0).to_numpy(float)
    sim = d.MOD_RUN.to_numpy(float)
    out = {}
    for name, (a, b) in (("cal", CAL), ("val", VAL)):
        k = ((date >= a) & (date <= b)).to_numpy()
        out[f"nse_{name}"] = nse(obs[k], sim[k])
        out[f"bias_{name}"] = float(np.nanmean(sim[k][np.isfinite(obs[k])]) / np.nanmean(obs[k])) if k.any() else np.nan
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", required=True)
    ap.add_argument("--basins", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    select(a.archive, pd.read_csv(a.basins, dtype={"gauge_id": str}).gauge_id.tolist(), a.out)


def select(archive, gauges, out):
    """Write each basin's best calibration run (module docstring) to out, with out/runs.csv."""
    os.makedirs(out, exist_ok=True)
    z = zipfile.ZipFile(archive)
    names = [n for n in z.namelist() if not n.startswith("__MACOSX") and "/._" not in n]
    rows = []
    for g in gauges:
        outputs, seen = [], set()
        for n in sorted(n for n in names if re.search(rf"/{g}_(\d+)_model_output\.txt$", n)):
            if os.path.basename(n) not in seen:                  # the archive holds some basins more than once
                seen.add(os.path.basename(n))
                outputs.append(n)
        if not outputs:
            print(f"{g}: no runs in the archive")
            continue
        for n in outputs:
            run = re.search(rf"/{g}_(\d+)_model_output\.txt$", n).group(1)
            rows.append(dict(gauge_id=g, run=run, member=n, **score(z.read(n).decode())))
        best = max((r for r in rows if r["gauge_id"] == g), key=lambda r: -np.inf if np.isnan(r["nse_cal"]) else r["nse_cal"])
        for r in rows:
            if r["gauge_id"] == g:
                r["best"] = r is best
        stem = best["member"].replace("_model_output.txt", "")
        for suffix in ("_model_output.txt", "_model_parameters.txt", "_model_soil_state_output.txt"):
            member = stem + suffix
            if member in names:
                with open(os.path.join(out, os.path.basename(member)), "wb") as f:
                    f.write(z.read(member))
        plot = [n for n in names if n.endswith(f"/{g}_summary_best_calib.png")]
        if plot:
            with open(os.path.join(out, os.path.basename(plot[0])), "wb") as f:
                f.write(z.read(plot[0]))
        print(f"{g}: {len(outputs)} runs; best run {best['run']} (calibration NSE {best['nse_cal']:.3f}, "
              f"validation NSE {best['nse_val']:.3f})", flush=True)
    pd.DataFrame(rows).drop(columns="member").round(4).to_csv(os.path.join(out, "runs.csv"), index=False)
    print(f"wrote {out}/runs.csv")


if __name__ == "__main__":
    main()
