"""The sizes of the FS structures' additive errors (docs/methods.md, G.5.3 Structures for the search), measured on
the semi-synthetic structures (validation.c11.structures) in each basin: the correlation of each formulation's
component with its true component, on the analysis scale (the square root of flow) after the seasonal mean (the
calendar-day mean over the record) is removed, averaged over realizations.

- fractional_rho[c]: the fractional member's component (its own degraded rerun) with the true component c.
- shared_rho[c]: the shared-errors specialist's own component (the true component times the common factor) with
  the true component c.

The FS structures set each additive error's size from these (fs_structures.additive_sd). Runs the model, so it
runs in the container: python -m validation fs_sizes [--root ROOT] [--seeds N]; writes
selection_output/small_scale_study/setup/fs_sizes.csv (one row per basin, the correlations as JSON). Copy it to
validation/synthetic/data/fs_sizes.csv (a few lines of text, committed), which the FS runs and their known answers read,
so that they run on any machine without setup.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

COMPONENTS = ("fast", "inter", "base")


def anomaly_corr(x, y, dates):
    """The correlation of sqrt(x) and sqrt(y) after each one's calendar-day mean is removed."""
    from model_selection.preprocessing.seasonal import calendar_day
    d = calendar_day(pd.DatetimeIndex(dates))
    a, b = np.sqrt(np.clip(x, 0, None)), np.sqrt(np.clip(y, 0, None))
    ok = np.isfinite(a) & np.isfinite(b)
    a, b, d = a[ok], b[ok], d[ok]
    am = a - pd.Series(a).groupby(d).transform("mean").to_numpy()
    bm = b - pd.Series(b).groupby(d).transform("mean").to_numpy()
    if am.std() == 0 or bm.std() == 0:
        return float("nan")
    return float(np.corrcoef(am, bm)[0, 1])


def measure(b, sizes, seeds, years):
    """{"fractional_rho": {c: rho}, "shared_rho": {c: rho}} for one basin (module docstring)."""
    from validation.c11.structures import structure
    out = {"fractional_rho": {c: [] for c in COMPONENTS}, "shared_rho": {c: [] for c in COMPONENTS}}
    for seed in seeds:
        for name, key, pick in (("fractional", "fractional_rho", lambda p: p["fractional"]),
                                ("shared_errors", "shared_rho", lambda p: p["comp"])):
            parts = {}
            data, _ = structure(b, seed, name, years=years, sizes=sizes, parts=parts)
            dates = data.obs.index
            true = b.truth.reindex(dates)
            for c, v in pick(parts).items():
                out[key][c].append(anomaly_corr(np.asarray(v), true[c].to_numpy(), dates))
    return {k: {c: float(np.nanmean(v)) for c, v in d.items() if v and np.any(np.isfinite(v))}
            for k, d in out.items()}


def main(argv=None):
    import argparse
    from model_selection.batch import read
    from validation.small_scale_study import BASINS, EXE, YEARS, paths
    from validation.truth import Basin
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=os.environ.get("ROOT", "/work"))
    ap.add_argument("--exe", default=EXE)
    ap.add_argument("--basins", default=",".join(BASINS))
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args(argv)
    p = paths(a.root)
    sz = read(p["sizes"], ["basin", "sizes", "margins", "minutes", "error", "trace"])
    sz["basin"] = sz.basin.astype(str).str.zfill(8)
    sz = sz.set_index("basin")
    rows = []
    for g in a.basins.split(","):
        b = Basin(a.exe, p["runs"], p["daily"], g)
        r = measure(b, json.loads(sz.loc[g, "sizes"]), range(1, a.seeds + 1), YEARS)
        rows.append({"basin": g, "fractional_rho": json.dumps(r["fractional_rho"]),
                     "shared_rho": json.dumps(r["shared_rho"])})
        print(g, r, flush=True)
    out = os.path.join(p["setup"], "fs_sizes.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
