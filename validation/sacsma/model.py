"""
Run the Snow17SacUH build (build_model.py) for one basin and read its output (daily step).

run_model() writes the forcing, parameters and control file to a work folder, runs the executable and
returns a daily DataFrame: the model's air temperature, snow water equivalent, rain plus melt, PET, actual
ET, the six SAC-SMA storages, the routed flow (mm/day) and its routed components fast, inter and base
(mm/day), which add up to the flow. A work folder it creates is removed after the run.

check() is the reproduction test against the CAMELS benchmark: it runs one basin's selected calibration
run on its CAMELS NLDAS forcing and PET, from CAMELS's own soil states at the start of each segment
(1 October 1980 and 1 October 1995, where the CAMELS series restarts), and compares with the CAMELS
simulation. The study's setup step runs it for every basin.

On Windows, an executable path without .exe is taken to be a Linux build and is run inside WSL.
(Copied from scripts/validation/sacsma/model.py, without the hourly checks.)
"""
from __future__ import annotations

import argparse
import glob
import os
import subprocess
import tempfile

import numpy as np
import pandas as pd

SAC = ["uztwm", "uzfwm", "lztwm", "lzfpm", "lzfsm", "adimp", "uzk", "lzpk", "lzsk", "zperc", "rexp", "pctim",
       "pfree", "riva", "side", "rserv"]
SNOW = ["scf", "mfmax", "mfmin", "uadj", "si", "pxtemp", "nmf", "tipm", "mbase", "plwhc", "daygm"] + \
       [f"adc{i}" for i in range(1, 12)]
STATES = ["uztwc", "uzfwc", "lztwc", "lzfsc", "lzfpc", "adimc"]


def wsl_path(path):
    """A Windows path as WSL sees it: D:\\a\\b -> /mnt/d/a/b."""
    p = os.path.abspath(path).replace("\\", "/")
    if len(p) > 1 and p[1] == ":":
        p = f"/mnt/{p[0].lower()}{p[2:]}"
    return p


def in_wsl(exe):
    """Whether exe is a Linux build to run through WSL: on Windows, a file without .exe."""
    return os.name == "nt" and not exe.lower().endswith(".exe")


def read_params(path):
    return {k: float(v) for k, v in (l.split() for l in open(path) if l.strip())}


def run_model(exe, gid, params, forcing, lat, elev, area_km2, init=None, work=None):
    """Daily: forcing indexed by date with prcp (mm/day), tmax, tmin (C), pet (mm/day), run with the
    daily executable. Hourly: forcing indexed by hour, 24 rows per day from hour 0, with prcp (mm/h),
    tair (C), pet (mm/h), run with the hourly executable; flows and components are then mm/h.
    init: starting storages (mm) and swe, else the code's defaults."""
    own = work is None
    work = work or tempfile.mkdtemp(prefix=f"sac_{gid}_")
    try:
        return _run(exe, gid, params, forcing, lat, elev, area_km2, init, work)
    finally:
        if own:                       # thousands of runs would otherwise fill the disk
            import shutil
            shutil.rmtree(work, ignore_errors=True)


def _run(exe, gid, params, forcing, lat, elev, area_km2, init, work):
    os.makedirs(os.path.join(work, "out"), exist_ok=True)
    d = forcing.index
    hourly = "tair" in forcing
    if hourly and (len(d) % 24 or d[0].hour != 0):
        raise ValueError("hourly forcing must hold whole days, from hour 0")
    tmax = forcing.tair if hourly else forcing.tmax
    tmin = forcing.tair if hourly else forcing.tmin
    pd.DataFrame({"year": d.year, "mo": d.month, "dy": d.day, "hr": d.hour if hourly else 12,
                  "prcp_mm": forcing.prcp.to_numpy(),
                  "tmax_degC": tmax.to_numpy(), "tmin_degC": tmin.to_numpy(),
                  "pet_mm": forcing.pet.to_numpy()}).to_csv(os.path.join(work, f"forcing.{gid}"), sep=" ",
                                                            index=False, float_format="%.6f")
    with open(os.path.join(work, "sac.txt"), "w") as o:
        o.write(f"hru_id {gid}\nhru_area {area_km2:.4f}\n" + "".join(f"{k} {params[k]}\n" for k in SAC))
    with open(os.path.join(work, "snow.txt"), "w") as o:
        o.write(f"hru_id {gid}\nlatitude {lat}\nelev {elev}\n" + "".join(f"{k} {params[k]}\n" for k in SNOW))
    with open(os.path.join(work, "uh.txt"), "w") as o:
        o.write(f"hru_id {gid}\nunit_shape {params['unit_shape']}\nunit_scale {params['unit_scale']}\n")
    st = dict(swe=0.0, uztwc=25.0, uzfwc=25.0, lztwc=25.0, lzfsc=50.0, lzfpc=50.0, adimc=5.0)
    st.update(init or {})
    w = wsl_path(work) if in_wsl(exe) else work.replace("\\", "/")
    nl = [f'main_id = "{gid}"', "n_hrus = 1", f'forcing_root = "{w}/forcing."', f'output_root = "{w}/out/wbvars."',
          f'sac_param_file = "{w}/sac.txt"', f'snow17_param_file = "{w}/snow.txt"', f'uh_param_file = "{w}/uh.txt"',
          "output_hrus = 1", f"start_year = {d[0].year}", f"start_month = {d[0].month}", f"start_day = {d[0].day}",
          f"end_year = {d[-1].year}", f"end_month = {d[-1].month}", f"end_day = {d[-1].day}",
          *(f"init_{k} = {st[k]}" for k in ("swe", *STATES)), "warm_start_run = 0", "write_states = 0",
          *(f'{k} = "x"' for k in ("snow_state_in_root", "sac_state_in_root", "uh_state_in_root",
                                   "snow_state_out_root", "sac_state_out_root", "uh_state_out_root"))]
    with open(os.path.join(work, "namelist"), "w") as o:
        o.write("&INIT_CONTROL\n" + "\n".join(nl) + "\n/\n")
    if in_wsl(exe):         # a Linux build, run inside WSL (see build_model.py)
        cmd = ["wsl", "-e", wsl_path(exe), wsl_path(os.path.join(work, "namelist"))]
    else:
        cmd = [os.path.abspath(exe), os.path.join(work, "namelist")]
    # Its own process group on Windows, so that Ctrl+C in the console reaches only the script that
    # runs the model (which stops its workers), not every model run in progress.
    group = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {}
    r = subprocess.run(cmd, cwd=work, capture_output=True, text=True, **group)
    if r.returncode:
        raise RuntimeError(f"model run failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    out = pd.read_csv(os.path.join(work, "out", f"wbvars.{gid}"), sep=r"\s+")
    comp = pd.read_csv(os.path.join(work, "out", f"wbvars.{gid}.components"), sep=r"\s+")
    res = pd.DataFrame({"tair": out.tair, "swe": out.swe, "raim": out.raim, "pet": out.pet, "eta": out.eta,
                        **{k: out[k] for k in STATES}, "flow": comp.route_tci,
                        "fast": comp.fast, "inter": comp.inter, "base": comp.base, "route_tci": comp.route_tci})
    res.index = d
    return res


def _nse(o, s):
    m = np.isfinite(o) & np.isfinite(s)
    o, s = o[m], s[m]
    return float(1 - ((s - o) ** 2).sum() / ((o - o.mean()) ** 2).sum())


FORCING = {"nldas": "_lump_nldas_forcing_leap.txt", "daymet": "_lump_cida_forcing_leap.txt"}


def read_daily_forcing(daily, gauge, source="nldas"):
    """A basin's CAMELS daily forcing (prcp in mm/day, tmax and tmin in C, by date) and its
    latitude, elevation (m) and area (m2) from the file header."""
    from io import StringIO
    from validation.signatures import find as _find
    src = _find(daily, f"{gauge}{FORCING[source]}")
    raw = src.read().decode() if hasattr(src, "read") else open(src).read()
    lines = raw.splitlines()
    lat, elev, area = (float(lines[i]) for i in range(3))
    f = pd.read_csv(StringIO("\n".join(lines[3:])), sep=r"\s+")
    col = {c.lower().split("(")[0]: c for c in f.columns}
    f.index = pd.to_datetime(dict(year=f[col["year"]], month=f[col["mnth"]], day=f[col["day"]]))
    return (pd.DataFrame({"prcp": f[col["prcp"]], "tmax": f[col["tmax"]], "tmin": f[col["tmin"]]}),
            (lat, elev, area))


def observed_flow(daily, gauge, area_km2, dates):
    """The basin's observed daily flow (mm/day) on dates, from the CAMELS USGS record
    (<gauge>_streamflow_qc.txt in the daily archive), missing days as NaN. The observed flow column of
    the CAMELS model output (OBS_RUN) is not used: after the calibration period it holds 0 where it
    has no observation, so it cannot tell a dry day from a missing one."""
    from validation.signatures import find as _find, read_camels_flow
    q, d = read_camels_flow(_find(daily, f"{gauge}_streamflow_qc.txt"), area_km2)
    return pd.Series(q, index=d).reindex(dates)


def selected_run(runs, gauge):
    """The selected CAMELS calibration run of a basin (select_runs.py): its number, parameters,
    soil states and simulated output, the last two indexed by date."""
    out_f = glob.glob(os.path.join(runs, "**", f"{gauge}_*_model_output.txt"), recursive=True)
    if len(out_f) != 1:
        raise FileNotFoundError(f"{len(out_f)} model output files for {gauge} under {runs}")
    out_f = out_f[0]
    states = pd.read_csv(out_f.replace("_model_output.txt", "_model_soil_state_output.txt"), sep=r"\s+")
    camels = pd.read_csv(out_f, sep=r"\s+")
    for t in (camels, states):
        t.index = pd.to_datetime(dict(year=t.YR, month=t.MNTH, day=t.DY))
    return dict(run=os.path.basename(out_f).split("_")[1],
                params=read_params(out_f.replace("_model_output.txt", "_model_parameters.txt")),
                states=states, camels=camels)


def _first_day(run, a):
    """The first day of a segment that nominally starts on a: the day after the first day of
    CAMELS's simulated output and soil states, if those start later (some basins' records do)."""
    return max(pd.Timestamp(a), run["camels"].index[0] + pd.Timedelta(days=1),
               run["states"].index[0] + pd.Timedelta(days=1))


def _start(run, s0):
    """CAMELS's storages and SWE at the end of the day before s0."""
    prev = run["states"].loc[s0 - pd.Timedelta(days=1)]
    init = {k: float(prev[k.upper()]) for k in STATES}
    init["swe"] = float(run["camels"].loc[s0 - pd.Timedelta(days=1), "SWE"])
    return init


def check(exe, runs, gauge, daily, source="nldas"):
    run = selected_run(runs, gauge)
    f, (lat, elev, area) = read_daily_forcing(daily, gauge, source)
    camels = run["camels"]
    forcing = f.join(camels.PET.rename("pet"), how="inner")
    print(f"{gauge}, calibration run {run['run']} ({source} forcing)")
    for a, s1 in (("1980-10-02", "1995-10-01"), ("1995-10-02", str(camels.index[-1].date()))):
        s0 = str(_first_day(run, a).date())
        res = run_model(exe, gauge, run["params"], forcing.loc[s0:s1], lat, elev, area / 1e6,
                        _start(run, pd.Timestamp(s0)))
        c = camels.loc[s0:s1]
        closure = np.abs(res.fast + res.inter + res.base - res.flow).max()
        print(f"  {s0} to {s1}: flow NSE against CAMELS {_nse(c.MOD_RUN.to_numpy(), res.flow.to_numpy()):.4f}, "
              f"mean ratio {res.flow.mean() / c.MOD_RUN.mean():.4f}, largest SWE difference "
              f"{np.abs(res.swe.to_numpy() - c.SWE.to_numpy()).max():.1f} mm; components add up to the flow "
              f"within {closure:.4f} mm/day")
