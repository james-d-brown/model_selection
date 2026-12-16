"""
Build the Snow-17 / SAC-SMA / unit-hydrograph model used for the validation
suite's true flows: NCAR's Snow17SacUH (Andy Wood's version of the NWS codes
behind the CAMELS benchmark, Newman et al., 2015), downloaded at a fixed
commit, with one addition: the driver also routes and writes SAC-SMA's runoff
components, which the code already computes:
  fast   surface, direct and impervious-area runoff (ROIMP + SDRO + SSUR)
  inter  interflow (SIF)
  base   baseflow (BFS + BFP)
each routed through the same unit hydrograph as the total, so that with the
side parameter at 0 (as in CAMELS) they add up to the simulated flow. Nothing
else in the model changes.

A second executable runs at an hourly step (Snow17SacUH_hourly), with four
changes to the driver: a 3600 s step, the record counted in hours, the
forcing read until the record is full (24 rows per day, from hour 0), and a
unit-hydrograph array of 1000 steps (50 in the daily code, which would cut the
hydrograph at 50 hours); and one to the unit hydrograph (DUAMEL): its cut-off
of the tail below exp(-8) of the gamma density is applied only after the
hydrograph's peak, since at an hourly step the start of the rising limb of a
late-peaking hydrograph is also below it and the cut-off would end the
hydrograph there (with every ordinate zero, as in 14166500). SAC-SMA and Snow-17 convert their parameters to the
step internally (DT = DTM/86400 in SAC-SMA; the 6-hour melt factors scaled by
the step in Snow-17), as the NWS runs them at sub-daily steps.

Compiler flags: -fno-automatic and -finit-local-zero give the Fortran 77
routines the static, zero-initialized local variables they were written for.

Usage (gfortran from WinLibs on Windows, or any gfortran):
  python -m validation.sacsma.build_model --fc C:\\winlibs\\mingw64\\bin\\gfortran.exe
Writes scripts/validation/sacsma/bin/Snow17SacUH(.exe) and Snow17SacUH_hourly(.exe).

Where application control blocks locally built Windows programs, build the
Linux programs inside WSL instead, from the repository root as WSL sees it
(e.g. /mnt/d/...), with Ubuntu's gfortran (sudo apt install gfortran):
  python3 -m validation.sacsma.build_model --fc gfortran --out scripts/validation/sacsma/bin/linux
The scripts run on Windows then call these through WSL (model.py).
"""
from __future__ import annotations

import argparse
import io
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile

COMMIT = "976d4cc590f5d781766cbfaa2da6e365b51ee15c"           # NCAR/NWS_hydro_models, 2 December 2022
URL = f"https://codeload.github.com/NCAR/NWS_hydro_models/zip/{COMMIT}"
HERE = os.path.dirname(os.path.abspath(__file__))
SHARE = ["nrtype", "constants", "def_namelists", "interfaces", "read_namelist", "ascii_io", "day_of_year",
         "sfc_pressure"]
SNOW = ["zero19", "rout19", "aesc19", "melt19", "SNEW", "SNOWT", "SNOWPACK", "adjc19", "aeco19", "updt19",
        "SNDEPTH", "PACK19", "exsnow19"]
SAC = ["sac1", "ex_sac1", "duamel"]
FLAGS = ["-O2", "-fno-automatic", "-finit-local-zero", "-std=legacy"]


def _replace(path, old, new):
    s = open(path).read()
    if s.count(old) != 1:
        raise RuntimeError(f"patch target not found exactly once in {os.path.basename(path)}: {old[:60]!r}")
    open(path, "w").write(s.replace(old, new))


def patch(src):
    """The output addition (see the module docstring)."""
    exsac = os.path.join(src, "sac", "ex_sac1.f")
    _replace(exsac, "     &                 QS,QG,Q,ETA)", "     &                 QS,QG,Q,ETA,QIF)")
    _replace(exsac, "      REAL    ETA\n", "      REAL    ETA\n      REAL    QIF\n")
    _replace(exsac, "      QS = ROIMP + SDRO + SSUR + SIF\n", "      QS = ROIMP + SDRO + SSUR + SIF\n      QIF = SIF\n")
    drv = os.path.join(src, "driver", "multi_driver.f90")
    _replace(drv, "real(sp), dimension(:),allocatable\t:: qs, qg, eta, tci, route_tci",
             "real(sp), dimension(:),allocatable\t:: qs, qg, eta, tci, route_tci\n"
             "  real(sp), dimension(:),allocatable\t:: qif, comp_in, comp_out, route_fast, route_inter, route_base")
    _replace(drv, "      allocate(qg(sim_length))\n",
             "      allocate(qg(sim_length))\n      allocate(qif(sim_length))\n"
             "      allocate(route_fast(sim_length), route_inter(sim_length), route_base(sim_length))\n")
    _replace(drv, "      allocate(route_tci(sim_length+uh_length-1)) ! routing output, also includes spinup routing\n",
             "      allocate(route_tci(sim_length+uh_length-1)) ! routing output, also includes spinup routing\n"
             "      allocate(comp_in(sim_length+uh_length-1), comp_out(sim_length+uh_length-1))\n")
    _replace(drv, "qs(i),qg(i),tci(i),eta(i))", "qs(i),qg(i),tci(i),eta(i),qif(i))")
    _replace(drv, "      route_tci(1:sim_length) = route_tci(uh_length:sim_length+uh_length-1)  \n",
             "      route_tci(1:sim_length) = route_tci(uh_length:sim_length+uh_length-1)  \n"
             "      ! validation suite: route the runoff components through the same unit hydrograph\n"
             "      comp_in = 0.0\n"
             "      comp_in(uh_length:sim_length+uh_length-1) = qs(1:sim_length) - qif(1:sim_length)\n"
             "      m = 1000\n"
             "      call DUAMEL(comp_in, 1, unit_hydro, unit_shape(nh), unit_scale(nh), dtuh,&\n"
             "                    sim_length+uh_length-1, m, comp_out, k, ntau, TOC_length)\n"
             "      route_fast(1:sim_length) = comp_out(uh_length:sim_length+uh_length-1)\n"
             "      comp_in = 0.0\n"
             "      comp_in(uh_length:sim_length+uh_length-1) = qif(1:sim_length)\n"
             "      m = 1000\n"
             "      call DUAMEL(comp_in, 1, unit_hydro, unit_shape(nh), unit_scale(nh), dtuh,&\n"
             "                    sim_length+uh_length-1, m, comp_out, k, ntau, TOC_length)\n"
             "      route_inter(1:sim_length) = comp_out(uh_length:sim_length+uh_length-1)\n"
             "      comp_in = 0.0\n"
             "      comp_in(uh_length:sim_length+uh_length-1) = qg(1:sim_length)\n"
             "      m = 1000\n"
             "      call DUAMEL(comp_in, 1, unit_hydro, unit_shape(nh), unit_scale(nh), dtuh,&\n"
             "                    sim_length+uh_length-1, m, comp_out, k, ntau, TOC_length)\n"
             "      route_base(1:sim_length) = comp_out(uh_length:sim_length+uh_length-1)\n")
    _replace(drv, "      close(unit=45)\n    end if  ! IF case for writing HRU-specific output to file (not including states)\n",
             "      close(unit=45)\n"
             "      ! validation suite: routed runoff components (mm per step)\n"
             "      open(unit=46,FILE=trim(hru_output_filename)//'.components',FORM='formatted',status='replace')\n"
             "      write(46,'(A)') 'year mo dy hr fast inter base route_tci'\n"
             "      do i = 1,sim_length\n"
             "        write(46,'(I4.4,3(1x,I2.2),4(1x,ES15.7))') year(i),month(i),day(i),hour(i),&\n"
             "                     route_fast(i),route_inter(i),route_base(i),route_tci(i)\n"
             "      end do\n"
             "      close(unit=46)\n"
             "    end if  ! IF case for writing HRU-specific output to file (not including states)\n")


def patch_hourly(src):
    """The hourly step (see the module docstring)."""
    drv = os.path.join(src, "driver", "multi_driver.f90")
    _replace(drv, "  dt = 86400 ! (s) model timestep (86400 seconds = 1 day)",
             "  dt = 3600 ! (s) model timestep: hourly (validation suite)")
    _replace(drv, "      call date_diff_ndays(start_year,start_month,start_day,end_year,end_month,end_day,sim_length)\n",
             "      call date_diff_ndays(start_year,start_month,start_day,end_year,end_month,end_day,sim_length)\n"
             "      sim_length = sim_length*24   ! hourly steps (validation suite)\n")
    _replace(drv, "  real(sp),dimension(50)  :: unit_hydro", "  real(sp),dimension(1000)  :: unit_hydro")
    io_ = os.path.join(src, "share", "ascii_io.f90")
    _replace(io_, "    if(yr .eq. end_year .and. mnth .eq. end_month .and. dy .eq. end_day) then\n      read_flag = 2\n",
             "    if(i > size(year)) then   ! record full (hourly; validation suite)\n      read_flag = 2\n")
    # DUAMEL ends the unit hydrograph at the first ordinate after the first below exp(-8) of the
    # gamma density, meant for its tail; at an hourly step the rising limb of a late-peaking
    # hydrograph is also below it, which ends the hydrograph before its peak (all ordinates zero
    # when the first two are below it). The tail test is applied after the mode, (shape - 1) * scale.
    _replace(os.path.join(src, "sac", "duamel.f"), "          IF (I .GT. 1) THEN\n",
             "          IF (I .GT. 1 .AND. TOP .GT. UN1-1.) THEN\n")


def compile_exe(fc, src, work, exe):
    objs = []
    jobs = ([(os.path.join(src, "share", f + ".f90"), True) for f in SHARE]
            + [(os.path.join(src, "snow19", f + ".f"), False) for f in SNOW]
            + [(os.path.join(src, "sac", f + ".f"), False) for f in SAC]
            + [(os.path.join(src, "driver", "multi_driver.f90"), True)])
    for path, free in jobs:
        obj = os.path.join(work, os.path.splitext(os.path.basename(path))[0] + ".o")
        line = ["-ffree-line-length-none"] if free else ["-ffixed-line-length-none"]
        r = subprocess.run([fc, *FLAGS, *line, "-J", work, "-c", path, "-o", obj], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"compiling {os.path.basename(path)} failed:\n{r.stderr[-3000:]}")
        objs.append(obj)
    static = ["-static"] if os.name == "nt" else []        # a self-contained Windows program
    r = subprocess.run([fc, *FLAGS, *static, "-o", exe, *objs], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"linking failed:\n{r.stderr[-3000:]}")


def build(fc, out_dir, source=None):
    work = os.path.join(out_dir, "_build")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    if source is None:
        print(f"downloading NCAR/NWS_hydro_models at {COMMIT[:10]} ...", flush=True)
        data = urllib.request.urlopen(URL, timeout=120).read()
        zipfile.ZipFile(io.BytesIO(data)).extractall(work)
        root = next(os.path.join(work, d) for d in os.listdir(work) if d.startswith("NWS_hydro_models"))
    else:
        root = os.path.join(work, "NWS_hydro_models")
        shutil.copytree(source, root, ignore=shutil.ignore_patterns(".git"))
    src = os.path.join(root, "Snow17SacUH", "src_bin")
    patch(src)
    src_h = os.path.join(work, "hourly_src")
    shutil.copytree(src, src_h)
    patch_hourly(src_h)
    ext = ".exe" if os.name == "nt" else ""
    exes = []
    for s_dir, name in ((src, "Snow17SacUH"), (src_h, "Snow17SacUH_hourly")):
        objdir = os.path.join(work, "obj_" + name)
        os.makedirs(objdir)
        exe = os.path.join(out_dir, name + ext)
        compile_exe(fc, s_dir, objdir, exe)
        exes.append(exe)
    shutil.rmtree(work, ignore_errors=True)
    return exes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fc", default="gfortran", help="the gfortran executable")
    ap.add_argument("--out", default=os.path.join(HERE, "bin"))
    ap.add_argument("--source", default=None, help="a local copy of NWS_hydro_models instead of downloading")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for exe in build(a.fc, a.out, a.source):
        print(f"built {exe}")


if __name__ == "__main__":
    sys.exit(main())
