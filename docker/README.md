# Containers

Runs of the selection pipeline over many basins, and the validation studies (`validation/`), in containers that run the same way on any machine with Docker. Everything here runs from this folder, `docker/`.

## Set up a machine

Copy `.env.example` to `.env` in this folder and set:

- `ROOT`: the folder that holds the data. Output goes to `ROOT/selection_output`. On Windows, use forward slashes, for example `D:/data/selection_root`.
- `WORKERS`: runs in parallel, one core each.
- `API_USGS_PAT`: the USGS API token, for pipeline runs. It is passed to the container when it runs and is never built into an image.
- `RUN`: the run file that `docker compose up pipeline` uses, relative to ROOT.

`.env` is not committed. Then build the images once (naming one service per image: every service is started, or built, only when named):

```
docker compose build pipeline setup
```

The validation image also compiles the SAC-SMA / Snow-17 model from NCAR's code at a fixed commit, so the build needs internet access.

## Pipeline runs

A run file (YAML) holds every input of a run: its name, the basins, where each basin's model outputs are, the period, the censoring settings to run (`censoring: [null, 0.9]` runs each basin uncensored and censored), and any field of the selection, adequacy, seasonal and output configurations. Its format is described at the top of `model_selection/batch.py`. Unknown keys are refused.

```
docker compose up pipeline
docker compose run --rm pipeline runs/other.yaml
```

Output goes to `ROOT/selection_output/<name>/`: one folder per basin with its results and logs, `runs.csv` with one row per basin and censoring setting, and `summary.csv` across basins, those requiring review first. The USGS record is kept in `ROOT/usgs_cache`, one year per file, so later runs of the same basin reuse it. A resumed run must use the same run file. A changed run needs a new name.

## Validation studies

The small-scale study (`validation/small_scale_study.py`) expects the CAMELS archives in `ROOT/camels_data` and writes to `ROOT/selection_output/small_scale_study`. Its steps:

```
docker compose up setup
docker compose up -d pilot
docker compose logs -f pilot
docker compose run --rm study small_scale_study c11 --first-seed 2 --seeds 1
docker compose up summary
```

See `validation/README.md` for what each step does.

## Progress and stopping

Each finished run prints a line with the share done, the time elapsed and an estimate of the time left. `-d` runs a service in the background, and `docker compose logs -f SERVICE` follows it. To stop a run, use `docker compose stop SERVICE`, or Ctrl+C when it runs in the foreground. The runs in progress end, and every finished run is kept, since each is recorded as it ends. Starting the service again resumes where it stopped. A bare `docker compose up` starts nothing: each service runs only when named.
