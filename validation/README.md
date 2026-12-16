# Validation studies

The validation studies of `docs/methods.md`, Appendix G. Each study writes to its own folder under `ROOT/selection_output`.

## Data

All paths are under one folder, called ROOT here, which the container sees as `/work`:

```
ROOT/
├── camels_data/                                       read only
│   ├── basin_timeseries_v1p2_metForcing_obsFlow.zip   CAMELS forcing and USGS daily flow
│   └── basin_timeseries_v1p2_modelOutput_nldas.zip    CAMELS SAC-SMA calibration runs (NLDAS)
└── selection_output/                                  written by the studies
    └── small_scale_study/
        ├── setup/                 the basins' calibration runs, C11's error sizes
        ├── c11_semi_synthetic/    runs.csv, results/<basin>/..., summary.txt
        └── logs/                  one log per invocation
```

## Running

The studies run in the validation container (`docker/README.md`), from the `docker/` folder. The small-scale study (`validation/small_scale_study.py`) is a demonstration, centred on C11, on five basins:

```
docker compose up setup
docker compose up -d pilot
docker compose logs -f pilot
docker compose run --rm study small_scale_study c11 --first-seed 2 --seeds 1 --workers 6
docker compose up summary
```

- `setup` selects each basin's CAMELS calibration run, checks the model build against CAMELS and chooses C11's error sizes. It runs once.
- `pilot` runs C11 on the two hard basins for one realization. It times the study, and its runs count towards the first wave.
- `c11` runs C11's semi-synthetic waves. Each seed is one realization of every basin, structure and mode. Other options: `--basins a,b`, `--structures ...`, `--modes ...`.
- `summary` prints the rates so far and writes `summary.txt`.

Progress lines, stopping and resuming are described in `docker/README.md`. Without Docker, a step runs as `python -m validation small_scale_study STEP --root ROOT --exe EXE` from the repository root.
