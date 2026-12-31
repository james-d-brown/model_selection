# Validation studies

The validation studies of `docs/methods.md`, Appendix G. Each study writes to its own folder under `ROOT/selection_output`.

## Data

All paths are under one folder, called ROOT here, which the container sees as `/work`:

```
ROOT/
├── camels_data/                                       read only
│   ├── basin_timeseries_v1p2_metForcing_obsFlow.zip   CAMELS forcing and USGS daily flow
│   ├── basin_timeseries_v1p2_modelOutput_nldas.zip    CAMELS SAC-SMA calibration runs (NLDAS)
│   └── multi_model_simulations/data/contents/netcdf/  benchmark simulations, <gauge>_benchmark_models.nc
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
- `fs` runs C11's fully synthetic test on the committed constructions: realizations, then the known answers of the final selections, then the scores, in `selection_output/small_scale_study/c11_fully_synthetic/`. For example `docker compose run --rm study small_scale_study fs --first-seed 1 --seeds 1 --workers 6`. Options: `--basins a,b`, `--years`, `--modes ...`, `--fs-starts ...` (default all five start tiers). It refuses constructions that no longer match the code that builds them.
- `summary` prints the rates so far and writes `summary.txt`.

Progress lines, stopping and resuming are described in `docker/README.md`. Without Docker, a step runs as `python -m validation small_scale_study STEP --root ROOT --exe EXE` from the repository root.

## Fully synthetic tests

The fully synthetic constructions of Appendix G (G.5.3) are in `validation/fully_synthetic/`. The five constructions
are committed as data (`validation/fully_synthetic/data/constructions/<gauge>.npz`), so the tests run without any of the
files above. Each holds the basin's day maps, same-day structure, periodic lag-one transition, own-variance floor and
null formulations.

The benchmark simulations are those collected by Kratzert et al. (2019) for the CAMELS basins, water years 1990-1999:
one file per basin, `<gauge>_benchmark_models.nc`, with the USGS observations (`QObs`) and the ten model runs. They are
needed only to rebuild or check the constructions and to compare them with the basins.

- Realizations, known answers and scores (C11), as the small-scale study's `fs` step runs them, or directly:

  ```
  python -m validation.fully_synthetic.study run     --out DIR [--basins ...] [--seeds 1 2] [--years 10] [--workers 6]
  python -m validation.fully_synthetic.study answers --out DIR [--workers 6]
  python -m validation.fully_synthetic.study score   --out DIR
  ```

- Comparison of the constructions with their basins on the attributes that make selection hard (G.3.3), with figures:

  ```
  python -m validation.fully_synthetic.realism --bench BENCH --records 199 --out DIR --construction "Committed="
  ```

- Check of the committed constructions against the record and the fitting code (`build.py`): the models' day maps,
  the own-variance floor rule, the same-day structure, the transition and the nulls, each rebuilt from the committed
  construction and compared with it:

  ```
  python -m validation.fully_synthetic.build check --bench BENCH [--basins ...] [--steps maps floor sameday transition nulls]
  ```

  BENCH is the folder `ROOT/camels_data/multi_model_simulations/data/contents/netcdf`. The observations' day maps use
  their season from the full USGS record (CAMELS), which this check does not rebuild.
