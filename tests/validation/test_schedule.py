"""The study's order of runs (validation.small_scale_study.longest_first): one realization at a time, the
longest runs first within each."""
import pandas as pd

from validation.small_scale_study import SLOW_FIRST, longest_first


def task(seed, mode, structure, basin="B"):
    return (basin, seed, 20, mode, structure, 0, {})


def test_every_structure_of_a_seed_comes_before_the_next_seed():
    tasks = [task(s, m, st) for s in (3, 1, 2) for m in ("censored", "uncensored") for st in SLOW_FIRST]
    order = longest_first(tasks, pd.DataFrame())
    assert [t[1] for t in order] == sorted(t[1] for t in tasks)
    first = [t for t in order if t[1] == 1]
    assert [t[4] for t in first[:2]] == ["shared_errors", "shared_errors"]
    assert first[0][3] == "uncensored"                       # without timings, uncensored first


def test_within_a_seed_the_expected_longest_run_comes_first():
    done = pd.DataFrame({"structure": ["all_null", "shared_errors"], "mode": ["censored", "censored"],
                         "minutes": [50.0, 5.0], "error": [None, None]})
    tasks = [task(s, "censored", st) for s in (2, 1) for st in ("shared_errors", "all_null")]
    order = longest_first(tasks, done)
    assert [(t[1], t[4]) for t in order] == [(1, "all_null"), (1, "shared_errors"),
                                             (2, "all_null"), (2, "shared_errors")]
