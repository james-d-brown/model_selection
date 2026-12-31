"""The realism measures of validation.fully_synthetic.realism on series with known values (Appendix G, G.3.3)."""
import numpy as np
import pandas as pd

from validation.fully_synthetic import realism as R


def test_spells_counts_runs_and_their_mean_length():
    z = np.array([0, 1, 1, 0, 0, 1, 1, 1, 1, 0, 1], bool)
    n, mean = R.spells(z)
    assert n == 3 and mean == 7 / 3
    assert R.spells(np.zeros(5, bool)) == (0, 0.0)
    assert R.spells(np.ones(4, bool)) == (1, 4.0)


def test_zero_stats_on_a_known_record():
    dates = pd.date_range("2001-01-01", periods=3653, freq="D")         # ten years
    Q = np.ones((len(dates), 2))
    Q[(dates.month == 8) & (dates.day <= 10), 0] = 0.0                  # one 10-day spell a year in August
    Q[(dates.month == 8) & (dates.day <= 5), 1] = 0.0                   # inside it, 5 days a year
    out = R.zero_stats(Q, dates, [0, 1])
    share, djf, mam, jja, son, per_decade, mean_spell, both = out[1]
    assert np.isclose(out[0, 5], 10 * 3652.5 / 3653) and out[0, 6] == 10
    assert per_decade == out[0, 5] and mean_spell == 5
    assert djf == 0 and jja > 0 and both == 0.5
