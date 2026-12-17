"""The fully synthetic comparison's envelope test, and the semi-synthetic errors' circulant embedding."""
import numpy as np

from validation.synthetic.basin_stats import acf
from validation.persistence import Embedding, lognormal_correlogram
from validation.synthetic.compare import envelope, erl_pvalues, events_curve


def test_erl_pvalues_uniform_when_the_data_curve_is_drawn_like_the_others():
    rng = np.random.default_rng(1)
    p = np.array([erl_pvalues(np.cumsum(rng.standard_normal((100, 30)), axis=1))[0] for _ in range(300)])
    assert abs(np.mean(p <= 0.1) - 0.1) < 0.06                        # about 3.5 standard errors at 300 sets
    assert abs(np.mean(p <= 0.5) - 0.5) < 0.1


def test_an_outlying_curve_is_the_most_extreme():
    rng = np.random.default_rng(2)
    T = rng.standard_normal((200, 25))
    T[0] += 10.0                                                        # extreme at every point
    p = erl_pvalues(T)
    assert p[0] == p.min() and p[0] <= 1 / 200 + 1e-12
    lo, hi = envelope(T[1:], p[1:], 0.05)
    assert np.all(lo <= hi) and T[0, 10] > hi[10]


def test_embedding_reproduces_a_long_tailed_correlogram_and_the_lognormal_correction():
    n = 4000
    k = np.arange(n)
    r = 0.6 * np.exp(-k / 3) + 0.4 * np.exp(-k / 200)
    h = [1, 10, 100]
    rng = np.random.default_rng(4)
    E = Embedding(r)
    assert E.clipped == 0.0
    got = np.mean([[np.mean(g[j:] * g[:-j]) for j in h] for g in (E.draw(rng) for _ in range(300))], axis=0)
    assert np.max(np.abs(got - r[h])) < 0.03                          # population products, no mean removed
    sd = 0.4
    L = Embedding(lognormal_correlogram(r, sd))
    v = np.expm1(sd * sd)
    w = [np.exp(sd * L.draw(rng) - sd * sd / 2) - 1 for _ in range(300)]
    got = np.mean([[np.mean(x[j:] * x[:-j]) / v for j in h] for x in w], axis=0)
    assert np.max(np.abs(got - r[h])) < 0.04


def test_events_curve_starts_at_one_and_falls():
    z = np.random.default_rng(5).standard_normal(1000)
    c = events_curve(z, 50)
    assert 0 < c[0] < 1 and np.all(np.diff(c) <= 0) and c.size == 19


def test_a_point_where_every_curve_agrees_makes_no_curve_extreme():
    rng = np.random.default_rng(6)
    T = rng.standard_normal((500, 20))
    T[:, 0] = 1.0                                                       # every curve equal at one point
    p = np.array([erl_pvalues(np.roll(T, -i, axis=0))[0] for i in range(0, 500, 5)])
    assert abs(np.mean(p <= 0.1) - 0.1) < 0.08
