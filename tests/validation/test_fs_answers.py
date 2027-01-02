"""Known answers on the committed fully synthetic constructions (validation.fully_synthetic.answers, zero_answers,
ondemand): a null adds nothing given what it copies, exactly, and the answers meet their stated tolerance when their
integration is refined (Appendix G, Verification and tolerance). Both hold day by day, so each check uses a few
calendar days."""
import numpy as np
import pytest

from validation.fully_synthetic import answers as A
from validation.fully_synthetic import construction as CN
from validation.fully_synthetic import ondemand as O

DAYS = [0, 120, 240]


@pytest.fixture(scope="module")
def perennial():
    c = CN.Construction("03140000")
    return c, c.day_corr_all(), A.construction_maps1(c, days=DAYS)


def _answers(c, Cd, maps, cand, given):
    names = c.series
    return A.linear_nonlinear_exact2(Cd, maps, 0, names.index(cand), [names.index(z) for z in given], days=DAYS)


def test_n0_adds_nothing_given_anything():
    for tier in ("linear", "nonlinear", "free_form"):
        assert O.compute("03140000", "uncensored", tier, "N0", ["SAC_SMA"])["value"] == 0.0


def test_r1_adds_nothing_given_its_member(perennial):
    c, Cd, maps = perennial
    member = c.nulls["r1_member"]
    lin, nl = _answers(c, Cd, maps, "R1", [member])
    assert abs(lin) < 1e-12 and abs(nl) < 1e-12
    names = c.series
    assert abs(A.free_form(Cd, 0, names.index("R1"), [names.index(member)])) < 1e-12


def test_r1_adds_given_another_member(perennial):
    c, Cd, maps = perennial
    other = next(n for n in CN.GROUP_A if n != c.nulls["r1_member"])
    lin, nl = _answers(c, Cd, maps, "R1", [other])
    assert lin > 1e-3 and nl >= lin - 1e-9


def test_answers_meet_their_tolerance_under_refinement():
    # 12447390 at the verified floor 0.001: its pair of members closest to collinear in the conditioning set
    c = CN.Construction("12447390")
    Cd = c.day_corr_all()
    maps = A.construction_maps1(c, days=DAYS)
    try:
        A.set_outer_nodes(240)
        base = _answers(c, Cd, maps, "SAC_SMA", ["VIC_basin", "q_sim_fuse_900"])
        A.set_outer_nodes(480)
        fine = _answers(c, Cd, maps, "SAC_SMA", ["VIC_basin", "q_sim_fuse_900"])
    finally:
        A.set_outer_nodes(240)
    tol = O.TOL["uncensored", "linear"]
    assert abs(base[0] - fine[0]) <= tol and abs(base[1] - fine[1]) <= tol


# n = 200 draws leaves most calendar days with one draw, so the stratified Monte Carlo standard error (which needs two
# draws per day; the answers step uses n >= 730) is undefined here and numpy warns while computing it. The test checks
# the answers only, which are exact for each draw.
@pytest.mark.filterwarnings("ignore:Degrees of freedom <= 0:RuntimeWarning")
@pytest.mark.filterwarnings("ignore:invalid value encountered in scalar divide:RuntimeWarning")
def test_r1_adds_nothing_given_its_member_with_zero_flow():
    from validation.fully_synthetic.zero_answers import ZeroBasin
    c = CN.Construction("11124500")
    zb = ZeroBasin(c)
    ci, mi = zb.names.index("R1"), zb.names.index(c.nulls["r1_member"])
    r = zb.test(ci - 1, [mi - 1], n=200, seed=1000)
    assert abs(r["linear"]) < 1e-9 and abs(r["nonlinear"]) < 1e-9


def _save_many(args):
    path, who, n = args
    from validation.fully_synthetic import ondemand as OD
    OD.CACHE = path
    cache = {}                                  # each process knows only its own answers, as in cmd_answers
    for i in range(n):
        cache[f"{who}-{i}"] = {"value": float(i)}
        OD._save(cache)
    return who


def test_processes_answering_into_one_cache_at_once_keep_every_answer(tmp_path):
    import json
    from multiprocessing import get_context
    path = str(tmp_path / "answer_cache.json")
    with get_context("spawn").Pool(4) as pool:
        pool.map(_save_many, [(path, w, 40) for w in "abcd"])
    cache = json.load(open(path))
    assert set(cache) == {f"{w}-{i}" for w in "abcd" for i in range(40)}
    assert not [f for f in tmp_path.iterdir() if f.name.endswith(".tmp")]
