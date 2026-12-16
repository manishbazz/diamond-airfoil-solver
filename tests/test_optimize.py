import numpy as np

from diamond_cfd import optimize as O
from diamond_cfd.env import DesignSpace


def _setup(n=256):
    space = DesignSpace()
    ev = O.Evaluator(space, 3.0, "theory")
    X, R = O.sobol_sample(ev, n)
    ld = np.array([r["l_over_d"] for r in R])
    obj = O.Objective(ld_ref=ld.max(), cd_ref=min(r["cd"] for r in R))
    return ev, X, R, obj


def test_refinement_beats_random_and_seeds_agree():
    ev, X, R, obj = _setup()
    s = np.array([obj(r) for r in R])
    best_rand = s.max()
    starts = O.pick_starts(X, s, 3, ev.lo, ev.hi)
    res = [ev(O.slsqp(ev, obj, x0)) for x0 in starts]
    res += [ev(O.cem(ev, obj, iters=25, seed=k)) for k in (0, 1)]
    ld = np.array([r["l_over_d"] for r in res])
    assert obj(res[int(ld.argmax())]) >= best_rand
    assert (ld.max() - ld[-2:].min()) / ld.max() < 2e-3   # CEM seeds land on the optimum


def test_optimum_uses_minimum_thickness():
    ev, X, R, obj = _setup()
    s = np.array([obj(r) for r in R])
    x = O.slsqp(ev, obj, X[int(s.argmax())])
    assert abs(x[0] - ev.lo[0]) < 1e-6    # thinnest allowed section is best for L/D


def test_pareto_mask_and_drag_weight():
    cd = np.array([1.0, 2.0, 3.0, 2.5])
    ld = np.array([1.0, 3.0, 2.0, 4.0])
    assert O.pareto_mask(cd, ld).tolist() == [True, True, False, True]
    r = dict(valid=True, l_over_d=5.0, cd=0.01, cl=0.05)
    assert O.Objective(w_drag=1, cd_ref=0.01)(r) == 4.0
    assert O.Objective(cl_min=0.1)(r) < O.Objective()(r)
