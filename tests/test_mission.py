import math

import numpy as np
import pytest

from diamond_cfd import mission as MS
from diamond_cfd.geometry import DiamondAirfoil


def test_isa():
    p0, T0 = MS.isa(0.0)
    assert p0 == pytest.approx(101325.0) and T0 == pytest.approx(288.15)
    p11, T11 = MS.isa(11000.0)
    assert p11 == pytest.approx(22632, rel=2e-3) and T11 == pytest.approx(216.65)
    assert MS.isa(20000.0)[0] == pytest.approx(5475, rel=5e-3)


def test_face_angle_roundtrip():
    af = DiamondAirfoil(0.03, 0.025, 0.45, 0.6)
    back = MS.from_face_angles(MS.face_angles(af))
    for k in ("t_u", "t_l", "x_u", "x_l"):
        assert getattr(back, k) == pytest.approx(getattr(af, k), abs=1e-12)


def test_example_design_rear_angles():
    # the sketch's dimensions imply both rear faces at 11.06 deg (chord 100)
    af = DiamondAirfoil(0.58 * math.tan(math.radians(8.06)),
                        0.50 * math.tan(math.radians(11.06)), 0.58, 0.50)
    a = MS.face_angles(af)
    assert a[1] == pytest.approx(11.06, abs=0.01) and a[3] == pytest.approx(11.06, abs=0.01)


def test_trim_and_required_cl():
    cfg = MS.MissionConfig()
    ev = MS.MissionEvaluator(cfg)
    r = ev.evaluate_airfoil(DiamondAirfoil.symmetric(0.06))
    assert r["valid"]
    for p, clr in zip(r["points"], ev.cl_req):
        assert p["cl"] == pytest.approx(clr, abs=1e-8)
    # Cl_req = (W/S) / q
    p, _ = MS.isa(cfg.altitude)
    assert ev.cl_req[1] == pytest.approx(cfg.wing_loading / (0.7 * p * 4.0))
    assert r["mission_ld"] == pytest.approx(1.0 / r["J"])


def test_symmetric_section_has_no_camber_moment():
    ev = MS.MissionEvaluator(MS.MissionConfig())
    r = ev.evaluate_airfoil(DiamondAirfoil.symmetric(0.05))
    for p in r["points"]:
        assert abs(p["cm_ac"]) < 1e-3
        assert 0.4 < p["x_ac"] < 0.55        # supersonic a.c. near mid-chord


def test_constraints_flag_thin_spar():
    ev = MS.MissionEvaluator(MS.MissionConfig(spar_depth_min=0.04, spar_x=(0.3, 0.6)))
    r = ev.evaluate_airfoil(DiamondAirfoil.symmetric(0.05))   # depth 0.03 at x=0.3
    assert not r["feasible"]
    g = dict(zip(ev.constraint_names(), r["g"]))
    assert g["spar_depth"] < 0


def test_fixed_alpha_mode_requires_lift_from_shape():
    cfg = MS.MissionConfig(alpha_mode="fixed", alpha_fixed=0.0)
    ev = MS.MissionEvaluator(cfg)
    r = ev.evaluate_airfoil(DiamondAirfoil.symmetric(0.06))   # no lift at alpha 0
    assert all(abs(p["alpha"]) == 0 for p in r["points"])
    assert not r["feasible"]


def test_small_optimisation_is_feasible_and_beats_random():
    cfg = MS.MissionConfig(n_random=64, n_starts=2, seeds=[0])
    ev, X, R, cands = MS.optimise(cfg, log=lambda s: None)
    feas = [c for c in cands if c["r"]["feasible"]]
    best = max(feas, key=lambda c: c["r"]["mission_ld"])
    rand = max(r["mission_ld"] for r in R if r["valid"] and r["feasible"])
    assert best["r"]["mission_ld"] >= rand - 1e-9
    assert np.all(best["r"]["g"] >= -1e-6)
