import math

import numpy as np
import pytest

from diamond_cfd.euler import solve_euler
from diamond_cfd.geometry import DiamondAirfoil
from diamond_cfd.theory import (DetachedShock, oblique_shock, prandtl_meyer,
                                shock_expansion)


def test_oblique_shock_table():
    # NACA 1135: M=2, theta=10 deg -> beta=39.31 deg, p2/p1=1.7066, M2=1.6405
    M2, pr, _, beta = oblique_shock(2.0, math.radians(10))
    assert math.degrees(beta) == pytest.approx(39.31, abs=0.02)
    assert pr == pytest.approx(1.7066, rel=1e-3)
    assert M2 == pytest.approx(1.6405, rel=1e-3)


def test_prandtl_meyer():
    assert math.degrees(prandtl_meyer(2.0)) == pytest.approx(26.38, abs=0.01)


def test_detached_shock():
    with pytest.raises(DetachedShock):
        oblique_shock(1.5, math.radians(15))


def test_theory_matches_linear_ackeret_for_thin_airfoil():
    af, M, a = DiamondAirfoil.symmetric(0.01), 2.0, 0.5
    r = shock_expansion(af, M, a)
    b = math.sqrt(M * M - 1)
    ar = math.radians(a)
    assert r.cl == pytest.approx(4 * ar / b, rel=2e-3)
    assert r.cd == pytest.approx(4 / b * (ar ** 2 + af.thickness ** 2), rel=5e-3)


@pytest.mark.parametrize("af,M,a", [
    (DiamondAirfoil.from_half_angle(6.02), 3.0, 2.77),   # Fluent case
    (DiamondAirfoil(0.05, 0.02, 0.4, 0.6), 2.5, 3.0),    # asymmetric
])
def test_euler_matches_shock_expansion(af, M, a):
    th = shock_expansion(af, M, a)
    r = solve_euler(af, M, a, grid="coarse")
    assert r.converged
    assert r.cl == pytest.approx(th.cl, rel=5e-3)
    assert r.cd == pytest.approx(th.cd, rel=1e-2)
    surf = r.surface()
    x, _, pp, _ = surf["upper"]
    mid = (x > 0.1) & (x < af.x_u - 0.1)
    assert np.median(pp[mid]) == pytest.approx(th.panels[0].p_ratio, rel=5e-3)
