"""RANS checks (slower: about a minute in total)."""
import math

import numpy as np
import pytest

from diamond_cfd.bodies import FlatPlate
from diamond_cfd.grid import GridSpec
from diamond_cfd.rans import RansConfig, RansSolver, first_cell_height


def _cf_blasius(M, Re_x, T_inf):
    S = 110.4 / T_inf
    Tw = 1 + math.sqrt(0.72) * 0.2 * M * M
    Ts = 0.5 + 0.039 * M * M + 0.5 * Tw
    C = Ts ** 1.5 * (1 + S) / (Ts + S) / Ts
    return 0.664 * math.sqrt(C) / math.sqrt(Re_x)


def test_laminar_flat_plate_matches_blasius():
    spec = GridSpec(n_chord=80, n_up=12, n_down=6, x_up=0.3, x_down=0.1, height=0.5,
                    h_wall=8e-5, growth=1.12, h_max=0.015, y_cap=0.1)
    cfg = RansConfig(mach=2.0, reynolds=1e5, T_inf=288.0, turbulence="laminar")
    r = RansSolver(FlatPlate(), cfg, spec).solve(max_time=240, cfl_start=1.0, cfl_growth=1.02,
                                                   cfl_max=200, force_tol=1e-4)
    w = r.wall["upper"]
    i = int(np.argmin(abs(w["x"] - 0.5)))
    assert w["cf"][i] == pytest.approx(_cf_blasius(2.0, 1e5 * w["x"][i], 288.0), rel=0.05)
    assert abs(r.cl) < 1e-4                       # symmetric plate
    assert not r.separated


def test_turbulent_plate_runs_with_y_plus_one():
    M, Re = 2.0, 1e7
    spec = GridSpec(n_chord=60, n_up=10, n_down=4, x_up=0.3, x_down=0.1, height=0.5,
                    h_wall=first_cell_height(M, Re, 288.0), growth=1.2, h_max=0.02, y_cap=0.1)
    r = RansSolver(FlatPlate(), RansConfig(mach=M, reynolds=Re, T_inf=288.0), spec).solve(
        max_iter=3000, max_time=240, cfl_start=1.0, cfl_growth=1.02, cfl_max=200)
    w = r.wall["upper"]
    assert r.y_plus_max < 1.5
    i = int(np.argmin(abs(w["x"] - 0.5)))
    assert 0.0015 < w["cf"][i] < 0.0030           # turbulent level (laminar would be ~0.0003)
