"""One-call aerodynamic evaluation: Cl, Cd (wave + friction), L/D."""
from __future__ import annotations

from dataclasses import dataclass, asdict

from .euler import EulerResult, FlowConditions, EulerSolver
from .geometry import DiamondAirfoil
from .grid import GridSpec
from .theory import shock_expansion
from .viscous import (ViscousModel, friction_coefficients, pieces_from_euler,
                      pieces_from_theory)


@dataclass
class AeroResult:
    cl: float
    cd: float
    cd_wave: float
    cd_friction: float
    cm_le: float
    fidelity: str
    converged: bool = True
    wall_time: float = 0.0

    @property
    def l_over_d(self) -> float:
        return self.cl / self.cd if self.cd > 0 else float("inf")

    def to_dict(self):
        d = asdict(self)
        d["l_over_d"] = self.l_over_d
        return {k: (float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v) for k, v in d.items()}


def evaluate(airfoil: DiamondAirfoil, mach: float, alpha_deg: float,
             fidelity: str = "euler", viscous: ViscousModel | None = ViscousModel(),
             grid: GridSpec | str = "coarse", return_solution: bool = False, **solve_kw):
    """Evaluate a diamond airfoil.

    fidelity: "theory" (exact shock-expansion, ~1 ms) or "euler" (CFD, seconds).
    viscous: friction model, or None for inviscid only.
    """
    if fidelity == "theory":
        th = shock_expansion(airfoil, mach, alpha_deg)
        dcl, dcd = (friction_coefficients(viscous, mach, alpha_deg, pieces_from_theory(th))
                    if viscous else (0.0, 0.0))
        res = AeroResult(th.cl + dcl, th.cd + dcd, th.cd, dcd, th.cm_le, "theory")
        return (res, th) if return_solution else res
    if fidelity != "euler":
        raise ValueError("fidelity must be 'theory' or 'euler'")
    sol: EulerResult = EulerSolver(airfoil, FlowConditions(mach, alpha_deg), grid).solve(**solve_kw)
    dcl, dcd = (friction_coefficients(viscous, mach, alpha_deg, pieces_from_euler(sol))
                if viscous else (0.0, 0.0))
    res = AeroResult(sol.cl + dcl, sol.cd + dcd, sol.cd, dcd, sol.cm_le, "euler",
                     sol.converged, sol.wall_time)
    return (res, sol) if return_solution else res
