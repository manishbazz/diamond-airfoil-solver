"""Exact 2-D shock-expansion theory for a diamond airfoil.

Oblique shocks (theta-beta-M, weak branch) at compression corners and
Prandtl-Meyer expansions elsewhere. This is exact for inviscid flow on the
four panels as long as the leading-edge shocks stay attached and the waves
from one surface do not reach the other (always true for a sharp diamond).
It is the reference the Euler solver is validated against.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .geometry import DiamondAirfoil


class DetachedShock(ValueError):
    pass


def prandtl_meyer(M: float, g: float = 1.4) -> float:
    a = math.sqrt((g + 1) / (g - 1))
    b = math.sqrt(M * M - 1)
    return a * math.atan(b / a) - math.atan(b)


def inverse_prandtl_meyer(nu: float, g: float = 1.4) -> float:
    lo, hi = 1.0, 1.0
    while prandtl_meyer(hi, g) < nu:
        hi *= 2
        if hi > 1e4:
            raise ValueError("Prandtl-Meyer angle too large")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if prandtl_meyer(mid, g) < nu:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _theta_from_beta(beta: float, M: float, g: float) -> float:
    num = 2 / math.tan(beta) * (M * M * math.sin(beta) ** 2 - 1)
    den = M * M * (g + math.cos(2 * beta)) + 2
    return math.atan(num / den)


def oblique_shock_beta(M: float, theta: float, g: float = 1.4) -> float:
    """Weak-branch shock angle (rad) for deflection theta (rad)."""
    mu = math.asin(1 / M)
    if theta <= 0:
        return mu
    # find beta of max deflection by golden search
    a, b = mu, math.pi / 2
    for _ in range(200):
        m1 = a + 0.382 * (b - a)
        m2 = a + 0.618 * (b - a)
        if _theta_from_beta(m1, M, g) < _theta_from_beta(m2, M, g):
            a = m1
        else:
            b = m2
    beta_max = 0.5 * (a + b)
    if theta > _theta_from_beta(beta_max, M, g):
        raise DetachedShock(f"deflection {math.degrees(theta):.2f} deg > max at M={M:.3f}")
    lo, hi = mu, beta_max
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _theta_from_beta(mid, M, g) < theta:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def oblique_shock(M: float, theta: float, g: float = 1.4):
    """Return (M2, p2/p1, rho2/rho1, beta) across a weak oblique shock."""
    beta = oblique_shock_beta(M, theta, g)
    Mn1 = M * math.sin(beta)
    p_ratio = 1 + 2 * g / (g + 1) * (Mn1 ** 2 - 1)
    rho_ratio = (g + 1) * Mn1 ** 2 / ((g - 1) * Mn1 ** 2 + 2)
    Mn2 = math.sqrt((1 + 0.5 * (g - 1) * Mn1 ** 2) / (g * Mn1 ** 2 - 0.5 * (g - 1)))
    M2 = Mn2 / math.sin(beta - theta)
    return M2, p_ratio, rho_ratio, beta


def expansion(M: float, dtheta: float, g: float = 1.4):
    """Isentropic Prandtl-Meyer turn by dtheta>0. Returns (M2, p2/p1, rho2/rho1)."""
    M2 = inverse_prandtl_meyer(prandtl_meyer(M, g) + dtheta, g)
    t1 = 1 + 0.5 * (g - 1) * M * M
    t2 = 1 + 0.5 * (g - 1) * M2 * M2
    p_ratio = (t1 / t2) ** (g / (g - 1))
    return M2, p_ratio, p_ratio ** (1 / g)


def turn(M: float, dtheta: float, g: float = 1.4):
    """Compression (dtheta>0, shock) or expansion (dtheta<0). Returns M2, p2/p1, rho2/rho1."""
    if dtheta > 0:
        M2, pr, rr, _ = oblique_shock(M, dtheta, g)
        return M2, pr, rr
    if dtheta < 0:
        return expansion(M, -dtheta, g)
    return M, 1.0, 1.0


@dataclass
class PanelState:
    name: str
    M: float
    p_ratio: float          # p / p_inf
    rho_ratio: float        # rho / rho_inf
    p0: tuple
    p1: tuple
    side: str


@dataclass
class TheoryResult:
    cl: float
    cd: float              # wave drag (inviscid)
    cm_le: float           # pitching moment about LE, nose-up positive
    panels: list = field(default_factory=list)

    @property
    def l_over_d(self) -> float:
        return self.cl / self.cd if self.cd > 0 else float("inf")


def shock_expansion(airfoil: DiamondAirfoil, mach: float, alpha_deg: float,
                    gamma: float = 1.4) -> TheoryResult:
    a = math.radians(alpha_deg)
    th_uf = math.atan2(airfoil.t_u, airfoil.x_u)
    th_ur = -math.atan2(airfoil.t_u, 1 - airfoil.x_u)
    th_lf = -math.atan2(airfoil.t_l, airfoil.x_l)
    th_lr = math.atan2(airfoil.t_l, 1 - airfoil.x_l)

    # upper surface: compression when the surface turns up into the flow
    M1, p1, r1 = turn(mach, th_uf - a, gamma)
    M2, p2, r2 = turn(M1, th_ur - th_uf, gamma)
    # lower surface: compression when the surface turns down into the flow
    M3, p3, r3 = turn(mach, a - th_lf, gamma)
    M4, p4, r4 = turn(M3, -(th_lr - th_lf), gamma)

    pans = airfoil.panels()
    states = [(M1, p1, r1), (M2, p1 * p2, r1 * r2), (M3, p3, r3), (M4, p3 * p4, r3 * r4)]
    panels = [PanelState(n, s[0], s[1], s[2], q0, q1, side)
              for (n, q0, q1, side), s in zip(pans, states)]

    q = 0.5 * gamma * mach ** 2  # dynamic pressure / p_inf
    fx = fy = mz = 0.0
    for ps in panels:
        (x0, y0), (x1, y1) = ps.p0, ps.p1
        dx, dy = x1 - x0, y1 - y0
        # outward (into fluid) normal * length, panels ordered LE->TE
        nx, ny = (-dy, dx) if ps.side == "upper" else (dy, -dx)
        dp = ps.p_ratio - 1.0
        f_x, f_y = -dp * nx, -dp * ny
        fx += f_x
        fy += f_y
        xm, ym = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        mz += xm * f_y * -1 + ym * f_x   # nose-up positive about LE
    cl = (fy * math.cos(a) - fx * math.sin(a)) / q
    cd = (fx * math.cos(a) + fy * math.sin(a)) / q
    return TheoryResult(cl, cd, mz / q, panels)
