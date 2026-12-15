"""Skin-friction drag correction for the inviscid (Euler / theory) solution.

The wall shear is estimated face by face from the local inviscid edge state
using Eckert's reference-temperature method with an adiabatic wall:

    T*/Te = 0.5 + 0.039 Me^2 + 0.5 Tw/Te,  Tw/Te = 1 + r (g-1)/2 Me^2
    turbulent: Cf* = 0.455 / ln^2(0.06 Re*_s)     (White, local)
    laminar:   Cf* = 0.664 / sqrt(Re*_s)          (Blasius)
    tau = Cf* * 0.5 rho* ue^2,   rho* = rho_e Te / T*

s is the running length along each surface from the leading edge. This
captures how friction changes with Mach, Reynolds number and the different
edge states on the four panels, which is what ranking shapes needs. It does
not model shock/boundary-layer interaction or separation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class ViscousModel:
    p_inf: float = 70.5e3        # Pa   (owner's Fluent Mach 3 case)
    T_inf: float = 268.7         # K    (ISA temperature at that pressure, ~3 km)
    chord: float = 1.0           # m
    regime: str = "turbulent"    # "turbulent", "laminar" or "transition"
    re_transition: float = 5e5   # used when regime == "transition"
    gamma: float = 1.4
    R: float = 287.05

    @staticmethod
    def sutherland(T):
        return 1.716e-5 * (T / 273.15) ** 1.5 * (273.15 + 110.4) / (T + 110.4)

    def reynolds(self, mach: float) -> float:
        rho = self.p_inf / (self.R * self.T_inf)
        V = mach * math.sqrt(self.gamma * self.R * self.T_inf)
        return rho * V * self.chord / self.sutherland(self.T_inf)

    def wall_shear(self, mach, s, rho_e, u_e, p_e):
        """Non-dimensional shear (units of rho_inf a_inf^2) on wall pieces.

        s, rho_e, u_e, p_e use the solver's scaling: chord=1, rho_inf=1,
        a_inf=1, p_inf=1/gamma.
        """
        g = self.gamma
        Te = g * p_e / rho_e                       # T / T_inf
        Me = u_e / np.sqrt(Te)
        lam = self.regime == "laminar"
        r = math.sqrt(0.71) if lam else 0.71 ** (1 / 3)
        Tw = Te * (1 + r * 0.5 * (g - 1) * Me ** 2)
        Ts = Te * (0.5 + 0.039 * Me ** 2 + 0.5 * Tw / Te)
        rho_s = rho_e * Te / Ts
        mu_ratio = self.sutherland(Ts * self.T_inf) / self.sutherland(self.T_inf)
        re_ref = self.reynolds(mach) / mach          # rho_inf a_inf c / mu_inf
        Re_s = re_ref * rho_s * u_e * np.maximum(s, 1e-9) / mu_ratio
        cf_lam = 0.664 / np.sqrt(Re_s)
        cf_turb = 0.455 / np.log(0.06 * np.maximum(Re_s, 1e3)) ** 2
        if self.regime == "laminar":
            cf = cf_lam
        elif self.regime == "turbulent":
            cf = cf_turb
        else:
            cf = np.where(Re_s < self.re_transition, cf_lam, cf_turb)
        return cf * 0.5 * rho_s * u_e ** 2


def friction_coefficients(model: ViscousModel, mach: float, alpha_deg: float,
                          pieces) -> tuple[float, float]:
    """Sum friction over wall pieces; returns (dCl, dCd).

    pieces: iterable of (s, ds, tx, ty, rho_e, u_e, p_e) arrays per surface,
    where (tx, ty) is the unit vector of the edge velocity along the wall.
    """
    fx = fy = 0.0
    for s, ds, tx, ty, rho, u, p in pieces:
        tau = model.wall_shear(mach, s, rho, u, p)
        fx += np.sum(tau * ds * tx)
        fy += np.sum(tau * ds * ty)
    a = math.radians(alpha_deg)
    q = 0.5 * mach ** 2
    return ((fy * math.cos(a) - fx * math.sin(a)) / q,
            (fx * math.cos(a) + fy * math.sin(a)) / q)


def pieces_from_theory(result, gamma=1.4, n_sub=60):
    """Wall pieces from a shock-expansion TheoryResult (uniform panels)."""
    out = []
    run = {"upper": 0.0, "lower": 0.0}
    for ps in result.panels:
        (x0, y0), (x1, y1) = ps.p0, ps.p1
        L = math.hypot(x1 - x0, y1 - y0)
        t = (np.arange(n_sub) + 0.5) / n_sub
        s = run[ps.side] + t * L
        run[ps.side] += L
        ds = np.full(n_sub, L / n_sub)
        rho = np.full(n_sub, ps.rho_ratio)
        p = np.full(n_sub, ps.p_ratio / gamma)
        u = ps.M * np.sqrt(gamma * p / rho)
        tx = np.full(n_sub, (x1 - x0) / L)
        ty = np.full(n_sub, (y1 - y0) / L)
        out.append((s, ds, tx, ty, rho, u, p))
    return out


def pieces_from_euler(result):
    """Wall pieces from an EulerResult, edge state = first cell off the wall."""
    g = result.grid
    out = []
    for blk, W, jn in ((g.upper, result.W_upper[:, 0], 0), (g.lower, result.W_lower[:, -1], -1)):
        X, Y = blk.X[:, jn], blk.Y[:, jn]
        dx = np.diff(X)[g.wall]
        dy = np.diff(Y)[g.wall]
        ds = np.hypot(dx, dy)
        s = np.cumsum(ds) - 0.5 * ds
        tx, ty = dx / ds, dy / ds
        w = W[g.wall]
        ut = w[:, 1] * tx + w[:, 2] * ty            # tangential edge velocity
        sign = np.sign(ut)
        out.append((s, ds, tx * sign, ty * sign, w[:, 0], np.abs(ut), w[:, 3]))
    return out
