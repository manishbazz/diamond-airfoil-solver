"""Mission-based ("practical") optimisation of a diamond airfoil section.

Instead of the best peak L/D at one Mach number, the section is designed to
carry a required weight over several cruise Mach numbers, with the limits a
real airframe has built in.

Flight condition at each Mach M_i (ISA altitude h, wing loading W/S):
    q_i      = 0.5 gamma p(h) M_i^2
    Cl_req,i = (W/S) / q_i                    (lift = weight in level cruise)

Shape variables (shared by all Mach numbers):
    thickness t/c, upper_frac = t_u / t, x_u, x_l
Angle of attack:
    alpha_mode "trim":  at each Mach alpha_i is solved so that Cl = Cl_req,i,
                        and must lie in alpha_range (default 0..4 deg).
    alpha_mode "fixed": alpha = alpha_fixed at every Mach (e.g. 0 deg, body
                        fixed to the fuselage); Cl_i >= Cl_req,i must then come
                        from the shape alone.

Objective (minimise), the weighted drag per unit weight:
    J = sum_i w_i * D_i / W = sum_i w_i * Cd_i / Cl_req,i = sum_i w_i / (L/D)_i
Mission L/D is reported as 1/J.

Constraints (all configurable, g >= 0 means satisfied):
    t/c >= tc_min (bound), cross-section area >= area_min,
    spar depth (local thickness) >= spar_depth_min over spar_x = (x0, x1),
    leading- and trailing-edge included angles >= le_angle_min / te_angle_min,
    alpha in alpha_range (trim) or Cl >= Cl_req (fixed),
    centre-of-pressure travel over the Mach range <= xcp_shift_max,
    attached leading-edge shocks at every Mach.

Physics: exact shock-expansion theory + Eckert reference-temperature skin
friction (fidelity "theory"), re-ranked with Euler and RANS by the driver
script. 2-D section only: no sweep, tip or fuselage effects, and no subsonic or
transonic (take-off, landing) analysis.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .aero import evaluate
from .geometry import DiamondAirfoil
from .theory import DetachedShock
from .viscous import ViscousModel

G0, R_AIR, GAMMA = 9.80665, 287.05, 1.4


def isa(h: float) -> tuple[float, float]:
    """ISA static pressure [Pa] and temperature [K] at geometric altitude h [m] (0-20 km)."""
    if h <= 11000.0:
        T = 288.15 - 0.0065 * h
        return 101325.0 * (T / 288.15) ** (G0 / (0.0065 * R_AIR)), T
    p11 = 101325.0 * (216.65 / 288.15) ** (G0 / (0.0065 * R_AIR))
    return p11 * math.exp(-G0 * (h - 11000.0) / (R_AIR * 216.65)), 216.65


@dataclass
class MissionConfig:
    # --- flight condition (placeholders: set to your vehicle) -------------------
    wing_loading: float = 2500.0        # W/S [N/m^2]
    altitude: float | list = 12000.0    # m (ISA); one value, or one per Mach
    chord: float = 0.3                  # m (sets Reynolds number)
    regime: str = "turbulent"
    machs: list = field(default_factory=lambda: [1.5, 2.0, 3.0])
    weights: list = field(default_factory=lambda: [0.25, 0.5, 0.25])
    cl_req: list | None = None          # override the W/S-derived Cl per Mach
    # --- design space -----------------------------------------------------------
    thickness: tuple = (0.05, 0.12)     # lower bound = structural minimum t/c
    upper_frac: tuple = (0.25, 0.75)
    x_ridge: tuple = (0.25, 0.75)
    # --- practical constraints ----------------------------------------------------
    area_min: float = 0.0               # cross-section area / c^2 (diamond: = t/2)
    spar_depth_min: float = 0.04        # local thickness / c over the spar box
    spar_x: tuple = (0.30, 0.60)        # spar box chord range
    le_angle_min: float = 5.0           # deg, included angle at the leading edge
    te_angle_min: float = 5.0           # deg, included angle at the trailing edge
    alpha_mode: str = "trim"            # "trim" or "fixed"
    alpha_range: tuple = (0.0, 4.0)     # deg, allowed cruise alpha (trim mode)
    alpha_fixed: float = 0.0            # deg (fixed mode)
    xcp_shift_max: float = 0.10         # max centre-of-pressure travel over Mach range (x/c)
    # --- search -------------------------------------------------------------------
    n_random: int = 4096
    n_starts: int = 8
    seeds: list = field(default_factory=lambda: [0, 1, 2])
    top_k: int = 4
    euler_grid: str = "medium"
    rans_top: int = 2
    rans_grid: str = "medium"
    rans_max_time: float = 900.0
    # --- robustness -----------------------------------------------------------------
    angle_tol: float = 0.5              # +/- deg manufacturing error on each face angle
    n_monte_carlo: int = 2000

    def altitudes(self) -> list:
        h = self.altitude
        return list(h) if isinstance(h, (list, tuple)) else [h] * len(self.machs)

    def viscous(self, i: int = 0) -> ViscousModel:
        p, T = isa(self.altitudes()[i])
        return ViscousModel(p_inf=p, T_inf=T, chord=self.chord, regime=self.regime)

    def required_cl(self) -> np.ndarray:
        if self.cl_req is not None:
            return np.asarray(self.cl_req, float)
        p = np.array([isa(h)[0] for h in self.altitudes()])
        q = 0.5 * GAMMA * p * np.asarray(self.machs, float) ** 2
        return self.wing_loading / q

    @property
    def w(self) -> np.ndarray:
        w = np.asarray(self.weights, float)
        return w / w.sum()

    @property
    def bounds(self):
        lo = np.array([self.thickness[0], self.upper_frac[0], self.x_ridge[0], self.x_ridge[0]])
        hi = np.array([self.thickness[1], self.upper_frac[1], self.x_ridge[1], self.x_ridge[1]])
        return lo, hi


NAMES = ["thickness", "upper_frac", "x_u", "x_l"]


def to_airfoil(x) -> DiamondAirfoil:
    t, f, xu, xl = map(float, x)
    return DiamondAirfoil(t * f, t * (1 - f), xu, xl)


def from_airfoil(af: DiamondAirfoil) -> np.ndarray:
    t = af.thickness
    return np.array([t, af.t_u / t, af.x_u, af.x_l])


def face_angles(af: DiamondAirfoil) -> np.ndarray:
    """Face angles to the chord [deg]: upper front, upper rear, lower front, lower rear."""
    return np.degrees([math.atan2(af.t_u, af.x_u), math.atan2(af.t_u, 1 - af.x_u),
                       math.atan2(af.t_l, af.x_l), math.atan2(af.t_l, 1 - af.x_l)])


def from_face_angles(a_deg) -> DiamondAirfoil:
    """Inverse of face_angles (chord fixed at 1)."""
    uf, ur, lf, lr = np.tan(np.radians(a_deg))
    xu = ur / (uf + ur)
    xl = lr / (lf + lr)
    return DiamondAirfoil(xu * uf, xl * lf, xu, xl)


def geometry_metrics(af: DiamondAirfoil, cfg: MissionConfig) -> dict:
    a = face_angles(af)
    h = lambda x: float(af.upper(x) - af.lower(x))  # noqa: E731 (thickness is concave: min at ends)
    return dict(t_over_c=af.thickness, area=af.area,
                spar_depth=min(h(cfg.spar_x[0]), h(cfg.spar_x[1])),
                le_angle=a[0] + a[2], te_angle=a[1] + a[3])


class MissionEvaluator:
    """Shape -> per-Mach trimmed aero, objective and constraints (cached)."""

    def __init__(self, cfg: MissionConfig, fidelity: str = "theory"):
        self.cfg, self.fidelity = cfg, fidelity
        self.vms = {M: cfg.viscous(i) for i, M in enumerate(cfg.machs)}
        self.cl_req = cfg.required_cl()
        self.lo, self.hi = cfg.bounds
        self.cache: dict = {}
        self.n = 0

    def to_x(self, u):
        return self.lo + np.clip(u, 0, 1) * (self.hi - self.lo)

    def to_u(self, x):
        return (np.asarray(x) - self.lo) / (self.hi - self.lo)

    def aero(self, af, mach, alpha):
        r = evaluate(af, mach, alpha, fidelity="theory", viscous=self.vms[mach])
        return r

    def trim(self, af, mach, cl_target):
        """Alpha [deg] giving Cl = cl_target (Cl is monotonic in alpha)."""
        # secant iteration from alpha = 0 with the linear-theory slope as first guess;
        # stays near the answer so a far-off alpha cannot detach the shock
        slope = math.radians(4.0 / math.sqrt(mach * mach - 1.0))   # dCl/dalpha per deg
        a0, f0 = 0.0, self.aero(af, mach, 0.0).cl - cl_target
        a1 = a0 - f0 / slope
        for _ in range(30):
            f1 = self.aero(af, mach, a1).cl - cl_target
            if abs(f1) < 1e-10:
                return a1
            if f1 == f0:
                break
            a0, a1, f0 = a1, a1 - f1 * (a1 - a0) / (f1 - f0), f1
            if abs(a1) > 15:
                raise ValueError("cannot trim")
        return a1

    def point(self, af, mach, alpha) -> dict:
        r = self.aero(af, mach, alpha)
        a = math.radians(alpha)
        cn = r.cl * math.cos(a) + r.cd_wave * math.sin(a)
        xcp = -r.cm_le / cn if abs(cn) > 1e-9 else float("nan")
        # aerodynamic centre from a small alpha step (pressure forces)
        r2 = self.aero(af, mach, alpha + 0.1)
        dcl = r2.cl - r.cl
        x_ac = -(r2.cm_le - r.cm_le) / dcl if dcl else float("nan")
        return dict(mach=mach, alpha=alpha, cl=r.cl, cd=r.cd, cd_wave=r.cd_wave,
                    cd_friction=r.cd_friction, l_over_d=r.l_over_d, cm_le=r.cm_le,
                    xcp=xcp, x_ac=x_ac, cm_ac=r.cm_le + x_ac * cn)

    def __call__(self, x) -> dict:
        x = np.clip(np.asarray(x, float), self.lo, self.hi)
        key = tuple(np.round(x, 12))
        if key not in self.cache:
            self.cache[key] = self.evaluate_airfoil(to_airfoil(x))
            self.n += 1
        return self.cache[key]

    def evaluate_airfoil(self, af: DiamondAirfoil) -> dict:
        cfg = self.cfg
        geo = geometry_metrics(af, cfg)
        pts = []
        try:
            for M, clr in zip(cfg.machs, self.cl_req):
                alpha = self.trim(af, M, clr) if cfg.alpha_mode == "trim" else cfg.alpha_fixed
                pts.append(self.point(af, M, alpha))
        except (DetachedShock, ValueError, FloatingPointError) as e:
            return dict(valid=False, error=str(e), J=math.inf, mission_ld=0.0, geo=geo,
                        g=np.full(self.n_con, -1.0), points=[])
        cd = np.array([p["cd"] for p in pts])
        cl = np.array([p["cl"] for p in pts])
        J = float(np.sum(cfg.w * cd / self.cl_req))
        g = self._constraints(geo, pts, cl)
        return dict(valid=True, J=J, mission_ld=1.0 / J, geo=geo, points=pts, g=g,
                    feasible=bool(np.all(g >= -1e-6)))

    @property
    def n_con(self):
        return 5 + 2 * len(self.cfg.machs)

    def constraint_names(self):
        n = ["area", "spar_depth", "le_angle", "te_angle", "xcp_shift"]
        for M in self.cfg.machs:
            n += [f"alpha_min@M{M}", f"alpha_max@M{M}"] if self.cfg.alpha_mode == "trim" else \
                 [f"cl_req@M{M}", f"(unused)@M{M}"]
        return n

    def _constraints(self, geo, pts, cl):
        c = self.cfg
        xcp = [p["xcp"] for p in pts]
        g = [(geo["area"] - c.area_min) / 0.01,
             (geo["spar_depth"] - c.spar_depth_min) / max(c.spar_depth_min, 1e-3),
             (geo["le_angle"] - c.le_angle_min) / max(c.le_angle_min, 1.0),
             (geo["te_angle"] - c.te_angle_min) / max(c.te_angle_min, 1.0),
             (c.xcp_shift_max - (max(xcp) - min(xcp))) / max(c.xcp_shift_max, 1e-3)]
        for p, clr in zip(pts, self.cl_req):
            if c.alpha_mode == "trim":
                g += [(p["alpha"] - c.alpha_range[0]) / 4.0, (c.alpha_range[1] - p["alpha"]) / 4.0]
            else:
                g += [(p["cl"] - clr) / clr, 1.0]
        return np.array(g)

    def penalised(self, r, J_ref=1.0) -> float:
        if not r["valid"]:
            return 1e3
        return r["J"] / J_ref + 10.0 * float(np.sum(np.maximum(0.0, -r["g"])))


# ----------------------------------------------------------------------------
def sobol(ev: MissionEvaluator, n: int, seed: int = 0):
    from scipy.stats import qmc
    m = int(math.ceil(math.log2(max(n, 2))))
    U = qmc.Sobol(d=4, scramble=True, seed=seed).random_base2(m)
    X = ev.to_x(U)
    return X, [ev(x) for x in X]


def slsqp(ev: MissionEvaluator, x0, J_ref: float, maxiter: int = 200):
    """Constrained gradient refinement in the unit cube."""
    from scipy.optimize import minimize

    def f(u):
        r = ev(ev.to_x(u))
        return r["J"] / J_ref if r["valid"] else 1e3

    def g(u):
        return ev(ev.to_x(u))["g"]

    r = minimize(f, ev.to_u(x0), method="SLSQP", bounds=[(0, 1)] * 4,
                 constraints=[dict(type="ineq", fun=g)],
                 options=dict(maxiter=maxiter, ftol=1e-11, eps=1e-6))
    return ev.to_x(r.x)


def pick_starts(X, scores, k, ev, min_dist=0.15):
    U = ev.to_u(X)
    chosen = []
    for i in np.argsort(scores):
        if all(np.linalg.norm(U[i] - U[j]) >= min_dist for j in chosen):
            chosen.append(i)
        if len(chosen) == k:
            break
    return [X[i] for i in chosen]


def optimise(cfg: MissionConfig, log=print):
    """Sobol sample -> SLSQP from distinct good starts, for every seed.
    Returns (evaluator, sample X, sample results, list of candidate dicts)."""
    ev = MissionEvaluator(cfg)
    cands = []
    X_all, R_all = [], []
    for seed in cfg.seeds:
        X, R = sobol(ev, cfg.n_random, seed)
        feas = [r for r in R if r["valid"] and r["feasible"]]
        J_ref = min(r["J"] for r in feas) if feas else 1.0
        scores = np.array([ev.penalised(r, J_ref) for r in R])
        ib = int(np.argmin(scores))
        cands.append(dict(x=X[ib], source=f"random(seed {seed})", seed=seed))
        for x0 in pick_starts(X, scores, cfg.n_starts, ev):
            x = slsqp(ev, x0, J_ref)
            cands.append(dict(x=x, source=f"slsqp(seed {seed})", seed=seed))
        X_all.append(X)
        R_all += R
        nf = len(feas)
        log(f"seed {seed}: {len(X)} random designs, {nf} feasible, best random mission L/D "
            f"{(1 / J_ref if feas else float('nan')):.4f}")
    for c in cands:
        r = ev(c["x"])
        c.update(r=r, score=-(ev.penalised(r)))
    return ev, np.vstack(X_all), R_all, cands


def distinct(cands, k, ev, min_dist=0.05):
    out = []
    for c in sorted(cands, key=lambda c: -c["score"]):
        u = ev.to_u(c["x"])
        if all(np.linalg.norm(u - ev.to_u(o["x"])) >= min_dist for o in out):
            out.append(c)
        if len(out) == k:
            break
    return out


def robustness(ev: MissionEvaluator, af: DiamondAirfoil, tol: float, n: int, seed: int = 0):
    """Face-angle manufacturing errors (uniform +/- tol deg on each of the 4 faces),
    alpha re-trimmed. Returns one-at-a-time table and Monte Carlo samples."""
    a0 = face_angles(af)
    base = ev.evaluate_airfoil(af)
    names = ["upper front", "upper rear", "lower front", "lower rear"]
    oat = []
    for i, nm in enumerate(names):
        for s in (-1, 1):
            a = a0.copy()
            a[i] += s * tol
            r = ev.evaluate_airfoil(from_face_angles(a))
            oat.append(dict(face=nm, delta=s * tol, valid=r["valid"],
                            mission_ld=r["mission_ld"], feasible=r.get("feasible", False),
                            alphas=[p["alpha"] for p in r["points"]],
                            spar_depth=r["geo"]["spar_depth"]))
    rng = np.random.default_rng(seed)
    mc = []
    for _ in range(n):
        a = a0 + rng.uniform(-tol, tol, 4)
        r = ev.evaluate_airfoil(from_face_angles(a))
        mc.append(dict(mission_ld=r["mission_ld"], feasible=r.get("feasible", False),
                       valid=r["valid"], g=r["g"].tolist(),
                       alphas=[p["alpha"] for p in r["points"]]))
    return base, oat, mc
