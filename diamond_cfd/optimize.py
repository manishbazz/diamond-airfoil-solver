"""Global design optimisation of the diamond airfoil: best L/D with low drag.

Pipeline (each stage reusable on its own):

1. Global exploration: a space-filling quasi-random sample (scrambled Sobol)
   of the whole design space. Thousands of "absurdly random" designs make sure
   no region is missed, so the result is a global optimum and not just the
   nearest local hill.
2. Refinement from many starts: gradient optimisation (SLSQP) from the best,
   mutually distant sample points, a cross-entropy search (CEM) and,
   optionally, a PPO reinforcement-learning agent, each with several seeds.
3. Checks: the refined optimum must match or beat the best random design, and
   all seeds must agree.
4. Trade-off: the Pareto front of L/D against Cd (epsilon-constraint method:
   the best L/D for each drag cap).
5. Re-ranking of the top distinct designs at higher fidelity (Euler, RANS).

The objective is configurable (see `Objective`):
    J = (L/D) / LD_ref  -  w_drag * Cd / Cd_ref     subject to Cl >= cl_min
with w_drag = 0 for pure L/D. Cd_ref and LD_ref come from the random sample.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .aero import evaluate
from .env import DesignSpace, DiamondAirfoilEnv, EnvConfig
from .theory import DetachedShock
from .viscous import ViscousModel


# ----------------------------------------------------------------------------
@dataclass
class Objective:
    w_drag: float = 0.0          # weight on drag (0 = pure L/D)
    cl_min: float = 0.0          # minimum lift coefficient (constraint)
    ld_ref: float = 1.0          # normalisers, set from the sample
    cd_ref: float = 1.0
    penalty: float = 10.0        # per unit of Cl shortfall / cl_ref

    def __call__(self, r: dict) -> float:
        if not r["valid"]:
            return -1e3
        j = r["l_over_d"] / self.ld_ref - self.w_drag * r["cd"] / self.cd_ref
        if r["cl"] < self.cl_min:
            j -= self.penalty * (self.cl_min - r["cl"]) / max(self.cl_min, 1e-3)
        return float(j)


class Evaluator:
    """Design vector (physical units) -> aero dict, exact-key cache, eval counter."""

    def __init__(self, space: DesignSpace, mach: float, fidelity="theory",
                 viscous: ViscousModel | None = None, grid="coarse", **solve_kw):
        self.space, self.mach, self.fidelity = space, mach, fidelity
        self.viscous = viscous if viscous is not None else ViscousModel()
        self.grid, self.solve_kw = grid, solve_kw
        self.lo, self.hi = space.bounds
        self.cache: dict = {}
        self.n = 0

    def to_x(self, u):            # unit cube -> physical
        return self.lo + np.clip(u, 0, 1) * (self.hi - self.lo)

    def to_u(self, x):
        return (np.asarray(x) - self.lo) / (self.hi - self.lo)

    def __call__(self, x) -> dict:
        x = np.clip(np.asarray(x, float), self.lo, self.hi)
        key = tuple(np.round(x, 12))
        if key in self.cache:
            return self.cache[key]
        af, alpha = self.space.to_airfoil(x)
        try:
            r = evaluate(af, self.mach, alpha, fidelity=self.fidelity, viscous=self.viscous,
                         grid=self.grid, **self.solve_kw)
            out = dict(valid=bool(np.isfinite(r.cd) and r.cd > 0), cl=float(r.cl),
                       cd=float(r.cd), cd_wave=float(r.cd_wave),
                       cd_friction=float(r.cd_friction), l_over_d=float(r.l_over_d),
                       converged=bool(r.converged), wall_time=float(r.wall_time or 0.0))
        except (DetachedShock, FloatingPointError, ValueError) as e:
            out = dict(valid=False, error=str(e), cl=0.0, cd=math.inf, l_over_d=0.0)
        self.n += 1
        self.cache[key] = out
        return out


# ----------------------------------------------------------------------------
def sobol_sample(ev: Evaluator, n: int, seed: int = 0):
    """Stage 1: scrambled Sobol sample of the unit cube (n rounded up to 2^k)."""
    from scipy.stats import qmc
    m = int(math.ceil(math.log2(max(n, 2))))
    U = qmc.Sobol(d=len(ev.lo), scramble=True, seed=seed).random_base2(m)
    X = ev.to_x(U)
    R = [ev(x) for x in X]
    return X, R


def pick_starts(X, scores, k, lo, hi, min_dist=0.15):
    """Best k sample points that are at least min_dist apart (unit-cube metric)."""
    U = (X - lo) / (hi - lo)
    chosen = []
    for i in np.argsort(scores)[::-1]:
        if all(np.linalg.norm(U[i] - U[j]) >= min_dist for j in chosen):
            chosen.append(i)
        if len(chosen) == k:
            break
    return [X[i] for i in chosen]


def slsqp(ev: Evaluator, obj: Objective, x0, cd_cap: float | None = None, maxiter=200):
    """Local gradient refinement in the unit cube, optional constraint Cd <= cd_cap.
    The Cl >= cl_min requirement is a hard constraint here."""
    from scipy.optimize import minimize
    f = lambda u: -obj(ev(ev.to_x(u)))  # noqa: E731
    cons = []
    if cd_cap is not None:
        cons.append(dict(type="ineq", fun=lambda u: (cd_cap - ev(ev.to_x(u))["cd"]) / obj.cd_ref))
    if obj.cl_min > 0:
        cons.append(dict(type="ineq", fun=lambda u: ev(ev.to_x(u))["cl"] - obj.cl_min))
    r = minimize(f, ev.to_u(x0), method="SLSQP", bounds=[(0, 1)] * len(ev.lo),
                 constraints=cons, options=dict(maxiter=maxiter, ftol=1e-10, eps=1e-6))
    return ev.to_x(r.x)


def cem(ev: Evaluator, obj: Objective, iters=40, pop=64, elite=8, seed=0, history=None):
    """Cross-entropy method in the unit cube, started from the whole space."""
    rng = np.random.default_rng(seed)
    d = len(ev.lo)
    mu, sd = np.full(d, 0.5), np.full(d, 0.3)
    best_j, best_u = -np.inf, None
    for _ in range(iters):
        U = np.clip(rng.normal(mu, sd, (pop, d)), 0, 1)
        f = np.array([obj(ev(ev.to_x(u))) for u in U])
        idx = np.argsort(f)[-elite:]
        mu, sd = U[idx].mean(0), U[idx].std(0) + 1e-3
        if f[idx[-1]] > best_j:
            best_j, best_u = f[idx[-1]], U[idx[-1]].copy()
        if history is not None:
            history.append(best_j)
    return ev.to_x(best_u)


def ppo(space: DesignSpace, mach: float, viscous, obj: Objective, steps=30000, seed=0,
        horizon=20, step_size=0.1, history=None):
    """Train a PPO agent (stable-baselines3) on the theory environment with the
    configured objective as reward; return the best design it visited.
    Returns None when stable-baselines3 is not installed."""
    try:
        import gymnasium as gym
        from stable_baselines3 import PPO
    except ImportError:
        return None

    class ObjectiveReward(gym.Wrapper):
        def __init__(self, env):
            super().__init__(env)
            self.best = (-np.inf, None)

        def _track(self, info):
            j = obj(info)
            if info["valid"] and j > self.best[0]:
                self.best = (j, self.env.unwrapped.x.copy())
            return j

        def reset(self, **kw):
            o, info = self.env.reset(**kw)
            self._track(info)
            return o, info

        def step(self, a):
            o, r, term, trunc, info = self.env.step(a)
            j = self._track(info)
            if history is not None:
                history.append(self.best[0])
            return o, (r if not info["valid"] else j), term, trunc, info

    base = DiamondAirfoilEnv(EnvConfig(mach=mach, fidelity="theory", viscous=viscous, space=space,
                                       horizon=horizon, step_size=step_size, cache_decimals=6))
    env = ObjectiveReward(base)
    env.reset(seed=seed)
    model = PPO("MlpPolicy", env, seed=seed, verbose=0, n_steps=1024, batch_size=256,
                gamma=0.9, ent_coef=0.01, device="cpu")
    model.learn(steps)
    # greedy roll-outs of the trained policy from random starts
    for k in range(20):
        o, _ = env.reset(seed=10_000 + seed * 100 + k)
        for _ in range(horizon):
            a, _ = model.predict(o, deterministic=True)
            o, _, term, trunc, _ = env.step(a)
            if term or trunc:
                break
    return env.best[1]


def pareto_mask(cd, ld):
    """Non-dominated points: lower Cd and higher L/D are both better."""
    order = np.argsort(cd)
    keep = np.zeros(len(cd), bool)
    best = -np.inf
    for i in order:
        if ld[i] > best:
            keep[i], best = True, ld[i]
    return keep


def pareto_front(ev: Evaluator, obj_ld: Objective, starts, cd_lo, cd_hi, n=15):
    """Epsilon-constraint front: max L/D subject to Cd <= cap for caps in [cd_lo, cd_hi]."""
    pts = []
    for cap in np.linspace(cd_lo, cd_hi, n):
        best = None
        for x0 in starts:
            x = slsqp(ev, obj_ld, x0, cd_cap=cap)
            r = ev(x)
            if r["valid"] and r["cd"] <= cap * (1 + 1e-6) and r["cl"] >= obj_ld.cl_min - 1e-6:
                if best is None or r["l_over_d"] > best[1]["l_over_d"]:
                    best = (x, r)
        if best:
            pts.append(dict(cd_cap=float(cap), x=best[0].tolist(), **best[1]))
    return pts


def distinct(cands, k, lo, hi, min_dist=0.05):
    """Top k candidates (sorted by 'score') that differ by >= min_dist in the unit cube."""
    out = []
    for c in sorted(cands, key=lambda c: -c["score"]):  # stable: ties keep input order
        u = (np.asarray(c["x"]) - lo) / (hi - lo)
        if all(np.linalg.norm(u - (np.asarray(o["x"]) - lo) / (hi - lo)) >= min_dist for o in out):
            out.append(c)
        if len(out) == k:
            break
    return out


@dataclass
class OptConfig:
    mach: float = 3.0
    p_inf: float = 70.5e3
    T_inf: float = 268.7
    chord: float = 1.0
    regime: str = "turbulent"
    thickness: tuple = (0.05, 0.12)
    upper_frac: tuple = (0.2, 0.8)
    x_ridge: tuple = (0.25, 0.75)
    alpha: tuple = (0.0, 8.0)
    w_drag: float = 0.0
    cl_min: float = 0.0
    n_random: int = 16384
    n_starts: int = 8
    seeds: list = field(default_factory=lambda: [0, 1, 2])
    cem_iters: int = 40
    rl_steps: int = 30000
    pareto_points: int = 15
    top_k: int = 5
    euler_grid: str = "medium"
    rans_top: int = 3
    rans_grid: str = "medium"
    rans_max_time: float = 900.0
