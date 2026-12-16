"""Reinforcement-learning environment: optimise diamond-airfoil dimensions for L/D.

Gymnasium API (reset / step). If `gymnasium` is installed the class is a real
`gymnasium.Env` with Box spaces, so Stable-Baselines3 and friends work as is.

Design variables (non-dimensional by chord), in this order:
    thickness  t/c  = t_u + t_l          (bounded below: structural constraint)
    upper_frac      = t_u / (t_u + t_l)  (0.5 = symmetric about the chord)
    x_u, x_l        ridge positions
    alpha           angle of attack [deg]
With design="symmetric" only (thickness, x_ridge, alpha) are used.

Each step the agent nudges the design (action in [-1, 1] scaled by
`step_size` times the variable range). The reward is the L/D of the new
design (Cl/Cd with wave + friction drag). An invalid design (detached shock,
solver failure) ends the episode with `invalid_reward`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .aero import evaluate
from .geometry import DiamondAirfoil
from .theory import DetachedShock
from .viscous import ViscousModel

try:  # optional dependency
    import gymnasium as gym
    from gymnasium import spaces
    _Base = gym.Env
except ImportError:  # pragma: no cover
    gym = spaces = None
    _Base = object


@dataclass
class DesignSpace:
    design: str = "full"                       # "full" or "symmetric"
    thickness: tuple = (0.05, 0.12)            # t/c bounds (min = structural limit)
    upper_frac: tuple = (0.2, 0.8)
    x_ridge: tuple = (0.25, 0.75)
    alpha: tuple = (0.0, 8.0)                  # deg

    @property
    def names(self):
        if self.design == "symmetric":
            return ["thickness", "x_ridge", "alpha"]
        return ["thickness", "upper_frac", "x_u", "x_l", "alpha"]

    @property
    def bounds(self):
        b = {"thickness": self.thickness, "upper_frac": self.upper_frac,
             "x_ridge": self.x_ridge, "x_u": self.x_ridge, "x_l": self.x_ridge,
             "alpha": self.alpha}
        lo = np.array([b[n][0] for n in self.names], dtype=float)
        hi = np.array([b[n][1] for n in self.names], dtype=float)
        return lo, hi

    def to_airfoil(self, x: np.ndarray) -> tuple[DiamondAirfoil, float]:
        d = dict(zip(self.names, map(float, x)))
        if self.design == "symmetric":
            af = DiamondAirfoil.symmetric(d["thickness"], d["x_ridge"])
        else:
            t = d["thickness"]
            af = DiamondAirfoil(t * d["upper_frac"], t * (1 - d["upper_frac"]), d["x_u"], d["x_l"])
        return af, d["alpha"]


@dataclass
class EnvConfig:
    mach: float | tuple = 3.0            # fixed, or (lo, hi) sampled each episode
    fidelity: str = "theory"             # "theory" (ms), "euler" (s) or "rans" (min)
    grid: str = "coarse"                 # Euler grid preset
    viscous: ViscousModel | None = field(default_factory=ViscousModel)
    space: DesignSpace = field(default_factory=DesignSpace)
    horizon: int = 20
    step_size: float = 0.1               # fraction of each variable's range per unit action
    invalid_reward: float = -1.0
    random_start: bool = True
    cache_decimals: int = 4


class DiamondAirfoilEnv(_Base):
    metadata = {"render_modes": []}

    def __init__(self, config: EnvConfig | None = None, **overrides):
        self.cfg = config or EnvConfig()
        for k, v in overrides.items():
            setattr(self.cfg, k, v)
        self.lo, self.hi = self.cfg.space.bounds
        n = len(self.lo)
        self._cache: dict = {}
        self.n_evals = 0
        self.rng = np.random.default_rng()
        if spaces is not None:
            self.action_space = spaces.Box(-1.0, 1.0, (n,), dtype=np.float32)
            # normalised design (n) + Mach + [Cl, Cd*10, (L/D)/10]
            self.observation_space = spaces.Box(-20.0, 20.0, (n + 4,), dtype=np.float32)
        self.x = None
        self.mach = None
        self.t = 0
        self.best = (-math.inf, None)

    # ------------------------------------------------------------------
    def _norm(self, x):
        return 2 * (x - self.lo) / (self.hi - self.lo) - 1

    def evaluate_design(self, x: np.ndarray, mach: float | None = None) -> dict:
        """Evaluate one design vector (physical units); cached."""
        mach = self.mach if mach is None else mach
        x = np.clip(np.asarray(x, dtype=float), self.lo, self.hi)
        key = (round(mach, 4),) + tuple(np.round(x, self.cfg.cache_decimals))
        if key in self._cache:
            return self._cache[key]
        af, alpha = self.cfg.space.to_airfoil(x)
        try:
            r = evaluate(af, mach, alpha, fidelity=self.cfg.fidelity,
                         viscous=self.cfg.viscous, grid=self.cfg.grid)
            out = dict(valid=bool(np.isfinite(r.cd) and r.cd > 0), cl=r.cl, cd=r.cd,
                       cd_wave=r.cd_wave, cd_friction=r.cd_friction, l_over_d=r.l_over_d,
                       converged=r.converged)
        except (DetachedShock, FloatingPointError, ValueError) as e:
            out = dict(valid=False, error=str(e), cl=0.0, cd=0.0, l_over_d=0.0)
        self.n_evals += 1
        self._cache[key] = out
        return out

    def _obs(self, res):
        o = np.concatenate([self._norm(self.x), [self.mach, res["cl"], 10 * res["cd"],
                                                 res["l_over_d"] / 10]])
        return np.clip(o, -20, 20).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        if _Base is not object:
            super().reset(seed=seed)
            self.rng = self.np_random
        elif seed is not None:
            self.rng = np.random.default_rng(seed)
        m = self.cfg.mach
        self.mach = float(self.rng.uniform(*m)) if isinstance(m, tuple) else float(m)
        if options and "x" in options:
            self.x = np.clip(np.asarray(options["x"], float), self.lo, self.hi)
        elif self.cfg.random_start:
            self.x = self.rng.uniform(self.lo, self.hi)
        else:
            self.x = 0.5 * (self.lo + self.hi)
        self.t = 0
        res = self.evaluate_design(self.x)
        return self._obs(res), dict(res, design=self.design_dict())

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float), -1, 1)
        self.x = np.clip(self.x + a * self.cfg.step_size * (self.hi - self.lo), self.lo, self.hi)
        self.t += 1
        res = self.evaluate_design(self.x)
        truncated = self.t >= self.cfg.horizon
        if not res["valid"]:
            return self._obs(res), self.cfg.invalid_reward, True, truncated, dict(res)
        if res["l_over_d"] > self.best[0]:
            self.best = (res["l_over_d"], self.design_dict())
        return self._obs(res), float(res["l_over_d"]), False, truncated, dict(res, design=self.design_dict())

    def design_dict(self):
        af, alpha = self.cfg.space.to_airfoil(self.x)
        return dict(af.to_dict(), alpha_deg=alpha, mach=self.mach, thickness=af.thickness)
