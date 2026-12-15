"""Optimise diamond-airfoil dimensions for L/D through the RL environment.

Runs a cross-entropy-method (CEM) search on the fast 'theory' fidelity (a
stand-in for an RL agent, no deep-learning dependencies), then re-checks the
best design with the Euler CFD solver. Usage:
    python scripts/optimize_demo.py [--mach 3.0] [--tmin 0.05] [--iters 30]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diamond_cfd.aero import evaluate  # noqa: E402
from diamond_cfd.env import DesignSpace, DiamondAirfoilEnv, EnvConfig  # noqa: E402


def cem(env, iters=30, pop=64, elite=8, seed=0):
    rng = np.random.default_rng(seed)
    env.reset(seed=seed)
    lo, hi = env.lo, env.hi
    mu, sd = 0.5 * (lo + hi), 0.3 * (hi - lo)
    best = (-np.inf, None)
    for _ in range(iters):
        X = np.clip(rng.normal(mu, sd, (pop, lo.size)), lo, hi)
        f = np.array([env.evaluate_design(x)["l_over_d"] if env.evaluate_design(x)["valid"] else -1
                      for x in X])
        idx = np.argsort(f)[-elite:]
        mu, sd = X[idx].mean(0), X[idx].std(0) + 1e-3 * (hi - lo)
        if f[idx[-1]] > best[0]:
            best = (f[idx[-1]], X[idx[-1]].copy())
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mach", type=float, default=3.0)
    ap.add_argument("--tmin", type=float, default=0.05, help="minimum t/c (structural)")
    ap.add_argument("--iters", type=int, default=30)
    a = ap.parse_args()
    space = DesignSpace(thickness=(a.tmin, 0.12))
    env = DiamondAirfoilEnv(EnvConfig(mach=a.mach, fidelity="theory", space=space))
    ld, x = cem(env, a.iters)
    env.x = x
    d = env.design_dict()
    print(f"best (theory + friction) L/D = {ld:.3f} after {env.n_evals} evaluations")
    for k, v in d.items():
        print(f"  {k:10s} {v:.4f}")
    af, alpha = space.to_airfoil(x)
    r = evaluate(af, a.mach, alpha, fidelity="euler", grid="medium")
    print(f"Euler check: Cl={r.cl:.5f} Cd={r.cd:.5f} (wave {r.cd_wave:.5f}, friction "
          f"{r.cd_friction:.5f}) L/D={r.l_over_d:.3f}  [{r.wall_time:.1f} s]")
    base = evaluate(space.to_airfoil(np.array([0.1055, 0.5, 0.5, 0.5, 2.77]))[0], a.mach, 2.77,
                    fidelity="euler", grid="medium")
    print(f"Baseline (Fluent case shape, alpha 2.77): L/D={base.l_over_d:.3f}")


if __name__ == "__main__":
    main()
