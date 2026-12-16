"""Find the diamond airfoil with the best L/D (and low drag), globally.

    python scripts/train_optimizer.py                          # defaults: configs/mach3.json
    python scripts/train_optimizer.py --config configs/mach3.json --w-drag 0.5
    python scripts/train_optimizer.py --rans-top 0             # skip RANS (fast)
    python scripts/train_optimizer.py --rl-steps 0             # skip the PPO agent

Stages: Sobol random sample (global exploration) -> SLSQP from the best distinct
samples + CEM + PPO, for every seed (theory fidelity, ~1 ms per design) ->
validation against the random sample and across seeds -> Pareto front of L/D
vs Cd -> Euler and RANS re-ranking of the top distinct designs.

Writes results/<name>/: report.md, summary.json, sample.csv and plots.
Objective: J = (L/D)/LD_ref - w_drag * Cd/Cd_ref, with Cl >= cl_min.
"""
import argparse
import csv
import json
import sys
import time
from dataclasses import asdict, fields
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diamond_cfd import optimize as O  # noqa: E402
from diamond_cfd.env import DesignSpace  # noqa: E402
from diamond_cfd.viscous import ViscousModel  # noqa: E402


def load_config(argv=None) -> tuple[O.OptConfig, str, Path]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs" / "mach3.json"))
    ap.add_argument("--name", default=None, help="results sub-folder (default: config name)")
    for f in fields(O.OptConfig):
        flag = "--" + f.name.replace("_", "-")
        if f.type in ("float", float):
            ap.add_argument(flag, type=float)
        elif f.type in ("int", int):
            ap.add_argument(flag, type=int)
        elif f.type in ("str", str):
            ap.add_argument(flag)
        elif f.name == "seeds":
            ap.add_argument(flag, type=int, nargs="+")
        else:  # tuples: two numbers
            ap.add_argument(flag, type=float, nargs=2)
    a = ap.parse_args(argv)
    cfg = O.OptConfig()
    if a.config and Path(a.config).exists():
        for k, v in json.loads(Path(a.config).read_text()).items():
            if k.startswith("_"):
                continue
            setattr(cfg, k, tuple(v) if isinstance(getattr(cfg, k), tuple) else v)
    for f in fields(O.OptConfig):
        v = getattr(a, f.name)
        if v is not None:
            setattr(cfg, f.name, tuple(v) if isinstance(getattr(cfg, f.name), tuple) else v)
    name = a.name or Path(a.config).stem
    if cfg.w_drag:
        name += f"_wdrag{cfg.w_drag:g}"
    return cfg, name, ROOT / "results" / name


def main(argv=None):
    cfg, name, out = load_config(argv)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    space = DesignSpace(thickness=cfg.thickness, upper_frac=cfg.upper_frac,
                        x_ridge=cfg.x_ridge, alpha=cfg.alpha)
    vm = ViscousModel(p_inf=cfg.p_inf, T_inf=cfg.T_inf, chord=cfg.chord, regime=cfg.regime)
    ev = O.Evaluator(space, cfg.mach, "theory", vm)
    lo, hi = ev.lo, ev.hi
    names = space.names
    log = lambda s: print(f"[{time.time() - t0:7.1f} s] {s}", flush=True)  # noqa: E731

    # ---- 1. global exploration -------------------------------------------------
    X, R = O.sobol_sample(ev, cfg.n_random, seed=0)
    ld = np.array([r["l_over_d"] for r in R])
    cd = np.array([r["cd"] if r["valid"] else np.nan for r in R])
    cl = np.array([r["cl"] for r in R])
    valid = np.array([r["valid"] for r in R])
    ok = valid & (cl >= cfg.cl_min)
    obj = O.Objective(w_drag=cfg.w_drag, cl_min=cfg.cl_min,
                      ld_ref=float(ld[ok].max()), cd_ref=float(np.nanmin(cd[ok])))
    score = np.array([obj(r) for r in R])
    i_rand = int(np.argmax(score))
    log(f"random sample: {len(X)} designs, {(~valid).sum()} invalid, best L/D {ld[i_rand]:.4f}")

    # ---- 2. refinement from many starts, every seed -----------------------------
    starts = O.pick_starts(X, score, cfg.n_starts, lo, hi)
    cands, per_seed, hist = [], [], {}
    def add(method, seed, x):
        r = ev(x)
        cands.append(dict(method=method, seed=seed, x=list(map(float, x)), score=obj(r), **r))
        return cands[-1]
    add("random", 0, X[i_rand])
    for x0 in starts:
        add("slsqp", -1, O.slsqp(ev, obj, x0))
    for s in cfg.seeds:
        rng = np.random.default_rng(100 + s)
        # each seed: SLSQP from its own random starts + CEM + PPO
        best_s = max((add("slsqp", s, O.slsqp(ev, obj, ev.to_x(rng.random(len(lo)))))
                      for _ in range(cfg.n_starts)), key=lambda c: c["score"])
        h = []
        c = add("cem", s, O.cem(ev, obj, iters=cfg.cem_iters, seed=s, history=h))
        hist[f"cem seed {s}"] = h
        row = dict(seed=s, slsqp=best_s["l_over_d"], cem=c["l_over_d"], ppo=None)
        if cfg.rl_steps > 0:
            h = []
            xp = O.ppo(space, cfg.mach, vm, obj, steps=cfg.rl_steps, seed=s, history=h)
            if xp is not None:
                p = add("ppo", s, xp)
                # polish the agent's design with a local gradient step
                pp = add("ppo+slsqp", s, O.slsqp(ev, obj, xp))
                row.update(ppo=p["l_over_d"], ppo_polished=pp["l_over_d"])
                hist[f"ppo seed {s}"] = h
            else:
                log("stable-baselines3 not installed: PPO skipped (pip install -r requirements-rl.txt)")
        per_seed.append(row)
        log(f"seed {s}: SLSQP {row['slsqp']:.4f}  CEM {row['cem']:.4f}  PPO {row['ppo']}")

    best = max(cands, key=lambda c: c["score"])

    # ---- 3. validation -----------------------------------------------------------
    seed_best = [max((c for c in cands if c["seed"] == s), key=lambda c: c["score"]) for s in cfg.seeds]
    seed_ld = np.array([c["l_over_d"] for c in seed_best])
    U = np.array([ev.to_u(c["x"]) for c in seed_best])
    checks = dict(
        beats_random=bool(best["score"] >= score[i_rand] - 1e-9),
        gain_over_random_pct=float(100 * (best["l_over_d"] / ld[i_rand] - 1)),
        seed_ld_spread_pct=float(100 * (seed_ld.max() - seed_ld.min()) / seed_ld.max()),
        seed_design_spread=float(np.max(np.ptp(U, axis=0))) if len(U) > 1 else 0.0,
    )
    checks["seeds_agree"] = bool(checks["seed_ld_spread_pct"] < 0.1)
    xb = np.array(best["x"])
    active = [n for n, v, l_, h_ in zip(names, xb, lo, hi)
              if abs(v - l_) < 1e-4 * (h_ - l_) or abs(v - h_) < 1e-4 * (h_ - l_)]
    log(f"best {best['method']} L/D {best['l_over_d']:.4f}; checks {checks}; at bounds: {active}")

    # ---- 4. Pareto front L/D vs Cd ---------------------------------------------------
    obj_ld = O.Objective(cl_min=cfg.cl_min, ld_ref=obj.ld_ref, cd_ref=obj.cd_ref)
    x_ld = max(cands, key=lambda c: obj_ld(c))
    front = O.pareto_front(ev, obj_ld, starts[:4] + [np.array(x_ld["x"])],
                           float(np.nanmin(cd[ok])), x_ld["cd"], cfg.pareto_points)
    log(f"Pareto front: {len(front)} points")

    # ---- 5. re-rank top designs with Euler and RANS -----------------------------------
    pool = cands + [dict(method="pareto", seed=-1, score=obj(p), **p) for p in front]
    ub = ev.to_u(best["x"])
    others = [c for c in pool if np.linalg.norm(ev.to_u(c["x"]) - ub) >= 0.05]
    top = [best] + O.distinct(others, cfg.top_k - 1, lo, hi)  # best is always first
    eu = O.Evaluator(space, cfg.mach, "euler", vm, grid=cfg.euler_grid)
    for c in top:
        c["euler"] = eu(c["x"])
        log(f"Euler {cfg.euler_grid}: theory L/D {c['l_over_d']:.4f} -> {c['euler']['l_over_d']:.4f}")
    top.sort(key=lambda c: -obj(c["euler"]))
    if cfg.rans_top > 0:
        ra = O.Evaluator(space, cfg.mach, "rans", vm, grid=cfg.rans_grid, max_time=cfg.rans_max_time)
        for c in top[:cfg.rans_top]:
            c["rans"] = ra(c["x"])
            log(f"RANS {cfg.rans_grid}: L/D {c['rans'].get('l_over_d', float('nan')):.4f} "
                f"({c['rans'].get('wall_time', 0):.0f} s)")
        top.sort(key=lambda c: -(obj(c["rans"]) if "rans" in c else -1e9))

    # ---- outputs ---------------------------------------------------------------------
    with open(out / "sample.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(names + ["valid", "cl", "cd", "l_over_d", "score"])
        for x, r, s in zip(X, R, score):
            w.writerow([f"{v:.6g}" for v in x] + [int(r["valid"]), f"{r['cl']:.6g}",
                                                  f"{r['cd']:.6g}", f"{r['l_over_d']:.6g}", f"{s:.6g}"])
    summary = dict(config=asdict(cfg), objective=asdict(obj), n_theory_evals=ev.n,
                   random_best=dict(x=X[i_rand].tolist(), **R[i_rand]), best=best,
                   per_seed=per_seed, checks=checks, active_bounds=active, pareto=front,
                   top=top, wall_time_s=time.time() - t0)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    plots(out, X, ld, cd, valid, front, best, X[i_rand], R[i_rand], hist, space, cfg)
    report(out, name, cfg, summary, names)
    log(f"done: {out}")


def plots(out, X, ld, cd, valid, front, best, xr, rr, hist, space, cfg):
    fig, ax = plt.subplots(figsize=(7, 5))
    sc = ax.scatter(cd[valid] * 1e4, ld[valid], c=X[valid, -1], s=3, cmap="viridis", alpha=0.5)
    fig.colorbar(sc, label="alpha [deg]")
    if front:
        f = sorted(front, key=lambda p: p["cd"])
        ax.plot([p["cd"] * 1e4 for p in f], [p["l_over_d"] for p in f], "r.-", lw=2,
                label="Pareto front (best L/D for each Cd)")
    ax.plot(rr["cd"] * 1e4, rr["l_over_d"], "ks", mfc="none", ms=10, label="best random design")
    ax.plot(best["cd"] * 1e4, best["l_over_d"], "r*", ms=16, label=f"optimum ({best['method']})")
    ax.set(xlabel="Cd [counts, 1e-4]", ylabel="L/D (theory + friction)",
           title=f"Mach {cfg.mach:g}: {valid.sum()} random designs vs optimum")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "ld_vs_cd_pareto.png", dpi=130)
    plt.close(fig)

    if hist:
        fig, ax = plt.subplots(figsize=(7, 4))
        for k, h in hist.items():
            ax.plot(np.arange(1, len(h) + 1) / len(h), h, label=k)
        ax.set(xlabel="fraction of training", ylabel="best objective so far",
               title="Convergence of each search, per seed")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "convergence.png", dpi=130)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 2.6))
    for x, lab, st in ((xr, "best random", "k--"), (np.array(best["x"]), "optimum", "r-")):
        af, a = space.to_airfoil(x)
        ax.plot([0, af.x_u, 1, af.x_l, 0], [0, af.t_u, 0, -af.t_l, 0], st,
                label=f"{lab}: t/c {af.thickness:.4f}, alpha {a:.2f} deg")
    ax.set_aspect("equal")
    ax.set(xlabel="x/c", ylabel="y/c")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "best_shape.png", dpi=130)
    plt.close(fig)


def report(out, name, cfg, S, names):
    b, c = S["best"], S["checks"]
    L = [f"# Optimisation result: {name}", "",
         f"Mach {cfg.mach:g}, p {cfg.p_inf / 1e3:g} kPa, T {cfg.T_inf:g} K, chord {cfg.chord:g} m, "
         f"{cfg.regime} friction. Objective: L/D/{S['objective']['ld_ref']:.3f} - "
         f"{cfg.w_drag:g} x Cd/{S['objective']['cd_ref']:.5f}, Cl >= {cfg.cl_min:g}.", "",
         "## Best design (theory + friction)", "", "| variable | value |", "|---|---|"]
    L += [f"| {n} | {v:.4f} |" for n, v in zip(names, b["x"])]
    L += [f"| Cl | {b['cl']:.5f} |", f"| Cd | {b['cd']:.5f} (wave {b['cd_wave']:.5f}, friction "
          f"{b['cd_friction']:.5f}) |", f"| L/D | {b['l_over_d']:.4f} |", "",
          f"Found by: {b['method']}. Variables at a bound: {', '.join(S['active_bounds']) or 'none'}.", "",
          "## Checks", "",
          f"- Best of {cfg.n_random} random designs: L/D {S['random_best']['l_over_d']:.4f}. "
          f"Optimum beats it: {c['beats_random']} (+{c['gain_over_random_pct']:.2f}%).",
          f"- Spread of the best L/D across seeds {cfg.seeds}: {c['seed_ld_spread_pct']:.4f}% "
          f"(agree: {c['seeds_agree']}); largest design difference {c['seed_design_spread']:.4f} "
          "of a variable's range.", "",
          "| seed | SLSQP | CEM | PPO | PPO + SLSQP |", "|---|---|---|---|---|"]
    fmt = lambda v: "-" if v is None else f"{v:.4f}"  # noqa: E731
    L += [f"| {r['seed']} | {fmt(r['slsqp'])} | {fmt(r['cem'])} | {fmt(r.get('ppo'))} | "
          f"{fmt(r.get('ppo_polished'))} |" for r in S["per_seed"]]
    L += ["", "## Top designs at higher fidelity", "",
          "| # | found by | " + " | ".join(names) + " | L/D theory | L/D Euler | L/D RANS | Cd RANS |",
          "|---" * (len(names) + 6) + "|"]
    for i, t in enumerate(S["top"], 1):
        rn = t.get("rans")
        L.append(f"| {i} | {t['method']} | " + " | ".join(f"{v:.4f}" for v in t["x"]) +
                 f" | {t['l_over_d']:.4f} | {t['euler']['l_over_d']:.4f} | "
                 f"{fmt(rn['l_over_d']) if rn else '-'} | {fmt(rn['cd']) if rn else '-'} |")
    L += ["", "## Trade-off (Pareto front)", "", "| Cd cap | Cd | Cl | L/D |", "|---|---|---|---|"]
    L += [f"| {p['cd_cap']:.5f} | {p['cd']:.5f} | {p['cl']:.5f} | {p['l_over_d']:.4f} |"
          for p in sorted(S["pareto"], key=lambda p: p["cd"])]
    L += ["", "![L/D vs Cd](ld_vs_cd_pareto.png)", "", "![shape](best_shape.png)", "",
          "![convergence](convergence.png)", "",
          f"{S['n_theory_evals']} theory evaluations, total {S['wall_time_s'] / 60:.1f} min."]
    (out / "report.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
