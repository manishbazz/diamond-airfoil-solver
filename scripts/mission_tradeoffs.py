"""What the placeholder choices cost: re-optimise the mission section (theory
fidelity) while varying one assumption at a time.

    python scripts/mission_tradeoffs.py            # writes results/mission_tradeoffs/

Sweeps: spar depth requirement, wing loading, cruise altitude, and the allowed
alpha range. Each point is a full constrained optimisation (Sobol + SLSQP,
one seed, smaller sample) starting from configs/mission_drone.json.
"""
import json
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diamond_cfd import mission as MS  # noqa: E402

SWEEPS = {
    "spar_depth_min": [0.0, 0.03, 0.035, 0.04, 0.045, 0.05],
    "wing_loading": [1500.0, 2500.0, 4000.0, 6000.0],
    "altitude": [9000.0, 12000.0, 15000.0, 18000.0],
    "alpha_range": [(0.0, 1.0), (0.0, 2.0), (0.0, 4.0)],
}


def base_cfg():
    d = {k: v for k, v in json.loads((ROOT / "configs" / "mission_drone.json").read_text()).items()
         if not k.startswith("_")}
    for k in ("thickness", "upper_frac", "x_ridge", "spar_x", "alpha_range"):
        d[k] = tuple(d[k])
    d.update(n_random=1024, seeds=[0], n_starts=6)
    return MS.MissionConfig(**d)


def best(cfg):
    ev, X, R, cands = MS.optimise(cfg, log=lambda s: None)
    feas = [c for c in cands if c["r"]["valid"] and c["r"]["feasible"]]
    if not feas:
        return None
    c = max(feas, key=lambda c: c["r"]["mission_ld"])
    af = MS.to_airfoil(c["x"])
    return dict(mission_ld=c["r"]["mission_ld"], t_over_c=af.thickness, x_u=af.x_u, x_l=af.x_l,
                upper_frac=af.t_u / af.thickness,
                alphas=[p["alpha"] for p in c["r"]["points"]], cl_req=ev.cl_req.tolist(),
                ld=[p["l_over_d"] for p in c["r"]["points"]])


def main():
    out = ROOT / "results" / "mission_tradeoffs"
    out.mkdir(parents=True, exist_ok=True)
    cfg0 = base_cfg()
    res = {}
    for key, vals in SWEEPS.items():
        res[key] = []
        for v in vals:
            r = best(replace(cfg0, **{key: v}))
            res[key].append(dict(value=v, result=r))
            print(key, v, None if r is None else round(r["mission_ld"], 4), flush=True)
    (out / "tradeoffs.json").write_text(json.dumps(res, indent=1, default=str))

    L = ["# What the assumptions cost", "",
         "Each row is a full re-optimisation (theory + friction, Sobol 1024 + SLSQP, one seed) "
         "from configs/mission_drone.json with one value changed.", ""]
    fig, axs = plt.subplots(1, len(SWEEPS), figsize=(14, 3.3))
    for ax, (key, rows) in zip(axs, res.items()):
        L += [f"## {key}", "", f"| {key} | mission L/D | t/c | x_u | x_l | upper share | trim alpha per Mach [deg] | Cl required |",
              "|---|---|---|---|---|---|---|---|"]
        xs, ys = [], []
        for row in rows:
            r = row["result"]
            v = row["value"]
            if r is None:
                L.append(f"| {v} | no feasible design | | | | | | |")
                continue
            L.append(f"| {v} | {r['mission_ld']:.3f} | {r['t_over_c']:.4f} | {r['x_u']:.3f} | {r['x_l']:.3f} | "
                     f"{r['upper_frac']:.3f} | {' / '.join(f'{a:.2f}' for a in r['alphas'])} | "
                     f"{' / '.join(f'{c:.4f}' for c in r['cl_req'])} |")
            xs.append(v[1] if isinstance(v, tuple) else v)
            ys.append(r["mission_ld"])
        L.append("")
        ax.plot(xs, ys, "o-")
        ax.set_xlabel(key + (" (max alpha)" if key == "alpha_range" else ""))
        ax.set_ylabel("mission L/D")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "tradeoffs.png", dpi=130)
    L.append("![tradeoffs](tradeoffs.png)")
    (out / "report.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
