"""Longer RANS runs of the mission optimum, with force-convergence histories.

    python scripts/rans_check.py --name mission_drone --machs 1.5 2.0 --max-time 2400

Reads results/<name>/summary.json (best design, trim alpha, flight conditions),
runs RANS SST at each Mach, and writes results/<name>/rans_check.md and
rans_convergence.png. Reports how much Cl and Cd still move over the last 25%
of the iterations, so an unconverged run can be judged on its forces.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diamond_cfd import mission as MS  # noqa: E402
from diamond_cfd.rans import RansConfig, RansSolver  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="mission_drone")
    ap.add_argument("--machs", type=float, nargs="+", default=[1.5, 2.0, 3.0])
    ap.add_argument("--max-time", type=float, default=2400.0)
    ap.add_argument("--grid", default="medium")
    a = ap.parse_args()
    out = ROOT / "results" / a.name
    s = json.loads((out / "summary.json").read_text())
    d = s["best"]["design"]
    af = MS.to_airfoil([d["thickness"], d["upper_frac"], d["x_u"], d["x_l"]])
    cfg = MS.MissionConfig(**{k: (tuple(v) if isinstance(v, list) and k in
                                  ("thickness", "upper_frac", "x_ridge", "spar_x", "alpha_range") else v)
                              for k, v in s["config"].items()})
    pts = {p["mach"]: p for p in s["best"]["theory"]["points"]}
    rows = []
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.5))
    for M in a.machs:
        i = cfg.machs.index(M)
        vm = cfg.viscous(i)
        th = pts[M]
        rc = RansConfig(mach=M, alpha_deg=th["alpha"], reynolds=vm.reynolds(M), T_inf=vm.T_inf)
        r = RansSolver(af, rc, a.grid).solve(max_time=a.max_time, verbose=True, log_every=5000)
        h = np.array(r.history)
        tail = h[h[:, 0] >= 0.75 * h[-1, 0]]
        rows.append(dict(mach=M, alpha=th["alpha"], cl=r.cl, cd=r.cd, cd_f=r.cd_friction,
                         ld=r.l_over_d, it=r.iterations, t=r.wall_time, conv=r.converged,
                         drop=r.residual_drop, sep=r.separated, yp=r.y_plus_max,
                         dcl=100 * np.ptp(tail[:, 2]) / abs(r.cl), dcd=100 * np.ptp(tail[:, 3]) / r.cd,
                         cl_th=th["cl"], cd_th=th["cd"]))
        axs[0].plot(h[:, 0], h[:, 2] / th["cl"], label=f"M{M}")
        axs[1].plot(h[:, 0], h[:, 3] / th["cd"], label=f"M{M}")
        print(rows[-1], flush=True)
    for ax, lab in zip(axs, ("Cl RANS / Cl theory", "Cd RANS / Cd theory+friction")):
        ax.set_xlabel("iteration")
        ax.set_ylabel(lab)
        ax.set_ylim(0.8, 1.2)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "rans_convergence.png", dpi=130)
    L = ["# RANS convergence check of the mission optimum", "",
         f"Grid {a.grid}, time cap {a.max_time:.0f} s per run, alpha = theory trim.", "",
         "| Mach | alpha | Cl RANS | Cl theory | Cd RANS | Cd theory+friction | Cd friction RANS | L/D RANS | "
         "Cl / Cd change over last 25% of iterations | iterations | time [s] | converged | separation | max y+ |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['mach']} | {r['alpha']:.3f} | {r['cl']:.4f} | {r['cl_th']:.4f} | {r['cd']:.5f} | "
                 f"{r['cd_th']:.5f} | {r['cd_f']:.5f} | {r['ld']:.3f} | {r['dcl']:.2f}% / {r['dcd']:.2f}% | "
                 f"{r['it']} | {r['t']:.0f} | {r['conv']} | {r['sep'] or 'none'} | {r['yp']:.2f} |")
    L += ["", "![convergence](rans_convergence.png)", ""]
    (out / "rans_check.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
