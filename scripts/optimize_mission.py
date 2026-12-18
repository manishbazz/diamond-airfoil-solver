"""Practical, mission-based optimisation of the diamond airfoil section.

    python scripts/optimize_mission.py                                   # configs/mission_drone.json
    python scripts/optimize_mission.py --alpha-mode fixed --alpha-fixed 0 --name mission_alpha0
    python scripts/optimize_mission.py --rans-top 0                      # skip RANS (fast, ~2 min)
    python scripts/optimize_mission.py --wing-loading 3000 --altitude 15000

Minimises the weighted drag per unit weight, J = sum_i w_i Cd_i / Cl_req,i, over
several cruise Mach numbers, with the required Cl from W/S and altitude, and with
structural (t/c, spar depth, edge angles), alpha and centre-of-pressure limits.
See diamond_cfd/mission.py for the formulation.

Stages: Sobol random sample (theory) -> SLSQP with constraints from the best
distinct starts, per seed -> baselines (your example design, the earlier
Mach 3 L/D optimum, a plain 5% diamond) under the same mission -> Euler re-rank
of the top designs at every Mach -> RANS re-rank of the best ones -> +/-0.5 deg
face-angle robustness (alpha re-trimmed).

Writes results/<name>/report.md, summary.json and plots.
"""
import argparse
import json
import math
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
from diamond_cfd import mission as MS  # noqa: E402
from diamond_cfd.aero import evaluate  # noqa: E402
from diamond_cfd.geometry import DiamondAirfoil  # noqa: E402


def load_config(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs" / "mission_drone.json"))
    ap.add_argument("--name", default=None)
    for f in fields(MS.MissionConfig):
        flag = "--" + f.name.replace("_", "-")
        if f.type in ("float", float):
            ap.add_argument(flag, type=float)
        elif f.type in ("int", int):
            ap.add_argument(flag, type=int)
        elif f.type in ("str", str):
            ap.add_argument(flag, type=str)
        else:
            ap.add_argument(flag, type=float, nargs="+")
    a = ap.parse_args(argv)
    d = {k: v for k, v in json.loads(Path(a.config).read_text()).items() if not k.startswith("_")}
    for f in fields(MS.MissionConfig):
        v = getattr(a, f.name)
        if v is not None:
            d[f.name] = v[0] if isinstance(v, list) and f.name == "altitude" and len(v) == 1 else v
    for k in ("seeds",):
        if k in d:
            d[k] = [int(s) for s in d[k]]
    for k in ("thickness", "upper_frac", "x_ridge", "spar_x", "alpha_range"):
        if k in d:
            d[k] = tuple(d[k])
    cfg = MS.MissionConfig(**d)
    name = a.name or Path(a.config).stem
    return cfg, name, ROOT / "results" / name


def example_design():
    return DiamondAirfoil(0.58 * math.tan(math.radians(8.06)), 0.50 * math.tan(math.radians(11.06)),
                          0.58, 0.50)


def design_row(af):
    t = af.thickness
    return dict(thickness=t, upper_frac=af.t_u / t, x_u=af.x_u, x_l=af.x_l,
                face_angles=MS.face_angles(af).tolist())


def hi_fi(ev, af, r, fidelity, grid, **kw):
    """Evaluate every Mach point at the theory-trimmed alpha with a higher fidelity."""
    out = []
    for p in r["points"]:
        M = p["mach"]
        t0 = time.time()
        res = evaluate(af, M, p["alpha"], fidelity=fidelity, viscous=ev.vms[M], grid=grid, **kw)
        out.append(dict(mach=M, alpha=p["alpha"], cl=res.cl, cd=res.cd, cd_wave=res.cd_wave,
                        cd_friction=res.cd_friction, l_over_d=res.l_over_d, cm_le=res.cm_le,
                        converged=res.converged, time=time.time() - t0))
    w = ev.cfg.w
    # drag per weight at the actual Cl (L/D at that point), weighted
    J = float(np.sum(w * np.array([o["cd"] / o["cl"] for o in out])))
    return dict(points=out, mission_ld=1 / J)


def main(argv=None):
    cfg, name, out = load_config(argv)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    log_lines = []

    def log(s):
        print(s, flush=True)
        log_lines.append(s)

    ev, X, R, cands = MS.optimise(cfg, log=log)
    feas = [c for c in cands if c["r"]["valid"] and c["r"]["feasible"]]
    if not feas:
        infeasible_report(out, name, cfg, ev, X, R)
        log(f"no design meets every constraint -> {out / 'report.md'}")
        return
    top = MS.distinct(feas, cfg.top_k, ev)
    best = top[0]
    best_af = MS.to_airfoil(best["x"])
    slsqp_best = [max((c for c in feas if c["seed"] == s and c["source"].startswith("slsqp")),
                      key=lambda c: c["score"], default=None) for s in cfg.seeds]
    seed_ld = [c["r"]["mission_ld"] if c else float("nan") for c in slsqp_best]
    rand_best = max((c["r"]["mission_ld"] for c in feas if c["source"].startswith("random")),
                    default=float("nan"))
    log(f"best mission L/D {best['r']['mission_ld']:.4f} ({best['source']}); per seed {seed_ld}")

    baselines = {"your example design": example_design(),
                 "earlier Mach 3 L/D optimum": MS.to_airfoil([0.05, 0.5619, 0.5524, 0.5414]),
                 "plain 5% diamond": DiamondAirfoil.symmetric(0.05)}
    base_res = {k: ev.evaluate_airfoil(af) for k, af in baselines.items()}

    # --- Euler re-rank
    for c in top:
        af = MS.to_airfoil(c["x"])
        c["euler"] = hi_fi(ev, af, c["r"], "euler", cfg.euler_grid)
        log(f"Euler: theory {c['r']['mission_ld']:.4f} -> {c['euler']['mission_ld']:.4f}")
    # --- RANS re-rank
    for c in top[:cfg.rans_top]:
        af = MS.to_airfoil(c["x"])
        c["rans"] = hi_fi(ev, af, c["r"], "rans", cfg.rans_grid, max_time=cfg.rans_max_time)
        log(f"RANS: {c['rans']['mission_ld']:.4f} " +
            ", ".join(f"M{p['mach']} {p['time']:.0f}s conv={p['converged']}" for p in c["rans"]["points"]))

    # --- robustness of the best design
    base, oat, mc = MS.robustness(ev, best_af, cfg.angle_tol, cfg.n_monte_carlo)
    mc_ld = np.array([m["mission_ld"] for m in mc])
    mc_feas = np.array([m["feasible"] for m in mc])
    g_names = ev.constraint_names()
    mc_g = np.array([m["g"] for m in mc])
    viol = {g_names[j]: float(np.mean(mc_g[:, j] < -1e-6)) for j in range(mc_g.shape[1])
            if np.any(mc_g[:, j] < -1e-6)}

    summary = dict(config=asdict(cfg), cl_req=ev.cl_req.tolist(),
                   flight={str(M): dict(p=ev.vms[M].p_inf, T=ev.vms[M].T_inf,
                                        Re=ev.vms[M].reynolds(M)) for M in cfg.machs},
                   evaluations=ev.n, time=time.time() - t_start,
                   best=dict(design=design_row(best_af), source=best["source"],
                             theory=best["r"], euler=best.get("euler"), rans=best.get("rans")),
                   seed_mission_ld=seed_ld, best_random_mission_ld=rand_best,
                   top=[dict(design=design_row(MS.to_airfoil(c["x"])), source=c["source"],
                             theory=c["r"], euler=c.get("euler"), rans=c.get("rans")) for c in top],
                   baselines={k: dict(design=design_row(baselines[k]), theory=v)
                              for k, v in base_res.items()},
                   robustness=dict(tol=cfg.angle_tol, one_at_a_time=oat,
                                   mc=dict(n=len(mc), ld_mean=float(mc_ld.mean()),
                                           ld_std=float(mc_ld.std()), ld_min=float(mc_ld.min()),
                                           ld_p05=float(np.percentile(mc_ld, 5)),
                                           ld_max=float(mc_ld.max()),
                                           feasible_frac=float(mc_feas.mean()),
                                           violated=viol)),
                   constraint_names=g_names, log=log_lines)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=_js))
    plots(out, cfg, ev, best_af, top, baselines, base_res, mc_ld)
    report(out, name, summary, cfg, ev)
    log(f"done in {time.time() - t_start:.0f} s -> {out}")


def infeasible_report(out, name, cfg, ev, X, R):
    """No feasible design: say which constraints cannot be met together, and how
    close the sample came (most lift relative to the requirement)."""
    names = ev.constraint_names()
    G = np.array([r["g"] for r in R if r["valid"]])
    Rv = [(x, r) for x, r in zip(X, R) if r["valid"]]
    frac = {n: float(np.mean(G[:, j] < -1e-6)) for j, n in enumerate(names) if "unused" not in n}
    geo_ok = [(x, r) for x, r in Rv if np.all(r["g"][1:4] >= -1e-6)]
    ratio = lambda r: min(p["cl"] / c for p, c in zip(r["points"], ev.cl_req))  # noqa: E731
    xb, rb = max(geo_ok or Rv, key=lambda t: ratio(t[1]))
    af = MS.to_airfoil(xb)
    L = [f"# Mission optimisation: {name}", "", "**No design meets every constraint.**", "",
         f"Alpha mode {cfg.alpha_mode} (alpha {cfg.alpha_fixed} deg), W/S {cfg.wing_loading:.0f} N/m^2, "
         f"altitude {cfg.altitude} m, Mach {cfg.machs}. Required Cl: " +
         ", ".join(f"M{M}: {c:.4f}" for M, c in zip(cfg.machs, ev.cl_req)) + ".", "",
         f"Share of {len(G)} random designs violating each constraint:", "",
         "| constraint | violated |", "|---|---|"] + \
        [f"| {n} | {100 * v:.1f}% |" for n, v in frac.items()] + \
        ["", "Design (meeting the geometry limits) with the most lift relative to the requirement:", "",
         f"t/c {af.thickness:.4f}, upper share {af.t_u / af.thickness:.3f}, x_u {af.x_u:.3f}, x_l {af.x_l:.3f}.", "",
         "| Mach | Cl | Cl required | L/D | x_cp / c |", "|---|---|---|---|---|"] + \
        [f"| {p['mach']} | {p['cl']:.4f} | {c:.4f} | {p['l_over_d']:.3f} | {p['xcp']:.3f} |"
         for p, c in zip(rb["points"], ev.cl_req)]
    (out / "report.md").write_text("\n".join(L) + "\n")
    (out / "summary.json").write_text(json.dumps(dict(config=asdict(cfg), feasible=False,
                                                      violated_share=frac, best_lift=dict(
                                                          design=design_row(af), theory=rb)),
                                                 indent=1, default=_js))


def _js(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return str(o)


def plots(out, cfg, ev, best_af, top, baselines, base_res, mc_ld):
    # shapes
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for (lab, af), ls in zip(baselines.items(), ["--", ":", "-."]):
        ox, oy = af.outline()
        ax.plot(ox, oy, ls, lw=1.2, label=lab)
    ox, oy = best_af.outline()
    ax.plot(ox, oy, "r-", lw=2, label="mission optimum")
    ax.axvspan(*cfg.spar_x, color="0.9", zorder=0, label="spar box")
    ax.set_aspect("equal")
    ax.set_xlabel("x / c")
    ax.set_ylabel("y / c")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.35), ncol=3)
    ax.set_title("Sections (true aspect ratio)")
    fig.tight_layout()
    fig.savefig(out / "shapes.png", dpi=130)
    plt.close(fig)

    # L/D, alpha, x_cp vs Mach (theory); hi-fi points for the best
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
    series = [("mission optimum", top[0]["r"], "r")] + \
             [(k, v, c) for (k, v), c in zip(base_res.items(), ["C0", "C1", "C2"])]
    for lab, r, c in series:
        if not r["valid"]:
            continue
        M = [p["mach"] for p in r["points"]]
        axs[0].plot(M, [p["l_over_d"] for p in r["points"]], "o-", color=c, label=lab)
        axs[1].plot(M, [p["alpha"] for p in r["points"]], "o-", color=c)
        axs[2].plot(M, [p["xcp"] for p in r["points"]], "o-", color=c)
    for key, mk in (("euler", "s"), ("rans", "^")):
        if top[0].get(key):
            P = top[0][key]["points"]
            axs[0].plot([p["mach"] for p in P], [p["l_over_d"] for p in P], mk, mfc="none",
                        color="k", ms=9, label=f"optimum, {key.upper()}")
    axs[0].set_ylabel("L/D at required Cl")
    axs[1].set_ylabel("trim alpha [deg]")
    axs[1].axhspan(*cfg.alpha_range, color="0.92", zorder=0)
    axs[2].set_ylabel("centre of pressure x_cp / c")
    for a in axs:
        a.set_xlabel("Mach")
        a.grid(alpha=0.3)
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "mach_sweep.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.hist(mc_ld, bins=40, color="C0")
    ax.axvline(top[0]["r"]["mission_ld"], color="r", label="nominal")
    ax.set_xlabel("mission L/D")
    ax.set_ylabel("count")
    ax.set_title(f"+/-{cfg.angle_tol} deg face-angle errors, alpha re-trimmed")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "robustness.png", dpi=130)
    plt.close(fig)


def report(out, name, s, cfg, ev):
    b = s["best"]
    d = b["design"]
    L = [f"# Mission optimisation: {name}", "",
         "## Assumptions (placeholders, change in the config)", "",
         f"- Wing loading W/S = {cfg.wing_loading:.0f} N/m^2, altitude {cfg.altitude} m (ISA), "
         f"chord {cfg.chord} m, {cfg.regime} friction.",
         f"- Cruise Mach numbers {cfg.machs} with weights {[round(float(w), 3) for w in cfg.w]}.",
         "- Required Cl per Mach (lift = weight): " +
         ", ".join(f"M{M}: {c:.4f}" for M, c in zip(cfg.machs, s["cl_req"])) + ".",
         "- Reynolds number per Mach: " +
         ", ".join(f"M{M}: {v['Re']:.2e}" for M, v in s["flight"].items()) + ".",
         f"- Alpha: {'trimmed per Mach, allowed ' + str(cfg.alpha_range) + ' deg' if cfg.alpha_mode == 'trim' else 'fixed at ' + str(cfg.alpha_fixed) + ' deg; lift must come from the shape'}.",
         f"- Constraints: t/c >= {cfg.thickness[0]}, spar depth >= {cfg.spar_depth_min} c over "
         f"x/c {cfg.spar_x}, LE included angle >= {cfg.le_angle_min} deg, TE >= {cfg.te_angle_min} deg, "
         f"x_cp travel over the Mach range <= {cfg.xcp_shift_max} c, area >= {cfg.area_min} c^2.",
         "- Objective: minimise J = sum w_i Cd_i / Cl_req,i (drag per unit weight). "
         "Mission L/D = 1/J.", "",
         "## Best design", "",
         "| variable | value |", "|---|---|",
         f"| t/c | {d['thickness']:.4f} |", f"| upper share of thickness | {d['upper_frac']:.4f} |",
         f"| upper crest x/c | {d['x_u']:.4f} |", f"| lower crest x/c | {d['x_l']:.4f} |",
         "| face angles (upper front / rear, lower front / rear) | " +
         " / ".join(f"{a:.2f}" for a in d["face_angles"]) + " deg |",
         f"| spar depth | {b['theory']['geo']['spar_depth']:.4f} c |",
         f"| LE / TE included angle | {b['theory']['geo']['le_angle']:.2f} / {b['theory']['geo']['te_angle']:.2f} deg |",
         f"| mission L/D (theory) | {b['theory']['mission_ld']:.4f} |"]
    if b.get("euler"):
        L.append(f"| mission L/D (Euler + friction) | {b['euler']['mission_ld']:.4f} |")
    if b.get("rans"):
        L.append(f"| mission L/D (RANS SST) | {b['rans']['mission_ld']:.4f} |")
    g = np.array(b["theory"]["g"])
    act = [n for n, v in zip(s["constraint_names"], g) if abs(v) < 1e-3 and "unused" not in n]
    lo, hi = ev.lo, ev.hi
    xb = [d["thickness"], d["upper_frac"], d["x_u"], d["x_l"]]
    act += [f"{n} at {'lower' if abs(v - l) < 1e-6 else 'upper'} bound" for n, v, l, h in
            zip(MS.NAMES, xb, lo, hi) if abs(v - l) < 1e-6 or abs(v - h) < 1e-6]
    L += ["", f"Active constraints: {', '.join(act) if act else 'none'}. Found by {b['source']}.", "",
          "### Per Mach (theory, alpha trimmed)", "",
          "| Mach | alpha [deg] | Cl | Cd | Cd wave | Cd friction | L/D | x_cp / c | x_ac / c | Cm_ac |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for p in b["theory"]["points"]:
        L.append(f"| {p['mach']} | {p['alpha']:.3f} | {p['cl']:.4f} | {p['cd']:.5f} | {p['cd_wave']:.5f} | "
                 f"{p['cd_friction']:.5f} | {p['l_over_d']:.3f} | {p['xcp']:.3f} | {p['x_ac']:.3f} | {p['cm_ac']:.5f} |")
    for key, lab in (("euler", "Euler + friction"), ("rans", "RANS SST")):
        if b.get(key):
            L += ["", f"### Per Mach ({lab}, at the theory trim alpha)", "",
                  "| Mach | Cl | Cd | Cd pressure | Cd friction | L/D | time [s] | converged |",
                  "|---|---|---|---|---|---|---|---|"]
            for p in b[key]["points"]:
                L.append(f"| {p['mach']} | {p['cl']:.4f} | {p['cd']:.5f} | {p['cd_wave']:.5f} | "
                         f"{p['cd_friction']:.5f} | {p['l_over_d']:.3f} | {p['time']:.0f} | {p['converged']} |")
    L += ["", "## Checks", "",
          f"- Best of {cfg.n_random} x {len(cfg.seeds)} random designs (feasible): mission L/D "
          f"{s['best_random_mission_ld']:.4f}; optimum {b['theory']['mission_ld']:.4f}.",
          f"- Best SLSQP result per seed {cfg.seeds}: " +
          ", ".join(f"{v:.4f}" for v in s["seed_mission_ld"]) + ".",
          f"- {s['evaluations']} designs evaluated in {s['time']:.0f} s.", "",
          "## Compared with other sections under the same mission", "",
          "| section | t/c | mission L/D | L/D at " + " / ".join(f"M{M}" for M in cfg.machs) +
          " | alpha " + " / ".join(f"M{M}" for M in cfg.machs) + " | meets all constraints | violated |",
          "|---|---|---|---|---|---|---|"]
    rows = [("mission optimum", b["design"], b["theory"])] + \
           [(k, v["design"], v["theory"]) for k, v in s["baselines"].items()]
    for k, dd, r in rows:
        if not r["valid"]:
            L.append(f"| {k} | {dd['thickness']:.3f} | invalid ({r.get('error')}) | | | no | |")
            continue
        vio = [n for n, v in zip(s["constraint_names"], r["g"]) if v < -1e-6]
        L.append(f"| {k} | {dd['thickness']:.3f} | {r['mission_ld']:.3f} | " +
                 " / ".join(f"{p['l_over_d']:.2f}" for p in r["points"]) + " | " +
                 " / ".join(f"{p['alpha']:.2f}" for p in r["points"]) +
                 f" | {'yes' if r['feasible'] else 'no'} | {', '.join(vio)} |")
    L += ["", "## Top distinct designs", "",
          "| # | source | t/c | upper share | x_u | x_l | mission L/D theory | Euler | RANS |",
          "|---|---|---|---|---|---|---|---|---|"]
    for i, c in enumerate(s["top"], 1):
        dd = c["design"]
        L.append(f"| {i} | {c['source']} | {dd['thickness']:.4f} | {dd['upper_frac']:.4f} | {dd['x_u']:.4f} | "
                 f"{dd['x_l']:.4f} | {c['theory']['mission_ld']:.4f} | "
                 f"{c['euler']['mission_ld'] if c.get('euler') else float('nan'):.4f} | "
                 f"{c['rans']['mission_ld'] if c.get('rans') else float('nan'):.4f} |")
    rb = s["robustness"]
    m = rb["mc"]
    L += ["", f"## Manufacturing tolerance (+/-{rb['tol']} deg on each face angle, alpha re-trimmed)", "",
          f"Monte Carlo, {m['n']} samples: mission L/D {m['ld_mean']:.3f} +/- {m['ld_std']:.3f} "
          f"(min {m['ld_min']:.3f}, 5th percentile {m['ld_p05']:.3f}, max {m['ld_max']:.3f}); "
          f"{100 * m['feasible_frac']:.0f}% of samples meet every constraint."]
    if m["violated"]:
        L.append("Share of samples violating: " +
                 ", ".join(f"{k} {100 * v:.0f}%" for k, v in m["violated"].items()) + ".")
    L += ["", "| face | error [deg] | mission L/D | change | spar depth / c |", "|---|---|---|---|---|"]
    ld0 = b["theory"]["mission_ld"]
    for o in rb["one_at_a_time"]:
        L.append(f"| {o['face']} | {o['delta']:+.1f} | {o['mission_ld']:.3f} | "
                 f"{100 * (o['mission_ld'] / ld0 - 1):+.2f}% | {o['spar_depth']:.4f} |")
    L += ["", "![shapes](shapes.png)", "", "![mach](mach_sweep.png)", "", "![robustness](robustness.png)", "",
          "## Limits", "",
          "2-D section only. No sweep, wing tips, fuselage or inlet. No subsonic or transonic "
          "analysis, so take-off, landing and the transonic centre-of-pressure jump (~0.25c to ~0.5c) "
          "are not covered here. x_cp and x_ac use pressure forces only."]
    (out / "report.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
