"""Validate the solver on the owner's real example design at 0 deg AoA.

The Fluent Mach 3 case was run at alpha = 0 on an ASYMMETRIC diamond (from the
SolidWorks sketch, chord 100 units):
    upper crest at 58% chord, upper front half-angle 8.06 deg
    lower crest at 50% chord, lower front half-angle 11.06 deg
so t_u = 0.58 tan(8.06) = 0.0821 c, t_l = 0.50 tan(11.06) = 0.0977 c, t/c = 0.180.
(Both rear faces then come out at 11.06 deg, which confirms the 100-unit chord.)

Earlier validation used a fitted "symmetric 6.02 deg diamond at 2.77 deg"; this
script replaces that with the real geometry and compares with the Fluent
pressure legend (35.7 to 148.4 kPa, p_inf 70.5 kPa).

    python scripts/validate_example.py              # theory + Euler (fine) + RANS (medium)
    python scripts/validate_example.py --no-rans    # skip RANS (~5-10 min)
    python scripts/validate_example.py --chord 0.1  # chord in m (sets Reynolds number)

Writes docs/validation_example.md, docs/validation_example.json and figures.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diamond_cfd.euler import solve_euler  # noqa: E402
from diamond_cfd.geometry import DiamondAirfoil  # noqa: E402
from diamond_cfd.theory import shock_expansion  # noqa: E402
from diamond_cfd.viscous import ViscousModel  # noqa: E402

OUT = ROOT / "docs"
P_INF_KPA = 70.5
FLUENT_LEGEND = (35.7, 148.4)
MACH, ALPHA = 3.0, 0.0


def example_design() -> DiamondAirfoil:
    tu = 0.58 * math.tan(math.radians(8.06))
    tl = 0.50 * math.tan(math.radians(11.06))
    return DiamondAirfoil(tu, tl, 0.58, 0.50)


def field_range(xc, yc, p, box=(-0.5, 2.0, -1.0, 1.0)):
    m = (xc >= box[0]) & (xc <= box[1]) & (yc >= box[2]) & (yc <= box[3])
    return float(p[m].min()), float(p[m].max())


def _cells(W, xc):
    """Strip ghost layers so W matches the cell-centre array."""
    gi = (W.shape[0] - xc.shape[0]) // 2
    gj = (W.shape[1] - xc.shape[1]) // 2
    return W[gi:W.shape[0] - gi, gj:W.shape[1] - gj]


def field_pressure(sol):
    """(xc, yc, p in kPa) for both grid blocks."""
    g = sol.grid
    out = []
    for blk, W in ((g.upper, sol.W_upper), (g.lower, sol.W_lower)):
        Wc = _cells(W, blk.xc)
        out.append((blk.xc, blk.yc, Wc[..., 3] * 1.4 * P_INF_KPA))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-rans", action="store_true")
    ap.add_argument("--chord", type=float, default=0.1, help="chord [m]; sketch is in mm, so 0.1")
    ap.add_argument("--rans-grid", default="medium")
    ap.add_argument("--rans-max-time", type=float, default=1800)
    a = ap.parse_args()

    af = example_design()
    vm = ViscousModel(p_inf=P_INF_KPA * 1e3, T_inf=268.7, chord=a.chord)
    th = shock_expansion(af, MACH, ALPHA)
    th_fit = shock_expansion(DiamondAirfoil.from_half_angle(6.02), MACH, 2.77)
    res = dict(geometry=af.to_dict(), t_over_c=af.thickness, mach=MACH, alpha=ALPHA,
               chord_m=a.chord, reynolds=vm.reynolds(MACH), fluent_legend_kpa=FLUENT_LEGEND)
    res["theory"] = dict(cl=th.cl, cd=th.cd, cm_le=th.cm_le,
                         panels={p.name: p.p_ratio * P_INF_KPA for p in th.panels})
    res["theory_old_fit"] = dict(cl=th_fit.cl, cd=th_fit.cd,
                                 panels={p.name: p.p_ratio * P_INF_KPA for p in th_fit.panels})

    # Mach that would make the theory reproduce the legend maximum (diagnostic)
    from scipy.optimize import brentq
    f = lambda M: shock_expansion(af, M, 0).panels[2].p_ratio * P_INF_KPA - FLUENT_LEGEND[1]  # noqa
    res["mach_matching_legend_max"] = brentq(f, 1.8, 3.0)

    print("Euler (fine grid) ...", flush=True)
    eu = solve_euler(af, MACH, ALPHA, grid="fine", tol=1e-8, force_tol=1e-7, max_iter=8000)
    from diamond_cfd.aero import evaluate
    eu_v = evaluate(af, MACH, ALPHA, fidelity="euler", grid="medium", viscous=vm)
    rng = [field_range(x, y, p) for x, y, p in field_pressure(eu)]
    surf = eu.surface()
    panel_eu = {}
    for name, (x0, _), (x1, _), side in af.panels():
        xs, _, ps, _ = surf[side]
        lo, hi = sorted((x0, x1))
        m = (xs > lo + 0.1 * (hi - lo)) & (xs < hi - 0.1 * (hi - lo))
        panel_eu[name] = float(np.mean(ps[m]) * P_INF_KPA)
    res["euler"] = dict(cl=eu.cl, cd=eu.cd, cm_le=eu.cm_le, cells=eu.grid.n_cells,
                        converged=eu.converged, time=eu.wall_time, panels=panel_eu,
                        field_kpa=(min(r[0] for r in rng), max(r[1] for r in rng)),
                        with_friction=dict(cl=eu_v.cl, cd=eu_v.cd, cd_friction=eu_v.cd_friction,
                                           l_over_d=eu_v.l_over_d))

    rs = None
    if not a.no_rans:
        from diamond_cfd.rans import RansConfig, RansSolver
        print("RANS ...", flush=True)
        s = RansSolver(af, RansConfig(mach=MACH, alpha_deg=ALPHA, reynolds=vm.reynolds(MACH),
                                      T_inf=vm.T_inf), a.rans_grid)
        rs = s.solve(verbose=True, max_time=a.rans_max_time, log_every=2000)
        rng = [field_range(x, y, p) for x, y, p in field_pressure(rs)]
        panel_rs = {}
        for name, (x0, _), (x1, _), side in af.panels():
            w = rs.wall[side]
            lo, hi = sorted((x0, x1))
            m = (w["x"] > lo + 0.1 * (hi - lo)) & (w["x"] < hi - 0.1 * (hi - lo))
            panel_rs[name] = float(np.mean(w["p"][m]) * P_INF_KPA)
        # surface range away from the sharp-edge singular points (2% of chord)
        wr = [rs.wall[s_]["p"][(rs.wall[s_]["x"] > 0.02) & (rs.wall[s_]["x"] < 0.98)] for s_ in rs.wall]
        res["rans"] = dict(cl=rs.cl, cd=rs.cd, cd_pressure=rs.cd_pressure,
                           cd_friction=rs.cd_friction, cm_le=rs.cm_le, l_over_d=rs.l_over_d,
                           cells=rs.grid.n_cells, converged=rs.converged, time=rs.wall_time,
                           y_plus_max=rs.y_plus_max, separated=rs.separated,
                           field_kpa=(min(r[0] for r in rng), max(r[1] for r in rng)),
                           panels=panel_rs,
                           wall_kpa=(float(min(v.min() for v in wr)) * P_INF_KPA,
                                     float(max(v.max() for v in wr)) * P_INF_KPA))

    # ---------------- figures
    fig, ax = plt.subplots(figsize=(9, 4.2))
    levels = np.linspace(20, 160, 29)
    for x, y, p in field_pressure(rs if rs is not None else eu):
        cs = ax.contourf(x, y, p, levels=levels, cmap="jet", extend="both")
    ox, oy = af.outline()
    ax.fill(ox, oy, color="0.6", zorder=3)
    ax.set_aspect("equal")
    ax.set_xlim(-0.3, 1.6)
    ax.set_ylim(-0.7, 0.7)
    ax.set_xlabel("x / c")
    ax.set_ylabel("y / c")
    fig.colorbar(cs, ax=ax, label="static pressure [kPa]")
    ax.set_title(f"Example design, M=3, alpha=0 ({'RANS SST' if rs is not None else 'Euler'})")
    fig.tight_layout()
    fig.savefig(OUT / "example_contour_m3.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    for side, c in (("upper", "C0"), ("lower", "C3")):
        xs, _, ps, _ = surf[side]
        ax.plot(xs, ps * P_INF_KPA, c + ":", lw=1.2, label=f"Euler {side}")
        if rs is not None:
            w = rs.wall[side]
            ax.plot(w["x"], w["p"] * P_INF_KPA, c, label=f"RANS {side}")
    for p in th.panels:
        (x0, _), (x1, _) = p.p0, p.p1
        ax.hlines(p.p_ratio * P_INF_KPA, x0, x1, colors="k", lw=0.8)
    ax.axhspan(*FLUENT_LEGEND, color="0.85", zorder=0, label="Fluent legend range")
    ax.set_xlabel("x / c")
    ax.set_ylabel("surface pressure [kPa]")
    ax.set_title("Example design, M=3, alpha=0 (black: shock-expansion theory)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "example_surface_m3.png", dpi=120)
    plt.close(fig)

    (OUT / "validation_example.json").write_text(json.dumps(res, indent=1, default=float))
    write_report(res)
    print(json.dumps(res, indent=1, default=float)[:3000])


def write_report(r):
    t, e = r["theory"], r["euler"]
    L = ["# Validation on the real example design (M = 3, alpha = 0)", "",
         "Generated by `scripts/validate_example.py`.", "",
         f"Geometry from the SolidWorks sketch: upper crest 58% chord at 8.06 deg, lower crest 50% "
         f"chord at 11.06 deg, so t_u = {r['geometry']['t_u']:.4f} c, t_l = {r['geometry']['t_l']:.4f} c, "
         f"t/c = {r['t_over_c']:.3f}. Chord {r['chord_m']} m, Re_c = {r['reynolds']:.2e}, "
         f"p_inf 70.5 kPa, T_inf 268.7 K (assumed).", "",
         "## Coefficients", "",
         "| model | Cl | Cd | L/D | Cm (LE, nose-up +) |", "|---|---|---|---|---|",
         f"| shock-expansion theory (inviscid) | {t['cl']:.5f} | {t['cd']:.5f} | {t['cl']/t['cd']:.3f} | {t['cm_le']:.5f} |",
         f"| Euler fine ({e['cells']} cells, inviscid) | {e['cl']:.5f} | {e['cd']:.5f} | {e['cl']/e['cd']:.3f} | {e['cm_le']:.5f} |",
         f"| Euler medium + friction correlation | {e['with_friction']['cl']:.5f} | {e['with_friction']['cd']:.5f} | {e['with_friction']['l_over_d']:.3f} | |"]
    if "rans" in r:
        s = r["rans"]
        L.append(f"| RANS SST ({s['cells']} cells, {s['time']:.0f} s) | {s['cl']:.5f} | {s['cd']:.5f} | "
                 f"{s['l_over_d']:.3f} | {s['cm_le']:.5f} |")
    L += ["", "## Pressures (kPa)", "",
          "| panel (mean over the middle 80%) | theory | Euler | RANS | old fitted model (6.02 deg at 2.77 deg) |",
          "|---|---|---|---|---|"]
    for k in t["panels"]:
        rp = f"{r['rans']['panels'][k]:.1f}" if "rans" in r else "-"
        L.append(f"| {k} | {t['panels'][k]:.1f} | {e['panels'][k]:.1f} | {rp} | {r['theory_old_fit']['panels'][k]:.1f} |")
    L += ["", "| range | min | max |", "|---|---|---|",
          f"| Fluent legend | {r['fluent_legend_kpa'][0]} | {r['fluent_legend_kpa'][1]} |",
          f"| theory, surface | {min(t['panels'].values()):.1f} | {max(t['panels'].values()):.1f} |",
          f"| Euler, field (x/c -0.5..2, abs(y/c)<1; includes the one-cell spike at the sharp leading edge) | {e['field_kpa'][0]:.1f} | {e['field_kpa'][1]:.1f} |"]
    if "rans" in r:
        L += [f"| RANS, surface (x/c 0.02-0.98) | {r['rans']['wall_kpa'][0]:.1f} | {r['rans']['wall_kpa'][1]:.1f} |",
              f"| RANS, field (same box, includes the leading-edge spike) | {r['rans']['field_kpa'][0]:.1f} | {r['rans']['field_kpa'][1]:.1f} |"]
    L += ["", f"Mach at which theory would give the legend maximum (148.4 kPa) on the lower front face: "
          f"{r['mach_matching_legend_max']:.2f}.", "",
          "![contour](example_contour_m3.png)", "", "![surface](example_surface_m3.png)", ""]
    (OUT / "validation_example.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
