# diamond-airfoil-solver

2-D compressible flow solver for supersonic diamond (double-wedge) airfoils, built
to replace Ansys Fluent inside a reinforcement-learning loop that optimises the
airfoil's dimensions for lift-to-drag ratio. The project is 2-D only.

## What's inside

| module | what it does |
|---|---|
| `diamond_cfd/rans.py` | Compressible RANS: Navier-Stokes + Menter k-ω SST-2003, no-slip adiabatic walls, Sutherland viscosity, y+≈1 grids, implicit matrix-free LU-SGS. Resolves boundary layers, shock/boundary-layer interaction and separation |
| `diamond_cfd/bodies.py` | Flat plate and compression ramp used to validate the viscous solver |
| `diamond_cfd/euler.py` | Finite-volume Euler solver: HLLC Riemann solver, MUSCL (van Leer) reconstruction, SSP-RK3 with local time stepping, numba-parallel kernels |
| `diamond_cfd/grid.py` | Two-block structured H-grid fitted to the airfoil; `coarse` / `medium` / `fine` presets |
| `diamond_cfd/theory.py` | Exact shock-expansion theory (oblique shock + Prandtl-Meyer), the validation reference and a 1 ms surrogate |
| `diamond_cfd/viscous.py` | Skin-friction drag from the inviscid edge state (Eckert reference temperature, turbulent / laminar / transition) |
| `diamond_cfd/aero.py` | `evaluate(airfoil, mach, alpha, fidelity="theory" / "euler" / "rans")` returns Cl, Cd (pressure + friction), L/D |
| `diamond_cfd/env.py` | Gymnasium RL environment; reward = L/D, actions nudge the design |
| `diamond_cfd/mission.py` | Practical (mission) design: least drag at the lift the vehicle needs, over several Mach numbers, with structural, alpha and centre-of-pressure limits |

Design variables: thickness t/c (lower bound = structural limit), upper/lower
thickness split, upper and lower ridge positions, angle of attack. A
`symmetric` design space (t/c, ridge position, alpha) is also available.

## Accuracy

Against exact shock-expansion theory, inviscid (full table in [docs/validation.md](docs/validation.md)):

| Fluent Mach 3 case (t/c 0.105, alpha 2.77 deg) | cells | Cl error | Cd error | time |
|---|---|---|---|---|
| coarse | 11.5k | -0.04% | -0.34% | ~1.5 s |
| medium | 43k | -0.05% | -0.17% | ~8 s |
| fine | 166k | -0.03% | -0.09% | ~55 s |

Panel pressures match theory to 0.1 kPa. Across Mach 1.8 to 4, alpha 0 to 6 deg
and asymmetric shapes, the medium grid is within 0.2% on Cl and Cd.

Limits of the `euler` and `theory` fidelities: no shock/boundary-layer
interaction or separation (friction is a correlation added to the inviscid
result). Use `rans` for those. A detached bow shock (very thick wedge or low
Mach) is reported as an invalid design in theory mode.

### Three fidelities

| fidelity | physics | time per design (4 cores) | use |
|---|---|---|---|
| `theory` | exact shock-expansion + friction correlation | ~1 ms | RL training |
| `euler` | inviscid CFD + friction correlation | ~1.5 s (coarse) | screening, shocks from any shape |
| `rans` | Navier-Stokes + k-ω SST, y+ ≈ 1 | ~2-15 min | final ranking, separation, Fluent-equivalent |

RANS validation (flat plates vs Blasius and van Driest II, Settles 24°
compression ramp, and the diamond itself) is in
[docs/validation_rans.md](docs/validation_rans.md); regenerate with
`python scripts/validate_rans.py`.

## Quick start

```bash
pip install -e ".[dev]"
pytest                                    # physics benchmarks + env checks
python scripts/validate.py                # regenerate docs/validation.md and plots
python scripts/optimize_demo.py --mach 3 --tmin 0.05
```

```python
from diamond_cfd.geometry import DiamondAirfoil
from diamond_cfd.aero import evaluate
from diamond_cfd.viscous import ViscousModel

af = DiamondAirfoil.from_half_angle(6.02)
r = evaluate(af, mach=3.0, alpha_deg=2.77, fidelity="euler", grid="coarse",
             viscous=ViscousModel(p_inf=70.5e3, T_inf=268.7, chord=1.0))
print(r.cl, r.cd, r.l_over_d)
```

### RL

```python
from diamond_cfd.env import DiamondAirfoilEnv, EnvConfig, DesignSpace
env = DiamondAirfoilEnv(EnvConfig(mach=3.0, fidelity="theory",
                                  space=DesignSpace(thickness=(0.05, 0.12))))
# e.g. with stable-baselines3:
# from stable_baselines3 import PPO; PPO("MlpPolicy", env).learn(50_000)
```

Train on `fidelity="theory"` (about 1 ms per step), then check the best designs
on `fidelity="euler"` (about 1.5 s) and re-rank the shortlist with
`fidelity="rans"` (minutes each). Results are cached per design.

## Finding the best design (global optimisation)

```bash
python -m pip install -r requirements.txt        # add requirements-rl.txt for the PPO agent
python scripts/train_optimizer.py                # Mach 3 case from configs/mach3.json
python scripts/train_optimizer.py --w-drag 0.5   # weight drag as well as L/D
python scripts/train_optimizer.py --rans-top 0   # skip RANS for a quick (~3 min) run
```

1. **Global exploration.** A scrambled Sobol sample (16k designs by default) covers
   the whole design space evenly, so no region is skipped and the optimum found
   is the global one, not just the nearest local peak.
2. **Refinement from many starts.** SLSQP from the best distinct sample points and
   from random points, a cross-entropy search, and a PPO agent
   (stable-baselines3) trained on the theory environment, for each seed.
3. **Checks.** The optimum must match or beat the best random design, and every
   seed must land on the same design.
4. **Trade-off.** The Pareto front of L/D against Cd (best L/D for each drag cap).
   Minimum drag alone gives zero lift, so the front shows what each drag
   saving costs in L/D. Use `--w-drag` or `--cl-min` to choose a point on it.
5. **Re-ranking.** The top distinct designs are re-evaluated with Euler and
   the best few with RANS.

Objective: `J = (L/D)/LD_ref - w_drag * Cd/Cd_ref`, with `Cl >= cl_min`.
Results go to `results/<name>/report.md` with `summary.json`, `sample.csv`
and plots.

## Practical design for a real vehicle (mission optimisation)

Peak L/D at one Mach number is not what a vehicle needs. `scripts/optimize_mission.py`
designs the section to carry a given weight over several cruise Mach numbers:

```bash
python scripts/optimize_mission.py                       # configs/mission_drone.json (placeholders)
python scripts/optimize_mission.py --rans-top 0          # skip RANS (~20 min instead of ~1-2 h)
python scripts/optimize_mission.py --alpha-mode fixed --alpha-fixed 0 --name mission_drone_alpha0
python scripts/optimize_mission.py --wing-loading 3000 --altitude 15000 --name heavier_higher
```

- **Lift requirement** from wing loading and ISA altitude: `Cl_req = (W/S) / q` at each Mach.
- **Objective**: weighted drag per unit weight, `J = sum w_i Cd_i / Cl_req,i`;
  mission L/D = 1/J.
- **Alpha**: trimmed at each Mach to give `Cl_req`, limited to a range (default
  0-4 deg), or fixed (e.g. 0 deg) so lift has to come from the shape.
- **Constraints**: minimum t/c, minimum cross-section area, minimum spar depth
  over a chord range, minimum leading/trailing-edge included angles,
  centre-of-pressure travel across the Mach range, attached shocks.
- **Checks**: Euler re-rank of the top designs at every Mach, RANS for the best,
  and the effect of +/-0.5 deg manufacturing errors on each face angle (one at a
  time and Monte Carlo, alpha re-trimmed).

All flight values in `configs/mission_drone.json` are placeholders; set them to
the vehicle. `scripts/validate_example.py` checks the solver on the owner's
asymmetric example design at 0 deg ([docs/validation_example.md](docs/validation_example.md)).

## Conditions and units

Non-dimensional inside the solver (chord 1, rho_inf 1, a_inf 1). The friction
model needs dimensional freestream values: defaults are p_inf 70.5 kPa (the
Fluent case), T_inf 268.7 K (ISA at that pressure, about 3 km) and chord 1 m.
Set them to match your case, since friction drag depends on Reynolds number.
For `rans` they set the Reynolds number (`ViscousModel.reynolds(mach)`) and the
grid's first-cell height is chosen automatically for y+ ≈ 1.

```python
r, sol = evaluate(af, 3.0, 2.77, fidelity="rans", grid="medium", return_solution=True)
print(r.cl, r.cd_wave, r.cd_friction, sol.separated, sol.y_plus_max)
```
