# Optimisation result: mach3

Mach 3, p 70.5 kPa, T 268.7 K, chord 1 m, turbulent friction. Objective: L/D/7.403 - 0 x Cd/0.00634, Cl >= 0.

## Best design (theory + friction)

| variable | value |
|---|---|
| thickness | 0.0500 |
| upper_frac | 0.5619 |
| x_u | 0.5524 |
| x_l | 0.5414 |
| alpha | 3.8462 |
| Cl | 0.09446 |
| Cd | 0.01258 (wave 0.00980, friction 0.00277) |
| L/D | 7.5113 |

Found by: ppo+slsqp. Variables at a bound: thickness.

## Checks

- Best of 16384 random designs: L/D 7.4032. Optimum beats it: True (+1.46%).
- Spread of the best L/D across seeds [0, 1, 2]: 0.0000% (agree: True); largest design difference 0.0000 of a variable's range.

| seed | SLSQP | CEM | PPO | PPO + SLSQP |
|---|---|---|---|---|
| 0 | 7.5113 | 7.5113 | 7.5112 | 7.5113 |
| 1 | 7.5113 | 7.5113 | 7.5108 | 7.5113 |
| 2 | 7.5113 | 7.5113 | 7.5109 | 7.5113 |

## Top designs at higher fidelity

| # | found by | thickness | upper_frac | x_u | x_l | alpha | L/D theory | L/D Euler | L/D RANS | Cd RANS |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | ppo+slsqp | 0.0500 | 0.5619 | 0.5524 | 0.5414 | 3.8462 | 7.5113 | 7.5195 | 7.5763 | 0.0126 |
| 2 | pareto | 0.0500 | 0.5549 | 0.5518 | 0.5420 | 3.4165 | 7.4586 | 7.4667 | 7.5292 | 0.0112 |
| 3 | random | 0.0509 | 0.5424 | 0.5544 | 0.6277 | 3.9417 | 7.4032 | 7.4104 | 7.4729 | 0.0131 |
| 4 | pareto | 0.0500 | 0.5468 | 0.5511 | 0.5427 | 2.9229 | 7.2358 | 7.2435 | - | - |
| 5 | pareto | 0.0500 | 0.5372 | 0.5502 | 0.5435 | 2.3254 | 6.6484 | 6.6554 | - | - |

## Trade-off (Pareto front)

| Cd cap | Cd | Cl | L/D |
|---|---|---|---|
| 0.00634 | 0.00634 | 0.00990 | 1.5612 |
| 0.00679 | 0.00679 | 0.02696 | 3.9729 |
| 0.00723 | 0.00723 | 0.03682 | 5.0921 |
| 0.00768 | 0.00768 | 0.04455 | 5.8040 |
| 0.00812 | 0.00812 | 0.05113 | 6.2957 |
| 0.00857 | 0.00857 | 0.05696 | 6.6484 |
| 0.00901 | 0.00901 | 0.06224 | 6.9063 |
| 0.00946 | 0.00946 | 0.06711 | 7.0962 |
| 0.00990 | 0.00990 | 0.07166 | 7.2358 |
| 0.01035 | 0.01035 | 0.07593 | 7.3373 |
| 0.01079 | 0.01079 | 0.07998 | 7.4094 |
| 0.01124 | 0.01124 | 0.08383 | 7.4586 |
| 0.01168 | 0.01168 | 0.08751 | 7.4897 |
| 0.01213 | 0.01213 | 0.09105 | 7.5063 |
| 0.01258 | 0.01258 | 0.09446 | 7.5113 |

![L/D vs Cd](ld_vs_cd_pareto.png)

![shape](best_shape.png)

![convergence](convergence.png)

32733 theory evaluations, total 17.7 min.
