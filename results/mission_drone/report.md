# Mission optimisation: mission_drone

## Assumptions (placeholders, change in the config)

- Wing loading W/S = 2500 N/m^2, altitude 12000.0 m (ISA), chord 0.3 m, turbulent friction.
- Cruise Mach numbers [1.5, 2.0, 3.0] with weights [0.25, 0.5, 0.25].
- Required Cl per Mach (lift = weight): M1.5: 0.0821, M2.0: 0.0462, M3.0: 0.0205.
- Reynolds number per Mach: M1.5: 2.90e+06, M2.0: 3.87e+06, M3.0: 5.81e+06.
- Alpha: trimmed per Mach, allowed (0.0, 4.0) deg.
- Constraints: t/c >= 0.05, spar depth >= 0.04 c over x/c (0.3, 0.6), LE included angle >= 5.0 deg, TE >= 5.0 deg, x_cp travel over the Mach range <= 0.1 c, area >= 0.0 c^2.
- Objective: minimise J = sum w_i Cd_i / Cl_req,i (drag per unit weight). Mission L/D = 1/J.

## Best design

| variable | value |
|---|---|
| t/c | 0.0525 |
| upper share of thickness | 0.5118 |
| upper crest x/c | 0.3000 |
| lower crest x/c | 0.5845 |
| face angles (upper front / rear, lower front / rear) | 5.12 / 2.20 / 2.51 / 3.53 deg |
| spar depth | 0.0400 c |
| LE / TE included angle | 7.62 / 5.72 deg |
| mission L/D (theory) | 3.1479 |
| mission L/D (Euler + friction) | 3.1564 |
| mission L/D (RANS SST) | 3.2944 |

Active constraints: spar_depth. Found by slsqp(seed 1).

### Per Mach (theory, alpha trimmed)

| Mach | alpha [deg] | Cl | Cd | Cd wave | Cd friction | L/D | x_cp / c | x_ac / c | Cm_ac |
|---|---|---|---|---|---|---|---|---|---|
| 1.5 | 1.335 | 0.0821 | 0.01963 | 0.01317 | 0.00646 | 4.184 | 0.505 | 0.468 | -0.00310 |
| 2.0 | 1.173 | 0.0462 | 0.01375 | 0.00818 | 0.00557 | 3.358 | 0.511 | 0.470 | -0.00192 |
| 3.0 | 0.869 | 0.0205 | 0.00895 | 0.00480 | 0.00415 | 2.293 | 0.530 | 0.456 | -0.00152 |

### Per Mach (Euler + friction, at the theory trim alpha)

| Mach | Cl | Cd | Cd pressure | Cd friction | L/D | time [s] | converged |
|---|---|---|---|---|---|---|---|
| 1.5 | 0.0821 | 0.01958 | 0.01316 | 0.00642 | 4.193 | 33 | False |
| 2.0 | 0.0462 | 0.01372 | 0.00818 | 0.00554 | 3.367 | 34 | False |
| 3.0 | 0.0205 | 0.00893 | 0.00480 | 0.00413 | 2.300 | 7 | True |

### Per Mach (RANS SST, at the theory trim alpha)

| Mach | Cl | Cd | Cd pressure | Cd friction | L/D | time [s] | converged |
|---|---|---|---|---|---|---|---|
| 1.5 | 0.0822 | 0.01901 | 0.01328 | 0.00573 | 4.327 | 900 | False |
| 2.0 | 0.0465 | 0.01324 | 0.00826 | 0.00498 | 3.511 | 902 | False |
| 3.0 | 0.0209 | 0.00866 | 0.00486 | 0.00380 | 2.418 | 754 | True |

## Checks

- Best of 4096 x 3 random designs (feasible): mission L/D 3.0636; optimum 3.1479.
- Best SLSQP result per seed [0, 1, 2]: 3.1479, 3.1479, 3.1478.
- 57333 designs evaluated in 5609 s.

## Compared with other sections under the same mission

| section | t/c | mission L/D | L/D at M1.5 / M2.0 / M3.0 | alpha M1.5 / M2.0 / M3.0 | meets all constraints | violated |
|---|---|---|---|---|---|---|
| mission optimum | 0.052 | 3.148 | 4.18 / 3.36 / 2.29 | 1.33 / 1.17 / 0.87 | yes |  |
| your example design | 0.180 | 0.523 | 0.62 / 0.57 / 0.40 | 0.40 / 0.69 / 0.24 | no | xcp_shift |
| earlier Mach 3 L/D optimum | 0.050 | 3.531 | 4.73 / 3.75 / 2.57 | 1.35 / 1.19 / 0.89 | no | spar_depth |
| plain 5% diamond | 0.050 | 3.536 | 4.74 / 3.76 / 2.57 | 1.30 / 1.14 / 0.83 | no | spar_depth |

## Top distinct designs

| # | source | t/c | upper share | x_u | x_l | mission L/D theory | Euler | RANS |
|---|---|---|---|---|---|---|---|---|
| 1 | slsqp(seed 1) | 0.0525 | 0.5118 | 0.3000 | 0.5845 | 3.1479 | 3.1564 | 3.2944 |
| 2 | slsqp(seed 2) | 0.0530 | 0.4788 | 0.3000 | 0.5667 | 3.1416 | 3.1501 | 3.2914 |
| 3 | slsqp(seed 1) | 0.0529 | 0.5175 | 0.5686 | 0.3000 | 3.1377 | 3.1453 | nan |
| 4 | slsqp(seed 2) | 0.0533 | 0.5436 | 0.5555 | 0.3000 | 3.1337 | 3.1409 | nan |

## Manufacturing tolerance (+/-0.5 deg on each face angle, alpha re-trimmed)

Monte Carlo, 2000 samples: mission L/D 3.160 +/- 0.165 (min 2.721, 5th percentile 2.898, max 3.659); 19% of samples meet every constraint.
Share of samples violating: spar_depth 81%, te_angle 4%.

| face | error [deg] | mission L/D | change | spar depth / c |
|---|---|---|---|---|
| upper front | -0.5 | 3.256 | +3.43% | 0.0374 |
| upper front | +0.5 | 3.045 | -3.28% | 0.0400 |
| upper rear | -0.5 | 3.370 | +7.07% | 0.0339 |
| upper rear | +0.5 | 2.958 | -6.04% | 0.0400 |
| lower front | -0.5 | 3.307 | +5.06% | 0.0364 |
| lower front | +0.5 | 3.000 | -4.69% | 0.0400 |
| lower rear | -0.5 | 3.245 | +3.08% | 0.0365 |
| lower rear | +0.5 | 3.059 | -2.83% | 0.0400 |

![shapes](shapes.png)

![mach](mach_sweep.png)

![robustness](robustness.png)

## Limits

2-D section only. No sweep, wing tips, fuselage or inlet. No subsonic or transonic analysis, so take-off, landing and the transonic centre-of-pressure jump (~0.25c to ~0.5c) are not covered here. x_cp and x_ac use pressure forces only.
