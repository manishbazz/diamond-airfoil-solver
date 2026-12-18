# Mission optimisation: mission_drone_alpha0

**No design meets every constraint.**

Alpha mode fixed (alpha 0.0 deg), W/S 2500 N/m^2, altitude 12000.0 m, Mach [1.5, 2.0, 3.0]. Required Cl: M1.5: 0.0821, M2.0: 0.0462, M3.0: 0.0205.

Share of 3821 random designs violating each constraint:

| constraint | violated |
|---|---|
| area | 0.0% |
| spar_depth | 28.6% |
| le_angle | 1.8% |
| te_angle | 2.0% |
| xcp_shift | 99.8% |
| cl_req@M1.5 | 99.9% |
| cl_req@M2.0 | 100.0% |
| cl_req@M3.0 | 95.7% |

Design (meeting the geometry limits) with the most lift relative to the requirement:

t/c 0.1177, upper share 0.258, x_u 0.510, x_l 0.453.

| Mach | Cl | Cl required | L/D | x_cp / c |
|---|---|---|---|---|
| 1.5 | 0.0842 | 0.0821 | 1.107 | -0.210 |
| 2.0 | 0.0408 | 0.0462 | 0.863 | -0.334 |
| 3.0 | 0.0345 | 0.0205 | 1.126 | -0.131 |
