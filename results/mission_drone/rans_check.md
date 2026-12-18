# RANS convergence check of the mission optimum

Grid medium, time cap 2400 s per run, alpha = theory trim.

| Mach | alpha | Cl RANS | Cl theory | Cd RANS | Cd theory+friction | Cd friction RANS | L/D RANS | Cl / Cd change over last 25% of iterations | iterations | time [s] | converged | separation | max y+ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.5 | 1.335 | 0.0822 | 0.0821 | 0.01901 | 0.01963 | 0.00573 | 4.327 | 0.01% / 0.00% | 60000 | 1556 | False | none | 1.30 |
| 2.0 | 1.173 | 0.0465 | 0.0462 | 0.01324 | 0.01375 | 0.00498 | 3.512 | 0.03% / 0.02% | 60000 | 1585 | False | none | 1.35 |

![convergence](rans_convergence.png)
