# Multiresolution constrained offset pilot — 2026-12-08

Reference: Gradient Anchored 160. Prior full workflow 48147954637 completed all 182 rows. PD16 mean JOD 9.9806618, worst 9.9406548; PD24 mean 9.9914017, worst 9.9731760; PD40 mean 9.9974303, worst 9.9898834. PG64 (unconstrained pair gradients) mean 9.9722189.

Actual local pilot: central native 256x256 crops, seven scenes, two gains, 14 equally weighted pairs. Active PQ RMS against reference normalized by recovery-off RMS for each crop/gain. Constraint violations count both 1 and 4-pixel pairs, > one PQ10 code. Different from prior full-frame per-distance metrics.

| Candidate | Normalized RMS (%) | Violations (%) |
|--|--:|--:|
| PD16 | 40.17 | 0.56090 |
| PD24 | 31.33 | 0.20289 |
| PD40 | 20.41 | 0.03176 |
| Coarse PD4, 32 iterations | 45.14 | 1.59235 |
| Coarse PD8, 32 iterations | 49.59 | 2.04526 |
| PD4 + 2 native refinement | 36.53 | 2.58278 |
| PD4 + 8 native refinement | 30.39 | 0.91617 |
| PD8 + 8 native refinement | 32.12 | 0.93983 |
| Guided PD4 + 8 native refinement | 30.54 | 0.96852 |
| PD4 + 4 pair projections | 43.98 | 0.79256 |
| PD8 + 2 pair projections | 48.69 | 1.53362 |
| Best tested box-filter + projections | 51.16 | 1.40378 |
| Leave-one-scene-out ridge fit, 24 multiscale features | 49.15 | 1.88315 |

The ridge fit used local source and offset means, clipped candidate corrections and variance-dependent gates; ridge .01 selected retrospectively from five tested settings, not a separate validation split. Do not deploy it. Direct Gaussian/box approximations did not match the constrained solver. The coarse + 8 refinement solution has about the numerical error of PD24, but more gradient violations and still substantial GPU cost. No claim of live quality or speed. The new native-resolution workflow checks the full-frame JOD and worst-case errors of nine approximations against PD16/24/40/160 and Balanced (196 rows). All comparisons to the fixed-gain offline approximation; no changes to the live shader.
