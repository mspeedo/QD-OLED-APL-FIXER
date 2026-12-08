# Analytical gradient refinement and accelerated coarse solver

User-approved PD160 remains the reference. All measurements below are local native 256x256 central crops of seven HDR images, 1.5x and 2x fixed gains, equally weighted across 14 cases; normalized active PQ RMS vs PD160 divided by Off error, and fraction of active-edge pairs with >1 PQ10 code violation, combined 1 and 4 distances.

| Candidate | Normalized RMS % | Violation % |
|---|---:|---:|
| C4_32 | 45.136 | 1.59235 |
| C4_PD2 | 36.535 | 2.58278 |
| C4_Fast1 (step .24, penalty 1) | 37.540 | 1.90513 |
| C4_Fast2 | 34.704 | 2.16801 |
| C4_Hard1 | 42.403 | .62999 |
| C4_Hard2 | 40.958 | .27100 |
| C4_16 symmetric | 49.972 | 1.91534 |
| C4_Accel16 (tau 2, sigma .0578, warm dual) | 45.476 | 1.66518 |
| C8_Accel8+Fast1 (tau 4, sigma .0289, warm dual) | 41.454 | 2.17386 |

A coarse cascade (C8_32 -> C4_16 warm dual) reached 44.201% RMS but adds an extra coarse stage; with analytical update 36.531%/1.88581%. Soft local coordinate penalties and hard-interval projection did not match all metrics simultaneously. Fast uses original quadratic objective plus a soft squared interval violation term, not exactly PD. Hard solves a scalar fixed-neighbor interval where feasible; Jacobi does not guarantee simultaneous feasibility.

Full-image experiment includes 11 new candidate/control modes plus Balanced and PD16/24/40/160 = 16 modes x 14 cases = 224 scores against PD160. Exact block means, same fixed-gain approximation and provisional display model. Live GPU candidate on test/x36-gradient-coarse4-refine uses exact 4x4 averages, two eight-iteration shared-memory batches, packed source/base and one fused analytical correction. Not yet a validated replacement.
