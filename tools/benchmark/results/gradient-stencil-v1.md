# Completed stencil refinement results

Run 48159681135: all seven scene jobs and aggregate succeeded; 168 unique scene/gain/candidate results. Mean over 14 cases per candidate. JOD reference is offline PD160. Active-region RMS is absolute PQ. Violation percentages are active-edge pair fractions exceeding one PQ10 code.

| Candidate | Mean JOD | Worst JOD | Fine recovery % | Broad recovery % | 1px violation % | 4px violation % |
|--|--:|--:|--:|--:|--:|--:|
| Balanced | 9.93394 | 9.85215 | 34.36 | 24.74 | 1.63861 | 4.91683 |
| PD24 | 9.99140 | 9.97318 | 62.22 | 54.09 | 0.01222 | 0.13528 |
| PD160 | 10.00000 | 10.00000 | 61.68 | 55.13 | 0.00018 | 0.00087 |
| C8_Raw | 9.98083 | 9.94694 | 45.24 | 56.26 | 0.18242 | 1.93750 |
| C8_Fast1 | 9.98627 | 9.95781 | 57.79 | 56.20 | 0.48847 | 1.19284 |
| C8_FineFixed | 9.98331 | 9.95092 | 58.05 | 55.03 | 0.38604 | 1.87014 |
| C8_FineAdaptive | 9.98290 | 9.95004 | 56.54 | 55.50 | 0.31439 | 1.87115 |
| C8_AllAdaptive | 9.98445 | 9.95414 | 54.94 | 56.94 | 0.22932 | 1.42087 |
| C8_FinePenalty2 | 9.98274 | 9.94986 | 55.37 | 55.66 | 0.25405 | 1.83915 |
| C8_AllPenalty2 | 9.98442 | 9.95400 | 53.61 | 56.79 | 0.17424 | 1.21142 |
| C8_LongFixed | 9.98453 | 9.95516 | 46.70 | 57.67 | 0.25310 | 1.01240 |
| C4_Fast1 | 9.99189 | 9.97777 | 58.70 | 56.57 | 0.48303 | 0.96979 |

Static HDR images and approximate fixed-gain shader. Neither GPU parity nor temporal behavior verified. Four-neighbor candidate 59ea907138ff1c9941be5ed8ff37844888052a11 compiled on RTX 4080 and measured .262318 ms whole technique on matched FG2/DLSS Quality workload, vs approximately .27834 ms eight-neighbor baseline. This is not a full-feature shader timing (sharpening disabled).
