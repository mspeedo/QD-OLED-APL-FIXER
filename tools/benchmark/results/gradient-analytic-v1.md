# Completed analytical refinement results

Run 48157166603: all seven scene jobs and aggregate succeeded; 224 unique scene/gain/candidate results. Mean over 14 cases per candidate. JOD reference is offline PD160. Active-region RMS is absolute PQ. Violation percentages are active-edge pair fractions exceeding one PQ10 code.

| Candidate | Mean JOD | Worst JOD | Fine recovery % | 1px violation % | 4px violation % | CPU s |
|--|--:|--:|--:|--:|--:|--:|
| Balanced | 9.93394 | 9.85216 | 34.36 | 1.63859 | 4.91666 | 0.077 |
| PD16 | 9.98066 | 9.94065 | 61.82 | 0.04042 | 0.42518 | 3.581 |
| PD24 | 9.99140 | 9.97318 | 62.22 | 0.01222 | 0.13527 | 5.426 |
| PD40 | 9.99743 | 9.98988 | 62.25 | 0.00349 | 0.02305 | 9.091 |
| PD160 | 10.00000 | 10.00000 | 61.68 | 0.00018 | 0.00087 | 36.680 |
| C4_32 | 9.98871 | 9.97083 | 48.60 | 0.33063 | 1.50087 | 0.284 |
| C4_PD2 | 9.99127 | 9.97586 | 62.09 | 0.59224 | 1.41125 | 0.975 |
| C4_Fast1 | 9.99189 | 9.97778 | 58.70 | 0.48306 | 0.96976 | 0.636 |
| C4_Fast2 | 9.99259 | 9.97858 | 59.46 | 0.70348 | 1.34933 | 1.020 |
| C4_Hard1 | 9.99077 | 9.97420 | 49.81 | 0.22374 | 0.45757 | 1.004 |
| C4_Hard2 | 9.99146 | 9.97511 | 51.58 | 0.05564 | 0.21991 | 1.742 |
| C4_Accel16 | 9.98801 | 9.96759 | 48.07 | 0.25077 | 1.57235 | 0.249 |
| C4_Accel16_Fast1 | 9.99125 | 9.97504 | 58.71 | 0.47227 | 0.98722 | 0.630 |
| C4_Accel16_Fast2 | 9.99212 | 9.97657 | 59.47 | 0.65091 | 1.35490 | 1.023 |
| C4_Accel16_Hard1 | 9.98978 | 9.97014 | 49.65 | 0.17601 | 0.48006 | 0.977 |
| C8_Accel8_Fast1 | 9.98627 | 9.95781 | 57.79 | 0.48844 | 1.19282 | 0.569 |

Full-frame results only; static images and fixed gains, provisional display model. Live GPU parity and temporal behavior unverified. Separate packed Coarse8 branch had reserved identifier compiler failure, fixed at 02289b2c5872df833c11c4dd4525a4d2eaaf6381. LUT experiment 4702b0b2e4b15b72b1d71b54b4dadc4384ba06a2. Bridge closed with original/runtime restored; live verification pending.
