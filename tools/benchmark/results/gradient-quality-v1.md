# Completed quality sweep

Run 48167351596, 238 rows. All seven scene jobs and aggregate succeeded. Mean over 14 cases per candidate. Static fixed-gain offline approximation; no GPU parity claim.

| Candidate | Mean JOD | Worst JOD | Fine recovery % | Broad recovery % | 1px violation % | 4px violation % |
|--|--:|--:|--:|--:|--:|--:|
| Balanced | 9.93394 | 9.85216 | 34.36 | 24.74 | 1.63860 | 4.91673 |
| PD24 | 9.99140 | 9.97318 | 62.22 | 54.09 | 0.01222 | 0.13528 |
| PD160 | 10.00000 | 10.00000 | 61.68 | 55.13 | 0.00018 | 0.00087 |
| C8_8_Fine | 9.98331 | 9.95092 | 58.05 | 55.03 | 0.38603 | 1.87008 |
| C8_8_All | 9.98627 | 9.95781 | 57.79 | 56.20 | 0.48845 | 1.19280 |
| C8_16_Fine | 9.98389 | 9.95131 | 58.25 | 54.99 | 0.38914 | 1.85975 |
| C8_32_Fine | 9.98397 | 9.95128 | 58.26 | 54.96 | 0.39242 | 1.85779 |
| C6_8_Fine | 9.98508 | 9.96248 | 58.06 | 55.65 | 0.38967 | 1.84713 |
| C6_16_Fine | 9.98734 | 9.96569 | 58.61 | 55.57 | 0.38930 | 1.67866 |
| C4_8_Fine | 9.97418 | 9.92871 | 57.76 | 56.45 | 0.41285 | 2.78205 |
| C4_16_Fine | 9.99000 | 9.97309 | 59.56 | 56.75 | 0.37537 | 1.52083 |
| C6_8_All | 9.98707 | 9.96528 | 57.69 | 56.72 | 0.49012 | 1.18771 |
| C4_8_All | 9.97771 | 9.93883 | 57.18 | 57.71 | 0.51633 | 1.86786 |
| C8_8_FineStrong | 9.98294 | 9.95070 | 59.01 | 52.88 | 0.63179 | 2.00295 |
| C8_8_FineSoft | 9.98314 | 9.95050 | 59.24 | 54.15 | 0.54541 | 1.99331 |
| C6_8_FineStrong | 9.98476 | 9.96258 | 58.97 | 53.41 | 0.62906 | 1.97553 |
| C4_8_FineStrong | 9.97504 | 9.93195 | 58.59 | 54.21 | 0.63607 | 2.86566 |

User observed C4/16 visually better than C8/8 but substantial (subjectively up to ~50%) contrast deficit in strongly compressed regions. Aggregate metrics insufficient. Follow-up compression-stratified metrics and native constrained correction.
