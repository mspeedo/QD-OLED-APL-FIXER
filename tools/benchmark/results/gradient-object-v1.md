# Completed object-interior global reconstruction sweep

Run 48174031235: 210 unique full-frame cases, 10 candidates, 7 scenes, 3 gain/peak settings. Pooled squared-error ratio to recovery Off, relative to PD160. LF metrics use box-filtered correction residual over >90% active windows. Retention uses directional projection, not exact image match. Violation is 4px >=90% compressed pairs above 1 PQ10 code.

| Candidate | Active RMS % | LF33 % | LF65 % | LF129 % | D4 retention % | D16 retention % | D4 violation % |
|--|--:|--:|--:|--:|--:|--:|--:|
| Off | 100.000 | 100.000 | 100.000 | 100.000 | 0.000 | 0.000 | 0.000 |
| PD160 | 0.000 | 0.000 | 0.000 | 0.000 | 100.000 | 100.000 | 0.007 |
| C4_Fine | 38.512 | 49.537 | 49.754 | 48.903 | 81.237 | 75.729 | 4.567 |
| C4_PD8 | 30.321 | 38.729 | 37.497 | 35.982 | 105.430 | 96.423 | 2.602 |
| C4_PD16 | 24.842 | 32.540 | 31.022 | 29.223 | 105.180 | 100.061 | 0.870 |
| A4_8 | 40.908 | 51.485 | 52.809 | 52.935 | 63.505 | 60.809 | 3.197 |
| A4_8_PD8 | 29.197 | 36.946 | 36.676 | 36.308 | 103.472 | 93.535 | 2.856 |
| A4_16_PD8 | 27.664 | 34.682 | 34.322 | 33.987 | 103.824 | 93.958 | 2.763 |
| A2_16 | 22.127 | 24.366 | 23.569 | 22.505 | 96.857 | 92.541 | 4.281 |
| A2_16_PD8 | 19.823 | 22.207 | 20.224 | 18.468 | 109.565 | 101.678 | 2.041 |

Offline CPU, static fixed-gain approximation, not GPU parity or performance. Global ADMM coarse solve is not an exact fine-grid solution. Synthetic center-contrast and full-frame low-frequency errors must both be considered; no production changes.
