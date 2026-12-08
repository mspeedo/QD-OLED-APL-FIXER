# Compact global multigrid and refinement experiments

Full-frame predecessor run 48174031235: 210 results. Half-res global ADMM + PD8 improves 129px low-frequency normalized RMS from 29.223% (C4 PD16) to 18.468%, but 4px severe compression violations increase from .870% to 2.041%. Global seed alone retains 97.23% of PD160 center contrast on 96px object, native PD8 86.53%.

## Actual local pilot

Same seven scenes x three gain/peak settings, selected native 256x256 crops. Mean relative active RMS to Off and mean combined D1/D4 violations; pooled 33px low-frequency error. Synthetic object center contrast, relative to PD160.

| Candidate | Active RMS % | Pair violations % | LF33 % | Center 64px % | Center 96px % | Center 128px % |
|--|--:|--:|--:|--:|--:|--:|
| Exact spectral A2/16 |18.58350|5.49355|19.54976|106.01|97.23|84.88|
| Exact + PD8 |15.77589|3.57726|15.46485|93.19|86.53|77.32|
| Exact + PD16 |13.30340|1.68984|13.43727|82.34|78.09|72.62|
| One recursive V-cycle, one pre/post, 12 bottom |18.61758|5.49539|19.56625|106.16|97.26|84.82|
| Two V-cycles, two pre/post, 12 bottom |18.58437|5.49347|19.54975|106.01|97.23|84.88|
| Compact 2 coarsenings, 1 pre/post, 1 bottom, 16 ADMM |18.61375|5.51593|19.23139|110.77|107.09|81.04|
| Compact 2 coarsenings, 1 pre/post, 2 bottom, 16 ADMM |18.61866|5.50312|19.45514|107.53|101.07|86.03|
| Compact + PD8 |15.80289|3.57666|15.44608|94.33|89.29|77.93|
| Compact, 12 ADMM |20.09708|5.67224|22.02604|110.07|90.15|55.52|
| Compact, 8 ADMM |23.42518|6.19269|27.96636|98.80|43.93|24.14|
| Exact + PD8 + 17px preserve |16.56049|2.88768|18.76968|106.01|97.27|84.98|
| Exact + PD8 + 17px half preserve |15.88275|3.16981|16.88079|99.60|91.90|81.15|

Select compact 16 ADMM, two coarsenings and two bottom smooths for initial GPU prototype. One V-cycle replaces spectral linear solve each outer iteration. No claim exact equality to DCT; convergence and visual performance require test. Preserve correction = box17(seed-native), clipped to original bounds; improves synthetic center recovery but worsens low-frequency error on real crops. Not default.

## Separable inverse negative result

Truncated periodic Green function (256x256), DC normalized, rank-2 SVD, radius 8/12 (17/25 taps), reflection boundary. Direct radius12 approximate solve: RMS 19.34072%, violations 5.55047%, LF33 21.06063%; PD8 16.48346%/3.61296%/16.76240%. Residual correction with smaller truncated kernels unstable across ADMM iterations (radius4 rank2 ~402% relative RMS). Reject as default: compact multigrid closer and easier to fuse. No GPU timing claim.

## Independent tile parity

16x16 core, 16-cell halo, 48x48 fine tile, 24x24 and 12x12 correction levels. CPU emulation max absolute errors 4.77e-7, 4.77e-7, 6.56e-7, 2.38e-7, 3.58e-7 on shapes 129x257,180x430,17x19,31x16,64x96. Very small grids (3x7) differ because recursive solver stops early; display-sized grids are target. GPU parity is untested. FP32 group memory. Full-frame workflow 210 comparisons.

GPU objective is still approximate coarse constraints with exact full-resolution bounds after upsampling, not original fine-grid equality. Preserve PD160 reference. Do not select solely on local JOD or directional retention.
