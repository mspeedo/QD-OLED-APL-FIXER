# Compression-aware evaluation and native refinement

## Why the metric changed

User observed up to approximately 50% less recovered contrast in compressed highlights with Coarse4 Quality, despite overall JOD 9.990. Previous 1.5x and 2x fixed-gain dataset contains almost no textured active-active 90%-compressed gradient pairs. Expand fixed-gain stress configurations to (gain,roll-off nits)=(2,1300),(4,1000),(6,600). The high gains/lower peaks are synthetic stress settings, not measured game-state gain. Use source PQ gradients >=2/1023 with both pixels active. For each step (1,4,16) and cumulative compression threshold (50%,75%,90%), sum lost gradient energy, reference and candidate directional projections onto lost gradients, error energy vs PD160, and violations beyond allowed interval by >1 PQ10 code. Retention=100*sum((Dx-Db)*(Ds-Db))/sum((Dref-Db)*(Ds-Db)); 100 means equal aggregate directional recovery, not exact image match. Report per-case counts and normalized reference error as well. 16px is not a native solver constraint.

## Actual crop pilot

21 native 256x256 selected crops, 7 scenes × 3 settings; selected on horizontal 4px compression score (weights 1/3/10 for >=50/75/90%). Same source data, fixed gain approximation, no GPU image claim. 102709 qualifying 4px >=90% pairs, 423112 >=75% pairs. Values pooled by reference projection, not mean of ratios.

| Candidate | 75% loss 1px retention | 75% loss 4px | 75% loss 16px | 90% loss 4px | Relative active RMS % | Pair violations % |
|--|--:|--:|--:|--:|--:|--:|
| C8_Fine | 68.960 | 66.555 | 62.484 | 60.932 | 42.745 | 6.461 |
| C4_Fine | 82.301 | 81.511 | 76.050 | 76.099 | 32.840 | 6.130 |
| C4_PD2 | 91.267 | 88.966 | 80.363 | 86.832 | 30.020 | 6.788 |
| C4_PD4 | 98.280 | 93.313 | 84.229 | 93.870 | 27.387 | 6.119 |
| C4_PD8 | 100.769 | 96.518 | 89.020 | 99.006 | 23.815 | 4.220 |
| C4_PD16 | 100.560 | 98.683 | 93.859 | 101.374 | 18.848 | 2.036 |
| C4_PD24 | 100.259 | 99.387 | 96.375 | 100.880 | 15.133 | 1.005 |
| C2_Fine | 102.168 | 99.909 | 93.909 | 100.430 | 21.693 | 6.835 |
| C2_PD8 | 103.375 | 101.523 | 96.450 | 103.615 | 17.984 | 3.623 |
| PD160 | 100 | 100 | 100 | 100 | 0 | .026 |

Native PD warm start uses exact original per-pixel bounds and D1/D4 edge intervals, tau=sigma=.24, anchor=.08, initial dual=w*(Dx-Ds). Larger primal step .48/.96 at fixed product .0576 worsened original central-crop metrics. The above crop pilot is reproducible with --crop-size 256 (minor FP rounding/order differences possible). Full-frame workflow: 336 rows, 16 candidates x 21 cases, no JOD needed for this specific diagnostic. No production changes.

## Strict restriction negative result

Also tested exact max lower/min upper bounds of constant block offsets (fallback to mean if empty intersection) and intersection of all D1/D4 native crossing-edge offset intervals on adjacent coarse blocks, for f=4,8. Coarse4 16-step mean/strict-crossing + Fine: 90%-loss 4px retention 100.335%, but relative RMS 39.219%, violations 7.911%, vs mean/mean 32.840%/6.130%. Strict block bounds alone overshot to 128.213% retention, RMS 37.257%, violations 9.128%. Both strict raised RMS to 67.55%, 137.857% retention. Thus exact piecewise-constant restriction overconstrains this interpolated coarse basis; do not integrate as a quality fix. This is not a full multigrid method.

## Visual prototypes

Coarse4/16 + native PD8: cc6f47de96544e76bf6ebe0a941e03b760ead64f. PD16: ed95acf0714b522c7410a1f29106ec22dc549089. Four modes, unchanged PD160, warm dual from coarse seed. FP32 guide, no integer packing. Bridge closed at latest status; neither combined shader compile-tested. These are quality prototypes, not real-time implementations.
