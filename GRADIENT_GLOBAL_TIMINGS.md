# First global multigrid architectural optimization benchmarks

All five standalone runs compiled and completed. Recorded settings and workload matched: true; 1929 valid samples. 3440x1440 PQ, RTX 4080, DLSS Quality, FG2, static daylight, boost .9, sharpening off, saturation 100, PQHDRLUT not compiled. Each job closed benchmark/restored original. 

| Job | Shader | Mean ms | p95 ms | Valid |
|--|--|--:|--:|--:|
| 1 | Original | 20.68439 | 20.83062 | 237 |
| 2 | Factored pre-smooth | 6.02375 | 6.14912 | 438 |
| 3 | Original repeat | 9.98090 | 10.12838 | 324 |
| 4 | Fused | 4.78433 | 4.89779 | 492 |
| 5 | Pre-smooth repeat | 6.01717 | 6.14810 | 438 |

Original A1 vs A2 differs significantly, 20.684 vs 9.981 ms, despite recorded matched conditions. Scheduling contention/clock/load are possible, not proven. Do not claim stable original baseline or average those runs for speedup. Factored pre-smooth repeat stable, mean 6.02046 ms. Fused 4.78433 ms, 20.53% reduction vs matched bracketing pre-smooth mean, 52.07% versus faster original observation. Original linear passes total 16.380/7.938 ms, pre-smooth candidate tiled linear 1.781 ms + global pre 1.723 ms + updates 2.103 ms (first B). Fused pre 1.788 ms, fused tile/update 2.633 ms. These are elapsed GPU timing observations, not proof of isolated GPU compute cost. Still too expensive for target.

Both changes preserve mathematical equations, FP32 precision, 16 iterations, output mapping, and multigrid levels. Live GPU output parity/temporal quality not verified. Fused A/B resource selection uses literal bool wrappers; compile success alone does not demonstrate correct resource bindings. Visual comparison shader ac3b831950b32918fd55dd6fead5b6867f04b5fa (Off / Standard / Global Multigrid / Gradient Optimized), combined compile and output untested; 77 scheduled passes and not valid for 64-pass profiler. No production changes. Baseline branches untouched.
