# Nsight Graphics hardware profiling — v9.9.2

Rechecked against the four original CSV exports. These are **pre-v9.9.3** counters and must not be used as if they were measured on the corrected 9.9.3 pipeline. No raw GPU trace, personal machine paths, or private logs copied here.

| Original CSV | SHA-256 |
|---|---|
| Shader_Pipelines.csv | 661336f7a14f0dab3fe37d4d6aa7060cea4ad0933ea2082752f5cd5b9258afde |
| Shader_Pipelines(1).csv | afadaf5ace6cbe3ac515d326c6c37fdad3e57deab83b9f7f7145e30acefaabd0 |
| main_boost.csv | f52512da5081c57f2eb6ee2ae1bc71d194171eb8afd738ff726eb07d0484cef8 |
| main_boost_sharpen disabled.csv | 2924309572c8045c351169df15d53288dc4c698749206ba46c372ed9785efcae |

## Isolated Main_Boost

Pixel shader hash 0x5715545a6f73063f, 37 allocated registers, 32 peak live registers, reported theoretical warps/SM ~11 in both captures. Same compiled shader, runtime branch bypass with sharpening disabled. Sample count is sum of warp-state counts, not time; proportions are not elapsed GPU percentages. The selected pixel shader accounts for 99.984% / 99.972% of profiling samples in the selected intervals.

| Metric | Sharpen ON | Sharpen OFF |
|---|---:|---:|
| Warp-state samples | 25096 | 14484 |
| Avg. warp latency (reported cycles) | 5343 | 3125 |
| NOTSEL | 37.90% | 22.11% |
| LGSB | 14.70% | 16.71% |
| WAIT | 12.75% | 18.77% |
| MATHTH | 10.22% | 7.37% |
| SELECT | 8.25% | 7.96% |
| SHRTSB | 5.20% | 9.29% |
| MIOT | 2.53% | 10.29% |
| NOINST | 4.24% | 3.27% |
| BRANCH | 2.00% | 2.65% |

MATHTH counts 2566 vs 1067, MIOT 636 vs 1491. Arithmetic pressure with neural enabled, texture-memory latency in both, substantial ready-but-not-selected samples. Hypotheses: increase independent math/texture overlap; do not blindly reduce register pressure; source attribution remains unknown.

## Compute pass identification (inferred from group shape/shared memory)

| Pass | Hash | Registers | Max warps | Shared bytes | Samples capture 1 / 2 |
|---|---|---:|---:|---:|---:|
| Setup | 0x3cea08d2b84c24e1 | 34 | 48 | 256 | 14 / 14 |
| Histogram build | 0xd93b5014d10eed1e | 33 | 48 | 2304 | 2047 / 2080 |
| Histogram reduce | 0x59c1ec0a256cc773 | 34 | 48 | 768 | 188 / 188 |
| Solver | 0xa0e8025c323063aa | 40 | 48 | 5376 | 18 / 17 |
| Horizontal HL | 0xb3d69f31e3092f1d | 40 | 48 | 1280 | 5028 / 4984 |
| Vertical HL | 0xbbc1e2ec9f868dc3 | 62 | 32 | 11520 | 1318 / 1309 |
| Neural motion | 0xcd3ea57c1add5903 | 40 | 48 | 3328 | 7 / 8 |

Second capture: horizontal THDBAR 34.69%, LGSB 32.87%, WAIT 8.47%, SHRTSB 5.46%; histogram LGSB 48.22%, WAIT 12.16%, THDBAR 6.63%, TEXTHR 5.24%; vertical WAIT 19.10%, LGSB 9.40%, THDBAR 7.87%, NOTSEL 17.88%. First and second capture agree on dominant bottlenecks. Low-sample passes cannot support strong conclusions. Source correlation None; executed-instruction/active-thread columns zero/unusable. Do not infer measured occupancy from theoretical max warps.

## Reproduction

Benchmark [5a704e2](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/5a704e25e2a0202a03913cfa91c5f77d21dc947a) supports native ReShade without dxgi.dll proxy. Instrumented [ReShade 52970fe](https://github.com/mspeedo/reshade/commit/52970fe1a0733434b21da0e3587e176638715710) has opt-in named GPU markers. Run run_nsight_native.bat or BenchmarkHost12.exe --reshade-native --mode pq --width 3440 --height 1440 --fps 120 --dlss quality --framegen 2 --camera static --lighting daylight --fullscreen --no-artifact-stress; use ReShade64.dll. X36_NSIGHT_MARKERS=1 enables release events. Select named pass timeline range and export Shader Pipelines. Native execution is once per host present; do not assume same FG placement or timing as proxy. Refresh captures for corrected 9.9.3 before attributing remaining stalls.
