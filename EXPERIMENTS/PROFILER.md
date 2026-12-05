# Nsight Graphics hardware profiling — v9.9.2 and v9.9.3

Rechecked against the four original CSV exports. The first section is **pre-v9.9.3** and is retained for comparison. The new v9.9.3 Main_Boost capture is documented separately below. No raw GPU trace, personal machine paths, or private logs copied here.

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

## New v9.9.3 Main_Boost capture — 2026-12-05

Source: `main_boost 9.9.3 with sharpen.csv` (5991 bytes), SHA-256 `eabc9661a3a63e0456db2490d8121c1512647a1bd84bcef5f6c110c35ff23297`. User identifies this as v9.9.3 with sharpening enabled. Expected baseline is corrected [5f3cd55](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/5f3cd55fcb1c6a0ff0429e622a264d8afa7362ad); the export does not independently establish the exact source SHA, full settings, or trace duration. [Machine-readable comparison including raw stall counts](profiler-main-boost.json).

| Metric | 9.9.2 sharpen ON | 9.9.3 sharpen ON |
|---|---:|---:|
| Pixel shader hash | 0x5715545a6f73063f | 0xec9fe1d4a4b851af |
| Main shader fraction of selected samples | 99.9841% | 99.9279% |
| Warp-state samples | 25,096 | 24,962 |
| Average warp latency (reported cycles) | 5,343 | 5,343 |
| Allocated registers/thread | 37 | 37 |
| Peak live registers | 32 | 32 |
| Reported approximate warps | ~11 | ~10 |
| Reported shared memory | ~180–1440 | ~204–1632 |
| Instruction Mix field | 993 | 983 |

New selected interval contains 24,980 raw warp-state samples, 24,962 in Main_Boost, 14 in the unchanged vertical-filter compute hash and 4 in the fullscreen vertex shader. Treat the other two as incidental overlap, not adequate per-pass profiling. The 10 fewer Instruction Mix entries (~1%) are not a measured reduction in executed instructions. Neither capture provides usable executed-instruction or active-thread counts.

### Stall comparison

| Warp state | 9.9.2 ON raw | 9.9.3 ON raw | 9.9.2 ON % | 9.9.3 ON % | Change (percentage points) |
|---|---:|---:|---:|---:|---:|
| SELECT | 2070 | 2103 | 8.248 | 8.425 | 0.176 |
| NOTSEL | 9511 | 9335 | 37.898 | 37.397 | -0.502 |
| THDBAR | 0 | 0 | 0.000 | 0.000 | 0.000 |
| SLEEP | 0 | 0 | 0.000 | 0.000 | 0.000 |
| BRANCH | 502 | 471 | 2.000 | 1.887 | -0.113 |
| WAIT | 3200 | 3155 | 12.751 | 12.639 | -0.112 |
| NOINST | 1063 | 1038 | 4.236 | 4.158 | -0.077 |
| DISPCH | 366 | 388 | 1.458 | 1.554 | 0.096 |
| MATHTH | 2566 | 2556 | 10.225 | 10.240 | 0.015 |
| SHRTSB | 1305 | 1437 | 5.200 | 5.757 | 0.557 |
| MIOT | 636 | 647 | 2.534 | 2.592 | 0.058 |
| DRAIN | 12 | 7 | 0.048 | 0.028 | -0.020 |
| IMCMIS | 8 | 16 | 0.032 | 0.064 | 0.032 |
| MEMBAR | 0 | 0 | 0.000 | 0.000 | 0.000 |
| LGSB | 3690 | 3671 | 14.704 | 14.706 | 0.003 |
| TEXTHR | 119 | 93 | 0.474 | 0.373 | -0.102 |
| LGTHR | 0 | 0 | 0.000 | 0.000 | 0.000 |
| MISC | 48 | 45 | 0.191 | 0.180 | -0.011 |

**Conclusion:** the new Main_Boost stall mix is remarkably similar. NOTSEL is down ~0.50 percentage points, SHRTSB up ~0.56; LGSB (~14.71%), WAIT (~12.64%) and MATHTH (~10.24%) are essentially unchanged. Average warp latency and register allocation are identical. Raw sample count is 0.53% lower, which is not an elapsed-time comparison. No large hardware-stall improvement can be inferred from this one capture, but it does not contradict the earlier total-technique timing gains from compute/dispatch changes. Do not rank the shaders by samples alone or conclude that hoisting failed. Prioritize independent math/texture scheduling and exact arithmetic reuse; avoid blindly reducing registers or repeating failed lifetime/pruning/tiled experiments. High NOTSEL indicates eligible warps not selected, not an isolated throughput bottleneck. Source attribution remains unknown.

### New compute pipeline metadata (not measured timings)

| Inferred pass | Shader hash | Group dimensions | Registers | Reported warps | Shared bytes | Peak live regs | Samples |
|---|---|---|---:|---:|---:|---:|---:|
| frame setup | 0x0d9c8af304c96678 | 256×1×1 | 34 | 48 | 256 | 30 | 0 |
| histogram build | 0xd93b5014d10eed1e | 16×16×1 | 33 | 48 | 2304 | 31 | 0 |
| fused solver/motion | 0x744377be67f0b2d2 | 256×1×1 | 42 | 40 | 10752 | 36 | 0 |
| horizontal highlight recovery | 0x6ed369415d051e7c | 128×1×1 | 40 | 48 | 768 | 29 | 0 |
| vertical highlight recovery | 0xbbc1e2ec9f868dc3 | 16×16×1 | 62 | 32 | 11520 | 52 | 14 |

Five compute shader entries are consistent with the new six-pass technique (five compute + Main_Boost). Histogram build and vertical highlight hashes remain unchanged from v9.9.2. The horizontal group is now 128 threads, with 768 bytes shared memory vs 1280 previously. The fused solver/motion entry reports 10752 bytes shared memory, 42 registers and 40 warps; it requires its own capture to judge actual scheduling and whether fusion costs occupancy. Metadata is not measured occupancy. With only 14 vertical samples and zero for other compute entries, this export cannot establish whether histogram or horizontal synchronization stalls improved.

### Next profiling
- Capture v9.9.3 Main_Boost with sharpening disabled, same selected pass and settings, for a matched runtime differential.
- Capture isolated histogram build, fused solver/motion and horizontal/vertical recovery ranges; get full-technique GPU timestamps as well.
- Use corrected v9.9.3 as the baseline for A/B/A and HDR output checks. Do not claim performance or visual equivalence from hardware counter shares alone.

## Reproduction

Benchmark [5a704e2](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/5a704e25e2a0202a03913cfa91c5f77d21dc947a) supports native ReShade without dxgi.dll proxy. Instrumented [ReShade 52970fe](https://github.com/mspeedo/reshade/commit/52970fe1a0733434b21da0e3587e176638715710) has opt-in named GPU markers. Run run_nsight_native.bat or BenchmarkHost12.exe --reshade-native --mode pq --width 3440 --height 1440 --fps 120 --dlss quality --framegen 2 --camera static --lighting daylight --fullscreen --no-artifact-stress; use ReShade64.dll. X36_NSIGHT_MARKERS=1 enables release events. Select named pass timeline range and export Shader Pipelines. Native execution is once per host present; do not assume same FG placement or timing as proxy. Refresh remaining pass captures for corrected 9.9.3 before attributing compute stalls.


## Post-9.9.3 live bridge results (not new Nsight captures)

See [POST_993.md](POST_993.md) and [S14](measurements-9.json)/[S15](measurements-10.json) for the latest controlled comparisons, including mean and median timings. No new hardware-counter CSVs were provided. Do not interpret shader timing deltas as new stall-counter measurements or outside-pass time as an isolated backbuffer-copy duration.
