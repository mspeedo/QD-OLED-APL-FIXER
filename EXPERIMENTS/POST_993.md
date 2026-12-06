# Post-9.9.3 architecture and micro-optimization experiments — 2026-12-05

## Decision and constraints

Keep corrected production candidate [5f3cd55](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/5f3cd55fcb1c6a0ff0429e622a264d8afa7362ad) unchanged. The owner explicitly prioritizes stock/official ReShade compatibility (no custom runtime/add-on dependency), original spatial Highlight Detail Recovery, PQ and scRGB support, color accuracy, temporal stability, and approximately 10% or greater improvement for substantial architectural changes. The instrumented ReShade fork remains a development-only profiler. Do not replace highlight recovery with a learned model, lower its spatial resolution, or require pre-FG game integration merely for speed. No candidate in this round qualifies for production.

## Measurement provenance and interpretation

29 additional root job records: S14/1–14 and S15/1–15, 26 successful (23 timed comparisons, 3 control jobs) and 3 errors. Sessions are anonymized. See [measurements-9.json](measurements-9.json), [measurements-10.json](measurements-10.json) and [measurement-index.json](measurement-index.json). All timed comparisons report baseline SHA-256 `914f50a229d344cf2b7eea69d1e78355f98ddc9301a12a1ffa30456df7a1e8c1`. Baseline source identified in earlier branch review as corrected 9.9.3. Source-blob hashes, candidate commit/source hashes, window metrics (including mean, median, p95, counts and per-pass data), settings and restoration flags retained. No raw CSV, private paths, PIDs, or real session identifiers included. Positive saving = faster B. Median column uses mean of adjacent-A medians / B medians across pairs (all paired measurements in these rounds are consistent with that aggregation); mean column is arithmetic mean of per-window means, not pooled frame samples. Never compare different sessions' absolute times without matched controls.

Common conditions: RTX 4080, benchmark D3D12, 3440×1440 output, DLSS Quality 2293×960, static camera/daylight, fullscreen, FG2 in PQ, Boost+Detail+Saturation 120%+Sharpen ON unless indicated. S14/10 sharpen OFF; S15/14 scRGB FG off. 2 s warmup, scene reset per window but not phase-synchronized. S14 mostly ABABA, S15 ABA. The complete window settings and reported scene flags are in JSON. No actual rendered-image equivalence capture was performed.

| Job | Candidate | A median ms | B median ms | Median saving | A mean ms | B mean ms | Valid samples |
|---|---|---:|---:|---:|---:|---:|---:|
| S14/5 | horizontal-halo-lanes | 0.245760 | 0.245760 | 0.00% | 0.245841 | 0.245343 | 3549 |
| S14/6 | vertical-direct | 0.245760 | 0.249344 | -1.46% | 0.245794 | 0.249562 | 3548 |
| S14/7 | neural-dual-accumulator | 0.245760 | 0.245760 | 0.00% | 0.245877 | 0.245848 | 3548 |
| S14/8 | histogram-fixed-offset | 0.245760 | 0.245760 | 0.00% | 0.245970 | 0.245851 | 3540 |
| S14/9 | 9.9.2 control | 0.245760 | 0.265216 | -7.92% | 0.245718 | 0.265441 | 2122 |
| S14/10 | 9.9.2 control | 0.191488 | 0.209920 | -9.63% | 0.191558 | 0.210217 | 2147 |
| S14/11 | neural-quad-pq | 0.245760 | 0.243200 | 1.04% | 0.245815 | 0.243442 | 3542 |
| S14/12 | parallel-pq-decode-table | 0.245760 | 0.245760 | 0.00% | 0.246055 | 0.245424 | 3540 |
| S14/13 | inline-vertical-recovery | 0.245760 | 0.280576 | -14.17% | 0.246048 | 0.280235 | 3536 |
| S14/14 | quad-halo-pq-setup | 0.245760 | 0.241664 | 1.67% | 0.245924 | 0.241531 | 2664 |
| S15/1 | lut-fastpath-ceiling | 0.245760 | 0.226304 | 7.92% | 0.246032 | 0.226352 | 1598 |
| S15/2 | dynamic-lut33 | 0.245760 | 0.239616 | 2.50% | 0.245922 | 0.239287 | 1596 |
| S15/3 | dynamic-lut33-fused-h | 0.245760 | 0.232448 | 5.42% | 0.246035 | 0.232045 | 1598 |
| S15/4 | dynamic-lut65-fused-h | 0.246272 | 0.241664 | 1.87% | 0.246150 | 0.241905 | 1596 |
| S15/5 | dynamic-lut17-fused-h | 0.245760 | 0.230400 | 6.25% | 0.245971 | 0.230201 | 1598 |
| S15/6 | hl-fused-tile32 | 0.246784 | 0.268288 | -8.71% | 0.246989 | 0.268136 | 1029 |
| S15/7 | pq-rational-encode | 0.246784 | 0.250880 | -1.66% | 0.246769 | 0.250552 | 1030 |
| S15/8 | hl-quarter-res | 0.246784 | 0.232448 | 5.81% | 0.247043 | 0.232400 | 1032 |
| S15/10 | hl-bypass-ceiling | 0.246784 | 0.190464 | 22.82% | 0.246941 | 0.190825 | 1033 |
| S15/11 | shared-pq-luma-saturation | 0.246784 | 0.245760 | 0.41% | 0.247194 | 0.245960 | 1029 |
| S15/12 | shared-rolloff-response | 0.246784 | 0.246784 | 0.00% | 0.246486 | 0.247103 | 1032 |
| S15/14 | shared-scrgb-luma | 0.302592 | 0.302080 | 0.17% | 0.307126 | 0.306904 | 1048 |
| S15/15 | shared-hl-neural-luma | 0.246784 | 0.287744 | -16.60% | 0.246936 | 0.288295 | 1030 |

## Key findings

- **9.9.3 vs 9.9.2:** S14/9 and /10 independently compare the older 9.9.2 commit [0312f69](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/0312f69a5a80d5184b858dc788cb2f6bd4de9f36) to the installed corrected 9.9.3. Median older version costs .265216 vs .245760 ON, .209920 vs .191488 OFF. Mean-window ON .265441 vs .245718. The improvement is not simply neural sharpening.
- **Astra combined optimization:** S14/14 median gain 4.096 µs (1.67%), means .245924→.241531 ms (1.79%). Main saves about 3.2 µs; solver .616 µs and H .499 µs. Zero observed median A drift. Not retained. Standalone quad reuse is about 1% and carries edge and derivative risks; combined implementation retains fallback on non-D3D11/12 or scRGB.
- **Dynamic 3D LUT:** S15/1 intentionally bypasses below-knee color math, saving 19.456 µs (7.92%); this is a diagnostic, not correct output. S15/2 real 33^3 LUT adds .00539 ms generation and ~.00288 ms outside-pass overhead, despite main falling .13254→.11745 ms. S15/3 appends independent LUT groups to H, six passes, saving 13.312 µs. H grows only ~.00050 ms. S15/5 fused 17^3 is fastest LUT (6.25%) but has greater interpolation risk; 65^3 S15/4 only 1.87%, drift 1.024 µs. Standalone 17^3/65^3 were prepared but never timed. A prior conversational CPU color sweep reported approximate mean/p99/worst ΔEITP at 17^3 .46–.48/3.46–3.52/11.58, 33^3 .17/1.30–1.35/7.03, 65^3 .08/.45–.48/4.43. These numbers are unverified retrospective notes, not archived reproducible test artifacts; do not treat as proof. Do not confuse these dynamic cubes with calibration PQHDRLUT or earlier 1D PQ encode LUT.
- **Highlight filtering:** S15/6 fusing both passes in 32x32 tiles with halos raises combined H/V cost from .03685 to .06071 ms; redundant extraction outweighs dispatch saving. S15/8 quarter-resolution 860×360 vs 1720×720 cuts H/V means .03691→.02269 ms, but changes sampling and is rejected to preserve the feature. Prior conversational synthetic stress result (up to 20 PQ10 codes on thin lines) is unverified, not archived numerical evidence. S15/10 removes both spatial passes and reconstruction (diagnostic only): saves .056320 ms/22.82%; main .13294→.11917 ms; outside-pass median .04144→.035872. This defines the cost of the feature, not permission to remove it. First attempt S15/9 failed due to unreachable code; corrected source removes dead statements.
- **Rational PQ encoder:** S15/7 .246784→.250880 ms; arithmetic replacement loses. Prior conversation reported a max PQ error ~1.15e-5, but CPU test artifact not available for independent reproduction. No production change.
- **Shared intermediates:** PQ sharpener uses weighted PQ-code RGB, highlight recovery uses PQ of physical linear luminance, and color processing operates in linear light. They are not interchangeable. S15/11 reuse physical boost luminance for unclipped PQ saturation: +0.41%. S15/12 shared PQ guide / roll-off response: tie (mean slightly worse). S15/14 scRGB scale propagation: +0.17%, smaller than 1.024 µs drift; S15/13 failed because benchmark FG requires PQ. S15/15 full-resolution R32F cache built in existing H pass adds .04119 ms to H with no measurable main gain. This and older failed luminance/tiled prepasses argue against extra full-res intermediate traffic.
- **Outside-pass timing:** ReShade runtime starts technique query before implicit backbuffer copy (RGB10A2 19.8 MB at 3440×1440); timings also include dispatch/binding/query overhead. The outside-pass total is not an isolated copy measurement or all avoidable. Official ReShade requirement rules out custom runtime changes as production optimization.

## Future research guardrails

Prioritize mathematically safe early exits with demonstrably zero effect and selective mixed precision only after checking stock ReShade FX compiler support and numerical parity. Earlier exact-zero neural bypass already regressed; don't repeat unchanged. Use matched controls, enough repeat windows, scene reset, sharpening on/off, PQ/scRGB, saturation 100/120, boost and highlight toggles, odd dimensions, near-black/saturated HDR, wires/fireflies/balloon silhouettes, static and motion/FG where supported. Preserve full bilateral weights/footprint, pre-sharpen guide, APL history and bounds fix. No performance-only claim implies visual equivalence. Stop if expected gain is below meaningful threshold.

## Branch-by-branch record (23 verified tips)

### test/x36-993-dynamic-lut17-fused-h

- Source: [972bfeb](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/972bfebc907ed9e249b8c9d813385a70663bab91) (972bfebc907ed9e249b8c9d813385a70663bab91)
- Implementation: Fused 17^3 RGBA16F dynamic PQ RGB cube in appended horizontal-filter groups; below-knee only.
- Assessment: Reject: fastest actual LUT but coarse interpolation; quality risk.
- Evidence: S15/5

### test/x36-993-dynamic-lut17

- Source: [c689ad2](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/c689ad2bb610839efb3a5328275bf42ca66f2c85) (c689ad2bb610839efb3a5328275bf42ca66f2c85)
- Implementation: Standalone 17^3 dynamic cube generation pass.
- Assessment: Prepared, not benchmarked.
- Evidence: No matched timing; source only.

### test/x36-993-dynamic-lut33-fused-h

- Source: [89467ba](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/89467ba570240566e79fe72755d620f9f04ab174) (89467ba570240566e79fe72755d620f9f04ab174)
- Implementation: Fused 33^3 cube generation into independent groups of existing horizontal pass; six passes retained.
- Assessment: Reject: 5.42% median gain is below target and interpolation unvalidated.
- Evidence: S15/3

### test/x36-993-dynamic-lut33

- Source: [0aa5ddf](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/0aa5ddfce358587fbcc039fa5268ae4b125dcc2e) (0aa5ddfce358587fbcc039fa5268ae4b125dcc2e)
- Implementation: 33^3 RGBA16F trilinear cube, one extra compute dispatch; exact spatial fallback outside conservative max-channel knee domain.
- Assessment: Reject: generation and dispatch overhead absorb most saving.
- Evidence: S15/2

### test/x36-993-dynamic-lut65-fused-h

- Source: [fdccc4c](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/fdccc4c205f2a6a9005961208ad651bb8576addc) (fdccc4c205f2a6a9005961208ad651bb8576addc)
- Implementation: Fused 65^3 cube; larger working set and improved nominal sampling density.
- Assessment: Reject: small gain; numerical/visual parity unproven.
- Evidence: S15/4

### test/x36-993-dynamic-lut65

- Source: [64a96ae](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/64a96ae224d3cf4715750d0d9b323534d0e96054) (64a96ae224d3cf4715750d0d9b323534d0e96054)
- Implementation: Standalone 65^3 dynamic cube generation pass.
- Assessment: Prepared, not benchmarked.
- Evidence: No matched timing; source only.

### test/x36-993-histogram-fixed-offset

- Source: [9a955b5](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/9a955b5218d3dc9075107f317d943a4fcf676736) (9a955b5218d3dc9075107f317d943a4fcf676736)
- Implementation: Exact bounded fixed-point histogram offset division.
- Assessment: Tie; not retained.
- Evidence: S14/8

### test/x36-993-hl-bypass-ceiling

- Source: [a596c01](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/a596c01812ee61a5bd6b7c40d06061c8562af983) (a596c01812ee61a5bd6b7c40d06061c8562af983)
- Implementation: Remove both bilateral passes and main spatial reconstruction while retaining standard roll-off, sharpening, saturation and APL.
- Assessment: DIAGNOSTIC ONLY; intentionally removes critical visual feature. Initial S15/9 failed (unreachable code); fixed in measured tip.
- Evidence: S15/10

### test/x36-993-hl-fused-tile32

- Source: [1a7f79a](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/1a7f79a5cd9c8ef8294ebd8f61482cb6dd0b71d3) (1a7f79a5cd9c8ef8294ebd8f61482cb6dd0b71d3)
- Implementation: 32x32 half-resolution tiles, 12-texel 2D halos, shared H/V intermediates with explicit FP16 round-trip.
- Assessment: Reject: redundant halo extraction; no pixel equivalence established.
- Evidence: S15/6

### test/x36-993-hl-quarter-res

- Source: [443235f](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/443235f101ce659823410a1d79b56190bb415e51) (443235f101ce659823410a1d79b56190bb415e51)
- Implementation: Quarter-resolution bilateral base, scaled tap spacing and full-resolution joint bilateral guide.
- Assessment: Reject: changes sampling footprint and fine-detail behavior. Preserve existing half-resolution bilateral algorithm.
- Evidence: S15/8

### test/x36-993-horizontal-halo-lanes

- Source: [84e22eb](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/84e22eb17daecb56768d6445f80796238eadd51e) (84e22eb17daecb56768d6445f80796238eadd51e)
- Implementation: Distribute horizontal halo loads across more lanes and publish knee at existing row barrier.
- Assessment: Tie by median; marginal mean change.
- Evidence: S14/5

### test/x36-993-inline-vertical-recovery

- Source: [29b9a77](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/29b9a77a43b5b49924654f6225b781f232d3c1f8) (29b9a77a43b5b49924654f6225b781f232d3c1f8)
- Implementation: Move vertical recovery into main full-resolution pass.
- Assessment: Reject: main-pass work increases substantially.
- Evidence: S14/13

### test/x36-993-lut-fastpath-ceiling

- Source: [b91d25c](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/b91d25c32dcc44a270d4a7fbb421096086f34023) (b91d25c32dcc44a270d4a7fbb421096086f34023)
- Implementation: Below-knee PQ diagnostic bypass of boost/saturation color math, retaining spatial fallback and sharpening.
- Assessment: DIAGNOSTIC ONLY; deliberately incorrect colors; bounds this specific fast path, not all color processing.
- Evidence: S15/1

### test/x36-993-neural-dual-accumulator

- Source: [7b2d1d3](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/7b2d1d307efe1d47a2b31a46606b96cca5597ccb) (7b2d1d307efe1d47a2b31a46606b96cca5597ccb)
- Implementation: Independent cross/diagonal neural layer 1 accumulators.
- Assessment: Tie; not retained.
- Evidence: S14/7

### test/x36-993-neural-quad-pq

- Source: [a0c0354](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/a0c03549378657c0861c961a337e68dc3376999c) (a0c03549378657c0861c961a337e68dc3376999c)
- Implementation: D3D11/12 PQ quad derivative reuse for neighbor samples; original fallback elsewhere.
- Assessment: Small gain; edge/odd-size/quad and API parity risks.
- Evidence: S14/11

### test/x36-993-parallel-pq-decode-table

- Source: [33e852f](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/33e852fbdde63a416f7ceee9e462e894800e3bbc) (33e852fbdde63a416f7ceee9e462e894800e3bbc)
- Implementation: Parallel frame PQ decode setup in independent workgroups.
- Assessment: Tie; not retained.
- Evidence: S14/12

### test/x36-993-pq-rational-encode

- Source: [060cca4](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/060cca4c54fd02e067c3c25bb2d17da331cfd756) (060cca4c54fd02e067c3c25bb2d17da331cfd756)
- Implementation: Rational approximation of ST.2084 final output encoding using nested square roots and polynomial ratio.
- Assessment: Reject: slower; approximation accuracy not independently reproduced here.
- Evidence: S15/7

### test/x36-993-quad-halo-pq-setup

- Source: [e6f3f6c](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/e6f3f6c6204f9978691f0ac33a96e3a283cb5aaa) (e6f3f6c6204f9978691f0ac33a96e3a283cb5aaa)
- Implementation: Combine PQ quad reuse, halo lane distribution and parallel PQ decode setup.
- Assessment: Reject: 1.67% median / 1.79% window-mean gain insufficient for added complexity and compatibility risk. Validate decode table guards if revisited.
- Evidence: S14/14

### test/x36-993-shared-hl-neural-luma

- Source: [78bca72](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/78bca724ea63515615dd886c8674519a855f8f3a) (78bca724ea63515615dd886c8674519a855f8f3a)
- Implementation: Reuse highlight extraction RGB reads, populate full-resolution R32F neural PQ-proxy cache, four gathers in main.
- Assessment: Reject: 19.8 MB extra cache, expensive writes and no main-pass gain.
- Evidence: S15/15

### test/x36-993-shared-pq-luma-saturation

- Source: [a61d3de](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/a61d3de16a6849532a20043077d05b4c7b83cd7e) (a61d3de16a6849532a20043077d05b4c7b83cd7e)
- Implementation: Share boosted physical luminance with saturation for unclipped positive RGB; retain fallback.
- Assessment: Reject: marginal gain; floating-point order and clipping guard parity not independently validated.
- Evidence: S15/11

### test/x36-993-shared-rolloff-response

- Source: [4888e29](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/4888e297d057c4a2dce3f947ac649f7b62653bb9) (4888e297d057c4a2dce3f947ac649f7b62653bb9)
- Implementation: Frame-local 4096-entry RGBA32F scalar roll-off and compression table, built inside H dispatch; reuse physical PQ guide.
- Assessment: Tie; extra lookup cancels savings; table interpolation not equivalent by construction.
- Evidence: S15/12

### test/x36-993-shared-scrgb-luma

- Source: [d2eb7ee](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/d2eb7eea36820d89cf804fb53edd203b771da54c) (d2eb7eea36820d89cf804fb53edd203b771da54c)
- Implementation: Carry signed scRGB physical luminance through sharpening scale, boost and saturation.
- Assessment: Inconclusive: measured gain smaller than baseline drift. FG requires PQ in benchmark; retry with FG off.
- Evidence: S15/14

### test/x36-993-vertical-direct

- Source: [ce7ff53](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/ce7ff53137b717b3b06837b9dff6c8c3ba1841e6) (ce7ff53137b717b3b06837b9dff6c8c3ba1841e6)
- Implementation: Direct vertical filter instead of current shared implementation.
- Assessment: Reject: slower vertical pass.
- Evidence: S14/6

---

## Post-main (`3bc0cb7`) pass-consolidation & dark-skip experiments — 2026-12-06

### Decision

Keep production `main` ([3bc0cb7](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/3bc0cb708fb2b405fec01e097e9a343357056bb4), v9.9.3 + `NeuralSharpenMotionBoost = 0.0` default + automatic `__FILE_NAME_HASH__` texture isolation) unchanged. Both 5-pass and 4-pass APL pass consolidation produced clean, repeatable, zero-drift wins (+3.35% to +5.85%), confirming why the earlier `29023e0` 5-pass test regressed, but the owner declined promotion due to complexity-to-gain tradeoff. Pre-baked 3D LUTs were also ruled out based on `S15/1–5` bounds: fused generation already cut per-frame build cost to ~0–1 µs, so even 0 µs pre-baking caps out at ~6% (`33³`, interpolation risk) or ~2.7% (`65³`, L1/L2 cache thrashing), and live APL gain varies continuously per frame.

### Measurements (`S16`, anonymized)

7 additional job records in [measurements-11.json](measurements-11.json): 2 initial preset-not-ready errors (`S16/1–2`) and 5 valid `precompiled_pair_v1` ABABA runs (`S16/3–7`, 5 windows × 4 s, 2 s warmup, scene reset per window). All timed runs report baseline SHA-256 `fe912f986bf8e448da0d4650a5b183b7f3fb9e8030c18e963975c27d9e5acbf3` (`main` @ `3bc0cb7`), RTX 4080, PQ 3440×1440, DLSS Quality (2293×960) + FG2, static daylight, Boost + HL Detail + Sat 120%, `ShowOSD = false`. No rendered-image visual diff was captured.

| Job | Candidate | Sharpen | A median ms | B median ms | Median saving | A mean ms | B mean ms | Mean saving | Drift | Valid samples |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S16/3 | `test/x36-main-5pass-texlut` (`9b5a3e1`) | ON | 0.244736 | 0.236544 | +8.19 µs (+3.35%) | 0.244885 | 0.236730 | +8.16 µs (+3.33%) | 0.000 ms | 3,552 |
| S16/4 | `test/x36-main-5pass-texlut` (`9b5a3e1`) | OFF | 0.191488 | 0.183296 | +8.19 µs (+4.28%) | 0.191877 | 0.183641 | +8.24 µs (+4.29%) | 0.000 ms | 3,582 |
| S16/5 | `test/x36-main-hl-dark-skip` (`82362cb`) | ON | 0.244736 | 0.245760 | −1.02 µs (−0.42%) | 0.245089 | 0.245489 | −0.40 µs (−0.16%) | 0.000 ms | 3,548 |
| S16/6 | `test/x36-main-4pass-lastgroup` (`1d92cdb`) | ON | 0.244736 | 0.233984 | +10.75 µs (+4.39%) | 0.245050 | 0.233979 | +11.07 µs (+4.52%) | 0.000 ms | 3,547 |
| S16/7 | `test/x36-main-4pass-lastgroup` (`1d92cdb`) | OFF | 0.192512 | 0.181248 | +11.26 µs (+5.85%) | 0.192232 | 0.181047 | +11.18 µs (+5.82%) | 0.000 ms | 2,306 |

### Key findings (`S16`)

- **5-pass diagnosis confirmed (`S16/3–4`):** Keeping hardware-filtered `TexAPLFastPQNits` (populated once on frame 0 in `HL_Bilateral_V` extra group) eliminated the constant-buffer serialization that caused `29023e0` to regress (`HistogramBuild` stayed at `0.0156 ms` vs `0.0319 ms`). Removing `APL_FrameSetup_And_RowHistogramClear` (−7.08 µs) plus one pass of `outside_pass_ms` (`0.04093 → 0.03814 ms`, −2.79 µs) yielded a rock-solid **+8.19 µs** (+3.35% ON / +4.28% OFF). Audit noted three fixable prototype edge cases (frame-0 max-boost flash before `TexAPLFastPQNits` init, `EnableEOTFBoost` OFF→ON phase-0 double-accumulate, stale `ShowOSD` peak-nits until rolling phases cycle), plus 8/8 UAV saturation in Pass 2 and ~3.4 KB extra `groupshared` in `HL_Bilateral_V`.
- **4-pass last-group solve (`S16/6–7`):** Fusing the 256-thread solver into the last completing workgroup of `APL_FullFrame_RowHistogramBuild` (7 UAVs, moving static `TexPQFrameNits` init to frame 0 in `HL_Bilateral_V`) cut `outside_pass_ms` another 2.89 µs (`0.03814 → 0.03525 ms`) with fused Pass 1 at `0.02980 ms` (slightly faster than 5-pass's `0.01562 + 0.01440 = 0.03002 ms`), reaching **+10.75–11.26 µs** (+4.4–4.5% ON, +5.8% OFF). Not promoted because ReShade FX lacks `globallycoherent` (cross-group UAV reads without atomic loads carry cross-API/vendor risk) and total gain stays below the complexity threshold.
- **PQ dark-pixel skip in `HL_ExtractPQAt` (`S16/5`):** Returning `Max3(color)` for pixels >5σ below `HL_SourceKneePQ_H` regressed `HL_Extract_And_Bilateral_H` mean `0.02584 → 0.02624 ms` (−0.42% total median), confirming the horizontal pass is memory/sync-bound.

### Branch-by-branch record (3 additional verified tips)

#### test/x36-main-5pass-texlut

- Source: [9b5a3e1](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/9b5a3e13abaca79f53654ad8aa79578b6ccd1131) (9b5a3e13abaca79f53654ad8aa79578b6ccd1131)
- Implementation: 5-pass pipeline eliminating `APL_FrameSetup_And_RowHistogramClear` while retaining hardware-filtered `TexAPLFastPQNits` (initialized once on frame 0 in `HL_Bilateral_V` extra workgroup); consolidates APL state into `TexAPLState`, clears next-phase 256 bins at the end of Pass 2, hosts motion in `HL_Bilateral_V`.
- Assessment: Not promoted: repeatable +3.35% ON / +4.28% OFF (+8.2 µs), but ~500-line complexity, 8/8 UAV saturation, and edge-case hardening are not worth the gain over `main`.
- Evidence: S16/3, S16/4

#### test/x36-main-4pass-lastgroup

- Source: [1d92cdb](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/1d92cdb2e029d98b4390eb0458533b1b874ced85) (1d92cdb2e029d98b4390eb0458533b1b874ced85)
- Implementation: 4-pass pipeline fusing 256-thread APL reduce/solve/smooth/next-phase clear into the final completing workgroup of `APL_FullFrame_RowHistogramBuild` via `memoryBarrier()` and atomic counter in `TexAPLMeasurementClock[5]`; initializes static `TexPQFrameNits` once on frame 0 in `HL_Bilateral_V` (7 UAVs in Pass 1).
- Assessment: Not promoted: fastest exact variant tested (+4.39% median / +4.52% mean ON, +5.85% OFF; +11.1 µs), but non-atomic cross-group UAV visibility lacks `globallycoherent` in ReShade FX and complexity outweighs gain.
- Evidence: S16/6, S16/7

#### test/x36-main-hl-dark-skip

- Source: [82362cb](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/82362cbfdf625e41d1762655d0822921922bafc9) (82362cbfdf625e41d1762655d0822921922bafc9)
- Implementation: Early-return `Max3(color)` in PQ `HL_ExtractPQAt` when `Max3(color) < HL_SourceKneePQ_H - 5 * sigmaR` to skip LUT decode and `NitsToPQ`.
- Assessment: Reject: slight regression (−0.42% median); confirms `HL_Extract_And_Bilateral_H` is memory/sync-bound.
- Evidence: S16/5


