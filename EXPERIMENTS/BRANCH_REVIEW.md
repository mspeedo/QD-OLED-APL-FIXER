# Branch-by-branch experiment review

All 44 existing test refs, pinned to the original tip. Decisions below distinguish controlled comparisons, exploratory standalone timing, and inferred conclusions. Full source and history remain reachable from the archive anchor; use `git show <sha>` or `git diff <base> <sha>` to inspect the actual change. Standalone neighboring controls are contextual comparisons, not equivalent to resident synchronized A/B/A; scene, settings and timing protocol changed over the campaign. Do not rank all standalone absolute numbers globally. Report IDs refer to the sanitized measurement JSON records, not live session identifiers.

### test/perceptual-anti-halo

- Source: [5f3cd55fcb1c6a0ff0429e622a264d8afa7362ad](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/5f3cd55fcb1c6a0ff0429e622a264d8afa7362ad)
- Tip change: Fix out-of-bounds shared histogram row reads in v9.9.3
- Assessment: ACTIVE: corrected v9.9.3; retains 9.9.2 perceptual halo protection and sharpening residual guide; integrated best 256-thread candidate. No matched GPU result for this combined tip. Keep branch until promotion.
- Evidence: No direct timing match for this branch tip.

### test/shader-benchmark-nsight

- Source: [4e2d55abf48f06190b91ede914bd04a2e075f504](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/4e2d55abf48f06190b91ede914bd04a2e075f504)
- Tip change: Add HDR reference tests, screenshot replay, artifact stress and inspection zoom
- Assessment: TOOLING: native HDR reference/SSAA/TAA, JXR replay, stress patterns and zoom. This tip is an ancestor of tools/shader-benchmark at 5a704e25; not an X36 timing candidate.
- Evidence: No direct timing match for this branch tip.

### test/x36-live-5pass-no-setup

- Source: [e4d675ba07280d97502d8825727a421a5554e69f](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/e4d675ba07280d97502d8825727a421a5554e69f)
- Tip change: Experiment: 5-pass pipeline eliminating APL setup pass and running neural motion in parallel with HL_Bilateral_V
- Assessment: FAILED/REPLACED: original five-pass experiment used RG32F typed UAV stores (earlier compile diagnostic X3004). No timing at this exact tip. See scalar-LUT compatibility branch. Mailbox S08/11 reports candidate schema unavailable; exact failed candidate SHA absent from result.
- Evidence: No direct timing match for this branch tip.

### test/x36-live-5pass-no-setup-scalar-lut

- Source: [29023e0049e8b8b255c191833ae094a93c9ec872](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/29023e0049e8b8b255c191833ae094a93c9ec872)
- Tip change: Keep histogram group barriers outside texture-dependent measurement predicate
- Assessment: REJECT vs accepted six-pass: .245760 vs .237568 ms. Fixed conditional group barriers after earlier X3663 failure; scalar LUT avoids RG32F UAV incompatibility. Histogram build became more expensive (.031936 vs .014336 ms). Earlier compiler error details are from prior experiment notes, not encoded in sanitized result. No equivalence proof.
- Evidence: S08/14 A/B/A 0.265216 → 0.245760 ms (7.34% saving; drift 0.000000 ms; sharpen ON)

### test/x36-live-apl-exact-offset-division

- Source: [8d6b1f6adc4235b3a551f228429c724bdcf2315c](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/8d6b1f6adc4235b3a551f228429c724bdcf2315c)
- Tip change: Experiment: exact histogram offset via float quotient and integer correction
- Assessment: NO CLEAR GAIN: integer quotient corrected from FP32 estimate; S02/18 .247808 vs adjacent original controls .246784/.246784. Do not retry unchanged.
- Evidence: S02/18 standalone 0.247808 ms (n=1632)

### test/x36-live-apl-fuse-512-motion

- Source: [7d8cb4c6f59b9d37653365a5c2031cf3508d329e](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/7d8cb4c6f59b9d37653365a5c2031cf3508d329e)
- Tip change: Experiment: scale fused APL+Motion solver pass to 512 threads with 8-way bin striping
- Assessment: TIE: .237568 ms, same as 256-thread winner. Prefer simpler 256 threads; 512 variant is not integrated.
- Evidence: S08/10 A/B/A 0.265216 → 0.237568 ms (10.42% saving; drift 0.000000 ms; sharpen ON)

### test/x36-live-apl-fuse-reduce-solve

- Source: [4986d46764ab7578d90e2a459145b33c8c7ebb4c](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/4986d46764ab7578d90e2a459145b33c8c7ebb4c)
- Tip change: Experiment: fuse APL row histogram reduction into solver pass
- Assessment: NO MEASURABLE GAIN alone: batch decision confirmed; useful as foundation for combined fusion.
- Evidence: S07/5 batch no_measurable_gain; 0.243712 ms (n=1688); total gain initial 0.21%, repeat —

### test/x36-live-apl-fuse-reduce-solve-motion

- Source: [27d74ea742d5743856a4fac4f4ec71ed89622491](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/27d74ea742d5743856a4fac4f4ec71ed89622491)
- Tip change: Experiment: run Neural_Sharpen_Motion in parallel group 1 of fused APL solver pass
- Assessment: PROMOTED CONCEPT: repeatable gains relative to hoist baseline; group 1 runs independent motion work alongside group 0 solver. Superseded by four-row batching winner.
- Evidence: S07/5 batch repeatable_gain; 0.235520 ms (n=1696), 0.237568 ms (n=1680); total gain initial 3.56%, repeat 2.93%

### test/x36-live-apl-fuse-unrolled-motion

- Source: [849b33c87070c7a65e027047b84203c51160e461](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/849b33c87070c7a65e027047b84203c51160e461)
- Tip change: Experiment: batch 4x unconditional row loads in fused APL+Motion pass and skip PQ LUT setup outside PQ mode
- Assessment: ACCEPTED historical winner: repeatably .237568 ms sharpen ON; .189440 OFF. Integrated into 9.9.3, which corrects non-short-circuit shared-memory row indexing. Do not restore the old unfixed candidate as production.
- Evidence: S07/6 batch repeatable_gain; 0.225280 ms (n=1633), 0.224256 ms (n=1712); total gain initial 5.17%, repeat 5.60%; S08/2 A/B/A 0.264704 → 0.237568 ms (10.25% saving; drift 0.001024 ms; sharpen ON); S12/4 A/B/A 0.263680 → 0.237568 ms (9.90% saving; drift 0.001024 ms; sharpen ON); S12/6 A/B/A 0.264192 → 0.237568 ms (10.08% saving; drift 0.000000 ms; sharpen ON); S13/1 A/B/A 0.210432 → 0.189440 ms (9.98% saving; drift 0.001024 ms; sharpen OFF)

### test/x36-live-apl-histogram-4banks

- Source: [ad7db35d74f62339b96431fac3bb3c5ca19ab636](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/ad7db35d74f62339b96431fac3bb3c5ca19ab636)
- Tip change: Experiment: four-bank replicated packed APL tile histogram
- Assessment: NO CLEAR GAIN: replicated packed histogram atomics; .248832 vs .248832/.247808 controls. Extra shared storage/reduction did not pay off.
- Evidence: S02/14 standalone 0.248832 ms (n=1624)

### test/x36-live-apl-solve-parallel-motion

- Source: [37028b9cbec7856a6dc3c0a51907e2e83f77b4e2](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/37028b9cbec7856a6dc3c0a51907e2e83f77b4e2)
- Tip change: Experiment: run Neural_Sharpen_Motion in parallel group 1 of APL solver pass (keep parallel APL reduce)
- Assessment: PROMISING alternative: keep separate reduction and fuse motion with solver; repeatable 3.23% improvement in batch. Fully fused batched winner preferred.
- Evidence: S07/6 batch repeatable_gain; 0.230400 ms (n=1712), 0.230400 ms (n=1712); total gain initial 3.23%, repeat 3.23%

### test/x36-live-direct-boost-scale

- Source: [a9c12c1ecc6dc3791f18e16fd3ad3ce29371c0cb](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/a9c12c1ecc6dc3791f18e16fd3ad3ce29371c0cb)
- Tip change: Experiment: return direct gain for uncompressed pixels, preserve roll-off scale math
- Assessment: INCONCLUSIVE: .245760 vs .244736/.250880 controls (large drift). Not integrated; direct scale math not proven better.
- Evidence: S02/8 standalone 0.245760 ms (n=1624)

### test/x36-live-h-128x4

- Source: [9e99e2fd9982dba5ddcc8b5b141d910d48cfc369](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/9e99e2fd9982dba5ddcc8b5b141d910d48cfc369)
- Tip change: Experiment: horizontal bilateral 128 threads by four rows
- Assessment: SMALL/INCONCLUSIVE alone: .244736 vs .245760/.246784 controls. Combined with corrected synchronization in h-sync-128x4.
- Evidence: S02/24 standalone 0.244736 ms (n=1631)

### test/x36-live-h-bilateral-batched

- Source: [6f9580c3284f7a7a05530531bfad6fbc6613c497](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/6f9580c3284f7a7a05530531bfad6fbc6613c497)
- Tip change: Experiment: batch eight horizontal bilateral rows behind one group barrier
- Assessment: NO GAIN: eight shared rows behind one barrier; .243712 vs .242688/.241664 controls. More shared storage/traffic did not pay off.
- Evidence: S06/12 standalone 0.243712 ms (n=1088)

### test/x36-live-h-bilateral-doublebuf-halo

- Source: [7b5fc463c152b1d4b0ddc142429b3d01e3227f04](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/7b5fc463c152b1d4b0ddc142429b3d01e3227f04)
- Tip change: Experiment: double-buffer horizontal bilateral tile row and split halo loads across warps
- Assessment: NO MEASURABLE GAIN: double-buffer row and split left/right halo across warps; batch decision. Do not repeat unchanged.
- Evidence: S07/5 batch no_measurable_gain; 0.243712 ms (n=1720); total gain initial -0.00%, repeat —

### test/x36-live-h-bilateral-sync

- Source: [195098ceeec6c49461ecb3ec8fa105f8dc6c2013](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/195098ceeec6c49461ecb3ec8fa105f8dc6c2013)
- Tip change: Experiment: remove horizontal bilateral row atomic and redundant synchronization
- Assessment: PROMISING / INTEGRATED CONCEPT: eliminate row atomic and intermediate barriers, add end-of-row barrier before overwrite. Standalone improvement variable; combined 128x4 variant integrated.
- Evidence: S02/6 standalone 0.242688 ms (n=1624); S02/10 standalone 0.246784 ms (n=1608); S06/10 standalone 0.240640 ms (n=966)

### test/x36-live-h-sync-64x4

- Source: [6a620fece8d0881abf8eb2c748b4d771204c7c83](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/6a620fece8d0881abf8eb2c748b4d771204c7c83)
- Tip change: Experiment: horizontal synchronization with 64 threads and four rows
- Assessment: SUPERSEDED geometry: .243712; adjacent original controls .247808/.250880; later 128x4 geometry selected. Not a controlled direct comparison against latest winner.
- Evidence: S02/30 standalone 0.243712 ms (n=1641)

### test/x36-live-h-sync-128x1

- Source: [2f917bd61f9c200621fcf07a97a367cf884c78dc](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/2f917bd61f9c200621fcf07a97a367cf884c78dc)
- Tip change: Experiment: combined horizontal bilateral 128 threads x 1 rows
- Assessment: SLOWER geometry: .244736 vs adjacent 128x4 controls .240640/.240640. One row loses reuse.
- Evidence: S02/40 standalone 0.244736 ms (n=1672)

### test/x36-live-h-sync-128x2

- Source: [4d5270df84894e39779d6f77627481d9a3519332](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/4d5270df84894e39779d6f77627481d9a3519332)
- Tip change: Experiment: combined horizontal bilateral 128 threads x 2 rows
- Assessment: SLOWER geometry: .243712 vs .241664/.241664 128x4 controls.
- Evidence: S02/36 standalone 0.243712 ms (n=1665)

### test/x36-live-h-sync-128x4

- Source: [500c3ac2059e552b0f1fc6bfc4b2ab0e9d68911c](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/500c3ac2059e552b0f1fc6bfc4b2ab0e9d68911c)
- Tip change: Experiment: combine horizontal synchronization reduction with 128x4 geometry
- Assessment: ACCEPTED geometry and synchronization basis: repeated standalone runs .240640–.243712. Integrated via hoist/fused winner. Not directly comparable across different scene/pacing conditions.
- Evidence: S02/28 standalone 0.243712 ms (n=1664); S02/32 standalone 0.242688 ms (n=1654); S02/35 standalone 0.241664 ms (n=1632); S02/37 standalone 0.241664 ms (n=1664); S02/39 standalone 0.240640 ms (n=1664); S02/41 standalone 0.240640 ms (n=1668); S02/43 standalone 0.242688 ms (n=1680); S02/45 standalone 0.242688 ms (n=1700); S02/47 standalone 0.242688 ms (n=1730); S02/49 standalone 0.241664 ms (n=1668)

### test/x36-live-h-sync-256x2

- Source: [109ab2fc5dbc43ee845e21a86d07ead11bd65952](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/109ab2fc5dbc43ee845e21a86d07ead11bd65952)
- Tip change: Experiment: combined horizontal bilateral 256 threads x 2 rows
- Assessment: TIE/INCONCLUSIVE: .240640 vs 128x4 .241664/.240640; no robust improvement over selected 128x4.
- Evidence: S02/38 standalone 0.240640 ms (n=1684)

### test/x36-live-highlight-parity-row

- Source: [02b1162aa2e5d5c8a25220fc25e2606a629329f4](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/02b1162aa2e5d5c8a25220fc25e2606a629329f4)
- Tip change: Experiment: parity-aware highlight reconstruction with two taps on even scanlines
- Assessment: NOT RETAINED: parity-aware two taps on even scanlines; early batch inconclusive (67 valid samples), later .244736 vs .240640/.241664 controls. Border/weight equivalence must be demonstrated before retry.
- Evidence: S07/3 batch inconclusive; 0.239616 ms (n=67); total gain initial —, repeat —; S10/14 standalone 0.244736 ms (n=1629)

### test/x36-live-hl-horizontal-batch4

- Source: [febd1b42ef4276d833a9725cc333bbebf79b4f6a](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/febd1b42ef4276d833a9725cc333bbebf79b4f6a)
- Tip change: Experiment: batch four horizontal bilateral rows with one group barrier
- Assessment: REJECT: .241664 vs accepted .237568; horizontal .029696 vs .025600. Four rows resident simultaneously and one barrier did not improve performance.
- Evidence: S08/4 A/B/A 0.264704 → 0.241664 ms (8.70% saving; drift 0.001024 ms; sharpen ON)

### test/x36-live-hl-vertical-single-barrier

- Source: [b3831ca2c1af55773659dc0e20ede38911bedbcd](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/b3831ca2c1af55773659dc0e20ede38911bedbcd)
- Tip change: Experiment: remove vertical bilateral tile atomic and load halos before single barrier
- Assessment: TIE: .237568 total, V .010240 vs .011264. Not integrated; possible future experiment if image correctness and repeatability verified.
- Evidence: S08/5 A/B/A 0.264704 → 0.237568 ms (10.25% saving; drift 0.001024 ms; sharpen ON)

### test/x36-live-log-pq-output-lut

- Source: [07f1fc0acd4e86548a03459bf66203184b850317](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/07f1fc0acd4e86548a03459bf66203184b850317)
- Tip change: Experiment: log-domain PQ output encode LUT in independent fused solve workgroup
- Assessment: REJECT: .252928 vs accepted .237568; main .139264 vs .123904. Additional log-domain encode LUT did not pay off; numerical equivalence not assumed.
- Evidence: S08/7 A/B/A 0.264704 → 0.252928 ms (4.45% saving; drift 0.001024 ms; sharpen ON)

### test/x36-live-main-flat-metadata

- Source: [01682379a8119a222b5405ad3f03e9187120259c](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/01682379a8119a222b5405ad3f03e9187120259c)
- Tip change: Experiment: mark frame-uniform main-pass metadata as noninterpolated
- Assessment: NO CLEAR GAIN: .247808 vs .247808/.246784; later low-sample batch inconclusive. nointerpolation metadata alone not retained.
- Evidence: S02/16 standalone 0.247808 ms (n=1628); S07/3 batch inconclusive; 0.247808 ms (n=62); total gain initial —, repeat —

### test/x36-live-main-format-specialization

- Source: [5fe6f6aeef10bcdc7a27c4c077a6a7bbbb88d2c0](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/5fe6f6aeef10bcdc7a27c4c077a6a7bbbb88d2c0)
- Tip change: Experiment: specialize Main Boost and sharpening by uniform HDR input format
- Assessment: NOT RETAINED: .243712 vs adjacent selected horizontal controls .240640/.242688. Test PQ and scRGB separately if revisiting.
- Evidence: S02/42 standalone 0.243712 ms (n=1651)

### test/x36-live-main-highlight-hoist

- Source: [7c805f1a3b7cdda588cb2ad38da26166b1bd6345](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/7c805f1a3b7cdda588cb2ad38da26166b1bd6345)
- Tip change: Experiment: hoist highlight reconstruction constants and activation into vertex metadata
- Assessment: NOT RETAINED: early batch inconclusive; later .245760 vs hoist controls .241664/.242688. Hoisting further highlight constants/activation did not show a gain.
- Evidence: S07/3 batch inconclusive; 0.245760 ms (n=67); total gain initial —, repeat —; S10/16 standalone 0.245760 ms (n=1601)

### test/x36-live-main-hoist-rolloff

- Source: [16241e6bd03b066e4298badffa41933980f77d13](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/16241e6bd03b066e4298badffa41933980f77d13)
- Tip change: Experiment: hoist BT.2390 shoulder constants into main vertex shader
- Assessment: ACCEPTED: repeatable 2.48–2.69% batch gains; later controlled .265216→.250880 ms (5.41%). Tip also incorporates chosen horizontal optimization; do not attribute full gain to roll-off alone. Integrated.
- Evidence: S02/44 standalone 0.241664 ms (n=1661); S02/48 standalone 0.239616 ms (n=1676); S04/4 standalone 0.244736 ms (n=345); S07/2 batch repeatable_gain; 0.240640 ms (n=1712), 0.241664 ms (n=1712); total gain initial 2.69%, repeat 2.48%; S08/1 A/B/A 0.265216 → 0.250880 ms (5.41% saving; drift 0.000000 ms; sharpen ON); S09/6 standalone 0.243712 ms (n=348); S10/1 standalone 0.239616 ms (n=1664); S10/3 standalone 0.240640 ms (n=1660); S10/5 standalone 0.240640 ms (n=1661); S10/7 standalone 0.239616 ms (n=1660); S10/9 standalone 0.241664 ms (n=1652); S10/11 standalone 0.242688 ms (n=1652); S10/13 standalone 0.240640 ms (n=1648); S10/15 standalone 0.241664 ms (n=1680); S10/17 standalone 0.242688 ms (n=1656); S11/2 A/B/A 0.265216 → 0.250880 ms (5.41% saving; drift 0.000000 ms; sharpen ON); S11/3 A/B/A 0.264192 → 0.249856 ms (5.43% saving; drift 0.000000 ms; sharpen ON); S12/3 A/B/A 0.263680 → 0.249856 ms (5.24% saving; drift 0.001024 ms; sharpen ON); S12/5 A/B/A 0.264192 → 0.249856 ms (5.43% saving; drift 0.000000 ms; sharpen ON)

### test/x36-live-main-neural-l1-stream

- Source: [057150e82f7e758b14376630bbc3ef0dea34af23](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/057150e82f7e758b14376630bbc3ef0dea34af23)
- Tip change: Experiment: stream L1 neural features and use max PReLU while keeping anti-halo after neural layers
- Assessment: REGRESSION: stream L1 features and max-based PReLU, retain post-network anti-halo. Batch -1.29% total gain (slower). No gain from simply shortening feature lifetimes.
- Evidence: S07/6 batch regression; 0.240640 ms (n=1675); total gain initial -1.29%, repeat —

### test/x36-live-main-scrgb-sat-direct

- Source: [545cdafe93e6f0b1e5534cedf2de7ccb5cc4a9e3](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/545cdafe93e6f0b1e5534cedf2de7ccb5cc4a9e3)
- Tip change: Experiment: eliminate dead PQ saturation inlining in scRGB path and reuse invNeutral
- Assessment: REGRESSION in tested workload: remove dead PQ inlining in scRGB path/reuse reciprocal. Batch -1.08%. scRGB-specific gain not established by PQ workload.
- Evidence: S07/6 batch regression; 0.240640 ms (n=1692); total gain initial -1.08%, repeat —

### test/x36-live-main-vecpq-only

- Source: [95477908f20c349fed6e066fc11896259fc88f02](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/95477908f20c349fed6e066fc11896259fc88f02)
- Tip change: Experiment: vectorize scRGB neural PQ conversion on top of direct scRGB saturation without moving anti-halo
- Assessment: REGRESSION: vectorize scRGB neural PQ conversion on direct scRGB saturation base, batch -0.86%. Not retained.
- Evidence: S07/6 batch regression; 0.239616 ms (n=1732); total gain initial -0.86%, repeat —

### test/x36-live-neural-lifetime-reduce

- Source: [dd68f9c202d4335a1445b7239dad6704bdbcc652](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/dd68f9c202d4335a1445b7239dad6704bdbcc652)
- Tip change: Experiment: shorten neural sharpening register lifetimes by moving anti-halo mask before layers and streaming L1 features
- Assessment: REGRESSION: move anti-halo early and stream L1 features; batch -0.84%. Do not assume lower registers improve GPU time.
- Evidence: S07/5 batch regression; 0.245760 ms (n=1700); total gain initial -0.84%, repeat —

### test/x36-live-neural-lifetime-vecpq

- Source: [f230cddd66439423222c2d8b0f301113c13fe6d8](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/f230cddd66439423222c2d8b0f301113c13fe6d8)
- Tip change: Experiment: vectorize scRGB neural PQ conversion and remove dead PQ saturation inlining
- Assessment: REGRESSION: lifetime optimization plus vectorized scRGB PQ conversion/direct saturation; batch -1.26%.
- Evidence: S07/5 batch regression; 0.246784 ms (n=1692); total gain initial -1.26%, repeat —

### test/x36-live-neural-luma-gather

- Source: [f87c30e1b43a190974665b0a68347881614f6ea1](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/f87c30e1b43a190974665b0a68347881614f6ea1)
- Tip change: Experiment: precompute FP32 neural luminance, gather 3x3 neighborhood in fused main pass
- Assessment: REJECT: .268288 vs hoist controls .239616/.241664; full-resolution FP32 luminance prepass/gather added overhead.
- Evidence: S10/8 standalone 0.268288 ms (n=1605)

### test/x36-live-neural-prune-zero

- Source: [800b8be06e4a475564a349d70122317249168e24](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/800b8be06e4a475564a349d70122317249168e24)
- Tip change: Experiment: explicitly prune zero-output-weight neural hidden unit
- Assessment: NO CLEAR GAIN: explicit prune of zero-output hidden neuron; .246784 vs .246784/.245760. Compiler may already remove dead work.
- Evidence: S02/26 standalone 0.246784 ms (n=1724)

### test/x36-live-neural-static-offsets

- Source: [df5d06ae750334650f5fa8ee3c1e652f9f44c215](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/df5d06ae750334650f5fa8ee3c1e652f9f44c215)
- Tip change: Experiment: use hardware constant texel offsets for neural sharpening neighborhood reads
- Assessment: NOT RETAINED: .259072 vs .245760/.247808 controls; later batch inconclusive (65 valid samples). Hardware constant-offset sampling did not show benefit.
- Evidence: S02/4 standalone 0.259072 ms (n=1616); S07/3 batch inconclusive; 0.254976 ms (n=65); total gain initial —, repeat —

### test/x36-live-neural-tiled-coalesced

- Source: [e43240cf0dc6d303f888796c72216002e48aad07](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/e43240cf0dc6d303f888796c72216002e48aad07)
- Tip change: Experiment: coalesced 32x8 center and halo loads for tiled neural sharpening
- Assessment: REJECT: .277504 vs .240640/.240640 hoist controls. 32x8 coalesced halo/center loads did not overcome prepass overhead.
- Evidence: S10/4 standalone 0.277504 ms (n=1609)

### test/x36-live-neural-tiled-fused-main

- Source: [2dd9bf7f42d7dc7e05898be6c9be24dbd5c808f6](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/2dd9bf7f42d7dc7e05898be6c9be24dbd5c808f6)
- Tip change: Experiment: fuse tiled neural inference with boost and saturation, retain pixel LUT and overlays
- Assessment: REJECT: .444416 vs .240640/.239616; fused tiled sharpen+boost+saturation compute with full-color FP32 intermediate substantially slower.
- Evidence: S10/6 standalone 0.444416 ms (n=1481)

### test/x36-live-neural-tiled-r32

- Source: [55399ff90b7f9b33da1d47e90ff87d8cad15e543](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/55399ff90b7f9b33da1d47e90ff87d8cad15e543)
- Tip change: Experiment: 16x16 tiled neural inference with FP32 scalar intermediate
- Assessment: REJECT: .272384 vs .239616/.240640; 16x16 tiled inference with scalar FP32 output did not pay off.
- Evidence: S10/2 standalone 0.272384 ms (n=1613)

### test/x36-live-neural-zero-mask

- Source: [ac2e7ed768d1419534be452d63967b1fb4ae6cad](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/ac2e7ed768d1419534be452d63967b1fb4ae6cad)
- Tip change: Experiment: bypass neural inference where existing sharpening masks are exactly zero
- Assessment: REJECT: .252928 vs .246784/.245760; exact-zero mask early bypass added overhead in tested scene.
- Evidence: S02/2 standalone 0.252928 ms (n=1616)

### test/x36-live-saturation-homogeneous

- Source: [6af87479aebbf4e7156cbd52b4df9b336003caa5](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/6af87479aebbf4e7156cbd52b4df9b336003caa5)
- Tip change: Experiment: reuse unboosted scRGB luminance and apply homogeneous saturation ray
- Assessment: NOT RETAINED: early batch inconclusive (44 valid samples); later .244736 vs .242688/.240640 hoist controls. PQ workload cannot establish scRGB-specific performance benefit.
- Evidence: S07/3 batch inconclusive; 0.242176 ms (n=44); total gain initial —, repeat —; S10/12 standalone 0.244736 ms (n=1638)

### test/x36-live-saturation-ray-unnormalized

- Source: [ce0ab41328c057a95c49ee1c7587db89dcd15c74](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/ce0ab41328c057a95c49ee1c7587db89dcd15c74)
- Tip change: Experiment: eliminate neutral normalization divisions from saturation ray math
- Assessment: NO IMPROVEMENT vs accepted: .238592 vs .237568; main .124928 vs .123904. Do not reapply unchanged.
- Evidence: S08/8 A/B/A 0.264704 → 0.238592 ms (9.86% saving; drift 0.001024 ms; sharpen ON)

### test/x36-live-v-bilateral-single-barrier

- Source: [cf351b591f917ce4927e3b59192df3e46e603a43](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/cf351b591f917ce4927e3b59192df3e46e603a43)
- Tip change: Experiment: one barrier for vertical highlight bilateral tile and halo
- Assessment: NO CLEAR GAIN: .246784 vs original .246784/.248832 controls. Later improved variant tested on fused baseline (hl-vertical-single-barrier); tied total.
- Evidence: S02/20 standalone 0.246784 ms (n=1644)


## Post-9.9.3 update

The additional 23 test branches, 29 job records, implementation notes, performance findings and decisions are documented in [POST_993.md](POST_993.md). The original branch-by-branch review above is preserved as the historical snapshot.
