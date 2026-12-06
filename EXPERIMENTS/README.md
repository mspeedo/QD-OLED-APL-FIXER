# X36 experiment archive

**Snapshot: 2026-12-06, updated with post-main (`3bc0cb7`) pass-consolidation and dark-skip experiments.** Permanent record of 70 experimental branch tips (44 original + 23 post-9.9.3 + 3 post-main), source-change review and measured outcomes. The archive is based on the 9.9 main tree and is NOT a production shader branch.

## Start here

- [Branch-by-branch experiment review](BRANCH_REVIEW.md) — original 44 experiments, implementation summaries, measured results, decisions and pitfalls.
- [Post-9.9.3 and post-main experiments and decisions](POST_993.md) — 23 post-9.9.3 + 3 post-main branches, 36 job records (`S14–S16`), architectural findings and current constraints.
- [Nsight hardware profiling](PROFILER.md) — verified CSV findings for 9.9.2 and 9.9.3 (Main_Boost with sharpening enabled), hashes and reproduction workflow.
- [Exact branch inventory](branch-inventory.json) — original names and full commit SHAs (70 tips).
- [Measurement index](measurement-index.json) — all 180 archived bridge job results, with source blob hashes for provenance; sessions anonymized.
- Detailed timing data: [batch 1](measurements-1.json), [batch 2](measurements-2.json), [batch 3](measurements-3.json), [batch 4](measurements-4.json), [batch 5](measurements-5.json), [batch 6](measurements-6.json), [batch 7](measurements-7.json), [batch 8](measurements-8.json), [batch 9 / S14](measurements-9.json), [batch 10 / S15](measurements-10.json), [batch 11 / S16](measurements-11.json).
- Source tip review metadata: [1](tip-review-01.json), [2](tip-review-02.json), [3](tip-review-03.json), [4](tip-review-04.json), [5](tip-review-05.json).

## Most important result

The accepted historical winner is 256-thread fused APL/response/motion, batched row loads, hoisted roll-off and optimized horizontal filter: [849b33c](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/849b33c87070c7a65e027047b84203c51160e461).

| Controlled measurement | A baseline ms | B candidate ms | Saving |
|---|---:|---:|---:|
| S08/1 hoist + horizontal | .265216 | .250880 | 5.41% |
| S08/2 winner, sharpen ON | .264704 | .237568 | 10.25% |
| S12/4 winner, repeat ON | .263680 | .237568 | 9.90% |
| S12/6 winner, repeat ON | .264192 | .237568 | 10.08% |
| S13/1 winner, sharpen OFF | .210432 | .189440 | 9.98% |

512-thread variant ties at .237568 ms; vertical single-barrier variant also ties total. More aggressive horizontal batching, log PQ encode LUT and constant-buffer five-pass designs lost versus the winner; tiled neural inference, gather luminance prepass, zero mask skip and register-lifetime rewrites did not show a superior solution. Later texture-LUT 5-pass (`9b5a3e1`, +3.35% ON / +4.28% OFF) and last-group 4-pass (`1d92cdb`, +4.39–4.52% ON / +5.85% OFF) proved clean gains over `main` (`3bc0cb7`) in `S16`, but were declined due to added complexity. Consult the branch-specific controls rather than comparing absolute timings from different sessions.

### Current active shader

**Use production `main` ([3bc0cb7](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/3bc0cb708fb2b405fec01e097e9a343357056bb4))**, which ships v9.9.3 (promoted from [5f3cd55](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/5f3cd55fcb1c6a0ff0429e622a264d8afa7362ad)) with `NeuralSharpenMotionBoost = 0.0` default and automatic `__FILE_NAME_HASH__` texture isolation. See [post-9.9.3 and post-main findings](POST_993.md).

## Coverage and provenance

Updated total: **180 root jobs across 16 anonymized sessions** (165 ok, 15 errors; 127 with timing data), including 7 new `S16` jobs (5 timed ABABA runs, 2 initial preset-not-ready errors). Original snapshot coverage is described below for provenance. New candidate source and settings are recorded in [POST_993.md](POST_993.md).

144 root job result records from 13 mailbox sessions: 134 status ok, 10 status error, 99 with capture/window/step timing data. All 144 read successfully. 41 exact experimental branch tips matched measured records; one original 5-pass candidate had no timing, one is a benchmark tool revision, and the current combined shader is not yet measured in these results. 42 unique recorded shader commit SHAs (including main) are all preserved by the snapshot. All original job IDs, sanitized settings, timing medians, p95s, sample counts, available per-pass metrics, comparison decisions and drift figures are stored in JSON when available. Not every job was a measurement. Raw CSV timings, diagnostic logs, session credentials/identifiers, user paths, and raw GPU traces are not copied from the private mailbox. Compiler errors described in prior experiment notes are distinguished from exact job outcomes. No missing measurements fabricated; earlier deleted experiments outside the existing 44 refs are not a complete historical census.

## Next optimization round

Current direction supersedes the older suggestions below: preserve stock ReShade compatibility and original highlight recovery. The new experiments rejected dynamic 3D LUT, fused/quarter-res HL, rational PQ encoding and shared-intermediate approaches; no production candidate. See the [updated research guardrails](POST_993.md#future-research-guardrails). Mixed precision and provably safe early exits are potential next steps; exact-zero neural bypass was previously slower.

1. Rebenchmark corrected 9.9.3 with sharpen on/off and compare HDR output against 9.9.2. New 9.9.3 Main_Boost sharpen-ON Nsight capture is archived: same 37 registers / 5343 reported warp latency, nearly identical stall mix; no elapsed-time conclusion. Still obtain sharpen-OFF and isolated compute pass traces.
2. Main_Boost: independent partial accumulators and math/texture scheduling, reuse exact intermediates; preserve neural model/halo/guide. High NOTSEL in both 9.9.2 and 9.9.3 suggests do not blindly target fewer registers.
3. Histogram build: memory latency and scheduling; retain row validation, maximum-luminance tracking, rolling phases and exact arithmetic.
4. Horizontal/vertical: profile new filter first; revisit vertical tie only with correctness evidence.
5. Investigate outside-pass overhead without assuming fewer passes automatically win. Preserve PQ/scRGB/SDR, LUT/OSD/graph, color preservation, motion state, no races or OOB. Keep scene reset, DLSS Quality + FG2, static camera, fullscreen, 2 s warmup, A/B/A and settings readback, verify restore/closure. Read [bridge instructions](https://github.com/mspeedo/reshade/blob/test/x36-live-bridge/tools/x36-profiler/BRIDGE.md).

## Delete/recover branches safely

The archive update itself is a second multi-parent anchor whose first parent is the previous archive head and whose additional parents are the 23 new verified test tips. The original 44-tip anchor remains an ancestor. No test branches were deleted. Retain the active corrected production ref separately. Do not squash/rebase this archive.

Archive anchor [8f087f3](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/8f087f31f32f949f869c7e8d16009d054bf83240) is an intentional multi-parent commit. Its first parent is main and the other 44 parents are the exact original test branch tips. All 45 parent SHAs were independently verified through GitHub. It preserves Git reachability without merging any experimental source tree into main or combining incompatible code. **Keep this archive ref.** Do not squash/rebase it onto main, since that can discard the history anchors.

The active test/perceptual-anti-halo branch contains v9.9.3; retain it or move it to a development/release branch before deletion. The other test refs can be removed once the inventory is verified against their current tips. No branches are deleted by this archive. Example recovery after deletion:

```sh
git fetch origin archive/x36-experiments
git branch test/x36-live-apl-fuse-unrolled-motion 849b33c87070c7a65e027047b84203c51160e461
# Or create an active branch from the corrected version:
git branch dev/x36 5f3cd55fcb1c6a0ff0429e622a264d8afa7362ad
```

All original refs appear below. Full commit IDs in inventory permit restoration under the original or a new branch name.

| Original branch | Exact tip |
|---|---|
| `test/perceptual-anti-halo` | [5f3cd55](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/5f3cd55fcb1c6a0ff0429e622a264d8afa7362ad) |
| `test/shader-benchmark-nsight` | [4e2d55a](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/4e2d55abf48f06190b91ede914bd04a2e075f504) |
| `test/x36-live-5pass-no-setup` | [e4d675b](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/e4d675ba07280d97502d8825727a421a5554e69f) |
| `test/x36-live-5pass-no-setup-scalar-lut` | [29023e0](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/29023e0049e8b8b255c191833ae094a93c9ec872) |
| `test/x36-live-apl-exact-offset-division` | [8d6b1f6](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/8d6b1f6adc4235b3a551f228429c724bdcf2315c) |
| `test/x36-live-apl-fuse-512-motion` | [7d8cb4c](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/7d8cb4c6f59b9d37653365a5c2031cf3508d329e) |
| `test/x36-live-apl-fuse-reduce-solve` | [4986d46](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/4986d46764ab7578d90e2a459145b33c8c7ebb4c) |
| `test/x36-live-apl-fuse-reduce-solve-motion` | [27d74ea](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/27d74ea742d5743856a4fac4f4ec71ed89622491) |
| `test/x36-live-apl-fuse-unrolled-motion` | [849b33c](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/849b33c87070c7a65e027047b84203c51160e461) |
| `test/x36-live-apl-histogram-4banks` | [ad7db35](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/ad7db35d74f62339b96431fac3bb3c5ca19ab636) |
| `test/x36-live-apl-solve-parallel-motion` | [37028b9](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/37028b9cbec7856a6dc3c0a51907e2e83f77b4e2) |
| `test/x36-live-direct-boost-scale` | [a9c12c1](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/a9c12c1ecc6dc3791f18e16fd3ad3ce29371c0cb) |
| `test/x36-live-h-128x4` | [9e99e2f](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/9e99e2fd9982dba5ddcc8b5b141d910d48cfc369) |
| `test/x36-live-h-bilateral-batched` | [6f9580c](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/6f9580c3284f7a7a05530531bfad6fbc6613c497) |
| `test/x36-live-h-bilateral-doublebuf-halo` | [7b5fc46](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/7b5fc463c152b1d4b0ddc142429b3d01e3227f04) |
| `test/x36-live-h-bilateral-sync` | [195098c](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/195098ceeec6c49461ecb3ec8fa105f8dc6c2013) |
| `test/x36-live-h-sync-64x4` | [6a620fe](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/6a620fece8d0881abf8eb2c748b4d771204c7c83) |
| `test/x36-live-h-sync-128x1` | [2f917bd](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/2f917bd61f9c200621fcf07a97a367cf884c78dc) |
| `test/x36-live-h-sync-128x2` | [4d5270d](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/4d5270df84894e39779d6f77627481d9a3519332) |
| `test/x36-live-h-sync-128x4` | [500c3ac](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/500c3ac2059e552b0f1fc6bfc4b2ab0e9d68911c) |
| `test/x36-live-h-sync-256x2` | [109ab2f](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/109ab2fc5dbc43ee845e21a86d07ead11bd65952) |
| `test/x36-live-highlight-parity-row` | [02b1162](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/02b1162aa2e5d5c8a25220fc25e2606a629329f4) |
| `test/x36-live-hl-horizontal-batch4` | [febd1b4](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/febd1b42ef4276d833a9725cc333bbebf79b4f6a) |
| `test/x36-live-hl-vertical-single-barrier` | [b3831ca](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/b3831ca2c1af55773659dc0e20ede38911bedbcd) |
| `test/x36-live-log-pq-output-lut` | [07f1fc0](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/07f1fc0acd4e86548a03459bf66203184b850317) |
| `test/x36-live-main-flat-metadata` | [0168237](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/01682379a8119a222b5405ad3f03e9187120259c) |
| `test/x36-live-main-format-specialization` | [5fe6f6a](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/5fe6f6aeef10bcdc7a27c4c077a6a7bbbb88d2c0) |
| `test/x36-live-main-highlight-hoist` | [7c805f1](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/7c805f1a3b7cdda588cb2ad38da26166b1bd6345) |
| `test/x36-live-main-hoist-rolloff` | [16241e6](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/16241e6bd03b066e4298badffa41933980f77d13) |
| `test/x36-live-main-neural-l1-stream` | [057150e](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/057150e82f7e758b14376630bbc3ef0dea34af23) |
| `test/x36-live-main-scrgb-sat-direct` | [545cdaf](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/545cdafe93e6f0b1e5534cedf2de7ccb5cc4a9e3) |
| `test/x36-live-main-vecpq-only` | [9547790](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/95477908f20c349fed6e066fc11896259fc88f02) |
| `test/x36-live-neural-lifetime-reduce` | [dd68f9c](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/dd68f9c202d4335a1445b7239dad6704bdbcc652) |
| `test/x36-live-neural-lifetime-vecpq` | [f230cdd](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/f230cddd66439423222c2d8b0f301113c13fe6d8) |
| `test/x36-live-neural-luma-gather` | [f87c30e](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/f87c30e1b43a190974665b0a68347881614f6ea1) |
| `test/x36-live-neural-prune-zero` | [800b8be](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/800b8be06e4a475564a349d70122317249168e24) |
| `test/x36-live-neural-static-offsets` | [df5d06a](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/df5d06ae750334650f5fa8ee3c1e652f9f44c215) |
| `test/x36-live-neural-tiled-coalesced` | [e43240c](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/e43240cf0dc6d303f888796c72216002e48aad07) |
| `test/x36-live-neural-tiled-fused-main` | [2dd9bf7](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/2dd9bf7f42d7dc7e05898be6c9be24dbd5c808f6) |
| `test/x36-live-neural-tiled-r32` | [55399ff](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/55399ff90b7f9b33da1d47e90ff87d8cad15e543) |
| `test/x36-live-neural-zero-mask` | [ac2e7ed](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/ac2e7ed768d1419534be452d63967b1fb4ae6cad) |
| `test/x36-live-saturation-homogeneous` | [6af8747](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/6af87479aebbf4e7156cbd52b4df9b336003caa5) |
| `test/x36-live-saturation-ray-unnormalized` | [ce0ab41](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/ce0ab41328c057a95c49ee1c7587db89dcd15c74) |
| `test/x36-live-v-bilateral-single-barrier` | [cf351b5](https://github.com/mspeedo/QD-OLED-APL-FIXER/commit/cf351b591f917ce4927e3b59192df3e46e603a43) |
