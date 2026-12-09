# Global Multigrid Optimization — FP16 Super-Fused Global V3 (`test/x36-gradient-global-fast`)

## Starting point & recorded visual acceptance

- User visually confirmed that the corrected fused comparison build `49fb6697d48a72446decd421fb2ebebf37d0b836` (`test/x36-gradient-global-fused-visual`, matching standalone `ac9f75e579bfcaba229fa2cb532c3d95b6dc222e`) works properly.
- The accepted original Global Multigrid (`MG2_16`, `baseline/x36-global-multigrid-visual`, `3ba5cf61ac2fb3fff7c57a3ce9a2956b3f157529`) remains the visual quality reference and is untouched.

## Architectural optimizations

Starting from corrected fused (`4.7887 ms`, 45 passes, 16 outer iterations of 48x48 overlapping half-res V2 tiles in FP32):

1. **Scaled ADMM penalty & 4-level Global-Half + Tiled-Quarter V-cycle (Candidate 1, `6a46e5a`)**:
   - Scaling both edge penalty (`rho = 2.5`) and box penalty (`boxrho = 0.20`, keeping `boxrho / rho = 0.08` exact) with over-relaxation `alpha = 1.8` and a 4-level V-cycle (`1/2 -> 1/4 -> 1/8 -> 1/16`) cuts outer ADMM iterations from **16 to 8** while matching `MG2_16` to **0.33 PQ10 codes mean RMS** across full-frame 3440x1440 scenes.
   - Eliminates 9x-redundant 48x48 half-res overlapping tiles: half-res pre-smooth + 2x2 residual restriction runs globally with an 18x18 shared tile, the 3-level coarse solve runs on the quarter grid (`860x360`, 4x fewer workgroups, 0.62 MB L2-resident `R16F`), and half-res prolongation uses hardware bilinear filtering (`SamplerMGQCLinear`).
   - Switches solver state/edge/bound buffers to `RGBA16F` / `R16F` (halving global memory bandwidth) and precomputes `(d0, ld, hd)` and edge intervals `(mnX, mxX, mnY, mxY)` once during init.
2. **Exact Folded Iteration 0 + Compact 32x32 CoarseV3 + Super-Fused 2-Pass Steps (Candidate 2, `3edfee3`)**:
   - On Iteration 0 (`d = v = d0, q = 0, z = grad(d0), u = 0`), `(mass*I + rho*L) d0 == rhs_0` identically, so the Iteration 0 linear solve is an exact no-op. Folding Iteration 0 + `PreRestrict_1` into a single `CS_MGInitPre1` pass eliminates 4 full passes and leaves 7 linear solves.
   - Shrinks `CS_MGCoarseV3` quarter halo from 16 to 8 (`32x32` Q / `16x16` B / `8x8` C, 11.0 KB shared memory), cutting `CoarseV3` from `0.0246 ms` to `0.0143 ms` with identical crop/synthetic metrics (`2.49%` NormRMS, `0.45` PQ10 RMS).
   - Fuses `PostProject(k)` + `PreRestrict(k+1)` into `CS_MGSuperStepBA/AB` and simplifies Iteration 7 to `CS_MGPostFinalBA` (writing only `StateA`), cutting total technique passes from 45 to 27.
3. **Packed `State = float4(rhs, v, q, x1)` + Single-Fetch `Box` (Candidate 3, `464a7ff`)**:
   - Packs `(rhs, v, q, x1)` directly into `RGBA16F` `TexMGStateA/B` (`.g` remains `v` for `Main_Boost`), eliminating 4 `R16F` textures (`TexMGRhsA/B`, `TexMGX1A/B`), 2 UAV writes per step, and duplicate `State`/`Box` fetches. Cuts `Gradient_GlobalStep` from `0.0627 ms` to `0.0448 ms` (`0.0430 ms` steady state).

## Matched RTX 4080 GPU benchmarks (3440x1440 HDR PQ)

Session `a0b791a49753ffaa4b068f813b02d249`, matched workload: static daylight, 3440x1440 PQ, DLSS Quality (`2293x960` render), FG2, requested 120 fps, boost `0.9`, recovery enabled, sharpening off, saturation `100`, OSD off, color protection off, no PQHDRLUT. All jobs `restored_original = true`, `valid_without_overlay == submitted`.

| Job | Build | Commit | Passes | Mean ms | Median ms | p95 ms | Valid | Speedup vs Fused |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 6 | Corrected Fused (baseline) | `ac9f75e` | 45 | 4.7887 | 4.7227 | 4.9019 | 492 | 1.00x |
| 7 | Candidate 1 (Global V3 FP16, 8 it) | `6a46e5a` | 37 | 1.0396 | 0.9769 | 1.1581 | 778 | 4.61x |
| 8 | Candidate 2 (Super-Fused 2-pass) | `3edfee3` | 27 | 0.8160 | 0.8156 | 0.8212 | 804 | 5.87x |
| 9 | Standard 9.9.4 (`origin/main`) | `6daab56` | 6 | 0.1775 | 0.1772 | 0.1792 | 896 | — |
| 10 | **Candidate 3 (Packed State)** | `464a7ff` | 27 | **0.6972** | **0.6973** | **0.7014** | 820 | **6.87x** |
| 11 | Corrected Fused (A-B-A repeat) | `ac9f75e` | 45 | 4.7832 | 4.7186 | 4.8988 | 492 | 1.00x |
| 12 | **Candidate 3 (A-B-A repeat)** | `464a7ff` | 27 | **0.6958** | **0.6963** | **0.6994** | 820 | **6.87x** |

Matched A-B-A mean (Jobs 10 & 12): **`0.6965 ms`** vs Job 11 (`4.7832 ms`) = **6.87x speedup** (**85.44% reduction**).

Candidate 3 per-pass breakdown (Job 10):
- `APL` (3 passes): `0.0358 ms`
- `HL_Bilateral` (2 unused passes kept for Standard compatibility): `0.0100 ms`
- `Gradient_CoarseExtract`: `0.0602 ms`
- `Gradient_GlobalInitPre1`: `0.0502 ms`
- `Gradient_GlobalCoarse_1..7` (7 passes): `0.0996 ms` (`0.0142 ms`/pass)
- `Gradient_GlobalStep_1..6` (6 passes): `0.2687 ms` (`0.0448 ms`/pass)
- `Gradient_GlobalFinal`: `0.0157 ms`
- `Main_Boost`: `0.0705 ms`
- `outside_pass_ms`: `0.0866 ms`

## Verification & offline quality equivalence vs accepted `MG2_16`

- **Static ReShade SRV/UAV call-graph audit**: Zero overlapping SRV/UAV resource bindings across all compute entry points in both standalone (`464a7ff`, 27 passes) and 4-mode visual comparison (`bc9b04c`, 60 passes).
- **Exact HLSL workgroup CPU emulation**: Max absolute difference vs reference FP16 solver on even and odd grids `(64x96, 66x98, 74x102)` is `<= 3.10e-5` (`0.032` PQ10 codes).
- **Full-frame 3440x1440 offline equivalence** (all 7 verified HDRRAW scenes x 3 stress configs `(2,1300), (4,1000), (6,600)`, 21 full-frame cases, compared directly to accepted `MG2_16`):
  - Pooled normalized active RMS vs `MG2_16`: **`2.78%`**
  - Mean active PQ10 RMS: **`0.33` codes** (worst case `0.61` codes on `cyberpunk_4` gain=6/peak=600)
  - Mean active 99th-percentile error: **`1.26` PQ10 codes** (worst `2.43` codes)
  - Pooled low-frequency residual vs `MG2_16`: **LF33 `2.58%`**, **LF65 `2.26%`**, **LF129 `1.86%`**
  - D4 severe violations: **`4.73%`** vs `MG2_16` `4.31%`
  - Exact fine-pixel box violations: **`0.0`**
- **Synthetic dark-object center contrast** (`192x192`, 590-nit surround, 400-nit square, gain=6, peak=600): **64 px `113.2%`**, **96 px `116.8%`**, **128 px `94.7%`** of `MG2_16`.

## Visual comparison build

- Branch: `test/x36-gradient-global-fast-visual`, commit `bc9b04c9f0ab0024b36608ebde0be8549eb7caaa`.
- Dropdown modes: `Off`, `Standard`, `Global Multigrid` (immutable FP32 baseline), `Gradient Optimized` (Candidate 3 FP16 Super-Fused Global V3).
- Live GPU output parity and visual confirmation of Candidate 3 are pending human visual inspection.
