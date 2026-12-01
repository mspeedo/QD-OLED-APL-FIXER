# 13-Tap Diamond + In-Bounds / Excursion Dual-Gate HDR Sharpening

Next-generation single-pass neural HDR sharpening architecture designed to push sharpening clarity higher (including `1.5x-2.0x` intensity) without halos, crunchiness, or hardcoded analytical masks.

## Architecture highlights
- **Single-pass 13-tap diamond stencil:** existing `3x3` window plus 4 L1-cached cardinal `+/-2 px` cross taps `(0, -2), (0, +2), (-2, 0), (+2, 0)` (0 extra render targets, 0 extra border loss since `rows_for` already crops 2 px from each tile edge).
- **4 new D4-invariant features (16 total):**
  1. `avgOuterDiff` (`* 8.0`): 2-ring medium-radius Laplacian for smooth `1-2 px` TAA/DLSS/FrameGen clarity.
  2. `outerRange` (`* 8.0`): outer `+/-2 px` contrast range.
  3. `outerShoulder` (`* 8.0`): mean `|outer_2px - inner_1px|` along all 4 cardinal arms — directly separates flat HDR silhouette shoulders (`~0`) from 1px thin wires, dense foliage, and upstream ringing (`large`).
  4. `centerPos`: smooth rank `((p4 - lo) + 0.5e-4) / ((hi - lo) + 1e-4)` in `[0, 1]`.
- **Intensity-aware `g_in / g_out` dual-gate output (`16->8->2`, 144 MACs):**
  - `dRaw = clamp(raw, -0.5, 0.5) * (0.22 * sharpenIntensity)`
  - `bounded = clamp(dRaw, lo - p4, hi - p4)`
  - `delta = g_in * bounded + g_out * (dRaw - bounded)`
  - Applying `sharpenIntensity` **before** the bounded/excursion split mathematically guarantees `0.0000` overshoot halo wherever `g_out == 0`, even at `1.5x-2.0x` intensity, while `g_in` keeps edge transitions crisp.
- **Exact warm start:** `prot0` + `g_in`/`g_out` warm-started directly from winning `prot_only-s43-e16` (run `46748952583`) with `prot1` fresh 4 ReLU units initialized to zero output contribution for exact epoch-0 parity.

## Competing arms (120 epochs x 128 steps, 80% real / 20% synthetic, teacher-harm masking, trained across 0.5x/1.0x/1.5x/2.0x)
- **Arm A (`prot13_dualgate`, seeds 42-43, 200 MACs):** Frozen `Fast9` (`9->4->4->1`) + `16->8->2` dual-gate protection.
- **Arm B (`joint13_dualgate`, seeds 44-45, 212 MACs):** Joint `12->4->4->1` 13-tap sharpening (adding `avgOuterDiff`, `outerRange`, `outerShoulder`, plus re-seeding dead `s.y` row 1 at `w3[1]=0` for zero epoch-0 perturbation) + `16->8->2` dual-gate protection.
- Evaluated on 24 test HDRIs (`0.5x/1.0x/1.5x` + dedicated **`2.0x` high-intensity check**), legacy subset, and 192-tile independent stress audit (`AUDIT_SEED=1810000`).
