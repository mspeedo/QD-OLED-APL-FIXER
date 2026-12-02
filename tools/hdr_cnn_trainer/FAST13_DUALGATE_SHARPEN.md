# True 13-Tap End-to-End HDR Sharpener (`Fast13 + DualGate13`)

Trains both the 13-tap 2-ring sharpening core (`Fast13`) and the `16->8->2` in-bounds/excursion dual-gate protection branch **directly on 2D spatial HDRI ground truth** with **zero `Fast9` distillation handcuff**.

## What changes vs. `prot13_dualgate` (`46756515053`)
- **2D spatial ground-truth objective:** Trains directly on full 2D `(blur, gt)` HDRI tiles using `L1 + 0.65 * 4-direction 2D gradient acuity + 0.08 * SSIM` at `1.0x`, plus multi-strength (`0.5x / 1.0x / 1.5x / 2.0x`) halo & flat-patch guards and 22% 2D synthetic stress tiles (`silhouette`, `thin_geometry_alias`, `firefly`, `fine_texture`, `smooth_gradient`, `specular`).
- **True 2-ring (`+/-1 px` + `+/-2 px`) sharpening:** `Fast13` receives all 12 sharpening D4 features (including `avgOuterDiff`, `outerRange`, `outerShoulder`) with awakened `s.y` and free learning rate (`1.2e-3 -> 3e-5`), warm-started cleanly from `Fast9` + `prot13_dualgate-s42-e40` (`prot13_dualgate_warmstart.json`).
- **Two competing sharpening capacities in one run (same 13 L1-cached texture taps, 1 single pass):**
  - **Arm A (`fast13_4x4`, seeds 42–43):** `12->4->4->1` (68 MACs) + `16->8->2` (144 MACs) = **212 MACs**.
  - **Arm B (`fast13_8x4`, seeds 44–45):** `12->8->4->1` (132 MACs, doubles Layer-1 sharpening bottleneck!) + `16->8->2` (144 MACs) = **276 MACs**.
  - **Direct comparator (`prot13_baseline`):** exact `prot13_dualgate-s42-e40` evaluated side-by-side on the 24 test HDRIs (`0.5x/1.0x/1.5x` + `2.0x`), legacy subset, and 192-tile independent stress audit.
