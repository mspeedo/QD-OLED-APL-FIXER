# Sharpness-Constrained, Intensity-Aware 108-MAC HDR Neural Protection

Experimental training branch: `test/hdr-cnn-intensity-aware-protection`
Trainer: `tools/hdr_cnn_trainer/train_intensity_aware_108_sharpen.py`

## Root-Cause Audit of Previous `Gaming Joint` (`joint_108-s44-e40`)
Real-game matched-sharpness validation on Crimson Desert and Cyberpunk 2077 revealed two specific issues in `train_gaming_108_sharpen.py`:
1. **Global sharpening attenuation (~15–20% softer at equal slider values):** Training a static (intensity-unaware) retention gate across `0.5×–2.0×` with `sw = 1.25` at `2.0×` and `harm_zero` on `already_sharp` encouraged shrinking `prot.bias` (`+1.1536 → +1.0435`) and `Fast9` output weights (`-4%`).
2. **Bright-vs-dark halo trade on Cyberpunk (`-10.2%` bright overshoot, `+6.1%` dark undershoot at matched contrast):** `base.excursion(z, lo, hi)` summed bright and dark excursions into a single scalar, allowing bright-edge suppression to mask worsening dark-edge undershoot caused by `Fast9`'s natural negative-residual bias.

## What Changes Here (Exact Same 9 Taps, 108 Per-Pixel MACs / `~0.227 ms`)
1. **Sharpness-Constrained Optimization:** Batch-level in-bounds texture sharpness floor on valid recoverable mid-contrast textures (`>=97%` of `prot_new` at `<=1.25×`, `>=95%` at `<=1.85×`, `>=92%` at `>1.85×`) plus `Fast9` residual anchor prevents gaming artifact metrics by globally dimming sharpness.
2. **Independent Bright Overshoot & Dark Undershoot Losses:** Separate mean, Huber, `p95/p99` tail, and `>4` / `>16` PQ-step penalties on bright (`z > hi`) and dark (`z < lo`) excursions (with `1.30×` weight on dark undershoot), gated by clean supersampled GT harm so valid detail recovery is never punished.
3. **Zero-Per-Pixel-Cost Intensity Conditioning:** `retention = G(image_features_12, eff_intensity)` adds 4 intensity weights that fold into the 4 protection hidden biases once per frame in `VS_MainPass`:
   `protBias = protBiasBase + (sharpenIntensity - 1.0) * protBiasSlope;`
   Trained over continuous stratified intensities `s ∈ [0.25, 2.50]` with smoothness & monotonicity regularization (monotone on recoverable textures, smooth saturation/plateau on unsafe structures).
4. **Expanded Gaming Scenarios & Temporal Proxy:** All 6 gaming scenarios + `neon_dark_edges` (dark urban/metal surfaces against intense HDR neon/lights) + 6 legacy stress scenarios + consecutive Halton-jitter temporal flicker evaluation.
5. **4-Arm Ablation Matrix:**
   - `loss_prot`: revised loss only (frozen `Fast9`, static `12→4→1`)
   - `icond_prot`: revised loss + intensity conditioning (frozen `Fast9`, VS-folded `13→4→1`)
   - `loss_joint`: revised loss + constrained joint `Fast9` (static `12→4→1`)
   - `icond_joint`: full (revised loss + intensity conditioning + constrained joint `Fast9`)

All arms are validated against `Main v9.9`, `b46b523`, `prot_only-s43-e16`, and `joint_108-s44-e40` at identical intensities (`0.5×–2.5×`) **and** true nonlinear calibrated matched useful texture sharpness (`1.0×` & `2.0×`).
