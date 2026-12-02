# Gaming-Focused 108-MAC HDR Sharpening Refinement (`train_gaming_108_sharpen.py`)

Keeps the exact **108-MAC decoupled 9-tap dual-branch architecture** (`Fast9` `9→4→4→1` + `Protection` `12→4→1`, zero extra texture fetches, `0.227 ms` GPU runtime) while improving **training data quality** and **multi-intensity recoverable-vs-harmful discrimination**.

## 1. Controlled HDR Gaming Scenarios (`gaming_tiles`)
Rendered in linear light (`4×` supersampling; `8×` for subpixel wires) and ST.2084 PQ-quantized to 10-bit input:
- `dark_foliage_clouds`: overlapping organic dark leaves/branches with recoverable internal leaf-vein detail against bright glowing HDR clouds (`PQ 0.62–0.92`).
- `subpixel_wires`: `8×`-supersampled crossing/curved thin wires (`0.12–0.78 px` width) with subpixel coverage, point-sample aliasing, and TAA history blur.
- `textured_object_bright_bg`: curved/polygonal objects with rich multi-frequency interior texture (bark/stone/brick/grass) against bright HDR sky/water silhouettes.
- `metallic_specular`: brushed metallic surfaces with recoverable directional grain plus intense GGX-like HDR specular streaks (`PQ 0.72–0.98`) and micro-glints.
- `taa_degradation`: 4-frame Halton-jittered temporal accumulation with tiny subpixel motion drift, bilinear history reprojection, and `3×3` neighborhood variance clamping.
- `already_sharp`: native crisp multi-frequency textures and edges (`inp == ref` on 75% of tiles) that should not receive excessive sharpening.

Combined with the verified 120-HDRI corpus (`70%` real HDRIs, `30%` synthetic split `70/30` between the 6 new gaming scenarios and 6 legacy stress scenarios).

## 2. Multi-Intensity Optimization (`0.5×, 1.0×, 1.5×, 2.0×`)
- **Oracle safe-gain target (`oracle_safe_gain`)** computed strictly inside the training loss (verified zero GT leakage at inference): distinguishes genuinely recoverable blurred detail (where moving along `Fast9` reduces `|z - y|` inside `[lo, hi]`) from harmful contrast amplification and already-sharp pixels.
- **Unshackled teacher-harm masking** checked across all four intensities (`0.5×–2.0×`) so protection can eliminate high-intensity leaks without being pulled back toward the real-only teacher.
- **Direct apples-to-apples benchmarking** against both the legacy teacher (`b46b523`) and current deployed `prot_new` (`prot_only-s43-e16`) across real HDRIs, the 192-tile legacy stress audit, and a disjoint 192-tile gaming stress audit at `0.5×–2.0×`.
