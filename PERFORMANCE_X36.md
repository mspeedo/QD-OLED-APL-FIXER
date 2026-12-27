# EOTF Boost v10.0 (X36) — Full Performance Measurements

Complete GPU timing and real frame-rate measurements for [`Shaders/EOTF_Boost_X36.fx`](Shaders/EOTF_Boost_X36.fx) (`v10.0`) vs. ReShade disabled and vs. `main` (v9.9.4).

## 0. Final v10.0 Build (`0eb4960`: 2-Pass APL + 2-Cycle Advanced MG, 5 Basic / 8 Advanced Passes, ≤ 8 UAVs)

Measured on **NVIDIA GeForce RTX 4080**, `3440×1440` HDR10 (PQ), **DLSS Quality** (`2293×960 → 3440×1440`) + **2× Frame Generation**, `daylight`, RT Off, uncapped (`--fps 0`), ReShade Configuration Mode (`4 s` capture, `1.0–1.5 s` warmup, bracketed before/after by `effects_enabled = false`).

- **Basic block Off baseline**: `124.34 → 124.17 FPS` (avg **124.26 FPS**, `8.048 ms`)
- **Advanced block Off baseline**: `124.08 → 124.24 FPS` (avg **124.16 FPS**, `8.054 ms`)

| Build | Boost | Contrast Recovery | Sharpening | MB | Sat | GPU med (ms) | GPU p95 (ms) | FPS avg | FPS Loss vs. Off | `ΔFT` vs. Off |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Basic (5p) | Off | Off (bypass) | Off | 0.0 | 100% | 0.0625 | 0.0635 | 120.93 | -3.33 (-2.68%) | +0.222 ms |
| Basic (5p) | Off | Off | Off | 0.0 | 120% | 0.1126 | 0.1137 | 120.24 | -4.02 (-3.23%) | +0.269 ms |
| Basic (5p) | On | Off | Off | 0.0 | 100% | 0.1331 | 0.1341 | 119.99 | -4.26 (-3.43%) | +0.286 ms |
| Basic (5p) | On | Off | Off | 0.0 | 120% | 0.1464 | 0.1485 | 119.65 | -4.60 (-3.71%) | +0.310 ms |
| **Basic (5p)** | **On** | **Basic (fast)** *(default)* | **Off** | **0.0** | **100%** | **0.1669** | **0.1690** | **119.63** | **-4.63 (-3.73%)** | **+0.312 ms** |
| Basic (5p) | On | Basic (fast) | On | 0.0 | 100% | 0.2191 | 0.2212 | 118.63 | -5.63 (-4.53%) | +0.382 ms |
| Basic (5p) | On | Basic (fast) | On | 0.0 | 120% | 0.2406 | 0.2427 | 118.32 | -5.94 (-4.78%) | +0.404 ms |
| Adv (8p) | Off | Advanced (idle) | Off | 0.0 | 100% | 0.0850 | 0.0870 | 120.52 | -3.64 (-2.93%) | +0.243 ms |
| Adv (8p) | On | Advanced (slow) | Off | 0.0 | 100% | 0.2540 | 0.2570 | 118.29 | -5.88 (-4.73%) | +0.400 ms |
| Adv (8p) | On | Advanced (slow) | On | 0.0 | 100% | 0.3041 | 0.3072 | 117.46 | -6.70 (-5.40%) | +0.459 ms |
| **Adv (8p)** | **On** | **Advanced (slow)** *(max)* | **On** | **1.0** | **120%** | **0.3277** | **0.3318** | **117.19** | **-6.97 (-5.61%)** | **+0.479 ms** |
| Adv (8p) Pan | On | Advanced (slow) | On | 0.0 | 100% | 0.3041 | 0.3205 | 131.47 | — | — |
| Adv (8p) Pan | On | Advanced (slow) | On | 1.0 | 100% | 0.3144 | 0.3267 | 130.80 | -0.67 vs MB 0.0 | +0.039 ms vs MB 0.0 |

---

## Earlier Pre-Pass-Reduction Matrix (`c8a16ee`: 6 Basic / 11 Advanced Passes vs. `main` v9.9.4)

### Test Setup

- **GPU**: NVIDIA GeForce **RTX 4080**
- **Workload**: `BenchmarkHost12.exe` (D3D12 HDR Alpine Landscape), `daylight`, RT Off
- **Resolution / Output**: `3440×1440` HDR10 (PQ) borderless fullscreen
- **Upscaling & Frame Generation**: **DLSS Quality** (`2293×960 → 3440×1440`) + **2× Frame Generation** (verified active on every capture), uncapped FPS (`--fps 0`)
- **ReShade Mode**: Configuration Mode (Performance Mode Off)
- **Capture Protocol**: Scene reset before every test, `1.5 s` warmup, `5 s` capture (~850–960 presented frames per point). Each shader block was bracketed before and after by `Shader Disabled` (`effects_enabled = false`) FPS baselines so thermal/clock drift is excluded from every FPS loss and `ΔFT` value.
- **Shader Builds**:
  - `v10.0` (Basic): `ADVANCED_CONTRAST_RECOVERY=0` (`c8a16ee`)
  - `v10.0` (Advanced): `ADVANCED_CONTRAST_RECOVERY=1` (same shader `c8a16ee`)
  - `main` (v9.9.4): `6daab56`

### Shader Disabled Baselines

| Block | Static Scene (`effects_enabled = false`) | Panning Scene (`effects_enabled = false`) |
| --- | :---: | :---: |
| `v10.0` (Basic) | 183.74 → 183.37 FPS (avg 183.56 FPS, 5.448 ms) | 191.29 FPS (5.228 ms) |
| `v10.0` (Advanced) | 184.86 FPS (pre-resume) / 182.22 FPS (post-resume) | 190.23 FPS (5.257 ms) |
| `main` (v9.9.4) | 182.06 → 181.93 FPS (avg 182.00 FPS, 5.495 ms) | 190.02 FPS (5.263 ms) |

---

## 1. Static Scene — `v10.0` Full Configuration Matrix (vs. ~183 FPS ReShade Disabled)

| Boost | Contrast Recovery | Sharpening | Motion Boost | Saturation | GPU med (ms) | GPU p95 (ms) | FPS avg | FPS Loss vs. Off | `ΔFT` vs. Off |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Off | Off | Off | 0.0 | 100% | 0.0686 | 0.0707 | 180.57 | -2.99 (-1.63%) | +0.090 ms |
| Off | Off | Off | 0.0 | 120% | 0.1198 | 0.1208 | 178.91 | -4.65 (-2.53%) | +0.141 ms |
| Off | Off | On | 0.0 | 100% | 0.1434 | 0.1444 | 178.66 | -4.90 (-2.67%) | +0.149 ms |
| Off | Off | On | 0.0 | 120% | 0.1792 | 0.1812 | 177.12 | -6.44 (-3.51%) | +0.198 ms |
| Off | Off | On | 1.0 | 100% | 0.1464 | 0.1505 | 178.50 | -5.06 (-2.75%) | +0.154 ms |
| Off | Off | On | 1.0 | 120% | 0.1833 | 0.1864 | 177.07 | -6.48 (-3.53%) | +0.199 ms |
| On | Off | Off | 0.0 | 100% | 0.1444 | 0.1464 | 178.76 | -4.79 (-2.61%) | +0.146 ms |
| On | Off | Off | 0.0 | 120% | 0.1567 | 0.1587 | 178.11 | -5.45 (-2.97%) | +0.167 ms |
| On | Off | On | 0.0 | 100% | 0.1966 | 0.1976 | 176.75 | -6.81 (-3.71%) | +0.210 ms |
| On | Off | On | 0.0 | 120% | 0.2161 | 0.2181 | 176.21 | -7.35 (-4.00%) | +0.227 ms |
| On | Off | On | 1.0 | 100% | 0.1997 | 0.2017 | 176.61 | -6.95 (-3.78%) | +0.214 ms |
| On | Off | On | 1.0 | 120% | 0.2181 | 0.2202 | 175.95 | -7.61 (-4.14%) | +0.236 ms |
| **On** | **Basic (fast)** *(default)* | **Off** | **0.0** | **100%** | **0.1802** | **0.1823** | **177.50** | **-6.06 (-3.30%)** | **+0.186 ms** |
| On | Basic (fast) | Off | 0.0 | 120% | 0.1946 | 0.1966 | 176.53 | -7.02 (-3.83%) | +0.217 ms |
| On | Basic (fast) | On | 0.0 | 100% | 0.2324 | 0.2335 | 175.36 | -8.19 (-4.46%) | +0.255 ms |
| On | Basic (fast) | On | 0.0 | 120% | 0.2519 | 0.2540 | 175.04 | -8.52 (-4.64%) | +0.265 ms |
| On | Basic (fast) | On | 1.0 | 100% | 0.2345 | 0.2365 | 175.76 | -7.79 (-4.25%) | +0.242 ms |
| On | Basic (fast) | On | 1.0 | 120% | 0.2540 | 0.2560 | 174.56 | -9.00 (-4.90%) | +0.281 ms |
| Off | Advanced (idle)* | Off | 0.0 | 100% | 0.1065 | 0.1085 | 180.39 | -4.47 (-2.42%) | +0.134 ms |
| On | Advanced (slow) | Off | 0.0 | 100% | 0.3041 | 0.3092 | 174.38 | -10.48 (-5.67%) | +0.325 ms |
| On | Advanced (slow) | Off | 0.0 | 120% | 0.3164 | 0.3205 | 174.19 | -10.67 (-5.77%) | +0.332 ms |
| On | Advanced (slow) | On | 0.0 | 100% | 0.3533 | 0.3584 | 170.58 | -11.64 (-6.39%) | +0.374 ms |
| On | Advanced (slow) | On | 0.0 | 120% | 0.3748 | 0.3789 | 170.35 | -11.87 (-6.51%) | +0.382 ms |
| On | Advanced (slow) | On | 1.0 | 100% | 0.3574 | 0.3615 | 170.80 | -11.42 (-6.27%) | +0.367 ms |
| **On** | **Advanced (slow)** *(max)* | **On** | **1.0** | **120%** | **0.3768** | **0.3809** | **170.05** | **-12.16 (-6.67%)** | **+0.392 ms** |

*\*`Advanced (idle)` shows the `ADVANCED_CONTRAST_RECOVERY=1` build with all features Off (`+0.038 ms` extra dispatch/barrier overhead vs. the default Basic build).*

---

## 2. Dynamic (`pan`) Scene — Motion Boost `0.0` vs. `1.0` (~190 FPS ReShade Disabled)

| Build | Boost | Contrast Recovery | Sharpening | Motion Boost | Saturation | GPU med (ms) | GPU p95 (ms) | FPS avg | FPS Loss vs. Off | `ΔFT` vs. Off |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v10.0` | Off | Off | On | **1.0** | 100% | 0.1464 | 0.1505 | 185.47 | -5.82 (-3.04%) | +0.164 ms |
| `v10.0` | On | Off | On | **0.0** | 100% | 0.1956 | 0.1997 | 184.01 | -7.28 (-3.81%) | +0.207 ms |
| `v10.0` | On | Off | On | **1.0** | 100% | 0.1997 | 0.2028 | 184.00 | -7.29 (-3.81%) | +0.207 ms |
| `v10.0` | On | Basic (fast) | On | **0.0** | 100% | 0.2294 | 0.2376 | 183.32 | -7.97 (-4.17%) | +0.227 ms |
| `v10.0` | On | Basic (fast) | On | **1.0** | 100% | 0.2345 | 0.2417 | 182.80 | -8.49 (-4.44%) | +0.243 ms |
| `v10.0` | On | Basic (fast) | On | **1.0** | 120% | 0.2540 | 0.2611 | 182.02 | -9.27 (-4.85%) | +0.266 ms |
| `v10.0` (Adv) | On | Advanced (slow) | On | **0.0** | 100% | 0.3502 | 0.3707 | 177.92 | -12.31 (-6.47%) | +0.364 ms |
| `v10.0` (Adv) | On | Advanced (slow) | On | **1.0** | 100% | 0.3543 | 0.3748 | 177.53 | -12.69 (-6.67%) | +0.376 ms |
| `v10.0` (Adv) | On | Advanced (slow) | On | **1.0** | 120% | 0.3738 | 0.3942 | 177.16 | -13.06 (-6.87%) | +0.388 ms |
| `main` 9.9.4 | On | Off | On | **0.0** | 100% | 0.1874 | 0.1915 | 183.27 | -6.75 (-3.55%) | +0.194 ms |
| `main` 9.9.4 | On | Off | On | **1.0** | 100% | 0.1905 | 0.1935 | 183.17 | -6.85 (-3.60%) | +0.197 ms |
| `main` 9.9.4 | On | Basic (fast) | On | **0.0** | 100% | 0.2232 | 0.2314 | 181.98 | -8.03 (-4.23%) | +0.232 ms |
| `main` 9.9.4 | On | Basic (fast) | On | **1.0** | 100% | 0.2263 | 0.2335 | 181.80 | -8.22 (-4.33%) | +0.238 ms |
| `main` 9.9.4 | On | Basic (fast) | On | **1.0** | 120% | 0.2478 | 0.2560 | 181.01 | -9.01 (-4.74%) | +0.262 ms |

---

## 3. Static Scene — `main` (v9.9.4) vs. `v10.0` Head-to-Head

| Boost | Recovery | Sharpening | MB | Sat | `main` 9.9.4 GPU med | `v10.0` GPU med | `Δ GPU` | `main` 9.9.4 FPS Loss | `v10.0` FPS Loss |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Off | Off | Off | 0.0 | 100% | 0.0686 ms | 0.0686 ms | +0.0000 ms | -2.64 (-1.45%) | -2.99 (-1.63%) |
| Off | Off | Off | 0.0 | 120% | 0.1198 ms | 0.1198 ms | +0.0000 ms | -4.12 (-2.26%) | -4.65 (-2.53%) |
| Off | Off | On | 0.0 | 100% | 0.1393 ms | 0.1434 ms | +0.0041 ms | -4.65 (-2.56%) | -4.90 (-2.67%) |
| Off | Off | On | 0.0 | 120% | 0.1746 ms | 0.1792 ms | +0.0046 ms | -5.83 (-3.20%) | -6.44 (-3.51%) |
| On | Off | Off | 0.0 | 100% | 0.1423 ms | 0.1444 ms | +0.0020 ms | -4.65 (-2.55%) | -4.79 (-2.61%) |
| On | Off | Off | 0.0 | 120% | 0.1577 ms | 0.1567 ms | -0.0010 ms | -5.43 (-2.98%) | -5.45 (-2.97%) |
| On | Off | On | 0.0 | 100% | 0.1894 ms | 0.1966 ms | +0.0072 ms | -6.34 (-3.48%) | -6.81 (-3.71%) |
| On | Off | On | 0.0 | 120% | 0.2109 ms | 0.2161 ms | +0.0051 ms | -6.87 (-3.77%) | -7.35 (-4.00%) |
| On | Off | On | 1.0 | 100% | 0.1894 ms | 0.1997 ms | +0.0102 ms | -6.31 (-3.47%) | -6.95 (-3.78%) |
| On | Basic (fast) | Off | 0.0 | 100% | 0.1792 ms | 0.1802 ms | +0.0010 ms | -6.07 (-3.33%) | -6.06 (-3.30%) |
| On | Basic (fast) | Off | 0.0 | 120% | 0.1935 ms | 0.1946 ms | +0.0010 ms | -6.51 (-3.58%) | -7.02 (-3.83%) |
| On | Basic (fast) | On | 0.0 | 100% | 0.2253 ms | 0.2324 ms | +0.0072 ms | -7.44 (-4.09%) | -8.19 (-4.46%) |
| On | Basic (fast) | On | 0.0 | 120% | 0.2478 ms | 0.2519 ms | +0.0041 ms | -8.11 (-4.46%) | -8.52 (-4.64%) |
| On | Basic (fast) | On | 1.0 | 100% | 0.2253 ms | 0.2345 ms | +0.0092 ms | -7.65 (-4.20%) | -7.79 (-4.25%) |
| On | Basic (fast) | On | 1.0 | 120% | 0.2478 ms | 0.2540 ms | +0.0061 ms | -8.21 (-4.51%) | -9.00 (-4.90%) |

---

## 4. Per-Feature Incremental Cost Summary & Technical Notes

| Feature | Added GPU time | Added FPS cost (vs. 183 FPS) |
| --- | :---: | :---: |
| ReShade + shader base overhead (bypass) | ~0.07 ms | ~1.6% (~3.0 FPS) |
| Enable EOTF Boost | +0.08 ms | ~1.0% (~1.8 FPS) |
| Contrast Recovery: Basic (fast) | +0.04 ms | ~0.7% (~1.3 FPS) |
| Contrast Recovery: Advanced (slow) | +0.16 ms | ~3.1% (~5.7 FPS) |
| Enable HDR Neural Sharpening | +0.05 ms | ~1.1% (~2.0 FPS) |
| Sharpening Motion Boost (> 0) | +0.005 ms | <0.3% (<0.5 FPS) |
| HDR Saturation (≠ 100%, with Boost On) | +0.02 ms | ~0.5% (~1.0 FPS) |
| HDR Saturation (≠ 100%, with Boost Off) | +0.05 ms | ~0.9% (~1.7 FPS) |
| **Default settings total (Boost On + Basic recovery)** | **~0.18 ms** | **~3.3% (~6.1 FPS)** |
| **Worst-case total (Boost + Advanced + Sharpening + Saturation)** | **~0.38 ms** | **~6.7% (~12.2 FPS)** |

### Notes

- **Linear Frame-Time Scaling**: Across all 63 verified captures, total frame-time delta (`ΔFT`) tracks `GPU time + ~0.015–0.025 ms` (ReShade hook overhead) with zero scheduling cliffs.
- **Why HDR Saturation costs more when EOTF Boost is Off**: With Boost On, `Main_Boost` already decodes PQ → linear RGB and re-encodes linear RGB → PQ, so Saturation reuses that linear value in-place (`+0.01–0.02 ms`). With Boost Off, neither bypass nor Neural Sharpening (which runs directly in PQ space) converts to linear RGB, so Saturation pays the full PQ ↔ linear conversion (`+0.04–0.05 ms`).
- **Why Neural Sharpening FPS cost is nearly independent of EOTF Boost**: Neural Sharpening runs directly in PQ space (`~0.05 ms` CNN), costing `~1.0–1.2%` (`~1.9–2.1 FPS`) whether Boost is On or Off.
- **Regional Motion Boost**: Adds only `+0.002–0.004 ms` on static scenes and `+0.004–0.005 ms` on panning scenes (`<0.5 FPS`), essentially matching `main` 9.9.4's scalar motion boost while adding per-region coarse motion masking, local contrast normalization, and dark-region gating.
- **ReShade Performance Mode**: All numbers above were captured in Configuration Mode; switching ReShade to Performance Mode further reduces runtime overhead slightly once settings are finalized.
