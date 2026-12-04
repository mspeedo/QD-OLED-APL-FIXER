# Mathematical Model of Human HDR Visual Perception for Real-Time Sharpening

This document establishes the psychophysical and optical foundation for designing and validating a **13-tap diamond analytical HDR sharpener** for `Shaders/EOTF_Boost_X36.fx` (targeting 4K HDR QD-OLED displays with EOTF Boost, TAA/DLSS/FSR, and FrameGen).

Rather than tuning ad-hoc heuristics against isolated visual complaints, every filter stage is derived from published human visual system (HVS) models and validated automatically by [`tools/hvs_sharpen_bench/run_benchmark.py`](run_benchmark.py).

---

## 1. Display & Viewing Geometry Model

Following *ColorVideoVDP* (Mantiuk et al., SIGGRAPH 2024), pixel frequencies are mapped to retinal cycles per visual degree (cpd) via the display's pixels-per-degree ($n_{\text{ppd}}$):

$$n_{\text{ppd}} = \frac{\pi}{360\,\arctan\!\left(\frac{0.5\,d_{\text{width}}}{r_w\,d_v}\right)}$$

For a reference **32-inch 4K (3840×2160) QD-OLED** ($d_{\text{width}} = 0.708\text{ m}$) viewed at desk distance $d_v = 0.70\text{ m}$:
- $n_{\text{ppd}} \approx 68.4\text{ px/deg}$, Nyquist limit $u_{\text{nyq}} = 34.2\text{ cpd}$.
- **Fine 1-px detail band** ($0.30\text{–}0.50\text{ cyc/px}$): $u_{\text{fine}} \approx 20\text{–}34\text{ cpd}$ (micro-texture, foliage grain, fabric, RT denoiser noise).
- **Medium 2-px TAA/DLSS blur band** ($0.12\text{–}0.24\text{ cyc/px}$): $u_{\text{med}} \approx 8\text{–}16\text{ cpd}$ (softened geometry edges, motion smear).
- **Low-frequency halo / banding band** ($0.04\text{–}0.08\text{ cyc/px}$): $u_{\text{low}} \approx 3\text{–}6\text{ cpd}$ (peak human CSF sensitivity — where 2–4 px silhouette halos and 10-bit banding are most visible).

Displayed linear luminance accounts for OLED black level and ambient screen reflection:

$$L_{\text{disp}}(\mathbf{x}) = \min\!\big(\text{EOTF}_{\text{PQ}}(I_{\text{PQ}}(\mathbf{x})) \cdot G_{\text{boost}}(\mathbf{x}),\, L_{\text{peak}}\big) + L_{\text{refl}}, \qquad L_{\text{refl}} = k_{\text{refl}}\frac{E_{\text{amb}}}{\pi}$$

Because `EOTF_Boost_X36.fx` applies **EOTF Boost ($1.1\times\text{–}2.0\times$)** *after* sharpening, any shadow artifact or bright-edge overshoot created in the sharpener is subsequently multiplied by $G_{\text{boost}}$ before reaching the panel.

---

## 2. Spatiotemporal Contrast Sensitivity (Barten 1999 / ITU-R BT.2246-4) & ST.2084 PQ Jacobian

### 2.1 Barten (1999) Contrast Sensitivity Function
For adaptation luminance $L$ ($\text{cd/m}^2$), field size $X_0 = 40^\circ$, and spatial frequency $u$ (cpd):

$$d(L) = 5 - 3\tanh\!\left(0.4\log_{10}\!\left(\frac{L X_0^2}{40^2}\right)\right) \quad [\text{mm}]$$

$$\sigma(d) = \sqrt{\sigma_0^2 + (C_{ab}\,d)^2}, \qquad M_{\text{opt}}(u) = \exp\!\big(-2\pi^2 \sigma^2 u^2\big)$$

$$E(L, d) = \frac{\pi d^2}{4}\,L\left(1 - \left(\frac{d}{9.7}\right)^2 + \left(\frac{d}{12.4}\right)^4\right) \quad [\text{Trolands}]$$

$$S(u, L) = \frac{M_{\text{opt}}(u) / k}{\sqrt{\frac{2}{T}\left(\frac{1}{X_0^2} + \frac{1}{X_{\max}^2} + \frac{u^2}{N_{\max}^2}\right)\left(\frac{1}{\eta p E} + \frac{\Phi_0}{1 - e^{-(u/u_0)^2}}\right)}}$$

with ITU-R BT.2246 standard observer constants: $\sigma_0 = 0.5/60^\circ$, $C_{ab} = 0.08/60^\circ/\text{mm}$, $k = 3.0$, $T = 0.1\text{ s}$, $X_{\max} = 12^\circ$, $N_{\max} = 15$, $\eta = 0.03$, $p = 1.2274\times 10^6$, $\Phi_0 = 3\times 10^{-8}$, $u_0 = 7\text{ cpd}$.

### 2.2 Exact ST.2084 PQ Weber Jacobian vs Barten JND Density
A small PQ step $\Delta\text{PQ}$ produces fractional linear luminance change (Weber contrast) $\frac{\Delta L}{L} \approx \frac{d(\ln L)}{d(\text{PQ})}\,\Delta\text{PQ}$, corresponding to Michelson modulation $m \approx \frac{1}{2}\frac{\Delta L}{L}$ and visual visibility $\text{JND}(u, L) \approx m \cdot S(u, L)$.

Evaluated directly across the HDR luminance range at $n_{\text{ppd}} = 68.4\text{ px/deg}$:

| Luminance $L$ (nits) | ST.2084 PQ | Pupil $d$ (mm) | $\frac{d(\ln L)}{d(\text{PQ})}$ | $S(4\text{ cpd})$ | $S(11\text{ cpd})$ | $S(24\text{ cpd})$ | JND / `0.01 PQ` @ 4 cpd (halo) | @ 11 cpd (TAA) | @ 24 cpd (1-px) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.05 | 0.046 | 6.43 | 48.49 | 48.1 | 13.9 | 1.8 | 11.67 | 3.38 | 0.43 |
| 0.50 | 0.117 | 5.36 | 23.35 | 135.3 | 41.5 | 6.5 | 15.80 | 4.84 | 0.76 |
| 1.00 | 0.150 | 5.00 | 19.62 | 180.5 | 56.5 | 9.4 | 17.70 | 5.54 | 0.92 |
| 2.50 | 0.202 | 4.53 | 16.08 | 257.8 | 83.7 | 14.9 | 20.72 | 6.73 | 1.20 |
| 5.00 | 0.248 | 4.18 | 14.15 | 329.6 | 111.1 | 20.8 | 23.32 | 7.86 | 1.47 |
| 10.00 | 0.300 | 3.86 | 12.68 | 410.5 | 145.2 | 28.4 | 26.03 | 9.21 | 1.80 |
| 25.00 | 0.377 | 3.48 | 11.28 | 521.6 | 201.1 | 41.3 | 29.42 | 11.34 | 2.33 |
| 100.00 | 0.508 | 3.01 | 9.96 | 662.3 | 300.7 | 65.5 | 33.00 | 14.98 | 3.26 |
| 250.00 | 0.603 | 2.77 | 9.48 | 721.1 | 361.7 | 81.2 | 34.18 | 17.14 | 3.85 |
| 500.00 | 0.677 | 2.62 | 9.27 | 748.6 | 397.7 | 91.0 | 34.69 | 18.43 | 4.22 |
| 1000.00 | 0.752 | 2.50 | 9.17 | 765.5 | 423.3 | 98.2 | 35.11 | 19.42 | 4.51 |

### Key Psychophysical Implications from the Table
1. **8–10× Halo-vs-Microdetail Asymmetry:** At 100–500 nits, a `0.01 PQ` wide halo (`4 cpd`) has **33–35 JNDs**, whereas the exact same `0.01 PQ` 1-px micro-detail (`24 cpd`) has only **3.3–4.2 JNDs**. Sharpening energy MUST be concentrated in high frequencies (`16–34 cpd`) and strictly suppressed from leaking into wide `4–8 cpd` halo fringes.
2. **ST.2084 PQ is NOT Frequency-Uniform Across Luminance:** PQ was fit to Barten's peak (`~4 cpd`) envelope. At `24 cpd`, a fixed `0.01 PQ` step produces **2.5× more JNDs at 1000 nits (4.51)** than at **10 nits (1.80)**, and **5× more** than at **1 nit (0.92)** — while physical Weber contrast $\frac{\Delta L}{L}$ per PQ unit is **2.1–2.5× LARGER** in dark forest shadows (`0.5–2.5 nits`) than in midtones (`100 nits`).
3. **Why Dark Forests Turn Noisy & Cartoonish at $I > 1.0$:** In dark shadows (`0.5–5 nits`), pupil dilation ($4.2\text{–}5.4\text{ mm}$) blurs true optical `24 cpd` detail while `4–11 cpd` contrast remains highly visible (16–23 JND / `0.01 PQ`). Amplifying shadow noise clumps or crushing shading ramps (`Fast9`'s `-0.04` to `-0.07` PQ dark-ramp bias = 50–100 JNDs!) creates harsh comic-book outlines and gritty noise — which EOTF Boost then elevates into the photopic sensitivity zone.

---

## 3. Multi-Scale Contrast & Cross-Channel Masking (ColorVideoVDP / Legge–Foley)

Following *ColorVideoVDP* (Mantiuk et al., SIGGRAPH 2024) and *Peli (1990)*:

1. **Local Band-Limited Contrast:** In spatial frequency band $b$ and opponent channel $c \in \{\text{ach}, \text{rg}, \text{vy}\}$:
   $$C_{b,c}(\mathbf{x}) = \frac{\mathcal{L}_{b,c}(\mathbf{x})}{L_{\text{bkg},b}(\mathbf{x})}, \qquad C'_{b,c}(\mathbf{x}) = C_{b,c}(\mathbf{x})\,S_{b,c}\big(\rho_b, L_{\text{bkg},b}(\mathbf{x})\big)$$
2. **Mutual & Cross-Channel Masking (`ColorVideoVDP` Eq. 9–11):**
   $$C^{\text{mm}}_{b,c}(\mathbf{x}) = \min\!\big(|C'^{\text{test}}_{b,c}(\mathbf{x})|,\, |C'^{\text{ref}}_{b,c}(\mathbf{x})|\big), \qquad C^{\text{mask}}_{b,c}(\mathbf{x}) = \sum_i k_{i,c}\,\big((C^{\text{mm}}_{b,i})^{q_c} * g_{\sigma_{\text{sp}}}\big)(\mathbf{x})$$
   $$D_{b,c}(\mathbf{x}) = \frac{|C'^{\text{test}}_{b,c}(\mathbf{x}) - C'^{\text{ref}}_{b,c}(\mathbf{x})|^p}{1 + C^{\text{mask}}_{b,c}(\mathbf{x})}, \qquad p = 2.264, \quad q_{\text{ach}} = 1.303$$
3. **Crucial Asymmetry (*Switkes et al. 1988* / *ColorVideoVDP* Fig. 9):**
   - **Busy luminance texture strongly masks sharpening artifacts** ($C^{\text{mask}} \gg 1$ in foliage/brick/fabric), whereas **smooth regions** (skies, clouds, skin, fog, walls) have $C^{\text{mask}} \approx 0$ → artifacts are completely unmasked.
   - **Chromatic contrast strongly masks achromatic luminance halos** (vivid colored objects/neons hide small luminance overshoots), **but luminance contrast does NOT mask chromatic/hue errors**! Therefore, any hue or saturation distortion introduced by sharpening is immediately visible.

---

## 4. Opponent Color Integrity (`ICtCp` & ITU-R BT.2124 $\Delta E_{\text{ITP}}$)

In BT.2020 HDR, perceptual color fidelity is standardized by Dolby `ICtCp` (ITU-R BT.2100) and $\Delta E_{\text{ITP}}$ (ITU-R BT.2124, where `1.0` ≈ 1 JND across `0.001–10,000 nits`):

$$\begin{bmatrix}L\\M\\S\end{bmatrix} = \frac{1}{4096}\begin{bmatrix}1688 & 2146 & 262\\683 & 2951 & 462\\99 & 309 & 3688\end{bmatrix}\begin{bmatrix}R\\G\\B\end{bmatrix}_{\text{lin}}, \qquad \begin{bmatrix}I\\C_T\\C_P\end{bmatrix} = \frac{1}{4096}\begin{bmatrix}2048 & 2048 & 0\\6610 & -13613 & 7003\\17933 & -17390 & -543\end{bmatrix}\begin{bmatrix}\text{PQ}(L)\\\text{PQ}(M)\\\text{PQ}(S)\end{bmatrix}$$

$$\Delta E_{\text{ITP}} = 720\sqrt{(\Delta I)^2 + (0.5\,\Delta C_T)^2 + (\Delta C_P)^2}, \qquad \Delta E_{\text{ITP,chroma}} = 720\sqrt{(0.5\,\Delta C_T)^2 + (\Delta C_P)^2}$$

**Verified finding (PQ additive vs linear ratio scaling):** Adding a uniform PQ luma delta `(R', G', B') + Δ` (guarded near pure black `origColor * 32`) produces **far lower $\Delta E_{\text{ITP,chroma}}$** than multiplying linear RGB by a constant ratio (`0.01` vs `2.36` JND on warm skin; `1.04` vs `5.14` JND on forest green; `3.99` vs `6.74` JND on vivid red neon), because `Ct` and `Cp` are linear differences of PQ-encoded cone signals where uniform additive PQ offsets approximately cancel out.

---

## 5. Intraocular Veiling Glare & Surround Polarity (Bright-on-Dark vs Dark-on-Bright)

According to the **CIE Age-Adjusted Stiles–Holladay Disability Glare Equation** (CIE 146:2002):

$$L_{\text{veil}}(\theta) \propto 10\left(1 + \left(\frac{\text{Age}}{70}\right)^4\right)\frac{E_{\text{glare}}}{\theta^2}$$

Intraocular light scatter creates a fundamental perceptual asymmetry between the two polarities of high-contrast HDR edges:
- **Dark object on bright background** (dark trees, roofs, wires, backlit palm fronds against bright sky/clouds):
  - The large bright field adapts the eye to high luminance ($100\text{–}400\text{ nits}$), where Barten sensitivity is near peak (`33–35 JND / 0.01 PQ` at `4 cpd`).
  - Both bright sky overshoot (`> hi`) and dark-side ramp crushing (`< lo`) stand out starkly against the uniform, unmasked sky background.
- **Bright emissive object on dark background** (Cyberpunk night neons, headlights, lamps, stars on `0.5–5 nit` night streets):
  - The eye is adapted to the dark surround ($L_{\text{adapt}} \ll L_{\text{neon}}$), and intraocular veiling glare naturally wraps the emissive edge in a soft physical glow.
  - Steepening the emissive edge *in-bounds* (`[lo, hi]`) and allowing controlled bright crispness on dark-surrounded emissive ridges counteracts TAA/bloom blur without reading as an artificial halo — whereas suppressing all high-contrast edges (`maxCross - minCross > 0.18`) destroys night-scene crispness.

---

## 6. Mach Bands, Curvature & Why 13-Tap Diamond Beats 3×3

Human lateral inhibition (retinal DoG) creates **Mach bands** whenever sharpening introduces overshoot at a **smooth luminance inflection point** (cylindrical tree bark, skin curvature, soft shadows, sky gradients).

A **3×3 (9-tap)** stencil cannot distinguish:
1. A genuinely blurred **2–3 px TAA edge** from an already razor-sharp **1-px HUD stroke** or a **wide 6-px soft shading ramp**, OR
2. A **dark object on a bright sky** from a **bright neon edge on a dark night street** at the exact boundary pixel.

A **13-tap diamond** (inner 3×3 + 4 radius-2 cardinal taps `pN2, pS2, pW2, pE2` in the same L1 cache neighborhood) directly measures all four missing physical quantities:

```text
                pN2 (0,-2)
                   |
        p0(-1,-1) p1(0,-1) p2(+1,-1)
                   |
pW2(-2,0)--p3(-1,0)--p4(0,0)--p5(+1,0)--pE2(+2,0)
                   |
        p6(-1,+1) p7(0,+1) p8(+1,+1)
                   |
                pS2 (0,+2)
```

1. **Two Orthogonal Retinal DoG Frequency Bands:**
   - **Fine band (`B_fine = p4 - G_1`, peak ~20–34 cpd):** recovers 1-px micro-texture & foliage detail with isotropic circular weights (`cross 4, diag 1`).
   - **Medium band (`B_med = G_1 - G_2`, peak ~8–16 cpd):** recovers wider 2-px TAA/DLSS/motion blur, applied **strictly inside `[lo, hi]`** (zero out-of-bounds halo!).
2. **Radius-2 Background Adaptation $L_{\text{adapt}}$ & Polarity:**
   - Outer ring (`pN2, pS2, pW2, pE2` + corners) sees 2 pixels into the background to separate bright-dominated skies from dark-dominated night scenes.
3. **Exact Zero-Bias Ramp & Inflection / Blur-Width Detector:**
   - Isotropic Laplacian is identically `0` on linear ramps (eliminating cel-shaded dark outlines forever).
   - Comparing 1-px inner steps against 2-px outer steps distinguishes: (a) smooth ramps/inflections (suppress overshoot), (b) already-sharp 1-px HUD/text steps (avoid ringing), (c) genuinely blurred 2-px TAA/motion edges (full in-bounds steepening), and (d) isolated 1-px fireflies (zero amplification).
4. **In-Bounds vs Out-of-Bounds Decomposition + Sub-Linear Intensity Law (`I = 0.0 → 2.0+`):**
   - `inBounds = clamp(delta, lo - p4, hi - p4)` scales strongly up to `I = 2.0+` (for Motion Boost & heavy TAA deblur) because in-bounds steepening physically cannot generate a halo.
   - `overshoot = delta - inBounds` is governed by a CSF/masking/polarity-aware soft ceiling that saturates sub-linearly above `I = 1.0`, guaranteeing halo stability at maximum slider.

---

## 7. Automated Validation Protocol (Phase 2 — Expanded to 23 Scenarios / 17 Gates)

Every candidate sharpener is evaluated automatically by [`run_benchmark.py`](run_benchmark.py) across **23 calibrated 2D HDR scenarios** spanning `I ∈ {0.0, 0.5, 1.0, 1.5, 2.0}` (both raw and post-EOTF-Boost) before any live ReShade testing. During Phase 3 iteration, the benchmark was audited and strengthened with seven real-world scenarios (`lines`, `hc_neon`, `mixed`, `checker`, `native4k` unblurred 4K natural texture, `aa_edges` exact 64× SSAA shallow/diagonal anti-aliased edges + soft TAA edge recovery, and `energy_tex` high-contrast & bright sunlit textures for DC brightness conservation + single-pixel nit-ratio bounds), **Barten (1990/1999) SQRI Perceived Sharpness (Acutance in human JNDs)**, a **multiplicative Sharpness Activity Gate** (`activity_gate = sat(mean_dSQRI / 1.00)^0.75`, guaranteeing that a do-nothing `identity` shader scores `0.0 / 100` and can never outscore a real sharpener by collecting 100% safety), and **slider responsiveness tracking** (`I = 1.0 → 1.5` for Motion Boost and `I = 1.0 → 2.0`), plus three measurement fixes:
- Switched spatial edge-energy from L1 gradient sum (which telescopes to `hi − lo` on any monotonic edge and is blind to halo-free in-bounds steepening) to **L2 RMS gradient energy**.
- Evaluated **rotational isotropy** via MAE deblurring gain on `0°` vs `45°` blurred edges.
- Excluded artificial split seams in multi-band test frames (`forest_ramp`, `skin_sky`, `banding`, `oled_chroma`) and removed an artificial `y % 4` vertical stripe from the 10-bit banding scene.

**17 hard perceptual safety & quality gates** enforce zero regressions on halos, palm canopy overshoot, smooth ramps/Mach bands, post-EOTF-Boost shadow noise grit, 10-bit banding, OLED pure-black floor, `ΔE_ITP` chroma/hue shift, fireflies, HUD ringing, checkerboard shimmer, **sub-pixel AA edge preservation**, **scene DC & single-pixel brightness stability**, vivid/white/high-contrast night neons, thin 1-px lines, real TAA/micro/motion deblurring, and **visible Barten SQRI acutance + proportional slider/Motion Boost scaling**.

---

## 8. Phase 3 Mathematical Discoveries & Final `hvs_diamond13` Architecture

Iterative validation against the HVS benchmark and live ReShade testing revealed eight mathematical insights that resolved every failure mode of prior PQ-space and neural sharpeners:

1. **True Linear-Photon 13-Tap Diamond DoG (`NeuralFastPQToLinear` 0-`pow` Optical Deconvolution):**
   - Game TAA, DLSS, bloom, and motion blur operate in **linear HDR light**, not ST.2084 PQ space. Across a `1 → 850 nit` blurred neon edge (`0.15 → 0.73 PQ`), the linear midpoint (`425 nits`) lies at `0.66 PQ` rather than `0.44 PQ`, causing a PQ-space Laplacian to invert sign on ~30% of edge pixels.
   - Worse, because ST.2084 PQ is strongly convex ($\frac{d\ln Y}{dp} \approx 10\text{–}20$ across `5–500 nits`), **any** zero-mean PQ high-pass sharpener mathematically inflates linear photon luminance by $+\frac{1}{2}(\frac{d\ln Y}{dp})^2 \operatorname{Var}(\Delta p) \approx \mathbf{+13\text{–}16\%}$ on fine midtone textures (gravel, dirt, grass, foliage), washing them out brighter than the original scene!
   - Transforming all 13 taps directly into **true linear HDR light** via the vectorized 0-`pow` rational fit `HvsFastPQToLinear4(pq)` (`NeuralFastPQToLinear`, strictly monotonic, zero `pow()` taps) and evaluating BOTH `dYIn` and `dYOv` in linear photon space achieves **100.0 / 100 Neon clarity**, boosts Deblur from `55.6 → 63.9`, and eliminates PQ-space Jensen texture brightening!

2. **Exact $O(k^6)$ Rotationally Isotropic 13-Tap Diamond DoG:**
   - Setting `G1 = 0.25·p4 + 0.60·avgC + 0.15·avgD` and `G2 = 0.15·p4 + 0.28·avgC + 0.47·avgD + 0.10·avgF` satisfies the 4th-order isotropy identity $\sum w x^4 = 3 \sum w x^2 y^2$ (`0.45 = 3×0.15` for `G1`, `1.41 = 3×0.47` for `G2`), eliminating 4th-order directional anisotropy on BOTH `bFine` and `bMed = G1 − G2` (in both PQ perception masks and linear-photon DoG).

3. **Bilateral Ridge/Valley Theorem (`R+` / `R−` Across All 6 Diamond Axes):**
   - Define the bilateral ridge height $R_+ = \max(0, \min(p_4-p_1, p_4-p_7), \dots, \min(p_4-p_{W2}, p_4-p_{E2}))$ and symmetric valley depth $R_-$ across all 4 inner axes and 2 outer radius-2 axes.
   - On **every monotonic step edge** (dark roof on bright sky, thin wire sky-side, `0°`/`45°` edges, banding staircases), $R_+ \equiv 0$ and $R_- \equiv 0$ **identically** — mathematically guaranteeing zero step-edge overshoot and zero dark halo trenches at any intensity while unlocking full out-of-bounds crest/trough recovery on blurred TAA texture, DLSS micro-detail, thin lines, and camera-pan motion bars.

4. **Exact Taylor-Series Parabolic Shading Apex Guard ($r_3 / r_5 = 0.25$):**
   - At the apex of any smooth quadratic shading curve $f(x) = -a x^2$ (cylindrical dark tree trunks, shaded skin, soft clouds), $r_3 = a$ and $r_5 = 4a \implies r_3 / r_5 = 0.25$, whereas genuine blurred textures and edges have $r_3 / r_5 \in [0.50, 1.00]$. Gating overshoot by `smoothstep(0.29, 0.45, r3 / r5)` reduces dark forest cylinder distortion from `0.0274 PQ` (`fast9`) down to **`0.0011 PQ`** at `I = 2.0` (`SkinSkyRamp = 0.0000`).

5. **Exact Artifact Selectivity & `ICtCp`-Safe Asymmetric PQ Application:**
   - **8-neighbor dot-firefly guard** (`max(p4 − max8, min8 − p4)`) zeroes isolated 1-px specular fireflies (`0.0000`) while preserving 1-px thin horizontal, vertical, and diagonal lines/hair.
   - **Flat-ring checkerboard guard** (`(|p4 − avgC|/r3) · (1 − max(maxC−minC, maxD−minD)/r3)`) zeroes 1-px foliage alpha-to-coverage shimmer (`ChkShimmer@2 = 1.00x`) with zero false positives on `45°` diagonal edges.
   - **`ICtCp`-safe asymmetric PQ application** protects OLED pure-black subpixels on `delta > 0` (`saturate(rgb * 32)`) and protects dark channels of saturated colors on `delta < 0` (`0.25 + 0.75 * saturate(rgb / max(p4, 0.08))`), cutting worst-case chromatic distortion from `4.24–19.99 JND` down to **`1.98 JND`**.

6. **Slider-Proportional Overshoot Headroom & `0.57×` Calibration:**
   - Calibrating `scaledI = 0.57 · I` matches `main @ 1.0` **exactly** (`+1.11 JND` vs `+1.11 JND`), while scaling `ov_cap` proportionally with `inten_ov = scaledI / (1 + 0.14·scaledI)` gives smooth **`1.38×` (`I = 1.5`)** and **`1.70×` (`I = 2.0`)** perceptual headroom for Motion Boost and high-intensity use.

7. **Exact 1-Pixel Sub-Pixel Anti-Aliasing Preservation Guard (`cstep = max(|p1-p7|, |p3-p5|) / r5`):**
   - On clean 1-px anti-aliased edges at any angle (`16°`, `24°`, `42°`), intermediate AA coverage pixels satisfy `cstep = 1.000` with `is_mono = 1.000`, whereas blurred TAA/DLSS/neon edges have `cstep <= 0.75`. Gating in-bounds steepening by `aa_preserve` and capping monotonic edge travel reduces clean 64× SSAA edge error **37×** (`0.3463 → 0.0094 PQ` at `I = 2.0` — **4.2× cleaner than `main_fast9`**) while improving soft AA recovery to `+45.2%`.

8. **Center-Excluded `yRing` Surround Normalization & Zero-Roundtrip Linear-Photon Conservation (`v11`):**
   - Using the center-excluded surround linear luminance `yRing = 0.33·yC + 0.55·yD + 0.12·yF` for symmetric damping (`dYIn / (1 + 0.35·|dYIn| / yRing)`), linear overshoot ceilings (`yRing · slopeG2 · ovCapPQ`), and step caps (`±0.55·yRing·min(effInI, 1.5)`), combined with symmetric bright-surface sky-block balance, per-pixel nit-ratio clamping (`[0.42×, 1.95×]`), and zero-roundtrip conversion (`LinearToPQBT2100(yNew) − LinearToPQBT2100(y4)`), eliminates real-game gravel/foliage brightening (`+16.0% → +3.6%` on Cyberpunk gravel, `+13.3% → +3.2%` on Reference grass, `+6.9% → +0.6%` on Crimson ground at `I = 2.0`) while keeping worst single-pixel nit jump at **`2.38×`** and benchmark DC shift at **`4.4%`**.

### Final 23-Scenario / 17-Gate Benchmark Leaderboard (Slider-Calibrated to `main @ 1.0`)

| Model | Total | Acut | dSQRI@1 | Deblur | Halo | Neon | Shad/Rmp | Safety | BrightStab@2 (DC / MaxPx) | Gates |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`hvs_diamond13` (v11)** | **85.4** | **75.0** | **+1.11J** | 63.9 | **96.3** | **100.0** | **94.3** | **90.5** | **4.4% / 2.38×** | **17/17** |
| `main_fast9` | 58.4 | 75.0 | +1.11J | **71.1** | 28.7 | 91.6 | 33.1 | 53.1 | 13.5% / 3.66× | 9/17 |
| `perceptual_fast9` | 45.6 | 62.5 | +0.76J | 32.2 | 60.5 | 90.0 | 33.1 | 65.3 | 12.1% / 3.66× | 8/17 |
| `hq10_pruned` | 43.0 | 52.5 | +0.80J | 42.3 | 44.0 | 40.2 | 65.4 | 65.4 | 5.1% / 1.42× | 8/17 |
| `amd_cas_pq` | 38.6 | 100.0 | +2.74J | 43.9 | 0.0 | 38.8 | 23.9 | 20.0 | 326.8% / 30.90× | 4/17 |
| `identity` (no sharpening) | 0.0 | 0.0 | +0.00J | 10.0 | 100.0 | 0.0 | 100.0 | 100.0 | 0.0% / 1.00× | 12/17 |


