# EOTF Boost v9.9.3 for the MSI MPG 341CQR QD-OLED X36

This ReShade shader compensates for the X36’s APL-dependent HDR dimming. It estimates average picture level (APL) with a rolling full-frame histogram and uses the monitor’s measured brightness response to set the boost. Highlight roll-off fades the added gain to zero at the target luminance (1300 nits by default), optional edge-aware bilateral highlight detail recovery preserves local highlight contrast inside the compressed roll-off shoulder, and optional fused HDR Fast neural sharpening enhances fine detail with FrameGen-safe camera-pan motion boost and perceptual anti-halo protection.

By default the shader measures one histogram phase every effect frame. At a capped measurement rate, it continues smoothing the boost in log-gain (stops) space toward the latest solved APL on every effect frame.

Enable `EOTF_Boost_1D_APL_LUT` in ReShade. **APL Input Mode** defaults to **Auto**, which detects HDR10 PQ and scRGB from ReShade’s buffer color space and bypasses the shader in SDR or unknown color spaces. You can also select **PQ Decoded Normalized** or **scRGB Normalized** manually. [Download the X36 shader](Shaders/EOTF_Boost_X36.fx).

Version 9.9.3 integrates the tested 256-thread performance candidate into the 9.9.2 perceptual anti-halo branch. The APL histogram reduction, response solver and neural motion tracking share one dispatch with independent workgroups. The horizontal highlight filter uses 128-thread groups, roll-off constants are computed in the fullscreen vertex shader, and PQ frame LUT setup is skipped outside PQ mode. The normal HDR pipeline uses six passes instead of eight (excluding optional diagnostic passes). The 9.9.2 anti-halo and pre-sharpen highlight-detail guide are retained. The combined revision requires its own GPU validation.

## Boost and color

| ReShade option | Default | What it does |
| --- | --- | --- |
| Enable EOTF Boost | On | Applies the X36 brightness compensation. You can turn it off and still use HDR neural sharpening, saturation, the calibration LUT, and the stats overlay. |
| APL Input Mode | Auto | **Auto** detects HDR10 PQ / Rec.2020 or linear scRGB / Rec.709 from ReShade’s buffer color space and bypasses the shader in SDR or unknown color spaces. Select **PQ Decoded Normalized** or **scRGB Normalized** to force a mode manually (manual selection also works when ReShade reports an unknown color space, such as an add-on custom render target). Controls how the shader reads the signal for APL, boost, and saturation. |
| APL Reference White (nits) | 1300 | Defines 100% APL. At 1300 nits, a frame averaging 130 nits has 10% raw APL. |
| Compensation Freeze APL % | 50% | Holds the measured compensation factor at the selected APL for all higher solved APL values. Set to 0 to disable the freeze. |
| Global APL Boost Strength | 0.5 | Scales the measured correction from 0 (unity gain) to 1 (full measured correction) before roll-off. |
| Boost Roll-Off Target (nits) | 1300 | Fades added boost to zero at the target so brighter source highlights keep their luminance. Set to 0 to disable roll-off. |
| Boost Roll-Off Shape | 1.25 | Higher values start easing off the boost earlier. Lower values keep the full boost farther into the highlights. |
| Enable Highlight Detail Recovery | On | Restores local highlight contrast compressed inside the **Boost Roll-Off** shoulder using an edge-aware half-resolution bilateral filter. Pixels below the roll-off knee are untouched. Its tuning constants (`HIGHLIGHT_DETAIL_RECOVERY`, `HIGHLIGHT_DETAIL_RADIUS`, `HIGHLIGHT_DETAIL_EDGE_SIGMA`) can be edited directly in the shader if needed. |
| APL Measurement Rate (Hz) | 0 | Targets 1–240 histogram phase updates per second, up to one per effect execution. Set to 0 to update one histogram phase on every effect execution. At 60 Hz the default six phases cover the screen in about 100 ms. At 120 Hz they take about 50 ms if the effect runs that often. |
| Boost Smoothing Time (s) | 0.15 | Exponential smoothing time constant in log-gain (stops) space, updated every effect frame from the wall-clock timer (63% of the stop gap in one time constant). The first measurement initializes it directly. Set to 0 to apply each measured target immediately. |
| Drop Smoothing Scale | 0.65 | Scales **Boost Smoothing Time (s)** when boost is decreasing (bright-to-dark transitions). `1.0` gives symmetric rise and fall; lower values release boost faster to prevent dark-scene flash when OLED ABL releases. |
| Enable HDR Neural Sharpening | Off | Applies lightweight 2D HDR-trained neural sharpening (**HDR Fast**, `9->4->4->1`, 56 FMAs) fused directly into the main pass before EOTF boost, with OLED pure-black, aliasing, firefly and perceptual anti-halo protection. Sharpening is bypassed when off. |
| Sharpening Intensity | 1.0 | Base stationary HDR neural sharpening strength (`0.0–2.0`). Set to `0.0` with **Sharpening Motion Boost** > 0 for pan-only sharpening. |
| Sharpening Motion Boost | 0.50 | Extra HDR neural sharpening added during camera pans using FrameGen-safe wall-clock motion tracking integrated into the APL response pass (`0.0–2.0`). Set to `0.0` to disable motion tracking completely. |
| Preserve Color by Reducing Boost | Off | Reduces brightness gain near a channel limit so saturated highlights can retain their RGB ratios. |
| HDR Saturation (%) | 100% | Adjusts color after boost and before the LUT while preserving signal luminance. 0% gives grayscale, 100% bypasses the adjustment, and increases up to 150% taper near channel limits. |
| scRGB Signal Reference (nits) | 80 | Sets the luminance represented by a linear scRGB value of 1.0 for APL, boost and saturation. The optional calibration LUT uses the standard 80-nit scRGB conversion. |
| Show APL Stats | Off | Displays raw input APL, estimated output APL, Max Raw Nits, and the active APL mode (`PQ`, `SCRGB`, `SDR`, or `UNK`). Works independently of **Enable EOTF Boost**. Max Raw Nits is the highest input pixel luminance before boost across the rows in the rolling histogram. |
| OSD Brightness | 0.5 | Adjusts the brightness of the stats overlay and debug graph. |

The neural sharpener uses built-in perceptual anti-halo protection with no separate controls, texture samples, or passes. It reuses the 3×3 luminance neighborhood to separate monotonic silhouettes (including curved edges and corners) from fine texture, then weights suppression by human halo visibility: low-saturation bright colors (grays, overcast clouds, concrete, pale and clear blue skies) trigger protection early (~20–110 nits, PQ 0.36–0.52), while vivid saturated colors rely on chromatic masking until much higher luminance (~135–620 nits, PQ 0.54–0.70), evaluated symmetrically on the local 3×3 maximum PQ luminance to avoid darkening edge ramps. Bright non-monotonic detail retains its positive sharpening residual, subject to the existing aliasing and firefly protection. All sharpening and its protection operate before boost, while Highlight Detail Recovery computes its local detail against the unsharpened input so sharpening overshoots are not double-boosted inside the roll-off shoulder.

## Optional calibration LUT

Set `PQHDRLUT_ENABLE=1` to expose these controls. Place your Rec.2020 PQ calibration file, `PQHDRLUT.cube`, in a ReShade texture search path.

| ReShade option | Default | What it does |
| --- | --- | --- |
| Enable PQ HDR LUT | On | Applies the calibration LUT after brightness and saturation adjustments. |
| LUT Input Color Space | Auto | Auto reads ReShade’s reported buffer color space and falls back to HDR10 PQ. Select **HDR10 PQ / Rec.2020** or **scRGB / linear Rec.709** to override detection for the LUT. |

## Optional per-APL boost strength

Set `PER_APL_BOOST_STRENGTH_ENABLE=1` to expose **Enable Per-APL Boost Strength** (default **On**). When enabled, each slider sets the boost strength at the named APL. The shader interpolates between adjacent settings and uses the nearest endpoint outside the 3–50% range. Turn the option off to return to **Global APL Boost Strength**.

| ReShade option | Default | ReShade option | Default |
| --- | --- | --- | --- |
| APL 3% Boost Strength | 0.40 | APL 18% Boost Strength | 0.54 |
| APL 5% Boost Strength | 0.80 | APL 22% Boost Strength | 0.50 |
| APL 7% Boost Strength | 0.90 | APL 25% Boost Strength | 0.50 |
| APL 10% Boost Strength | 0.80 | APL 35% Boost Strength | 0.50 |
| APL 14% Boost Strength | 0.65 | APL 50% Boost Strength | 0.50 |

## Optional EOTF debug graph

Set `ENABLE_APL_GRAPH=1` to expose these controls. They affect the diagnostic overlay only.

| ReShade option | Default | What it does |
| --- | --- | --- |
| Show APL EOTF Debug Graph | On | Plots the reference, measured panel response, remapped signal and predicted output curves. |
| Graph Show BT.2390-Style Reference | Off | Adds a BT.2390-style roll-off curve for comparison. |
| Graph Use Window Projection | On | Uses measured test-window data to predict the response across input levels. Turn off to examine one fixed raw APL. |
| Graph Projection Window Size | 100% Window | Selects the measured window used for projection. Choices are 100%, 50%, 25%, 15% and 10% of the screen. |
| Graph APL (%) | 50% | Sets the raw APL for the fixed-APL graph when window projection is off. |
| Graph Input Signal Limit (nits) | 0 | Caps the input signal used in graph calculations. Set to 0 to remove the cap. |
| Graph Axis Max (nits) | 1300 | Sets the upper luminance shown on both axes. |
| Graph Opacity | 0.5 | Controls how strongly the graph is drawn over the image. |
| Graph PQ-Encoded Axes | On | Uses PQ spacing to give darker values more room on the graph. Turn off for linear spacing. Labels stay in nits. |

## ReShade preprocessor definitions

| Definition | Default | What it does |
| --- | --- | --- |
| `PQHDRLUT_ENABLE` | 0 | Set to 1 to compile calibration LUT support. |
| `PQHDRLUT_SIZE` | 65 | Sets the LUT grid size per axis when LUT support is enabled. Match this to the file’s `LUT_3D_SIZE`. |
| `PQHDRLUT_FILE` | `"PQHDRLUT.cube"` | Sets the calibration LUT filename when `PQHDRLUT_ENABLE=1`. |
| `PER_APL_BOOST_STRENGTH_ENABLE` | 0 | Set to 1 to expose the ten per-APL strength sliders. |
| `ENABLE_APL_GRAPH` | 0 | Set to 1 to compile the debug graph and its rendering passes. |
| `ENABLE_UI_TOOLTIPS` | 0 | Set to 1 to show descriptions when hovering over controls. |
| `ALLOW_SDR_MANUAL_OVERRIDE` | 0 | When 0, strips HDR compute and pixel passes at compile time in confirmed SDR (`BUFFER_COLOR_SPACE == 1`) and keeps only the lightweight SDR OSD pass (full pipeline stays compiled for HDR and unknown color spaces). Set to 1 to keep the full pipeline compiled in confirmed SDR as well for manual PQ/scRGB override. |
| `APL_FULLFRAME_ROLLING_PHASES` | 6 | Refreshes one of six interleaved groups of image rows per APL measurement. Set to 0 to refresh the entire histogram at every measurement. More phases spread the work over more executions. |

## Measured PQ EOTF

X36 in Peak 1300 nits mode with default shader settings and a 100% window.

<img width="914" height="739" alt="Measured PQ EOTF tracking on the X36 with a 100% window" src="https://github.com/user-attachments/assets/250e1214-2ff3-4aea-88d1-1a9f51f97249" />
