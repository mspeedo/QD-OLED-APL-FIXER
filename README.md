# EOTF Boost v10.0 for the MSI MPG 341CQR QD-OLED X36

Based on the original [QD-OLED-APL-FIXER](https://github.com/DespairArdor/QD-OLED-APL-FIXER) by **DespairArdor**.

This ReShade shader compensates for the X36’s HDR brightness dimming, improving brightness accuracy while preserving highlight detail. It also offers optional HDR neural sharpening with built-in anti-halo protection, saturation adjustment and support for a custom HDR calibration LUT.

## Getting started

[Download the X36 shader](Shaders/EOTF_Boost_X36.fx), place it in your ReShade shader folder and enable `EOTF_Boost_1D_APL_LUT` in ReShade.

Under **Advanced**, leave **APL Input Mode** on **Auto** for HDR10 or scRGB. The shader is calibrated for the X36’s Peak 1300 nits mode.

## Requirements

- **ReShade**: **6.0 or newer** (required for `__FILE_NAME_HASH__` automatic texture isolation and compute shaders; latest 6.x recommended).
- **Graphics API**: **Direct3D 11** (`D3D_FEATURE_LEVEL_11_0` with typed UAV load support for `R32I`, `RGBA16F`, `RGBA32F`; strictly ≤ 8 UAV slots per pass), **Direct3D 12**, **Vulkan**, or **OpenGL 4.3+**. Direct3D 9 and 10 are not supported.
- **GPU**: Modern compute-capable GPU with typed UAV loads (NVIDIA GeForce GTX 900 / Maxwell or newer, AMD Radeon RX 400 / GCN or newer, Intel Arc / Gen9+ or newer).
- **HDR Output**: Windows HDR enabled with the game outputting **HDR10 (PQ)** or **scRGB**. SDR output is automatically bypassed unless `SDR_MANUAL_OVERRIDE=1` is set.

## Main controls

| ReShade option | Default | What it does |
| --- | --- | --- |
| Enable EOTF Boost | On | Compensates for HDR brightness dimming. Other features remain available when boost is disabled. |
| APL Freeze (%) | 50% | Stops increasing the compensation above the selected APL. Set to 0 to disable the freeze. |
| Boost Strength | 0.5 | Adjusts brightness compensation from 0 (none) to 1 (full). |
| ABL Linearization | 0.0 | Straightens the steep low-APL (3–10%) OLED ABL drop so remaining dimming decreases more linearly with APL up to APL Freeze. |
| Contrast Recovery | Basic (fast) | Off: disables recovery. Basic (fast): single-scale edge-aware bilateral recovery. Advanced (slow): optional temporal multigrid recovery for larger-scale HDR depth and highlight separation (requires `ADVANCED_CONTRAST_RECOVERY=1`). |
| Enable HDR Neural Sharpening | Off | Enhances fine HDR detail with built-in protection against halos and sharpening artifacts. |
| Sharpening Intensity | 1.0 | Adjusts base stationary sharpening strength from 0.0 to 2.0. |
| Sharpening Motion Boost | 0.0 | Adds extra sharpening to moving regions during camera pans to counteract motion blur. Set to 0.0 to disable motion tracking completely. |
| HDR Saturation (%) | 100% | Adjusts color saturation from 50% to 150%. 100% keeps the original saturation. |

## Advanced

The Advanced category is collapsed by default.

| ReShade option | Default | What it does |
| --- | --- | --- |
| APL Input Mode | Auto | Automatically detects HDR10 or scRGB. Select PQ Decoded Normalized or scRGB Normalized to override detection. |
| APL Reference White (nits) | 1300 | Sets the reference brightness for average picture level (APL). |
| APL Measurement Rate (Hz) | 0 | Controls how often brightness is measured. Set to 0 for automatic updates on every effect frame. |
| Boost Roll-Off Target (nits) | 1300 | Gradually reduces boost near the target brightness to preserve bright highlights. Set to 0 to disable roll-off. |
| Boost Roll-Off Shape | 1.25 | Higher values reduce boost earlier in bright highlights. |
| Boost Smoothing Time (s) | 0.15 | Controls how gradually the brightness boost changes. Set to 0 for immediate adjustment. |
| Boost Drop Smoothing Scale | 0.65 | Lower values reduce boost more quickly during bright-to-dark transitions. |
| Color Protection | Disabled | Disabled leaves color protection off. Preserve Color by Reducing Boost reduces boost when necessary to preserve saturated highlight colors. |
| scRGB Signal Reference (nits) | 80 | Sets the reference brightness for scRGB input. |
| Show APL Stats | Off | Displays input and estimated output APL, peak input brightness and the active input mode. |
| OSD Brightness | 0.5 | Adjusts the brightness of the stats overlay and debug graph. |

## Optional Advanced Contrast Recovery

Advanced recovery is compiled out by default. Set `ADVANCED_CONTRAST_RECOVERY=1` in ReShade’s preprocessor definitions to compile **Advanced (slow)** instead of **Basic (fast)** (the unused recovery pipeline is compiled out to keep runtime overhead minimal).

| Preprocessor value | Available modes | Recovery default |
| --- | --- | --- |
| `0` (default) | Off, Basic (fast) | Basic (fast) |
| `1` | Off, Advanced (slow) | Advanced (slow) |

## Optional calibration LUT

Set `PQHDRLUT_ENABLE=1` in ReShade’s preprocessor definitions to expose the controls under **Advanced**. Place your Rec.2020 PQ calibration file, `PQHDRLUT.cube`, in a ReShade texture search path.

| ReShade option | Default | What it does |
| --- | --- | --- |
| Enable PQ HDR LUT | On | Applies your HDR calibration LUT. |
| LUT Input Color Space | Auto | Automatically detects the HDR input format. Select HDR10 PQ / Rec.2020 or scRGB / linear Rec.709 to override it. |

## Optional EOTF debug graph & motion mask

Set `APL_DEBUG_GRAPHS=1` to expose the diagnostic graph controls under **Advanced** (plus **Show Motion Boost Mask (Debug)** under Main controls for visualizing regional Motion Boost). These settings do not affect image processing unless enabled.

| ReShade option | Default | What it does |
| --- | --- | --- |
| Show Motion Boost Mask (Debug) | Off | Overlays the regional motion boost mask on screen for tuning Motion Boost. |
| Show APL EOTF Debug Graph | On | Displays the HDR brightness response graph. |
| Graph Show BT.2390-Style Reference | Off | Shows an additional reference curve for comparison. |
| Graph Use Window Projection | On | Shows the predicted response for the selected test window size. Turn off to use a fixed APL. |
| Graph Projection Window Size | 100% Window | Selects the test window size (100%, 50%, 25%, 15% or 10%). |
| Graph APL (%) | 50% | Selects the APL when window projection is disabled. |
| Graph Input Signal Limit (nits) | 0 | Limits the input brightness shown in the graph. Set to 0 for no limit. |
| Graph Axis Max (nits) | 1300 | Sets the upper brightness limit of the graph axes. |
| Graph Opacity | 0.5 | Adjusts graph opacity. |
| Graph PQ-Encoded Axes | On | Gives darker brightness levels more room on the graph. |

## ReShade preprocessor definitions

| Definition | Default | What it does |
| --- | --- | --- |
| `ADVANCED_CONTRAST_RECOVERY` | 0 | Compiles Advanced (slow) multigrid contrast recovery instead of Basic (fast). |
| `PQHDRLUT_ENABLE` | 0 | Enables optional HDR calibration LUT support. |
| `PQHDRLUT_SIZE` | 65 | Match to the calibration LUT's `LUT_3D_SIZE`. |
| `PQHDRLUT_FILE` | `"PQHDRLUT.cube"` | Sets the calibration LUT filename. |
| `APL_DEBUG_GRAPHS` | 0 | Enables the optional EOTF debug graph and Motion Boost mask overlay. |
| `UI_TOOLTIPS_ENABLE` | 0 | Enables descriptions when hovering over controls. |
| `SDR_MANUAL_OVERRIDE` | 0 | Allows manual HDR input selection even if ReShade reports SDR. |
| `APL_FULLFRAME_ROLLING_PHASES` | 6 | Adjusts the balance between brightness measurement responsiveness and performance. Set to 0 for full-frame measurements. |

## Performance

Measured on an **RTX 4080** at **3440×1440 HDR (PQ)** with **DLSS Quality + 2× Frame Generation** (**vs. 124 FPS baseline with ReShade effects disabled**; ReShade Configuration Mode, 5 passes Basic / 8 passes Advanced). Actual FPS impact scales with GPU, resolution, and frame rate (higher FPS = larger absolute FPS delta for the same GPU time; lower FPS = smaller FPS delta).

| Feature | Added GPU time | Added FPS cost (vs. 124 FPS) |
| --- | :---: | :---: |
| ReShade + shader base overhead (bypass) | ~0.06 ms | ~2.7% (~3.3 FPS) |
| Enable EOTF Boost | +0.07 ms | ~0.8% (~0.9 FPS) |
| Contrast Recovery: Basic (fast) | +0.03 ms | ~0.3% (~0.4 FPS) |
| Contrast Recovery: Advanced (slow) | +0.12 ms | ~1.3% (~1.6 FPS) |
| Enable HDR Neural Sharpening | +0.05 ms | ~0.8% (~0.9 FPS) |
| Sharpening Motion Boost (> 0) | +0.004–0.010 ms | <0.5% (<0.7 FPS) |
| HDR Saturation (≠ 100%, with Boost On) | +0.02 ms | ~0.3% (~0.3 FPS) |
| HDR Saturation (≠ 100%, with Boost Off) | +0.05 ms | ~0.6% (~0.7 FPS) |
| **Default settings total (Boost On + Basic recovery)** | **~0.17 ms** | **~3.7% (~4.6 FPS)** |
| **Worst-case total (Boost + Advanced + Sharpening + Saturation)** | **~0.33 ms** | **~5.6% (~7.0 FPS)** |

*Note: Enabling ReShade **Performance Mode** further reduces runtime overhead slightly once your settings are finalized.*

## Measured PQ EOTF

X36 in Peak 1300 nits mode with default shader settings and a 100% window.

<img width="914" height="739" alt="Measured PQ EOTF tracking on the X36 with a 100% window" src="https://github.com/user-attachments/assets/250e1214-2ff3-4aea-88d1-1a9f51f97249" />
