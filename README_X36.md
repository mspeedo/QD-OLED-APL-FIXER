# EOTF Boost v10.0 for the MSI MPG 341CQR QD-OLED X36

This ReShade shader compensates for the X36’s HDR brightness dimming, improving brightness accuracy while preserving highlight detail. It also offers optional HDR neural sharpening with built-in anti-halo protection, saturation adjustment and support for a custom HDR calibration LUT.

## Getting started

[Download the X36 shader](Shaders/EOTF_Boost_X36.fx), place it in your ReShade shader folder and enable `EOTF_Boost_1D_APL_LUT` in ReShade.

Under **Advanced**, leave **APL Input Mode** on **Auto** for HDR10 or scRGB. The shader is calibrated for the X36’s Peak 1300 nits mode.

## Main controls

| ReShade option | Default | What it does |
| --- | --- | --- |
| Enable EOTF Boost | On | Compensates for HDR brightness dimming. Other features remain available when boost is disabled. |
| APL Freeze (%) | 50% | Stops increasing the compensation above the selected APL. Set to 0 to disable the freeze. |
| Boost Strength | 0.5 | Adjusts brightness compensation from 0 (none) to 1 (full). |
| Highlight Detail Recovery | Standard | Off: disables recovery. Standard: original single-scale recovery. Enhanced: multiscale recovery with bright-edge halo protection. |
| Enable HDR Neural Sharpening | Off | Enhances fine HDR detail with built-in protection against halos and sharpening artifacts. |
| Sharpening Intensity | 1.0 | Adjusts normal sharpening strength from 0.0 to 2.0. |
| Sharpening Motion Boost | 0.0 | Adds extra sharpening during camera pans to reduce perceived motion blur. Set to 0.0 to disable motion tracking. |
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

## Optional calibration LUT

Set `PQHDRLUT_ENABLE=1` in ReShade’s preprocessor definitions to expose the controls under **Advanced**. Place your Rec.2020 PQ calibration file, `PQHDRLUT.cube`, in a ReShade texture search path.

| ReShade option | Default | What it does |
| --- | --- | --- |
| Enable PQ HDR LUT | On | Applies your HDR calibration LUT. |
| LUT Input Color Space | Auto | Automatically detects the HDR input format. Select HDR10 PQ / Rec.2020 or scRGB / linear Rec.709 to override it. |

## Optional per-APL boost strength

Set `PER_APL_BOOST_STRENGTH_ENABLE=1` to expose individual boost strength sliders under **Advanced** for different scene brightness levels. **Enable Per-APL Boost Strength** defaults to **On**. Turn it off to use the global boost strength instead.

| ReShade option | Default | ReShade option | Default |
| --- | --- | --- | --- |
| APL 3% Boost Strength | 0.40 | APL 18% Boost Strength | 0.54 |
| APL 5% Boost Strength | 0.80 | APL 22% Boost Strength | 0.50 |
| APL 7% Boost Strength | 0.90 | APL 25% Boost Strength | 0.50 |
| APL 10% Boost Strength | 0.80 | APL 35% Boost Strength | 0.50 |
| APL 14% Boost Strength | 0.65 | APL 50% Boost Strength | 0.50 |

## Optional EOTF debug graph

Set `ENABLE_APL_GRAPH=1` to expose the diagnostic graph controls under **Advanced**. These settings do not affect the image processing.

| ReShade option | Default | What it does |
| --- | --- | --- |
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
| `PQHDRLUT_ENABLE` | 0 | Enables optional HDR calibration LUT support. |
| `PQHDRLUT_SIZE` | 65 | Match to the calibration LUT's `LUT_3D_SIZE`. |
| `PQHDRLUT_FILE` | `"PQHDRLUT.cube"` | Sets the calibration LUT filename. |
| `PER_APL_BOOST_STRENGTH_ENABLE` | 0 | Enables individual APL boost strength sliders. |
| `ENABLE_APL_GRAPH` | 0 | Enables the optional debug graph. |
| `ENABLE_UI_TOOLTIPS` | 0 | Enables descriptions when hovering over controls. |
| `ALLOW_SDR_MANUAL_OVERRIDE` | 0 | Allows manual HDR input selection even if ReShade reports SDR. |
| `APL_FULLFRAME_ROLLING_PHASES` | 6 | Adjusts the balance between brightness measurement responsiveness and performance. Set to 0 for full-frame measurements. |

## Measured PQ EOTF

X36 in Peak 1300 nits mode with default shader settings and a 100% window.

<img width="914" height="739" alt="Measured PQ EOTF tracking on the X36 with a 100% window" src="https://github.com/user-attachments/assets/250e1214-2ff3-4aea-88d1-1a9f51f97249" />
