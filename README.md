# EOTF Boost for QD-OLED — X36

Based on the original [QD-OLED-APL-FIXER](https://github.com/DespairArdor/QD-OLED-APL-FIXER) by **DespairArdor**.

This HDR ReShade shader compensates for brightness limiting in **Peak 1000 / High Brightness mode**. The X36 shader is calibrated to measured behavior of the **MSI MPG 341CQR QD-OLED X36**.

## Getting started

Use ReShade 6.0 or newer. Copy [EOTF_Boost_X36.fx](Shaders/EOTF_Boost_X36.fx) into the ReShade shader search path, enable its technique, and use your display's Peak 1000 HDR mode. Leave APL Input Mode on Auto unless manual PQ or scRGB selection is necessary.

## Main controls

| Control | Default | Purpose |
| --- | --- | --- |
| Enable EOTF Boost | On | Compensates for APL-dependent brightness loss. |
| APL Freeze (%) | 50 | Holds compensation constant above the selected APL. |
| Boost Strength | 0.5 | Adjusts brightness compensation. |
| ABL Linearization | 0.0 | Straightens the steep low-APL OLED ABL drop for more linear compensation vs. APL. |
| Contrast Recovery | Basic (fast) | Restores contrast lost during highlight compression. |
| Enable HDR Neural Sharpening | Off | Enhances fine HDR detail. |
| Sharpening Intensity | 1.0 | Controls sharpening strength when enabled. |
| Sharpening Motion Boost | 0.0 | Adds sharpening to moving regions during camera pans. |
| HDR Saturation (%) | 100 | Adjusts color intensity. |

**Contrast Recovery** offers Off and Basic (fast) by default. Advanced (slow) is an optional mode that preserves contrast across larger regions for natural HDR depth and highlight separation, at a higher GPU cost.

Advanced controls include input mode, APL reference white, measurement rate, boost roll-off and smoothing, Color Protection and optional APL stats. The default X36 reference white and roll-off target are both 1300 nits. Color Protection is disabled by default.

## Optional features

Advanced recovery is compiled out by default. To enable it, set `ADVANCED_CONTRAST_RECOVERY=1` in the shader's ReShade preprocessor definitions.

| Preprocessor value | Available modes | Recovery default |
| --- | --- | --- |
| 0 (default) | Off, Basic (fast) | Basic (fast) |
| 1 | Off, Advanced (slow) | Advanced (slow) |

Only the selected recovery pipeline is compiled: enabling Advanced removes the Basic bilateral passes and textures. Off remains available in either configuration. Existing presets retain Off or an enabled recovery selection; nonzero legacy selections use the compiled recovery mode.

Optional PQ HDR calibration LUT support, APL graphs and UI tooltips can be enabled through the corresponding preprocessor definitions.

## Display compatibility

The compensation curve is specific to the measured monitor. Other displays may need different calibration data; this is not a universal HDR preset. The monitor calibration section at the top of the shader contains the measured APL compensation table for adapting it to another display.
