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
| Contrast Recovery | Normal (fast) | Restores contrast lost during highlight compression. |
| Enable HDR Neural Sharpening | Off | Enhances fine HDR detail. |
| Sharpening Intensity | 1.0 | Controls sharpening strength when enabled. |
| Sharpening Motion Boost | 0.0 | Adds sharpening during camera pans. |
| HDR Saturation (%) | 100 | Adjusts color intensity. |

**Contrast Recovery** has three options: Off, Normal (fast), and Enhanced (slow). Enhanced preserves contrast across larger regions for natural HDR depth and highlight separation, at a higher GPU cost. Normal is the default.

Advanced controls include input mode, APL reference white, measurement rate, boost roll-off and smoothing, Color Protection and optional APL stats. The default X36 reference white and roll-off target are both 1300 nits. Color Protection is disabled by default.

## Optional features

To remove Enhanced recovery entirely, set `X36_ENHANCED_DETAIL_RECOVERY=0` in the shader's ReShade preprocessor definitions. Only Off and Normal remain available; the Enhanced textures and dispatches are compiled out. Leave it at 1 to retain all three modes.

Optional PQ HDR calibration LUT support, APL graphs and UI tooltips can be enabled through the corresponding preprocessor definitions.

## Display compatibility

The compensation curve is specific to the measured monitor. Other displays may need different calibration data; this is not a universal HDR preset. The monitor calibration section at the top of the shader contains the measured APL compensation table for adapting it to another display.
