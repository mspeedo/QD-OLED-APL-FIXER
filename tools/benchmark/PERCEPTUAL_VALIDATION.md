# X36 perceptual validation pilot

This is an offline, static evaluator for native HDRRAW1 captures from the existing reference/replay benchmark. It does not change the benchmark executable, shader, bridge permissions, or upload images.

## Install / validate

    py -m pip install -r requirements-perceptual.txt
    py analyze_perceptual.py --self-test

Optional ColorVideoVDP: install a suitable PyTorch CUDA build first, then `py -m pip install cvvdp==0.5.7`. The optional model uses BT.2020 PQ and an explicitly provisional 34-inch 3440x1440 display at 0.75 m, 1300 nits peak, 10 lux. Edit perceptual_config/display_models.json for the actual viewing conditions. It is not yet a fitted APL-dependent X36 display model. See https://github.com/gfxdisp/ColorVideoVDP.

## First experiment: enhanced highlight recovery

Use a single static JXR/HDRRAW replay, not live game motion. K saves input.hdrraw and result_image_NNN.hdrraw. Keep boost, roll-off, saturation, LUT, input and sharpening constant (sharpening OFF initially), let APL settle, and capture:

1. Off (boost ON, detail recovery OFF): baseline.
2. Standard (Fast).
3. Enhanced original: fine +/− 1/1, coarse +/− .5/.5.
4. Enhanced asymmetric: .75/1.25, 0/1.
5. Enhanced darkening-only: 0/1.25, 0/1.

    py analyze_perceptual.py --source input.hdrraw --baseline result_image_001.hdrraw --candidate Fast=result_image_002.hdrraw --candidate Original=result_image_003.hdrraw --candidate Asymmetric=result_image_004.hdrraw --candidate DarkOnly=result_image_005.hdrraw --maps

Run from the script folder with full paths if needed. Add --cvvdp for optional CUDA inference and --device cpu for CPU. An independently specified --ideal HDRRAW is used for ColorVideoVDP only; otherwise JOD is explicitly relative to a synthesized proxy, not human preference. Use the same dimensions, format, scene and settings. Do not mix capture sessions.

## Output / interpretation

metrics.json / metrics.csv: separate bright/dark plateau halo excursion, raw signed edge changes, 1/2/4/8 pixel detail-band error and restoration relative to the baseline, and low-frequency brightness change. Optional maps are local NPZ arrays, not images sent over a network. Pareto candidates are non-dominated across diagnostic objectives, not a final preference ranking. Missing mask coverage is null and excludes automatic ranking. Baseline is included as a control.

The proxy preserves the baseline low-frequency PQ luminance while substituting source spatial detail; it is not a mathematically unique ideal or a validated human-vision model. It can misclassify legitimate edges. PQ code differences are not JNDs. ColorVideoVDP is optional and its result is reference-dependent. Report both raw plateau changes and excess beyond the proxy. The pilot has no temporal metric, no automatic capture, no APL-dependent physical model or parameter optimizer yet. Validate ranking against human comparisons and multiple scenes before optimizing, use independent holdout scenes and report tradeoffs. In future, use measured panel EOTF/APL data and absolute emitted light, and automate capture locally with explicit opt-in rather than broadening the live bridge permissions.

## Synthetic test

The self-test checks identity, injected positive/negative edge artifacts, recovery of a blurred textured region and non-finite handling. It does not validate real-world visual preference.
