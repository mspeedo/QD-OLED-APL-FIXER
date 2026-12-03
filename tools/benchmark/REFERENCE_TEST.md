# HDR Detail Restoration Benchmark

This optional quality mode compares sharpening output with a spatially supersampled reference, independently of the GPU timing benchmark.

Run with ReShade 6.8 full add-on support and matching host/add-on binaries:

    BenchmarkHost.exe --reference-test --ssaa-samples 64 --mode pq

Or use run_reference.bat. Resolution defaults to 3440x1440; override with --width and --height. The window is fixed-size. PQ and scRGB are supported; use --mode scrgb for floating-point native signal. Options --lighting daylight|sunset|night, --peak-nits and --no-balloons remain available. Spatial samples may be 16, 64 or 256 (4x4, 8x8, 16x16).

The camera and animation are fixed at time zero. AO and bloom are disabled on both paths to avoid confounding stochastic sampling and bloom filtering. The renderer samples a centered regular subpixel grid, accumulates linear scene RGB in FP32, divides by sample count and applies the same HDR peak mapping/output transfer as native TAA. The TAA path resets history and renders 192 frames of existing eight-phase Halton jitter and YCoCg variance-clipped TAA, then retains the final frame. Both are immutable pre-ReShade snapshots. The reference approximates pixel-area integration rather than fully path-traced ground truth; native-resolution material filtering and screen-space shading limit it. Check convergence with 256 samples before making strong claims.

## Capture

When the console reports Ready:

- R: view supersampled reference.
- T: view TAA input.
- U: toggle reference/TAA.
- D: show absolute luminance difference amplified 4x, capped at 200 nits (visualization only).
- K: save post-ReShade output of either reference or TAA view before overlay (unavailable in difference view). Wait for shader compilation and settle any temporal uniforms. Disable motion boost for the static test. Use one sharpening technique at a time. Requires matching add-on and effects execution.
- J: toggle artifact stress and regenerate both reference/TAA snapshots; available during generation too. The selected view is restored when ready. Each stress change starts a new capture session, with files written only on the next K.
- Mouse wheel: zoom toward cursor (1x to 16x); left-button drag pans while zoomed; Z resets.
- Escape: exit.

Zoom is a post-ReShade, nearest-neighbor inspection view. K always saves the native unzoomed signal, and reference generation, resolution and APL are unchanged. The zoom position is retained when switching R/T/U or replay images. Close the ReShade menu before using zoom controls. Matching host and add-on binaries are required.

No directory or capture is written while generating or viewing reference images. On the first K press, a new reference_YYYYMMDD_HHMMSS_PID directory is created and the immutable reference.hdrraw, taa.hdrraw and manifest.json are saved for reproducible analysis. K writes result_reference_NNN.hdrraw or result_taa_NNN.hdrraw, with independent counters. Preserve these files together; do not mix sessions. Native capture stores exact packed 10-bit PQ or FP16 scRGB pixels; alpha is ignored. Reference accumulation is FP32, but the exported signal includes the same native swap-chain quantization as TAA/sharpened captures. Signed scRGB channels are preserved.

Capture each candidate at chosen settings; rename results or supply explicit labels. Capture an identity test with effects active but no visual change to verify post-effect capture matches taa.hdrraw. If capture fails, check ReShade.log and confirm API 20 add-on loaded.

## Analyze

    py -m pip install -r requirements-reference.txt
    py analyze_reference.py reference_20261201_120000_1234

TAA captures (result_taa_*.hdrraw and legacy result_NNN.hdrraw) are analyzed automatically. Reference captures are not treated as sharpening candidates. To specify names or regions:

    py analyze_reference.py reference_20261201_120000_1234 Neural=result_taa_001.hdrraw RCAS=result_taa_002.hdrraw --roi grass,200,950,500,250 --export-npy

Use the real folder and coordinates. To test with EOTF Boost active, capture R with sharpening disabled, then T with sharpening disabled, then T with each sharpener enabled. Keep the same boost, roll-off, detail recovery, saturation and LUT settings throughout, and let APL/boost settle before each capture. Use the processed reference and processed baseline explicitly:

    py analyze_reference.py --reference result_reference_001.hdrraw --baseline result_taa_001.hdrraw reference_20261201_120000_1234 Neural=result_taa_002.hdrraw RCAS=result_taa_003.hdrraw

The analyzer requires both overrides together. The host does not lock the adaptive EOTF gain: the two source images may produce slightly different APL/gain values. Check the reported boost and raw APL, and use unboosted comparisons for isolated sharpening accuracy. X36 fused sharpening runs before EOTF boost; standalone sharpeners can run after boost. Document the order for each candidate. Optional export writes decoded float32 linear BT.2020 RGB nits arrays, without inventing precision lost in native encoding.

The analyzer writes metrics.csv and metrics.json: PQ-luminance RMSE, Gaussian high-pass (sigma 1 pixel) RMSE, mean/p95 Delta E ITP, mean and peak luminance, and overshoot/undershoot outside reference 3x3 luminance bounds. Restoration percentages measure relative error reduction vs TAA (100% perfect, negative worse). Detail contrast restoration is a secondary contrast-only metric and can exceed 100%; it does not prove correct reconstruction. Local-bound excursions can include alignment/sampling differences and are not a pure halo metric. Signed scRGB is converted to BT.2020 without clipping RGB; PQ encoding clips input to valid range. All input dimensions and native formats must match; no resize, registration or tone mapping in analyzer.

Static spatial restoration only. Temporal sequences, high-resolution convergence tests and ColorVideoVDP are separate future validation tasks, not implemented metrics. Do not compare reference-mode GPU times to the normal benchmark.

    py analyze_reference.py --self-test

## Artifact stress rig

Hidden by default. Use `--artifact-stress` to enable it at launch or J in either normal interactive or reference mode. The wire lattice and isolated HDR reflectors are sampled before spatial/temporal accumulation, so both reference and TAA use the same scene. Reference manifests record `artifact_stress`. In reference mode J resets the spatial accumulation and TAA history, regenerates both cached images, and starts a fresh capture session without writing files until K. Previously saved sessions remain intact. Check the upper-central sky at the static camera, and observe shimmer in pan mode. The test geometry is deliberately diagnostic rather than photorealistic; actual visible placement and performance require GPU testing.

## Native HDR screenshot replay

```
BenchmarkHost.exe --image "D:\HDR\CrimsonDesert.jxr"
BenchmarkHost.exe --image "D:\HDR\CrimsonDesert.jxr" --mode pq
BenchmarkHost.exe --image-folder "D:\HDR" --fps 120
BenchmarkHost.exe --bench --image "D:\HDR\CrimsonDesert.jxr"
```

Drag a JXR or HDRRAW file onto the executable to launch replay; drag a supported file or folder onto the replay window to change the playlist. Left/right switches sorted files. A running session requires the same dimensions and output encoding; launch another session for other resolutions. The client area and swap chain match the source dimensions, even if larger than the monitor. Esc exits. Home opens ReShade normally. K saves the immutable input.hdrraw and numbered post-effect result_image_NNN.hdrraw on demand, before overlay. No folder is created on launch. --bench with one screenshot uses the existing automated effect timings, case synchronization and bench_config.txt (capture disabled during automated timing).

JXR uses WIC straight floating-point RGB/RGBA formats only. Default is scRGB with signed linear BT.709 RGB (1.0 = 80 nits); direct native RGBAHalf RGB copy or WIC float conversion followed by FP16 quantization. ICC transforms are not applied; nonstandard color profiles require external conversion, and the loader warns if color metadata is present. --mode pq converts linear scRGB to BT.2020 PQ10 with explicit clipping/quantization and logs clipped pixel count. HDRRAW1 uses exact native mode/format (no conversion). The screenshot is restored via CopyResource before every Present. No landscape, TAA, tone mapping, exposure normalization, bloom, filtering or extra texture sampling by the replay host. JXR itself may be lossy; this is fidelity to the decoded screenshot, not necessarily the original game backbuffer. Static replay cannot emulate temporal/game GPU contention or prove restoration accuracy without a clean reference. Use HDR on and match the game's output encoding where possible.
