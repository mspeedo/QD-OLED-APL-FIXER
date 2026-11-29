QD-OLED EOTF Boost 3D HDR Landscape GPU Shader Benchmark
========================================================

Renders a real-time procedural 3D HDR Alpine Valley landscape (raymarched terrain,
mountain lake with animated specular glints up to ~2,200 nits, volumetric clouds,
soft terrain shadows, dark OLED crevices, and vivid sunset/foliage colors) with
looping camera panning motion — providing realistic real-game GPU load, active
motion-boost / APL transitions, and great visual inspection!

Automated benchmark tests whatever shader is placed in `Shaders\EOTF_Boost_X36.fx`
across the 8 combinations of:
  - EnableEOTFBoost:               On / Off
  - HDRSaturationPercent:          Off (100) / On (115)
  - EnableHighlightDetailRecovery: On / Off

Waits automatically for ReShade to finish compiling the shader before starting
measurement, then records exact D3D11 hardware GPU timestamps (median, mean,
p95, min, max in ms) to tab-delimited `results.txt` (using your Windows locale
decimal separator) so you can `Ctrl+A`, `Ctrl+C`, and paste directly into Excel.

Quick Start
-----------
1. Copy 64-bit ReShade (FULL ADD-ON SUPPORT build from https://reshade.me/)
   into this folder renamed as `dxgi.dll`.
2. Copy the `EOTF_Boost_X36.fx` (or `Neural_Sharpen_HDR.fx`) shader you want to
   test into the `Shaders\` subfolder.
3. Double-click `BenchmarkHost.exe` for interactive 3D HDR landscape visual
   testing & ReShade setup (120 FPS cap).
4. Double-click `run_bench.bat` to run the automated benchmark in HDR10 PQ at
   3440x1440 @ 120 FPS with continuous camera pan.

Interactive Hotkeys (BenchmarkHost.exe without --bench)
-------------------------------------------------------
  Home    Open / close ReShade overlay
  F11     Toggle borderless fullscreen
  Space   Pause / resume camera pan
  C       Cycle camera mode: Pan -> APL-Sweep -> Static
  1/2/3   Switch lighting: 1=Sunset (~16% APL), 2=Daylight (~30% APL), 3=Night (~4% APL + campfires/stars)
  T       Toggle simulated linear-HDR TAA blur (great for live sharpening A/B testing!)
  Q       Cycle raymarch quality: High -> Med -> Low

CLI Arguments for run_bench.bat
-------------------------------
  run_bench.bat [mode] [width] [height] [fps] [camera] [lighting] [quality]

Examples:
  run_bench.bat pq 3440 1440 120 pan sunset high
  run_bench.bat pq 3440 1440 120 static sunset high
  run_bench.bat pq 3440 1440 120 apl-sweep sunset high
  run_bench.bat scrgb 3440 1440 120 pan daylight high
  run_bench.bat pq 3840 2160 120 pan night medium

Extra BenchmarkHost.exe Flags (for custom CLI runs)
---------------------------------------------------
  --camera pan|apl-sweep|static   Camera motion mode (default: pan)
  --lighting sunset|daylight|night Lighting preset (default: sunset)
  --quality low|medium|high       3D terrain/cloud raymarch detail (default: high)
  --taa-blur                      Enable simulated linear-HDR TAA softness before PQ/scRGB output
  --flush-l2                      Flush 64 MB L2 cache right before ReShade (worst-case cold-VRAM test)
