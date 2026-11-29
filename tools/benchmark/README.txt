QD-OLED EOTF Boost 3D HDR Landscape GPU Shader Benchmark
========================================================

Renders a real-time D3D11 rasterized 3D HDR Alpine Valley landscape:
  - 384x384 (295k tris) alpine valley terrain with 512x512 16x-anisotropic PBR textures & tri-planar granite cliffs
  - 3,200 instanced multi-species 3D trees (1,400 broadleaf oak/maple with ~7,500 individual leaves/tree + 1,800 alpine spruce conifers with ~47,000 needles/tree, 3D branching trunks/limbs, alpha-coverage-preserved mips, spherical crown lighting & backlit SSS)
  - Ultra-dense 2-tier wind-swept meadow grass (140,000 foreground 9-blade curved 3D grass & wildflower clumps + 160,000 mid-range multi-blade meadow cards)
  - 650 instanced sculpted mossy granite boulders along cliffs, meadows & shoreline
  - 4096x4096 directional shadow map with 12-tap rotated Poisson-disk PCF dappled leaf shadows
  - Depth-aware animated alpine lake (turquoise shallows, shoreline foam, Fresnel sky reflections & ~2,200 nit sun glints)
  - HDR sky dome with volumetric clouds, sun shafts (god rays), night stars + lakeside campfires
  - Real Halton(2,3) depth-reprojected YCoCg TAA (Karis tone-weighted 3x3 variance clipping — clean foliage AA + genuine TAA motion softness for sharpening testing!)
  - 1/4-res separable HDR bloom + ST.2084 HDR10 PQ / linear scRGB / ACES SDR output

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
  T       Toggle real Halton depth-reprojected TAA (ON/OFF — great for live sharpening A/B testing!)
  B       Toggle 1/4-res HDR Bloom (ON/OFF)
  Q       Cycle scene density & cloud quality: High (3,200 multi-species trees / 300k grass clumps) -> Med -> Low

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
  --quality low|medium|high       Tree/grass instance density & cloud steps (default: high)
  --no-taa                        Disable Halton depth-reprojected TAA
  --no-bloom                      Disable 1/4-res separable HDR bloom
  --flush-l2                      Flush 64 MB L2 cache right before ReShade (worst-case cold-VRAM test)
