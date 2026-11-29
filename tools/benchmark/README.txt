QD-OLED EOTF Boost 3D HDR Landscape GPU Shader Benchmark
========================================================

Renders a real-time native-DPI D3D11 rasterized 3D HDR Alpine Valley landscape:
  - Per-Monitor-V2 DPI aware (true 1:1 native 3440x1440 / 4K rendering with zero blurry Windows scaling)
  - 512x512 (524k tris) eroded alpine terrain with jagged granite peaks, stepped cliff strata, dual-scale 1024x1024 tri-planar cliff/scree/snow-gully textures, and 2,200 instanced 3D boulders & mountain crag rocks
  - ~2,740 instanced multi-species 2-LOD real 3D trees (NO crossing 2D sprite blobs!):
      * Hero/Mid Broadleaf: 307 real 3D branches + ~10,800 REAL INDIVIDUAL 3D CURVED LEAVES per tree (each mapped to a crisp 512x512 serrated veined leaf albedo + 3D normal/cuticle map with independent 3D tilt, hue, wind flutter & GGX glints)
      * Far Broadleaf: 54 real 3D branches + ~2,800 real individual 3D leaves per tree
      * Hero/Mid Conifers: 273 real 3D boughs + compact 3D volumetric bottle-brush needle sprigs extending up into rocky mountain foothills
  - Ultra-dense 3-tier wind-swept meadow grass (420,000 clumps across near 3D blades, mid & far 1024x1024 normal-mapped hillside cards with dielectric GGX sun highlights)
  - 2-Cascade Directional Shadow Maps:
      * Cascade 0 (4096x4096, ~1.1cm/texel): ALL 135k foreground 3D grass clumps (1.2M swaying blades!), real 3D leaf trees, boulders & terrain cast real-time shadows
      * Cascade 1 (4096x4096): full 290m mountain amphitheater, valley outcrops & all trees
  - Real-time Screen-Space Ray-Traced GTAO (Ground Truth Ambient Occlusion) + 16-Step Screen-Space Ray-Traced Sun Contact Shadows + Depth-Aware Bilateral Blur
  - High-contrast OLED HDR lighting, depth-aware alpine lake water, HDR volumetric sky/clouds, sun shafts, 5-tap Catmull-Rom TAA & 1/4-res HDR bloom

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
  O       Toggle Screen-Space Ray-Traced GTAO + Sun Contact Shadows (ON/OFF)
  B       Toggle 1/4-res HDR Bloom (ON/OFF)
  Q       Cycle scene density & cloud quality: High (3,300 300-branch trees / 420k grass clumps) -> Med -> Low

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
  --no-ao                         Disable Screen-Space Ray-Traced GTAO + Contact Shadows
  --no-bloom                      Disable 1/4-res separable HDR bloom
  --flush-l2                      Flush 64 MB L2 cache right before ReShade (worst-case cold-VRAM test)
