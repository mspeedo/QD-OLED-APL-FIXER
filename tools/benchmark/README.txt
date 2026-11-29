QD-OLED EOTF Boost 3D HDR Landscape GPU Shader Benchmark
========================================================

Renders a real-time native-DPI D3D11 rasterized 3D HDR Alpine Valley landscape:
  - Per-Monitor-V2 DPI aware (true 1:1 native 3440x1440 / 4K rendering with zero blurry Windows scaling)
  - 512x512 (524k tris) eroded alpine terrain with jagged granite peaks, stepped cliff strata, three-scale 1024x1024 tri-planar cliff/scree/snow-gully textures, and embedded 3D boulders and sparse shelf scree
  - Up to ~925 instanced 2-LOD real 3D broadleaf leaf trees (50% of generated instances per LOD) (NO conifers, NO crossing 2D sprite blobs!):
      * Hero/Mid Broadleaf: 307 real 3D branches + ~10,800 REAL INDIVIDUAL 3D CURVED LEAVES per tree (each mapped to a crisp 512x512 serrated veined leaf albedo + 3D normal/cuticle map with independent 3D tilt, hue, wind flutter & GGX glints)
      * Far Broadleaf: 54 real 3D branches + ~2,800 real individual 3D leaves per tree
  - Deterministic size-aware tree spacing across both LODs: at least 4.25 m between trunks, or 72% of both measured crown radii plus 0.15 m, whichever is larger. Hand-placed foreground trees have priority; overlapping groups are thinned without moving retained trees.
  - Ultra-dense 3-tier wind-swept meadow grass (420,000 clumps across near 3D blades, mid & far 1024x1024 normal-mapped hillside cards with dielectric GGX sun highlights)
  - 2-Cascade Directional Shadow Maps:
      * Cascade 0 (4096x4096, ~1.1cm/texel): ALL 135k foreground 3D grass clumps (1.2M swaying blades!), real 3D leaf trees, boulders & terrain cast real-time shadows
      * Cascade 1 (8192x8192, 4096 fallback): full 290m mountain amphitheater, valley outcrops & all trees; tighter foliage bias and sharper filtering
  - Real-time Screen-Space Ray-Traced GTAO (Ground Truth Ambient Occlusion) + 16-Step Screen-Space Ray-Traced Sun Contact Shadows + Depth-Aware Bilateral Blur
  - Daylight/sunset shadows use material-colored indirect skylight and subtle ground bounce; less aggressive compounded ambient occlusion preserves canopy and grass detail without lifting the output black level. Night, direct sunlight, shadow maps, specular BRDF and peak mapping are unchanged.
  - High-contrast OLED HDR lighting, depth-aware alpine lake water, HDR volumetric sky/clouds, clear air without distance fog or artificial sun shafts, 5-tap Catmull-Rom TAA & 1/4-res HDR bloom
  - Mountain rise reduced by 20%; left-hand mountain replaced by low rolling foothills (90% reduction above 3 m in the fully opened region) to expose more bright sky. The right-hand mountain, lake basin and foreground meadow are retained. A gentle additional 1.2-3.2 m left shoulder (tapered by terrain masks) restores relief without closing the skyline.
  - A continuous distant granite range spans the left skyline, joining the original massif (x=-103 m, z=112 m) with outer-left and inner-left ridges using a smooth terrain envelope. The existing 25-45 m peak-rise scale, central meadow and foreground remain open. It uses the same detailed rock material and continuous terrain geometry, without protruding rock instances.
  - Static daylight is the default in interactive and automated mode. Other camera and lighting presets remain selectable.
  - Steep cliff faces use continuous eroded terrain and three-scale rock strata rather than protruding boulder instances. Small scree is restricted to stable shelves, with footprint support checks and deeper embedding.
  - Camera vertical FOV widened to 57.3 degrees (all camera modes); nearest visible left foreground hero tree removed to open the sunlit meadow.
  - Front mountain replaced by rolling grass foothills with three-scale terrain detail and expanded far grass coverage; right-hand ridge retained.
  - Up to 24,000 fully geometric instanced wildflowers (white daisies, yellow buttercups, violet-blue alpine flowers plus saturated red, orange and blue variants), with tapered stems, folded leaves, cupped petals, wind animation, GGX highlights and both shadow cascades. Flower stem heights follow the existing grass LOD height bands (approximately 0.78-1.08 m near, 1.02-1.38 m mid, 1.38-1.83 m far), with smooth spatial transitions. Bloom diameter remains at the smaller previous scale; only the stems are raised. Quality presets reduce population consistently.
  - HDR stress features: bright granular snow with wind-sculpted relief, sparse blade-UV dew glints, multi-scale water reflection glints, saturated flower variants and enhanced cloud silver linings. All remain part of the natural scene; no additional draw calls.
  - World-space 3D cumulus density with fine edge erosion, Beer-Lambert extinction, sunlight ray-marched cloud self-shadowing, directional scattering and coherent water reflections.
    Sky view/light samples by quality: Low 16/3, Medium 32/5, High 48/8. Water uses reduced sample counts.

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
  1/2/3   Switch lighting: 1=Sunset, 2=Daylight, 3=Night (campfires/stars; APL varies with camera and peak)
  T       Toggle real Halton depth-reprojected TAA (ON/OFF — great for live sharpening A/B testing!)
  O       Toggle Screen-Space Ray-Traced GTAO + Sun Contact Shadows (ON/OFF)
  B       Toggle 1/4-res HDR Bloom (ON/OFF)
  Q       Cycle scene density & cloud quality: High (up to ~925 trees / 420k grass clumps; 48-step clouds) -> Med -> Low

CLI Arguments for run_bench.bat
-------------------------------
  run_bench.bat [mode] [width] [height] [fps] [camera] [lighting] [quality] [peak_nits]

Examples:
  run_bench.bat pq 3440 1440 120 pan sunset high
  run_bench.bat pq 3440 1440 120 static sunset high
  run_bench.bat pq 3440 1440 120 apl-sweep sunset high
  run_bench.bat scrgb 3440 1440 120 pan daylight high
  run_bench.bat pq 3840 2160 120 pan night medium
  run_bench.bat pq 3440 1440 120 pan daylight high 1600

Extra BenchmarkHost.exe Flags (for custom CLI runs)
---------------------------------------------------
  --peak-nits 100..10000          HDR output peak in nits (default: 1300; PQ and scRGB only)
  --camera pan|apl-sweep|static   Camera motion mode (default: static)
  --lighting sunset|daylight|night Lighting preset (default: daylight)
  --quality low|medium|high       Tree/grass instance density & cloud steps (default: high)
  --no-taa                        Disable Halton depth-reprojected TAA
  --no-ao                         Disable Screen-Space Ray-Traced GTAO + Contact Shadows
  --no-bloom                      Disable 1/4-res separable HDR bloom
  --flush-l2                      Flush 64 MB L2 cache right before ReShade (worst-case cold-VRAM test)


HDR Peak Mapping
----------------
The default HDR output peak is 1300 nits, for both interactive and automated runs.
For example: BenchmarkHost.exe --mode pq --peak-nits 1600
The peak is a ceiling on the brightest linear RGB channel, not a forced exposure.
Peak mapping is applied after scene lighting, materials, TAA and bloom. The final
HDR pass leaves pixels at or below 80% of the requested peak unchanged and maps
higher values through a smooth hue-preserving shoulder to the target peak at
10000 source nits. RGB ratios remain unchanged; absolute highlight brightness
and contrast above the knee are necessarily compressed. Source values above
10000 nits share the same output ceiling. PQ remains absolute ST.2084 (10000-nit
reference); scRGB remains 80 nits per unit. SDR output is unchanged. HDR10
10-bit quantization may cause small deviations from the nominal ceiling.
