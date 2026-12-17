QD-OLED EOTF Boost 3D HDR Landscape GPU Shader Benchmark
========================================================

Alpine lake scene
-----------------
BenchmarkHost12.exe runs the native D3D12 renderer with optional DXR, DLSS
and Frame Generation. BenchmarkHost11.exe and BenchmarkHost.exe run D3D11.
Both render the same procedurally generated valley at native display scale.

A worn dirt trail with scattered stones leads up to the cedar chalet. A split
rail fence, roof slates, window muntins and the planks of the landing add
fine geometry at different depths. The static mesh participates in shadow
maps, camera motion vectors and the DXR scene. Transparent panes reveal
curtains, lamps and shelving. The panes reflect the environment at grazing
angles. DXR adds reflections of nearby geometry. The depth buffer retains
the surfaces visible through the glass. Lamps are off during the day.
A small volume above the chimney carries smoke in the valley wind.

The foreground contains wind-driven grasses, trail-side wildflowers and
broadleaf trees. The higher slopes carry small groups of static spruce.
Displaced rock ledges on the right, snow pockets and a distant cirque
frame the central valley.
Daylight and sunset use aerial perspective beyond 50 metres. The lake
uses the underlying bed in shallow water and blends into deeper water
with distance along the view ray. Wind, fine ripples and foam are animated
from the same scene clock as the foliage. DXR adds geometry reflections.

The scene retains the original static view and 12-second figure-eight pan,
volumetric clouds, animated balloons, HDR bloom and PQ / scRGB output.
Press C to switch cameras, 1 / 2 / 3 for sunset, daylight or night, and I
to toggle the balloons. Use the same scene revision for both sides of a
ReShade comparison. The new scene changes luminance and GPU workload.

D3D12 hybrid ray tracing
------------------------
Run install_streamline.bat once for DLSS and Frame Generation. Try

  run_dlss_fg_rt.bat high quality 2 0 static 3440 1440 1300 daylight pq
  run_dlss_fg_rt.bat high quality 2 0 pan 3440 1440 1300 daylight pq

For native-resolution rendering with only 2x Frame Generation (no DLSS SR):
  run_fg_2x.bat       (RT High, static camera, uncapped FPS, PQ HDR)
  run_fg_2x.bat off   (same settings, ray tracing disabled)
  run_fg_2x.bat pt    (path tracing)
  The official Streamline runtime is still required; no MFG mod is loaded.

For native resolution without Streamline use
  BenchmarkHost12.exe --mode pq --rt high --camera static --lighting daylight --fps 0

X cycles Off / High / PT. DXR 1.1 and Shader Model 6.5 are
required for RT. Check the title for the active preset or raster fallback.
Use --rt off, --rt high or --rt pt (0, 2 and 3 respectively). High traces
two diffuse rays per receiver and two sun rays on static surfaces. PT uses
four of each and samples a second diffuse bounce for nearby hits. Both use
raster primary visibility, the same denoiser and two lake reflection rays.
PT is a hybrid preset. The second bounce uses approximate solar visibility
and contributes only when it intersects geometry.

The scene uses mesh normals at secondary hits, a slope-aware material
approximation, and one wave field for the lake, reflected sky and geometry.
Wind-driven vegetation casts animated shadows. Grass cards use their alpha
masks in both shadow cascades. In RT modes, the denoiser also estimates
local occlusion from visible grass depths. Moving blades stay outside the
static ray tracing geometry. Trees in the acceleration structure retain
their rest pose for indirect rays and reflections.
The static acceleration structure is reused. Async compute overlaps the
sky pass and finishes before compositing. No synthetic probe dispatch
runs during ReShade. The optional --flush-l2 stress test remains separate.

Use G to inspect pre-ReShade GPU time. The combined DXR and sky interval
includes queue synchronization. Use ReShade timing for the effect itself.
Compare shader off / on / off on the same host build, preset and camera.
Keep --fps 0 for throughput. For a reproducible pan add --fixed-scene-step
to the executable command (120 simulation steps/s when uncapped). Compare
matching frame indices after warm-up. Generated FPS includes interpolated
frames and cannot be used as the render frame time. Changing RT presets
resets temporal history and the scene profiler sample window.

--check-rt-filter runs a small WARP readback test without an RTX GPU.
--reference-test uses rasterization throughout for a consistent SSAA source.

Automated benchmark tests whatever shader is placed in `Shaders\EOTF_Boost_X36.fx`
across the 8 combinations of:
  - EnableEOTFBoost:               On / Off
  - HDRSaturationPercent:          Off (100) / On (115)
  - EnableHighlightDetailRecovery: On / Off

Waits automatically for ReShade to finish compiling the shader before starting
measurement, then records exact D3D11 hardware GPU timestamps (median, mean,
p95, min, max in ms) to tab-delimited `results.txt` (using your Windows locale
decimal separator). After a completed run, `run_bench.bat` automatically copies the entire unmodified contents of `results.txt` to the Windows clipboard, including the header and tabs, ready to paste directly into Excel. If copying fails, the file is retained.

HDR Detail Restoration Reference Test
-------------------------------------
Use run_reference.bat or BenchmarkHost.exe --reference-test --ssaa-samples 64.
See REFERENCE_TEST.md for native HDR capture controls and objective analysis.

Quick Start
-----------
1. Copy 64-bit ReShade 6.8.0 (FULL ADD-ON SUPPORT build from https://reshade.me/)
   The add-on is compiled against SDK API 20; older API versions are unsupported.
   into this folder renamed as `dxgi.dll`.
2. Copy the `EOTF_Boost_X36.fx` (or `Neural_Sharpen_HDR.fx`) shader you want to
   test into the `Shaders\` subfolder.
3. Double-click `BenchmarkHost.exe` for interactive 3D HDR landscape visual
   testing & ReShade setup (120 FPS cap).
4. Double-click `run_bench.bat` to run the automated benchmark in HDR10 PQ at
   3440x1440 @ 120 FPS with a static daylight camera by default.


Native ReShade / Nsight Graphics experiment (D3D12)
----------------------------------------------------
Use a separate copy of the benchmark folder for this mode, or rename the
local ReShade dxgi.dll proxy to ReShade64.dll. There must be no local
dxgi.dll, d3d12.dll or d3d11.dll graphics proxy in the executable directory.
Keep your existing ReShade.ini, preset, Shaders, Textures and optional
profiler add-on. Use the full-add-on-support ReShade 6.8 build from our
instrumented fork. The three explicit effect-runtime exports must be present.

In Nsight Graphics GPU Trace, set application to BenchmarkHost12.exe and
working directory to its installation folder. Start with:
  --reshade-native --mode pq --width 3440 --height 1440 --fps 120 --dlss off --framegen 1 --camera static --lighting daylight --no-artifact-stress

The host disables ReShade graphics hooks before loading ReShade64.dll,
creates an effect runtime on its existing swapchain and direct queue,
sets ReShade's HDR color-space private data, and renders effects after
scene submission and before DXGI Present. Resize destroys and recreates
the effect runtime; exit destroys it before Streamline shutdown. Home
opens the ReShade overlay if the runtime/input integration is available.
Check ReShade.log and confirm X36 actually renders. A successful runtime
creation alone is not evidence that the effect has compiled or is enabled.

Once the basic capture works, retry with --dlss quality --framegen 1.
Then optionally try --dlss quality --framegen 2. FG is experimental in
native mode: the effect is called once per real host Present, not for
each generated frame. Frame-generation ordering and profiler/bridge
compatibility are not yet hardware validated. Do not compare timings
directly with the proxy path as though the workloads were identical.
The original proxy mode remains unchanged when --reshade-native is omitted.
This experiment is interactive D3D12 only, not the automated sweep,
reference or pre-ReShade frame-capture mode.

Native D3D12, NVIDIA DLSS and Frame Generation (experimental)
-----------------------------------------------------------
Use BenchmarkHost12.exe for the native Direct3D 12 renderer. BenchmarkHost.exe
and BenchmarkHost11.exe are the legacy D3D11 renderer; neither supports DLSS/FG.
The existing run_bench.bat automated shader sweep still uses D3D11.

One-time setup:
  1. Extract the complete Windows benchmark artifact to a local folder.
  2. Install a current NVIDIA driver. Enable Windows HDR, and enable
     Hardware-accelerated GPU scheduling (HAGS) for Frame Generation; restart
     Windows if the setting requires it.
  3. For DLSS/FG, double-click install_streamline.bat, or run this command from
     the extracted folder in CMD:
       powershell -NoProfile -File .\Install-Streamline.ps1
     This fetches the pinned official NVIDIA Streamline SDK v2.14.16,
     checks the archive SHA-256, and installs production DLLs under Streamline\.
     The host no longer repeats Authenticode verification at launch; use only
     the installer-provided runtime and keep that directory trusted. NVIDIA's
     own SDK/plugin checks are not modified.
     No SDK runtime is redistributed in the benchmark ZIP. The installer does
     not elevate privileges or change system settings. If local PowerShell
     policy blocks the script, review your policy and the supplied script.
  4. For X36 shader measurements, install ReShade 6.8 full add-on support
     (dxgi.dll), the shader and the matching profiler add-on in the usual
     locations. Close the ReShade overlay before measuring. Native preview
     can also be started without ReShade.

Double-click examples (all use PQ HDR10, automatic interactive window size,
1300 nits, daylight, a static camera and a 120 rendered-FPS cap for comparison;
pass pan explicitly for the moving figure-eight camera):
  run_d3d12.bat     Native D3D12, no DLSS, no Frame Generation
  run_dlss.bat      DLSS Quality, no Frame Generation
  run_dlss_fg.bat   DLSS Quality + 2x Frame Generation
  install_streamline.bat  One-time official runtime installation

The same scripts can be run from CMD, with optional positional overrides:
  run_d3d12.bat [dlss] [fg] [fps] [camera] [width] [height] [peak_nits] [lighting] [mode]
  run_dlss.bat [fps] [camera] [width] [height] [peak_nits] [lighting] [mode]
  run_dlss_fg.bat [fps] [camera] [width] [height] [peak_nits] [lighting] [mode]

Width and height default to 0, which uses the normal interactive sizing:
92% of the primary screen width and 90% of its height (minimum 1280x720).
Explicit width/height override this; 0 in either field selects that automatic
dimension. F11 switches to native monitor resolution and back; DLSS/FG is reconfigured.

Examples:
  run_d3d12.bat balanced 2 60 pan 3440 1440 1300 daylight pq
  run_d3d12.bat dlaa 2 60 static
  run_d3d12.bat off 2 60 pan
  run_d3d12.bat quality 2 0 pan
  run_dlss_fg.bat 60 static 3840 2160

Equivalent direct commands:
  BenchmarkHost12.exe --mode pq --fps 120 --camera static --lighting daylight --peak-nits 1300 --dlss off --framegen 1
  BenchmarkHost12.exe --mode pq --fps 120 --camera static --lighting daylight --peak-nits 1300 --dlss quality --framegen 1
  BenchmarkHost12.exe --mode pq --fps 120 --camera static --lighting daylight --peak-nits 1300 --dlss quality --framegen 2

DLSS modes:
  off, dlaa, quality, balanced, performance, ultraperformance
Frame Generation:
  --framegen 1 = disabled; 2 = one generated frame per rendered frame.
  Values 3 through 6 request higher multipliers, only if the SDK, hardware
  and driver support them. The program checks the supported maximum and
  rejects unsupported requests; the stock runtime is not modified by the host.
  FG requires PQ HDR10; DLSS without FG also supports scRGB.
  --fps limits host/rendered FPS, not the SDK-presented FPS. At the default 120 FPS
  render cap and 2x FG, the target is approximately 240 presented FPS if
  the workload, driver and display permit it. 0 removes the render cap.
  Read the console's separate Rendered FPS, SDK presented FPS, and FG
  requested/active status; requested options alone do not prove activation.

Experimental RTX 40 multi-frame generation (optional, third-party):
  1. Install the normal official Streamline runtime first.
  2. Obtain and independently verify MFGUnlocker.dll from:
     https://github.com/dashdogy/MFG-Unlocker/releases
     Review its license, third-party notices and NVIDIA RTX SDK terms.
  3. Create an MFG subfolder beside BenchmarkHost12.exe and place that
     module there as MFG\version.dll. Do not overwrite any existing DLLs.
  4. Run run_dlss_fg_rt_mfg4.bat, or append --mfg-unlocker to an explicit
     BenchmarkHost12.exe command with --framegen 4.
  For native resolution with no DLSS Super Resolution, run run_fg_mfg4.bat.
  Optional first argument: off, high or pt (RT preset, default high).
  The DLSS Quality launcher uses RT High, DLSS Quality, 4x FG, static camera, uncapped
  FPS, daylight and PQ HDR. Leave the external mod on Follow game if offered.
  No third-party module is bundled or downloaded automatically. The normal
  launcher does not request the mod. Remove the MFG directory to uninstall.
  Compatibility with the pinned SDK is experimental. The host still checks
  the runtime's maximum multiplier and fails clearly if 4x is unavailable.
  Compare rendered FPS and SDK presented FPS in the console; a requested
  4x or a high reported maximum alone is not proof of distinct generated
  frames or correct pacing. Treat mod results separately from stock results.
  This third-party mod modifies driver/runtime behavior and may conflict
  with ReShade or other overlays. Use only a trusted build.

Limitations:
  DLSS/FG is an interactive preview, not the automated --bench sweep.
  Do not combine with --bench or --reference-test. Title and scene hotkeys
  are available, including F11 native borderless fullscreen, C, 1/2/3,
  A, B, I, J, P, H, G and Space. FG is suspended on fullscreen transitions,
  during pause and while showing the P chart. T cannot disable DLSS;
  restart with --dlss off to change AA. Drag-resizing/maximize/minimize
  buttons remain disabled in Streamline mode. Inspection zoom suspends FG while magnified; DLSS stays active.
  Use Escape or close the window to exit. All host modes accept Escape.
  For profiling, compare equivalent workloads using X36 Live Bridge with
  benchmark mode and compare jobs, or the interactive profiler workflow.
  GPU/driver feature activation, ReShade interposer order and shader behavior
  on generated frames still require physical RTX validation.
  If launch fails, read the console and ReShade.log (when installed). Check
  driver, Windows HDR/HAGS, Streamline DLLs and supported FG multiplier.
  See D3D12_MIGRATION.md for implementation details and current limitations.


Interactive Hotkeys (BenchmarkHost.exe without --bench)
-------------------------------------------------------
  Home    Open / close ReShade overlay
  Wheel   Zoom around the mouse cursor (1x to 16x; nearest-neighbor)
  Drag    Left-button pan while zoomed; Z resets to 1x
  F11     Toggle borderless fullscreen
  Space   Pause / resume scene animation
  R       Restart the scene at time zero with the current settings and zoom.
          Press Space then R to hold the start pose for shader comparisons.
          In reference mode R still selects the SSAA reference view.
  C       Toggle camera mode: Static <-> Figure-eight pan
  1/2/3   Switch lighting: 1=Sunset, 2=Daylight, 3=Night (campfires/stars; APL varies with camera and peak)
  T       Toggle TAA, camera jitter and temporal AO/contact-shadow noise together.
          OFF + Space (pause animation) provides a stationary input for shader comparisons.
  A       Toggle Screen-Space Ray-Traced GTAO + Sun Contact Shadows (ON/OFF)
  B       Toggle 1/4-res HDR Bloom (ON/OFF)
  I       Toggle hot-air balloons (ON/OFF); clears TAA history
  All shortcuts and toggle states are shown in the interactive window title.

Inspection zoom is available in interactive D3D11 and native D3D12 (including Streamline), reference and D3D11 image replay
modes with the matching ReShade 6.8 full-support add-on. Close the ReShade
menu before zooming/panning; while effects render, the menu stays unzoomed.
Zoom is post-effect, point-sampled and does not change APL, TAA, source
resolution or K captures. Automated --bench ignores all zoom input and does
not allocate or execute the zoom renderer. Zoom is retained when changing
reference views or replay images, for comparisons at the same location.
If effects are globally disabled and the ReShade menu is open, zoom display
is temporarily bypassed; close the menu to resume. Use Z to reset.

CLI Arguments for run_bench.bat
-------------------------------
  run_bench.bat [mode] [width] [height] [fps] [camera] [lighting] [peak_nits]

Legacy batch calls with a quality word in argument 7 also work; quality is ignored
and argument 8 remains the peak in that case.

Examples:
  run_bench.bat pq 3440 1440 120 pan sunset
  run_bench.bat pq 3440 1440 120 static sunset
  run_bench.bat pq 3440 1440 120 figure-eight sunset
  run_bench.bat scrgb 3440 1440 120 pan daylight
  run_bench.bat pq 3840 2160 120 pan night
  run_bench.bat pq 3440 1440 120 pan daylight 1600

Extra BenchmarkHost.exe Flags (for custom CLI runs)
---------------------------------------------------
  --peak-nits 100..10000          HDR output peak in nits (default: 1300; PQ and scRGB only)
  --camera pan|static             Camera motion mode (default: static)
  --lighting sunset|daylight|night Lighting preset (default: daylight)
  High quality is fixed. Legacy --quality arguments are accepted but ignored.
  --no-balloons                   Omit balloons (original sky content)
  --no-taa                        Disable TAA and camera jitter; fix AO/contact-shadow sampling
  --no-ao                         Disable Screen-Space Ray-Traced GTAO + Contact Shadows
  --no-bloom                      Disable 1/4-res separable HDR bloom
  --flush-l2                      Flush 64 MB L2 cache right before ReShade (worst-case cold-VRAM test)


HDR Peak Mapping
----------------
The default HDR output peak is 1300 nits, for both interactive and automated runs.
For example: BenchmarkHost.exe --mode pq --peak-nits 1600
The peak is a ceiling on the brightest linear RGB channel, not a forced exposure.
The daylight solar core is neutral and reaches the source shoulder endpoint
when visible, so both max RGB and luminance Y approach the configured peak.
A small world-space cloud opening maintains this highlight in the default view.
Daylight visible sky is toned down: sky base 86%, Mie glare 65%, cloud radiance
82%, bloom blend 0.32 instead of 0.40. Surface light constants are unchanged.
Night and sunset sky/peak behavior are unchanged; panning can move the sun offscreen.
Peak mapping is applied after scene lighting, materials, TAA and bloom. The final
HDR pass leaves pixels at or below 80% of the requested peak unchanged and maps
higher values through a smooth hue-preserving shoulder to the target peak at
10000 source nits. RGB ratios remain unchanged; absolute highlight brightness
and contrast above the knee are necessarily compressed. Source values above
10000 nits share the same output ceiling. PQ remains absolute ST.2084 (10000-nit
reference); scRGB remains 80 nits per unit. SDR output is unchanged. HDR10
10-bit quantization may cause small deviations from the nominal ceiling.

HDR VISUAL VALIDATION (interactive mode)
----------------------------------------
The balloons are enabled by default in interactive and automated modes. Use
Space to pause their animation, and optionally T to remove TAA/jitter, for
repeatable visual comparisons of Boost, Highlight Detail Recovery, Sharpening
and Saturation. To compare GPU timings against the earlier scene, launch the
host with --no-balloons and otherwise matching arguments. This skips
the entire balloon draw and changes both APL and GPU workload.

  Space   Pause/resume animation independently (camera motion, wind, water, clouds).
  P       Toggle full-screen HDR reference chart; normal scene is default.
  H       Toggle HDR statistics in a separate non-activating window (PQ/scRGB only).

  --freeze-animation   Pause animation only.
  --freeze-jitter      Legacy alias for --no-taa.
  --patterns           Start with reference chart.
  --hdr-stats          Start with signal statistics (ignored in --bench and SDR).

Reference chart (four equal-height horizontal bands, top to bottom):
  1: Black/log shadow ramp (0.01-10 nits), 10-200 nit ramp, 200-to-peak ramp,
     ten steps from 55% to 100% of peak (left to right; ranges limited by peak).
  2: 1/2/4/8-pixel checkerboards, 2 nits vs 200 nits (upper half) or peak (lower half).
  3: BT.2020 red/yellow/green/cyan/blue/magenta strips, saturation left to right,
     brightness from 40 nits to peak top to bottom; levels are maximum RGB, not Y.
  4: Near-peak textured neutral patches (20%, 10%, 4%, 1% contrast left to right).
Patterns bypass scene peak shoulder, TAA and bloom; output transfer remains active.
SDR preview is tone-mapped, not a calibrated HDR reference.

The scene is authored in linear BT.2020. PQ encodes those primaries directly;
scRGB converts to linear BT.709 and divides by 80 nits (signed channels retained).
SDR converts to BT.709, clips negative components and uses the existing ACES curve.
HDR statistics sample the actual host swap-chain signal before Present once per
second using nonblocking staging readback. APL = mean luminance / configured peak;
max and percentiles are luminance Y (percentiles quantized to 1 nit). Also reports
threshold coverage and pixels within/above 98% of peak by Y and maximum BT.2020 RGB.
This is not a measurement of physical panel luminance, nor a post-ReShade capture.
The statistics tool window is outside the scene and disabled during --bench.
It also shows current internal render dimensions, output dimensions (DLSS
reconstruction target when enabled), DLSS mode and the requested FG multiplier
with active/suspended status. FG status reflects the host's applied SDK mode,
not an independent measurement of generated frames. Metadata is updated
independently of HDR readback; H toggles the statistics window.

Performance optimizations (full high quality)
--------------------------------------------
Terrain blocks, spruce trees, rocks and vegetation use separate camera
and shadow bounds. Shadow passes keep offscreen casters whose shadows can
reach visible surfaces. The far cascade skips groups fully covered by the
near-only region. Grass cards use a separate sun-first shadow buffer.
Geometry density, LODs, shadow map sizes and filter taps are unchanged.
Dynamic instance buffers fall back to the original immutable buffers if
allocation or mapping fails. The tree shaders evaluate only
the active bark/broadleaf material, with explicit texture gradients preserving
anisotropic sampling. The removed conifer geometry is no longer shaded.
The clear solar opening skips cloud noise when density is exactly zero; detailed
noise is skipped at exactly unit density. Cloud sample counts remain unchanged.
TAA skips depth reprojection when the unjittered view matrix is identical to the
previous frame, retaining the temporal filter and all neighborhood samples.
AO-disabled mode skips both AO passes; animation-paused frames reuse identical
shadow maps until lighting, camera view or animation time changes.

The DXR denoiser shares a 22x22 input region among 16x16 output pixels.
It reuses the loaded depth for reprojection and skips grass horizon work
when the bilateral filter finds no blades nearby. Sky pixels bypass raw
lighting reads and writes. The filter keeps all 25 taps and the original
ray counts.

Vegetation tiles cull only fully clipped grass/flower groups in each camera or
light frustum, using conservative wind/lean-expanded bounds. Visible groups
use full geometry and merged contiguous instance ranges. Flower stem heights
are precomputed on CPU. Static TAA samples the exact history texel at its
pixel center (the Catmull-Rom kernel reduces to that texel); moving TAA is
unchanged. GTAO uses the equivalent squared-distance falloff and contact rays
stop early only when their maximum possible remaining contribution cannot
exceed the best hit. No AO, shadow or cloud sample counts are reduced.

Deterministic per-case rendering (BenchmarkHost + ShaderBench add-on)
-------------------------------------------------------------------
After shader compilation and case uniforms are ready, the add-on requests a
scene reset. The host starts the next frame at animation time zero, Halton
phase zero, AO phase zero, and invalidates TAA history and shadow cache.
Each case warms up on exactly frames 0..warmup-1 and measures the following
samples frames, independent of shader compilation duration and GPU query lag.
At default settings these are warmup frames 0..191 and measured frames 192..575.
One run per case; 384 measured frames cover complete 6-, 8- and 64-frame cycles.
D3D11 allocates one timestamp query set per measured frame and drains pending
queries after the fixed interval; invalid/missing measurements report
INCOMPLETE_SYNC instead of replacing them with later frames. Query timeout
aborts the run. Use matching host/add-on builds. This controls scene inputs,
not arbitrary ReShade shader-side persistent state, global frame count,
wall-clock uniforms, GPU clocks, or driver scheduling. Standalone add-on
use without the host synchronization flag retains the legacy timer path.

Interactive GPU pass profiler
-----------------------------
G toggles the profiler; --gpu-profile enables it at startup. It is ignored
in --bench mode so shader benchmark timings are not instrumented. The separate
non-activating window averages D3D11 hardware timestamp intervals over roughly
0.5 seconds. Near/far shadow maps, terrain/rock, trees, grass, flowers, GTAO
and blur, composite, sky/clouds, water, TAA/copy, bloom, HDR output and optional
L2 flush are measured separately. Intervals include associated GPU setup and
possible pipeline stalls; cached/disabled passes show near-zero rather than
necessarily exactly zero time. Total is the scene interval BEFORE ReShade,
statistics readback, Present and frame pacing. GPU-equivalent FPS is not
actual displayed FPS; the host frame rate is separately estimated from CPU
frame throughput. The query ring is nonblocking: invalid/disjoint timestamps
or busy slots are skipped and counted. No GPU queries are allocated until
profiling is enabled. Works with HDR and SDR.

Preset preservation
-------------------
After ReShade loads the initial preset, the add-on snapshots ordinary user
uniforms of the target effect (including bool/int/uint/float vectors and
arrays) and the enabled technique states. It restores the original uniform
values before each case, then applies only the overrides in bench_config.txt.
ReShade-managed source uniforms (timer, framecount, input, etc.) are excluded.
Only the target technique is enabled during measurements, as before. At normal
completion the original uniform values, technique states and effects-enabled
state are restored. Define overrides are scoped to the target effect; original
effect-local definitions are restored and reloaded before completion. Forced
process termination cannot guarantee runtime restoration. No benchmark preset
is explicitly saved to disk by the add-on. Configure and save your normal
preset in interactive ReShade before launching the benchmark.

ARTIFACT STRESS TEST
  J: toggle the artifact stress rig (default OFF); in reference mode rebuilds both cached images.
  --artifact-stress: enable at startup, including benchmark/reference mode; --no-artifact-stress explicitly disables it.
  The rig defaults to the original single-ray sampling on every rendered
  frame, including static-camera TAA and DLSS/FG workloads. It follows the
  current scene projection jitter, so subpixel wires/glints can change
  coverage and flicker; this is intentional for temporal sharpening tests.
  --raw-artifact-stress explicitly selects the default.
  --stable-artifact-stress optionally uses fixed 4x4 linear-HDR coverage
  in static interactive mode with temporal AA, for visual inspection only.
  Reference, automated benchmark, moving camera and TAA-off modes always
  retain raw sampling. The P reference chart remains stable and separate.
  The upper-central sky contains an open dark wire lattice and a dark plate
  with isolated HDR glints of several subpixel sizes. They are world anchored
  and rendered before TAA/SSAA or DLSS and HDR encoding. Static mode keeps
  the camera fixed but preserves temporal subpixel sampling; panning adds
  motion-induced shimmer. TAA off disables projection jitter.
  Compare both shaders with identical scene, TAA, peak and frame rate.
  Disable the rig for timing comparisons to older benchmark builds.

HDR screenshot replay: see REFERENCE_TEST.md for --image / --image-folder, JXR and HDRRAW1, native format, K capture and --bench timing. Artifact stress defaults OFF; J toggles it in normal and reference modes, or --artifact-stress enables it at startup. Reference-mode J regenerates both cached inputs and begins a new capture session (no writes until K). Reference mode creates output only on first K.

Streamline cloud motion: DLSS/FG use representative cloud depth derived from
the existing optical extinction integral and wind-aware current-to-previous
motion. Clear sky remains at the far plane. Cloud radiance and the ordinary
non-Streamline scene are unchanged. For A/B diagnosis, pass
--legacy-cloud-motion to restore far-plane-only sky motion (DLSS/FG only).
Compare with the same output dimensions, scene time and AA settings; to
separate D3D12 rasterization from temporal reconstruction, run native D3D12
with both DLSS and FG off first.

Native D3D12 cloud rendering uses strict arithmetic by default.
The combined sky pixel shader uses strict floating-point compilation,
FXC optimization level 1, the original lattice hash with explicit
rounding boundaries and masked cloud ray loops rather than divergent
breaks. Sample positions, thresholds, cloud density and lighting are
retained. The sky and lake reflections share a 4.25 MiB FP32 texture that
caches lattice faces and the four hash values per weather cell. Out-of-range
coordinates or a missing texture fall back to the arithmetic hash.
The sky skips later noise octaves when their maximum possible contribution
cannot raise a sample above the coverage threshold.
D3D11 and other shaders retain their original compilation options.
--legacy-cloud-shader remains available for diagnostic A/B comparisons.
The individual cause and performance cost have not been isolated.

Double-click capture_cloud_comparison.bat to create three deterministic PQ
captures (D3D11, D3D12 original and D3D12 conservative). The capture flag
renders once and exits before Present/ReShade, static camera at time zero,
TAA/bloom/AO/DLSS/FG off. Outputs native-d3d11.hdrraw,
native-d3d12-legacy.hdrraw and native-d3d12-safe.hdrraw in the working
directory. Each is a native PQ HDRRAW1 file. Rename existing captures
before repeating to preserve them.

Native D3D12 inspection zoom uses the updated ShaderBench.addon64 with
ReShade 6.8, after effects and before the overlay, including a fallback
when effects are disabled and the overlay is closed. Wheel zooms, left
drag pans, Z resets. Replace the addon as well as the host executable.
Zoom is available in Streamline mode too. DLSS stays enabled; FG is
suspended while magnified and for the first unzoomed frame, then resumes.
Automated benchmarking remains unaffected. No addon means no post-effect
inspection zoom; do not activate zoom in FG mode without the addon.

Streamline interactive animation uses the same elapsed-time clock as
ordinary D3D11/D3D12 (static camera does not mean frozen animation).
The once-per-second console line includes scene time and live/paused
status. --fixed-scene-step optionally advances by 1/requested FPS per
rendered frame (1/120 when uncapped), for controlled frame-indexed tests.
Automated --bench retains its original deterministic clock. Space
still freezes/resumes the scene. The clock correction removes slowdown
from missed render caps; if scene time advances but the sky does not,
the remaining problem is in rendering/reconstruction, not the clock.

Streamline analytic balloon motion: each visible balloon hit (envelope,
throat, basket, cables) is transformed from its existing object-local
intersection into the previous pose of the same balloon, including
translation, bob and angular sway. The motion MRT uses unjittered
current-to-previous projection and the depth MRT uses the actual hit
depth. All three balloons write hardware depth in the opaque pass. The
rainbow balloon floats in front of the distant ridge. Nearby branches can
occlude its envelope and basket. Fabric shading varies independently. Hardware temporal-quality validation is pending.

Phase-matched X36 bridge comparisons: matching profiler/bridge versions
automatically reset the scene and temporal history per A-B-A window and
temporarily use frame-indexed scene time (1/requested FPS, 1/120 uncapped).
The bridge arms the profiler before requesting reset, and profiles the same
host-frame interval after a fixed frame-count warmup. Scene controls are
locked during each active interval; Escape/close remain available. Resize,
minimize or a 240-second host timeout cancels phase indexing. Close overlays,
turn off H/G diagnostics, reset zoom to 1x and leave settings unchanged.
Ordinary interactive animation resumes after each window. Timing rows include
host epoch/frame; the bridge rejects missing frames or unequal submission
multiplicity. This does not reset private X36 effect resources; use adequate
warmup. FG-generated callback attribution is host-submission based, not
independently verified generated-frame identity.

Direct fullscreen startup (interactive landscape host): pass --fullscreen
to create the borderless window and initial swapchain at primary-monitor
native dimensions. --width/--height specify the normal window size used
when leaving fullscreen with F11; --windowed explicitly selects the normal
startup mode (the standalone default). No startup window resize or
Streamline FG suspension is needed. The bridge passes --fullscreen by
default. Existing --bench, reference-test and capture modes keep their
original explicit resolution behavior.


Machine-readable capability discovery (AI/bridge)
-------------------------------------------------
Run BenchmarkHost12.exe --capabilities or BenchmarkHost11.exe --capabilities.
The executable writes JSON to stdout and exits before creating a window, GPU
device, ReShade or Streamline runtime. It reports every declared command-line
option, type, accepted values, default, intended scope, description and
availability in the compiled backend, plus current live bridge IPC commands.
This does not test the installed GPU, driver, runtime DLLs or active feature
state. Use actual benchmark telemetry and diagnostics to verify activation.
The bridge can query this installed executable even when no scene is running.
For example: --dlss dlaa --framegen 4 requests DLAA plus 4x FG. On RTX 40-series,
the optional --mfg-unlocker flag requires an independently installed local
third-party module as described above; it does not install or activate it
without an explicit request.

Developer rule: define every new CLI option in BenchmarkOptions.h and refer to
its descriptor in BenchmarkHost.cpp or HdrImageReplay.h. Update the descriptor
when the option's accepted values/default/meaning changes. CI checks the
catalog against both executable manifests and guards against raw parser
comparisons bypassing the catalog. Generated JSON manifests are also packaged
with the benchmark artifacts for offline inspection.


Display and system idle protection
----------------------------------
BenchmarkHost11 and BenchmarkHost12 request continuous Windows display and
system activity for their execution lifetime, including paused/static scenes
and HDR image replay. Ordinary nonsecure screen saver and idle monitor-power
commands delivered to the benchmark window are suppressed. These requests
are released on exit (including errors); no power-plan or screen saver
settings are changed. Capability discovery exits without requesting activity.
Explicit user sleep/lock, enforced security policies, and monitor firmware
protection such as OLED panel care are not overridden.


Bridge-controlled HDR capture
-----------------------------
Install the matching ShaderBench.addon64 alongside BenchmarkHost11/12.
The bridge authorizes a local capture directory at launch. Host IPC command
20 advertises capture support; 21 arms a bounded one-shot capture ID/stage.
The benchmark add-on uses official ReShade begin/finish-effects events and
native staging readback to capture before/after the same effect execution,
including D3D12 and DLSS/FG host frames. The existing HDRRAW1 format is retained.
Reference-mode post-effect captures use the same readback backend. The capture
does not represent a generated FG frame or a measured monitor output. It
requires an active effect runtime with begin/finish callbacks, a supported
target, no overlay/inspection zoom, and no active timing window. If effects are globally disabled, the public pre-present callback reads the
unprocessed backbuffer before overlay rendering and the runtime present
callback confirms the bypass. Both stages contain the same pixels. K capture
in reference and replay modes uses the same fallback. No custom capture
export in ReShade is required. Readbacks are one-shot and stall the GPU
only on the capture frame.

Frame Warp benchmark (restart to change paths)
Use standard ReShade with full add-on support and DLSS. Set --camera to
warp-spin (60 deg/s), warp-snap (90 deg in 250 ms with holds), warp-reverse
(+/-30 deg), warp-walk (lateral and forward motion), or warp-mouse (raw
foreground mouse, 0.04 deg/count). R resets the path. Close overlays.
Use warp-probe and warp-reference for matching static scene PQ DLSS runs
without FG. The probe asks the instrumented add-on for +1 degree at frame
120. Reference renders that angle directly. Keep all other settings equal.
Use the bridge Frame Warp comparison job to pair these. The legacy camera
bit reports pan for all custom paths. Use the launch configuration instead.
