# Native D3D12 and NVIDIA Streamline preview

The native renderer shares the original landscape geometry, textures, animation, lighting and post-processing. It uses D3D12 command lists, PSOs, resource states and GPU timestamps, not D3D11On12. The legacy D3D11 executable remains available while native GPU parity is evaluated.

## Build and first run

The packaged benchmark's `README.txt` contains the complete user-facing quick start. Double-click `install_streamline.bat` once, then `run_dlss.bat` or `run_dlss_fg.bat`. `run_d3d12.bat` launches the same scene without DLSS/FG by default and accepts positional overrides for all preview settings.

The Windows workflow builds BenchmarkHost12.exe with Streamline v2.14.16 headers. SDK binaries are not redistributed. From the extracted benchmark directory run:
```powershell
powershell -NoProfile -File .\Install-Streamline.ps1
```
This downloads the official SDK release, verifies SHA-256, and copies its production runtime to Streamline/. The executable no longer repeats the interposer's Authenticode verification at launch; the pinned archive SHA-256 and installer checks remain, and the SDK's own checks are unchanged. Keep the local Streamline directory trusted. No runtime is loaded when DLSS and FG are off. If install selection fails, consult the official SDK archive rather than copying random game DLLs.

```cmd
BenchmarkHost12.exe --mode pq --camera static --fps 120
BenchmarkHost12.exe --mode pq --camera static --fps 120 --dlss quality
BenchmarkHost12.exe --mode pq --camera static --fps 120 --dlss quality --framegen 2
```

The feature flags are opt-in. DLSS modes: off, dlaa, quality, balanced, performance, ultraperformance. FG takes the requested multiplier (1=off), subject to SDK capability, driver, hardware, OS and HDR format. Unsupported features fail explicitly; no imitation or forced unsupported multiplier. FG uses PQ HDR10; scRGB is not supported by this FG path. Enable Windows HDR and Hardware-accelerated GPU scheduling for FG. SDK queried internal rendering resolution, unjittered camera matrices, jitter and dense motion/depth MRTs feed DLSS. Animated vegetation previous positions are evaluated at the prior frame time; water uses surface depth and geometry motion; sky uses camera reprojection plus wind-aware volumetric cloud motion and opacity-weighted representative depth (individual balloon surface motion/depth are now supplied; specular/refraction animation is not fully represented). DLSS output precedes bloom and the original HDR conversion. Frame Generation operates at Streamline Present, with Reflex and PCL markers. No HUD-less/UI separation is necessary for the initial no-HUD scene; close ReShade overlay for FG tests.

**Hardware validation and limits:** native D3D12, DLSS Quality and FG launch, F11, cloud rendering and animation speed were confirmed interactively on RTX 4080. CI can compile and exercise WARP HDR rendering and motion shader variants, not execute NVIDIA DLSS or FG. The temporal preview uses elapsed-time animation by default and separate SDK-reported presented/rendered FPS. Use `--fixed-scene-step` for deterministic frame-indexed animation. It now restores the interactive title and scene controls, supports native-resolution F11 transitions (FG off before resize, SDK output dimensions and resources rebuilt, history reset), and suspends FG for pause and the reference chart. DLSS stays active (T cannot disable it); free drag-resize remains disabled; inspection zoom temporarily suspends FG until the first unzoomed frame has been presented. Automated sweep, reference and image replay remain separate non-Streamline modes. ReShade/Streamline interposer ordering, whether X36 runs on generated frames, visual temporal quality, GPU feature status and actual displayed FPS require physical RTX testing. Native D3D12 reference capture/replay/inspection zoom still need feature-parity validation. Do not compare Nsight captures with uninstrumented timing as if equivalent.

SDK: https://github.com/NVIDIA-RTX/Streamline/releases/tag/v2.14.16
Manual hooking: https://github.com/NVIDIA-RTX/Streamline/blob/v2.14.16/docs/ProgrammingGuideManualHooking.md

The Windows workflow also checks the actual landscape motion-vector D3D12 pipeline states with WARP (`--check-motion-pipelines`). For hardware-specific failures, launch `BenchmarkHost12.exe --debug-d3d12` with the original options and Windows Graphics Tools installed; the console prints the failed shader pair, render formats and available debug messages. Debug mode is not suitable for timing comparisons.

Launchers use the host's monitor-relative interactive dimensions by default (width/height zero), with optional explicit overrides. Static daylight, PQ, 1300 nits and 120 rendered FPS are the defaults. DLSS skips the conventional TAA draw; post-processing binds the fullscreen vertex shader explicitly so bloom and final HDR output do not inherit the water geometry shader.

Cloud-motion A/B: `--legacy-cloud-motion` restores the old stationary far-plane cloud vectors and depth; omit it for the new extinction-weighted depth and wind-aware reprojection. This does not change radiance, cloud ray-march sample count or regular D3D11/non-SL D3D12 rendering. A translucent volume cannot have one exact motion/depth value per pixel; the new values are a representative approximation.

D3D12 cloud correction: visual testing on the RTX 4080 confirmed the artifact is resolved in native D3D12 without DLSS/FG. The validated combined sky pass remains the default with strict floating-point compilation, FXC optimization level 1, explicit rounding boundaries for the cloud hash and masked ray loops with unchanged termination thresholds. The unsuccessful split-pass experiment is removed. The individual root cause and performance cost are not isolated. Use `--legacy-cloud-shader` only for diagnostic A/B comparison. D3D11 and other shaders keep the original compiler flags. `capture_cloud_comparison.bat` captures identical pre-ReShade PQ frames without temporal AA/postprocessing/Streamline for backend comparison.

Native D3D12 inspection zoom now uses the ReShade 6.8 addon command-list API for point-sampled post-effect cropping. It allocates resources lazily, restores the resource state, and does not change host render resolution, temporal history or shader APL. Streamline supports the same post-effect crop; DLSS remains active, and FG is temporarily suspended during inspection and the first unzoomed present. Replace ShaderBench.addon64 alongside the host. D3D12 post-effect capture remains separate work; actual ReShade/RTX execution requires validation.

Interactive Streamline scene time is now elapsed-time based, like the ordinary host, rather than tied to the requested FPS cap. Optional `--fixed-scene-step` retains deterministic stepping. The SDK console report includes scene time and pause/inspection status for diagnosing stale animation; the elapsed-time correction was confirmed by the user on RTX 4080.

## Finalization scope

The Windows package retains D3D11 automated sweeps, reference and image replay; native D3D12 is the interactive workload path. Do not treat generated/presented FPS as the base render rate. For comparable shader timing keep the scene, dimensions, DLSS mode, requested render cap, FG multiplier, ReShade settings and diagnostic state identical; leave inspection at 1x and close overlays. For frame-indexed replay use --fixed-scene-step, not a higher FPS cap. The matching bridge update supports live Streamline controls and queries internal/output resolution and applied feature state through the existing window-message channel.

The H statistics window reports current internal render and output resolution, DLSS mode and FG requested multiplier/active-or-suspended SDK mode, including during F11 transitions and inspection. The displayed FG state is not a measured presented-frame ratio. HDR luminance metrics retain the existing asynchronous pre-ReShade readback.

Individual balloon motion uses the exact analytic local hit and the same balloon's previous translation and Z-axis sway to derive current-to-previous vectors, plus true projected hit depth for Streamline. Conventional TAA and hardware sky depth are unchanged. Motion variants are compiled and exercised by the existing WARP PSO checks; temporal reconstruction quality needs physical RTX validation. Window messages 14/15 expose packed render/output dimensions, and 16 exposes versioned applied feature flags and FG mode without expanding bridge filesystem or process access.

Artifact stress (J) defaults to a single current-frame jittered ray, not fixed 4x4 supersampling, to retain subpixel aliasing and temporal fireflies for shader evaluation. `--stable-artifact-stress` is optional inspection-only stabilization; `--raw-artifact-stress` explicitly selects the default. The separate P reference chart remains stable. In FG mode, generated frames are synthesized by Streamline, not independently ray-marched by the host.

Phase synchronization v1 (matching X36 bridge/profiler): window messages 17 (positive epoch, reset and temporary deterministic clock), 18 (end), 19 (capability) extend the existing pointer-free channel. During active windows the host publishes its epoch/frame immediately before Present in an in-process environment variable. The profiler measures a fixed frame interval; bridge checks the full ordered host-frame sequence across A-B-A. Interactive time is restored after the window, not globally tied to FPS. Phase locks scene controls and cancels on resize/minimize/timeout. No private effect-state reset or independent FG-frame identity is claimed.

Interactive --fullscreen resolves the primary monitor's native dimensions
before Streamline initialization and swapchain creation. Window state and
the saved F11 restore placement are initialized directly. This avoids
the previous bridge-initiated startup fullscreen resize. The standalone
default remains windowed; bridge launches default to fullscreen.
