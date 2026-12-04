# Native D3D12 migration — phase 1

This branch builds BenchmarkHost12.exe from the SAME landscape, mesh generation, material shader, TAA, shadows, HDR mapping, post-processing and camera source as BenchmarkHost.exe. Its scene renderer uses real ID3D12Device, command lists, a direct queue, PSOs, root signatures, descriptor heaps, explicit transitions and fence-managed resource lifetimes. D3D11 descriptions remain in the common scene code only as legacy data structs. There is no D3D11On12 translation.

The original D3D11 BenchmarkHost.exe and BenchmarkHost11.exe remain the default and reference until native execution and visual parity are verified. D3D12 image replay and D3D12-specific add-on capture/inspection zoom are not migrated yet. Native HDR reference input saving and scene timestamps have been ported, but need live validation. GPU marker ranges are enabled for native host diagnostic runs. Existing shader benchmarking scripts are unchanged.

Run BenchmarkHost12.exe --mode pq --width 3440 --height 1440 --fps 120 or --mode scrgb. Use full-add-on ReShade in the same folder and load through Nsight GPU Trace (D3D12). Confirm HDR output and scene appearance before relying on timings.

## NVIDIA Streamline integration (next phase)

Real DLSS SR + DLSS Frame Generation + Reflex require the signed Streamline SDK runtime (NVIDIA Developer download). DLLs are no longer in the public Git repository. Do not copy game DLLs or use an unverified download. Official: https://developer.nvidia.com/rtx/streamline/get-started

Requirements:
- Use SDK header/runtime versions from the same package and manual hook integration. Initialize Streamline before DXGI/D3D12. Register native device, handle proxy swapchain creation/recreation, correct shutdown, feature support, and errors.
- Separate render and display dimensions. Render scene and depth at selected internal resolution; DLSS SR consumes linear HDR input before final output encoding, produces full-resolution linear HDR for bloom/present. Keep native/TAA fallback; actual feature status must be exposed.
- Supply actual depth and current-to-previous motion vectors (camera, wind, object motion, sky and water as appropriate), jitter conventions and reset flags, camera matrices and frame tokens. Never use static zero vectors as a purported general integration.
- Tag HUD-less color/depth/motion, optional UI and required lifetimes; set common constants; integrate Reflex marker/sleep sequence; evaluate DLSS SR on native command list; use Streamline FG present path.
- Test supported FG multipliers with slIsFeatureSupported and actual DLSS-G state; RTX 4080 normally supports 2x FG, not native 4x MFG. Do not pretend unsupported multipliers are working.
- Inspect ordering of ReShade and Streamline's Present hook; determine whether X36 runs before FG (rendered frames only) or after FG (generated frames too). Validate shader motion history/rolling APL on the actual path. Report rendered FPS, displayed FPS and X36 execution count separately.
- Verify Nsight captures with NVIDIA counters; benchmark without profiler overhead for acceptance.
- No fake DLSS or synthetic FG. The phase-1 binary explicitly refuses --dlss/--framegen. CI can validate WARP resource and draw behavior but cannot validate hardware features without RTX hardware and SDK runtime.

Reference: https://github.com/NVIDIA-RTX/Streamline/tree/main/docs
