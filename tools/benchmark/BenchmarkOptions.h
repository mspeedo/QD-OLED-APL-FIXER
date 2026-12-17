#pragma once
#include <cstdio>
#include <cstring>

// The option catalog is shared by the actual command-line parser and the
// capability output. Define new CLI options here, then use their descriptor
// in the parser. Metadata describes syntax, not a hardware capability promise.
namespace bench_options {
struct Option {
    const char* name;
    const wchar_t* wide;
    const char* type;
    const char* values;
    const char* default_value;
    const char* backend;
    const char* scope;
    const char* description;
};
#define BENCH_OPTIONS(X) \
    X(capabilities, "--capabilities", "flag", "", "", "all", "discovery", "Print JSON capability manifest and exit before initialization.") \
    X(mode, "--mode", "enum", "pq,scrgb,sdr", "pq", "all", "interactive", "Output color mode.") \
    X(camera, "--camera", "enum", "static,still,pan,figure-eight,apl-sweep,sweep,warp-mouse,warp-spin,warp-snap,warp-reverse,warp-walk,warp-probe,warp-reference", "static", "all", "interactive", "Camera path. Warp cameras require restart. Probe and reference require PQ DLSS without FG.") \
    X(lighting, "--lighting", "enum", "sunset,daylight,day,night,dark", "daylight", "all", "interactive", "Lighting preset.") \
    X(width, "--width", "integer", "0 or positive", "0", "all", "interactive", "Windowed width; zero selects monitor-relative size.") \
    X(height, "--height", "integer", "0 or positive", "0", "all", "interactive", "Windowed height; zero selects monitor-relative size.") \
    X(fps, "--fps", "integer", "0 or positive", "120", "all", "interactive", "Rendered FPS cap; zero is uncapped.") \
    X(peak_nits, "--peak-nits", "number", "100..10000", "1300", "all", "interactive", "HDR output peak luminance.") \
    X(dlss, "--dlss", "enum", "off,dlaa,quality,balanced,performance,ultraperformance", "off", "streamline", "interactive", "DLAA or DLSS Super Resolution; requires HDR.") \
    X(framegen, "--framegen", "integer", "1,2,3,4,5,6", "1", "streamline", "interactive", "Presented-frame multiplier; 1 off, 2 conventional FG, 3-6 MFG; requires PQ and runtime support.") \
    X(mfg_unlocker, "--mfg-unlocker", "flag", "", "false", "streamline", "interactive", "Explicitly opt into an independently installed local third-party MFG Unlocker; requires framegen >=3. Does not install anything.") \
    X(rt, "--rt", "optional-enum", "off,0,high,2,pathtraced,pt,ultra,3", "off", "dxr", "interactive", "DXR tier; flag without value selects high. Hardware DXR 1.1 required.") \
    X(rt_mode, "--rt-mode", "optional-enum", "off,0,high,2,pathtraced,pt,ultra,3", "off", "dxr", "interactive", "Alias for --rt.") \
    X(fullscreen, "--fullscreen", "flag", "", "false", "all", "interactive", "Borderless fullscreen at native monitor resolution.") \
    X(windowed, "--windowed", "flag", "", "true", "all", "interactive", "Use normal window.") \
    X(no_taa, "--no-taa", "flag", "", "false", "all", "interactive", "Disable TAA; DLSS enables temporal rendering.") \
    X(no_ao, "--no-ao", "flag", "", "false", "all", "interactive", "Disable AO/contact shadows.") \
    X(no_bloom, "--no-bloom", "flag", "", "false", "all", "interactive", "Disable bloom.") \
    X(no_balloons, "--no-balloons", "flag", "", "false", "all", "interactive", "Omit balloons.") \
    X(artifact_stress, "--artifact-stress", "flag", "", "false", "all", "interactive", "Enable artifact stress content.") \
    X(no_artifact_stress, "--no-artifact-stress", "flag", "", "true", "all", "interactive", "Disable artifact stress content.") \
    X(raw_artifact_stress, "--raw-artifact-stress", "flag", "", "true", "all", "interactive", "Select raw stress jitter.") \
    X(stable_artifact_stress, "--stable-artifact-stress", "flag", "", "false", "all", "interactive", "Select stable stress coverage.") \
    X(freeze_animation, "--freeze-animation", "flag", "", "false", "all", "interactive", "Pause animation; FG can suspend.") \
    X(freeze_jitter, "--freeze-jitter", "flag", "", "false", "all", "legacy", "Alias for --no-taa.") \
    X(fixed_scene_step, "--fixed-scene-step", "flag", "", "false", "all", "interactive", "Advance scene by fixed FPS timestep.") \
    X(patterns, "--patterns", "flag", "", "false", "all", "interactive", "Start with reference chart; FG can suspend.") \
    X(hdr_stats, "--hdr-stats", "flag", "", "false", "all", "interactive", "Enable HDR diagnostics; disable for timing.") \
    X(gpu_profile, "--gpu-profile", "flag", "", "false", "all", "interactive", "Enable host GPU profiler; disable for timing.") \
    X(flush_l2, "--flush-l2", "flag", "", "false", "all", "interactive", "Flush L2 before ReShade; stress test.") \
    X(legacy_cloud_shader, "--legacy-cloud-shader", "flag", "", "false", "all", "interactive", "Select diagnostic legacy cloud shader.") \
    X(legacy_cloud_motion, "--legacy-cloud-motion", "flag", "", "false", "all", "interactive", "Select legacy far-plane cloud motion.") \
    X(legacy_sky_pass, "--legacy-sky-pass", "flag", "", "", "all", "legacy", "Accepted but ignored.") \
    X(split_sky_pass, "--split-sky-pass", "flag", "", "", "all", "legacy", "Accepted but ignored.") \
    X(quality, "--quality", "string", "", "", "all", "legacy", "Accepted but ignored; high quality fixed.") \
    X(reshade_native, "--reshade-native", "flag", "", "false", "d3d12", "interactive", "Native ReShade integration rather than proxy; interactive mode only.") \
    X(debug_d3d12, "--debug-d3d12", "flag", "", "false", "d3d12", "diagnostic", "Enable D3D12 debug layer; not for performance timing.") \
    X(bench, "--bench", "flag", "", "false", "all", "offline", "Built-in automated sweep; separate from bridge interactive profiling.") \
    X(reference_test, "--reference-test", "flag", "", "false", "all", "offline", "Reference SSAA capture mode.") \
    X(ssaa_samples, "--ssaa-samples", "integer", "16,64,256", "64", "all", "offline", "Reference SSAA sample count.") \
    X(capture_native_frame, "--capture-native-frame", "flag", "", "false", "all", "offline", "Capture ordinary PQ rendering, no DLSS/FG.") \
    X(done_file, "--done-file", "path", "", "bench_done.flag", "all", "local-only", "Output completion marker path.") \
    X(timeout, "--timeout", "integer", "0 or positive", "0", "all", "offline", "Automated run timeout in seconds.") \
    X(image, "--image", "path", "", "", "d3d11", "local-only", "Replay one HDR image.") \
    X(image_folder, "--image-folder", "path", "", "", "d3d11", "local-only", "Replay directory of HDR images.") \
    X(check_replay, "--check-replay", "flag", "", "", "d3d11", "diagnostic", "Run replay self-test.") \
    X(check_zoom, "--check-zoom", "flag", "", "", "all", "diagnostic", "Run inspection zoom self-test.") \
    X(check_rt_filter, "--check-rt-filter", "flag", "", "", "dxr", "diagnostic", "Run DXR filtering self-test.") \
    X(check_native12, "--check-native12", "flag", "", "", "d3d12", "diagnostic", "Run native D3D12 self-test.") \
    X(check_motion_shaders, "--check-motion-shaders", "flag", "", "", "all", "diagnostic", "Compile motion shaders.") \
    X(check_firefly_pipeline, "--check-firefly-pipeline", "flag", "", "", "d3d12", "diagnostic", "Check firefly graphics PSO.") \
    X(check_shaders, "--check-shaders", "flag", "", "", "all", "diagnostic", "Compile shaders.") \
    X(check_motion_pipelines, "--check-motion-pipelines", "flag", "", "", "d3d12", "diagnostic", "Check motion pipeline states.")
#define DECLARE(id, name, type, values, def, backend, scope, desc) \
    inline constexpr Option id{name,L##name,type,values,def,backend,scope,desc};
BENCH_OPTIONS(DECLARE)
#undef DECLARE
#define ENTRY(id, name, type, values, def, backend, scope, desc) &id,
inline constexpr const Option* catalog[]={BENCH_OPTIONS(ENTRY)};
#undef ENTRY
#undef BENCH_OPTIONS

inline bool BuiltFor(const char* backend) {
    if(std::strcmp(backend,"all")==0)return true;
#ifdef BENCH_NATIVE_D3D12
    if(std::strcmp(backend,"d3d12")==0)return true;
#else
    if(std::strcmp(backend,"d3d11")==0)return true;
#endif
#ifdef BENCH_DXR
    if(std::strcmp(backend,"dxr")==0)return true;
#endif
#ifdef BENCH_STREAMLINE
    if(std::strcmp(backend,"streamline")==0)return true;
#endif
    return false;
}
inline void JsonString(const char* s) {
    std::putchar('"');
    for(;*s;++s){
        const unsigned char c=static_cast<unsigned char>(*s);
        if(c=='"'||c=='\\'){std::putchar('\\');std::putchar(c);}
        else if(c<32)std::printf("\\u%04x",unsigned(c));
        else std::putchar(c);
    }
    std::putchar('"');
}
inline void Field(const char* key,const char* value){
    JsonString(key);std::putchar(':');JsonString(value);
}
inline void PrintCapabilities(){
    std::printf("{\"schema\":1,\"protocol\":\"QDOLED_BENCH_CAPABILITIES_V1\",\"application\":\"QDOLEDShaderBenchHost\",\"backend\":");
#ifdef BENCH_NATIVE_D3D12
    JsonString("d3d12");
#else
    JsonString("d3d11");
#endif
    std::printf(",\"build_date\":");JsonString(__DATE__ " " __TIME__);
    std::printf(",\"hardware_verified\":false,\"options\":[");
    bool first=true;
    for(const Option* o:catalog){
        if(!first)std::putchar(',');first=false;
        std::putchar('{');Field("flag",o->name);std::putchar(',');
        Field("type",o->type);std::putchar(',');Field("values",o->values);std::putchar(',');
        Field("default",o->default_value);std::putchar(',');Field("backend",o->backend);std::putchar(',');
        Field("scope",o->scope);std::putchar(',');Field("description",o->description);
        std::printf(",\"available_in_build\":%s}",BuiltFor(o->backend)?"true":"false");
    }
    std::printf("],\"live_ipc\":{\"protocol\":1,\"reset\":true,\"capture\":{\"protocol\":1,\"query_id\":20,\"arm_id\":21,\"requires_benchmark_addon\":true},\"settings\":[");
    std::printf(R"JSON({"key":"paused","id":2,"type":"boolean"},{"key":"taa","id":3,"type":"boolean"},{"key":"ao","id":4,"type":"boolean"},{"key":"bloom","id":5,"type":"boolean"},{"key":"balloons","id":6,"type":"boolean"},{"key":"artifact_stress","id":7,"type":"boolean"},{"key":"patterns","id":8,"type":"boolean"},{"key":"gpu_profile","id":9,"type":"boolean"},{"key":"hdr_stats","id":10,"type":"boolean"},{"key":"camera","id":11,"values":["pan","static"]},{"key":"lighting","id":12,"values":["sunset","daylight","night"]},{"key":"fullscreen","id":13,"type":"boolean"}]}})JSON");
    std::putchar('\n');
}
} // namespace bench_options
