// Generic ReShade 6.x Shader Benchmark Add-on (ShaderBench.addon64)
// Works with ANY shader version (old, current, future) via external bench_config.txt.
// Measures exact hardware GPU time around ReShade effect execution using D3D11/D3D12 timestamp queries.

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include "BenchSceneSync.h"
#include <d3d11.h>
#include <d3d12.h>
#include <wrl/client.h>

#include <reshade.hpp>

// Keep benchmark artifacts compatible with the ReShade 6.8 runtime.
static_assert(RESHADE_API_VERSION == 20, "Build ShaderBench against ReShade SDK v6.8.0 (API 20).");

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <numeric>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using Microsoft::WRL::ComPtr;
#include "ReferenceTest.h"
#include "BenchmarkCapture.h"
#include "InspectionZoom.h"

extern "C" __declspec(dllexport) const char *NAME = "QD-OLED Shader Benchmark";
extern "C" __declspec(dllexport) const char *DESCRIPTION =
    "Generic automated ReShade shader benchmark and compile-verification add-on driven by bench_config.txt.";

namespace
{
constexpr uint32_t kQueryRingSize = 6;

struct UniformSetting
{
    std::string kind; // "bool", "int", "uint", "float", or "auto"
    std::string name;
    std::string value;
};

struct BenchCase
{
    std::string name;
    std::map<std::string, std::string> defines;
    std::vector<UniformSetting> uniforms;
};

struct BenchConfig
{
    std::string effect = "EOTF_Boost_X36.fx";
    std::string technique = "EOTF_Boost_1D_APL_LUT";
    std::string outputCsv = "results.txt";
    std::string doneFile = "bench_done.flag";
    int warmupFrames = 192;
    int sampleFrames = 384;
    std::vector<BenchCase> cases;
};

struct D3D11QuerySlot
{
    ComPtr<ID3D11Query> disjoint;
    ComPtr<ID3D11Query> tsStart;
    ComPtr<ID3D11Query> tsEnd;
    bool open = false;
    bool submitted = false;
};

enum class BenchState
{
    Idle,
    WaitInitialLoad,
    SetupCase,
    WaitReload,
    ApplyUniforms,
    RestoreBaseline,
    Warmup,
    Measure,
    Done
};

// Store names and types rather than handles, which become invalid on reload.
struct SavedUniform
{
    std::string name;
    reshade::api::format type=reshade::api::format::unknown;
    uint32_t rows=0,columns=0,arrayLength=0;
    std::vector<uint32_t> values;
};
struct SavedTechnique
{
    std::string effect,name;
    bool enabled=false;
};

// D3D12 post-effect inspection renderer. ReShade owns the immediate
// command list/descriptor heaps; the API keeps their lifetimes synchronized.
// Never retain a swapchain buffer or its RTV across frames.
class InspectionZoom12 {
    reshade::api::resource copy={};
    reshade::api::resource_view srv={};
    reshade::api::pipeline_layout layout={};
    reshade::api::pipeline pipeline={};
    uint32_t width=0,height=0;
    reshade::api::format fmt=reshade::api::format::unknown;
public:
    void reset(reshade::api::effect_runtime* rt){
        auto* dev=rt->get_device();
        if(copy.handle||layout.handle||pipeline.handle||srv.handle){
            // Runtime reset/resize is outside active effect rendering.
            // ReShade waits for its own queue; explicitly wait before freeing.
            rt->get_command_queue()->wait_idle();
            if(srv.handle)dev->destroy_resource_view(srv);
            if(copy.handle)dev->destroy_resource(copy);
            if(pipeline.handle)dev->destroy_pipeline(pipeline);
            if(layout.handle)dev->destroy_pipeline_layout(layout);
        }
        copy={};srv={};layout={};pipeline={};width=height=0;fmt=reshade::api::format::unknown;
    }
    bool draw(reshade::api::effect_runtime* rt,reshade::api::command_list* cl,
        reshade::api::resource target,reshade::api::resource_view rtv,
        reshade::api::resource_usage state,const inspection_zoom::View& view){
        using namespace reshade::api;
        if(!cl||!target.handle||!rtv.handle||view.scale<=1.0)return false;
        auto* dev=rt->get_device();
        const auto desc=dev->get_resource_desc(target);
        const auto typed=dev->get_resource_view_desc(rtv).format;
        const auto f=format_to_default_typed(typed,0);
        if(desc.type!=resource_type::texture_2d||desc.texture.samples!=1||
           desc.texture.depth_or_layers!=1||desc.texture.levels!=1||
           !desc.texture.width||!desc.texture.height||
           (f!=format::r10g10b10a2_unorm&&f!=format::r16g16b16a16_float&&
            f!=format::r8g8b8a8_unorm&&f!=format::b8g8r8a8_unorm))return false;
        uint32_t w=0,h=0;rt->get_screenshot_width_and_height(&w,&h);
        if(w!=desc.texture.width||h!=desc.texture.height)return false;
        // A runtime is recreated on swapchain resize. Refuse an unexpected
        // live size/format change rather than freeing in-flight resources.
        if(copy.handle&&(width!=w||height!=h||fmt!=f))return false;
        if(!layout.handle){
            const pipeline_layout_param params[]={
                descriptor_range{0,0,0,1,shader_stage::pixel,1,descriptor_type::shader_resource_view},
                constant_range{0,0,0,4,shader_stage::pixel}};
            if(!dev->create_pipeline_layout(2,params,&layout))return false;
        }
        if(!pipeline.handle){
            ComPtr<ID3DBlob> v,p,err;
            const auto* src=inspection_zoom::kShader;
            if(FAILED(D3DCompile(src,std::strlen(src),"InspectionZoom12",nullptr,nullptr,"VS","vs_5_0",D3DCOMPILE_OPTIMIZATION_LEVEL3,0,&v,&err)))return false;
            err.Reset();
            if(FAILED(D3DCompile(src,std::strlen(src),"InspectionZoom12",nullptr,nullptr,"PS","ps_5_0",D3DCOMPILE_OPTIMIZATION_LEVEL3,0,&p,&err)))return false;
            shader_desc vs={v->GetBufferPointer(),v->GetBufferSize()},ps={p->GetBufferPointer(),p->GetBufferSize()};
            primitive_topology topology=primitive_topology::triangle_list;
            blend_desc blend={};blend.render_target_write_mask[0]=0xF;
            rasterizer_desc raster={};raster.cull_mode=cull_mode::none;raster.scissor_enable=true;
            depth_stencil_desc depth={};depth.depth_enable=false;depth.depth_write_mask=false;depth.stencil_enable=false;
            format output=typed;
            pipeline_subobject objects[]={
                {pipeline_subobject_type::vertex_shader,1,&vs},
                {pipeline_subobject_type::pixel_shader,1,&ps},
                {pipeline_subobject_type::primitive_topology,1,&topology},
                {pipeline_subobject_type::blend_state,1,&blend},
                {pipeline_subobject_type::rasterizer_state,1,&raster},
                {pipeline_subobject_type::depth_stencil_state,1,&depth},
                {pipeline_subobject_type::render_target_formats,1,&output}};
            if(!dev->create_pipeline(layout,static_cast<uint32_t>(sizeof(objects)/sizeof(objects[0])),objects,&pipeline))return false;
        }
        if(!copy.handle){
            const resource_desc cd(w,h,1,1,f,1,memory_heap::default_,resource_usage::copy_dest|resource_usage::shader_resource);
            if(!dev->create_resource(cd,nullptr,resource_usage::shader_resource,&copy))return false;
            width=w;height=h;fmt=f;
        }
        if(!srv.handle&&!dev->create_resource_view(copy,resource_usage::shader_resource,resource_view_desc(f),&srv))return false;
        cl->barrier(target,state,resource_usage::copy_source);
        cl->barrier(copy,resource_usage::shader_resource,resource_usage::copy_dest);
        cl->copy_resource(target,copy);
        cl->barrier(copy,resource_usage::copy_dest,resource_usage::shader_resource);
        cl->barrier(target,resource_usage::copy_source,resource_usage::render_target);
        cl->bind_pipeline(pipeline_stage::all_graphics,pipeline);
        const float crop[4]={float(view.x*w),float(view.y*h),float(view.span()),0};
        cl->push_constants(shader_stage::pixel,layout,1,0,4,crop);
        cl->push_descriptors(shader_stage::pixel,layout,0,descriptor_table_update{{},0,0,1,descriptor_type::shader_resource_view,&srv});
        const viewport vp={0,0,float(w),float(h),0,1};
        const rect sc={0,0,static_cast<int32_t>(w),static_cast<int32_t>(h)};
        cl->bind_viewports(0,1,&vp);cl->bind_scissor_rects(0,1,&sc);
        cl->bind_render_targets_and_depth_stencil(1,&rtv);
        cl->draw(3,1,0,0);
        if(state!=resource_usage::render_target)cl->barrier(target,resource_usage::render_target,state);
        return true;
    }
};

struct __declspec(uuid("7c4a9b12-8e34-4f1a-9d21-6c5e8a2f3b91")) BenchRuntimeData
{
    bool enabled = false;
    bool referenceCapture = false;
    benchmark_capture::Request bridgeCapture;
    benchmark_capture::Image bypassFrame;
    bool bypassReady=false;
    bool inspection=false, overlayOpen=false, zoomApplied=false, zoomErrorLogged=false;
    inspection_zoom::Renderer zoom;
    InspectionZoom12 zoom12;
    BenchConfig cfg;
    BenchState state = BenchState::Idle;

    size_t caseIdx = 0;
    std::map<std::string, std::string> appliedDefines;
    std::map<std::string,std::optional<std::string>> originalDefines;
    std::vector<SavedUniform> baselineUniforms;
    std::vector<SavedTechnique> baselineTechniques;
    bool baselineCaptured=false;
    bool originalEffectsEnabled=true;
    bool reloadedSinceRequest = false;
    bool initialReloadDone = false;
    uint32_t settleFrames = 0;
    ULONGLONG initStartTick = 0;
    ULONGLONG reloadStartTick = 0;
    uint32_t warmupLeft = 0;
    uint32_t measureFrames = 0;
    bool csvHeaderWritten = false;
    BenchSceneSync sceneSync;
    LONG sceneEpoch=0;
    uint32_t syncWarmupSeen=0;
    bool syncInvalid=false;
    ULONGLONG drainStartTick=0;

    std::vector<double> samplesMs;

    // GPU timing backend
    reshade::api::device_api api = reshade::api::device_api::d3d11;
    bool gpuTimerReady = false;

    // D3D11 queries
    std::vector<D3D11QuerySlot> d11Slots;
    uint64_t writeIdx = 0;
    uint64_t readIdx = 0;
    int activeSlot = -1;

    // D3D12 queries
    ComPtr<ID3D12QueryHeap> d12Heap;
    ComPtr<ID3D12Resource> d12Readback;
    uint64_t *d12Mapped = nullptr;
    uint64_t d12Freq = 0;

    // QPC fallback
    LARGE_INTEGER qpcFreq = {};
    LARGE_INTEGER qpcStart = {};
    bool qpcActive = false;
};

// The public swapchain present event precedes the runtime's effects and GUI.
// Track runtime ownership explicitly; only the selected swapchain may supply a bypass image.
static std::mutex captureRuntimeMutex;
static std::vector<reshade::api::effect_runtime *> captureRuntimes;

static std::string Trim(const std::string &s)
{
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

static bool LoadBenchConfig(const std::string &path, BenchConfig &out)
{
    std::ifstream f(path);
    if (!f.is_open())
        return false;

    BenchCase *curCase = nullptr;
    std::string line;
    while (std::getline(f, line))
    {
        std::string t = Trim(line);
        if (t.empty() || t[0] == '#' || t[0] == ';')
            continue;

        if (t.front() == '[' && t.back() == ']')
        {
            std::string sec = t.substr(1, t.size() - 2);
            if (sec.rfind("case:", 0) == 0)
            {
                out.cases.push_back(BenchCase{});
                curCase = &out.cases.back();
                curCase->name = Trim(sec.substr(5));
            }
            else
            {
                curCase = nullptr;
            }
            continue;
        }

        size_t eq = t.find('=');
        if (eq == std::string::npos)
            continue;

        std::string key = Trim(t.substr(0, eq));
        std::string val = Trim(t.substr(eq + 1));

        if (!curCase)
        {
            if (key == "effect") out.effect = val;
            else if (key == "technique") out.technique = val;
            else if (key == "output") out.outputCsv = val;
            else if (key == "done_file") out.doneFile = val;
            else if (key == "warmup") out.warmupFrames = std::max(1, std::atoi(val.c_str()));
            else if (key == "samples") out.sampleFrames = std::max(10, std::atoi(val.c_str()));
        }
        else
        {
            if (key.rfind("define:", 0) == 0)
            {
                curCase->defines[Trim(key.substr(7))] = val;
            }
            else if (key.rfind("bool:", 0) == 0)
            {
                curCase->uniforms.push_back({ "bool", Trim(key.substr(5)), val });
            }
            else if (key.rfind("int:", 0) == 0)
            {
                curCase->uniforms.push_back({ "int", Trim(key.substr(4)), val });
            }
            else if (key.rfind("uint:", 0) == 0)
            {
                curCase->uniforms.push_back({ "uint", Trim(key.substr(5)), val });
            }
            else if (key.rfind("float:", 0) == 0)
            {
                curCase->uniforms.push_back({ "float", Trim(key.substr(6)), val });
            }
            else if (key.rfind("uniform:", 0) == 0)
            {
                curCase->uniforms.push_back({ "auto", Trim(key.substr(8)), val });
            }
        }
    }

    return !out.cases.empty();
}

static void InitGpuTimers(reshade::api::effect_runtime *runtime, BenchRuntimeData &data)
{
    QueryPerformanceFrequency(&data.qpcFreq);
    data.api = runtime->get_device()->get_api();
    data.gpuTimerReady = false;

    if (data.api == reshade::api::device_api::d3d11)
    {
        ID3D11Device *dev = reinterpret_cast<ID3D11Device *>(runtime->get_device()->get_native());
        if (!dev) return;

        D3D11_QUERY_DESC dq = { D3D11_QUERY_TIMESTAMP_DISJOINT, 0 };
        D3D11_QUERY_DESC tq = { D3D11_QUERY_TIMESTAMP, 0 };
        bool ok = true;
        // Deterministic host: reserve one query set for every exact sample
        // frame. Never drop a measurement due to a full asynchronous ring.
        const size_t count=data.sceneSync.Valid()?static_cast<size_t>(data.cfg.sampleFrames):kQueryRingSize;
        data.d11Slots.resize(count);
        for (size_t i = 0; i < count; ++i)
        {
            if (FAILED(dev->CreateQuery(&dq, &data.d11Slots[i].disjoint)) ||
                FAILED(dev->CreateQuery(&tq, &data.d11Slots[i].tsStart)) ||
                FAILED(dev->CreateQuery(&tq, &data.d11Slots[i].tsEnd)))
            {
                ok = false;
                break;
            }
        }
        data.gpuTimerReady = ok;
    }
    else if (data.api == reshade::api::device_api::d3d12)
    {
        ID3D12Device *dev = reinterpret_cast<ID3D12Device *>(runtime->get_device()->get_native());
        ID3D12CommandQueue *queue = reinterpret_cast<ID3D12CommandQueue *>(runtime->get_command_queue()->get_native());
        if (!dev || !queue) return;

        if (FAILED(queue->GetTimestampFrequency(&data.d12Freq)) || data.d12Freq == 0)
            return;

        D3D12_QUERY_HEAP_DESC qhDesc = {};
        qhDesc.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
        qhDesc.Count = kQueryRingSize * 2;
        if (FAILED(dev->CreateQueryHeap(&qhDesc, IID_PPV_ARGS(&data.d12Heap))))
            return;

        D3D12_HEAP_PROPERTIES hp = {};
        hp.Type = D3D12_HEAP_TYPE_READBACK;
        D3D12_RESOURCE_DESC rd = {};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width = kQueryRingSize * 2 * sizeof(uint64_t);
        rd.Height = 1;
        rd.DepthOrArraySize = 1;
        rd.MipLevels = 1;
        rd.SampleDesc.Count = 1;
        rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        if (FAILED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
                                                D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                IID_PPV_ARGS(&data.d12Readback))))
            return;

        void *mapped = nullptr;
        D3D12_RANGE readRange = { 0, static_cast<SIZE_T>(rd.Width) };
        if (FAILED(data.d12Readback->Map(0, &readRange, &mapped)))
            return;
        data.d12Mapped = static_cast<uint64_t *>(mapped);
        data.gpuTimerReady = true;
    }
}

static void ResetTimerRing(BenchRuntimeData &data)
{
    data.writeIdx = 0;
    data.readIdx = 0;
    data.activeSlot = -1;
    data.qpcActive = false;
    for(auto& slot:data.d11Slots)
    {
        slot.open=false;
        slot.submitted=false;
    }
}

static std::string GetBufferColorSpaceString(reshade::api::effect_runtime *runtime)
{
    char buf[32] = {};
    if (runtime->get_preprocessor_definition("BUFFER_COLOR_SPACE", buf) && buf[0] != '\0')
        return std::string(buf);

    auto bb = runtime->get_current_back_buffer();
    if (bb.handle != 0)
    {
        auto desc = runtime->get_device()->get_resource_desc(bb);
        switch (desc.texture.format)
        {
        case reshade::api::format::r10g10b10a2_unorm:    return "10bit_PQ";
        case reshade::api::format::r16g16b16a16_float:  return "16f_scRGB";
        case reshade::api::format::r8g8b8a8_unorm:
        case reshade::api::format::r8g8b8a8_unorm_srgb:
        case reshade::api::format::b8g8r8a8_unorm:
        case reshade::api::format::b8g8r8a8_unorm_srgb: return "8bit_SDR";
        default: break;
        }
    }
    return "unknown";
}

static std::string GetSystemDecimalSeparator()
{
    char buf[16] = {};
    if (GetLocaleInfoA(LOCALE_USER_DEFAULT, LOCALE_SDECIMAL, buf, static_cast<int>(sizeof(buf))) > 1 && buf[0] != '\0')
        return std::string(buf);
    return ".";
}

static std::string FormatLocaleDouble(double v, const std::string &decSep)
{
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.4f", v);
    std::string s(buf);
    if (decSep != ".")
    {
        size_t pos = s.find('.');
        if (pos != std::string::npos)
            s.replace(pos, 1, decSep);
    }
    return s;
}

static void WriteCsvRow(
    reshade::api::effect_runtime *runtime,
    BenchRuntimeData &data,
    const std::string &caseName,
    const std::string &status,
    double medianMs,
    double meanMs,
    double p95Ms,
    double minMs,
    double maxMs,
    size_t validSamples)
{
    const std::string sep = "\t";
    const std::string dec = GetSystemDecimalSeparator();

    std::ios::openmode mode = data.csvHeaderWritten ? (std::ios::out | std::ios::app) : (std::ios::out | std::ios::trunc);
    std::ofstream out(data.cfg.outputCsv, mode);
    if (!out.is_open())
        return;

    if (!data.csvHeaderWritten)
    {
        out << "case" << sep << "status" << sep << "color_space" << sep << "width" << sep << "height" << sep
            << "timer" << sep << "samples" << sep << "median_ms" << sep << "mean_ms" << sep
            << "p95_ms" << sep << "min_ms" << sep << "max_ms\n";
        data.csvHeaderWritten = true;
    }

    uint32_t w = 0, h = 0;
    runtime->get_screenshot_width_and_height(&w, &h);
    const char *timerName = data.gpuTimerReady
        ? (data.api == reshade::api::device_api::d3d12 ? "d3d12_gpu" : "d3d11_gpu")
        : "cpu_qpc";

    std::ostringstream oss;
    oss << caseName << sep
        << status << sep
        << GetBufferColorSpaceString(runtime) << sep
        << w << sep << h << sep
        << timerName << sep
        << validSamples << sep
        << FormatLocaleDouble(medianMs, dec) << sep
        << FormatLocaleDouble(meanMs, dec) << sep
        << FormatLocaleDouble(p95Ms, dec) << sep
        << FormatLocaleDouble(minMs, dec) << sep
        << FormatLocaleDouble(maxMs, dec) << "\n";

    std::string line = oss.str();
    out << line;
    out.flush();

    reshade::log::message(reshade::log::level::info, line.c_str());
}

static void WriteDoneFlag(const std::string &path)
{
    std::ofstream f(path, std::ios::out | std::ios::trunc);
    f << "done\n";
    f.flush();
}

static void ApplyUniformSetting(
    reshade::api::effect_runtime *runtime,
    const std::string &effectName,
    const UniformSetting &u)
{
    auto var = runtime->find_uniform_variable(effectName.c_str(), u.name.c_str());
    if (var.handle == 0)
        return; // Gracefully skip controls that do not exist in older shader versions

    if (u.kind == "bool")
    {
        bool b = (u.value == "1" || u.value == "true" || u.value == "TRUE");
        runtime->set_uniform_value_bool(var, b);
    }
    else if (u.kind == "int")
    {
        int32_t v = static_cast<int32_t>(std::atoi(u.value.c_str()));
        runtime->set_uniform_value_int(var, v);
    }
    else if (u.kind == "uint")
    {
        uint32_t v = static_cast<uint32_t>(std::strtoul(u.value.c_str(), nullptr, 10));
        runtime->set_uniform_value_uint(var, v);
    }
    else if (u.kind == "float")
    {
        float v = static_cast<float>(std::atof(u.value.c_str()));
        runtime->set_uniform_value_float(var, v);
    }
    else
    {
        reshade::api::format baseType = reshade::api::format::unknown;
        runtime->get_uniform_variable_type(var, &baseType);
        if (baseType == reshade::api::format::r32_float)
            runtime->set_uniform_value_float(var, static_cast<float>(std::atof(u.value.c_str())));
        else if (baseType == reshade::api::format::r32_sint)
            runtime->set_uniform_value_int(var, static_cast<int32_t>(std::atoi(u.value.c_str())));
        else if (baseType == reshade::api::format::r32_uint)
            runtime->set_uniform_value_uint(var, static_cast<uint32_t>(std::strtoul(u.value.c_str(), nullptr, 10)));
        else
            runtime->set_uniform_value_bool(var, u.value == "1" || u.value == "true");
    }
}

static bool IsUserUniform(reshade::api::effect_runtime* rt,reshade::api::effect_uniform_variable v)
{
    // ReShade owns source-annotated values (timer, framecount, input etc.).
    size_t len=0;
    return !rt->get_annotation_string_from_uniform_variable(v,"source",nullptr,&len);
}
static void CaptureBaseline(reshade::api::effect_runtime* rt,BenchRuntimeData& data)
{
    using reshade::api::format;
    data.originalEffectsEnabled=rt->get_effects_state();
    rt->enumerate_uniform_variables(data.cfg.effect.c_str(),[&](reshade::api::effect_runtime* runtime,reshade::api::effect_uniform_variable v){
        if(!IsUserUniform(runtime,v))return;
        SavedUniform u;
        size_t len=0;
        runtime->get_uniform_variable_name(v,nullptr,&len);
        if(!len)return;
        std::vector<char> name(len);
        runtime->get_uniform_variable_name(v,name.data(),&len);
        u.name=name.data();
        runtime->get_uniform_variable_type(v,&u.type,&u.rows,&u.columns,&u.arrayLength);
        size_t components=static_cast<size_t>(u.rows)*u.columns;
        size_t count=std::max(1u,u.arrayLength);
        if(!components||components>16||count>65536)return;
        u.values.resize(components*count);
        for(size_t i=0;i<count;++i)
        {
            uint32_t* dest=u.values.data()+i*components;
            switch(u.type)
            {
            case format::r32_typeless:
            {
                bool vbool[16]={};
                runtime->get_uniform_value_bool(v,vbool,components,i);
                for(size_t j=0;j<components;++j)dest[j]=vbool[j]?1u:0u;
                break;
            }
            case format::r16_float: case format::r32_float:
            {
                float vals[16]={};
                runtime->get_uniform_value_float(v,vals,components,i);
                std::memcpy(dest,vals,components*sizeof(float));break;
            }
            case format::r16_sint: case format::r32_sint:
            {
                int32_t vals[16]={};
                runtime->get_uniform_value_int(v,vals,components,i);
                std::memcpy(dest,vals,components*sizeof(int32_t));break;
            }
            case format::r16_uint: case format::r32_uint:
                runtime->get_uniform_value_uint(v,dest,components,i);break;
            default:return;
            }
        }
        data.baselineUniforms.push_back(std::move(u));
    });
    rt->enumerate_techniques(nullptr,[&](reshade::api::effect_runtime* runtime,reshade::api::effect_technique t){
        size_t effectLen=0,nameLen=0;
        runtime->get_technique_effect_name(t,nullptr,&effectLen);
        runtime->get_technique_name(t,nullptr,&nameLen);
        if(!effectLen||!nameLen)return;
        std::vector<char> effect(effectLen),name(nameLen);
        runtime->get_technique_effect_name(t,effect.data(),&effectLen);
        runtime->get_technique_name(t,name.data(),&nameLen);
        data.baselineTechniques.push_back({effect.data(),name.data(),runtime->get_technique_state(t)});
    });
    // Only touch effect-local definitions; preserve original scoped values.
    for(const auto& bc:data.cfg.cases)for(const auto& kv:bc.defines)
    {
        if(data.originalDefines.count(kv.first))continue;
        size_t len=0;
        if(rt->get_preprocessor_definition_for_effect(data.cfg.effect.c_str(),kv.first.c_str(),nullptr,&len)&&len)
        {
            std::vector<char> value(len);
            rt->get_preprocessor_definition_for_effect(data.cfg.effect.c_str(),kv.first.c_str(),value.data(),&len);
            data.originalDefines.emplace(kv.first,std::string(value.data()));
        }
        else data.originalDefines.emplace(kv.first,std::nullopt);
    }
    data.baselineCaptured=true;
    std::printf("[ShaderBench] Preserved %zu preset uniforms and %zu technique states.\\n",
                data.baselineUniforms.size(),data.baselineTechniques.size());
}
static void RestoreUniforms(reshade::api::effect_runtime* rt,const BenchRuntimeData& data)
{
    using reshade::api::format;
    for(const auto& u:data.baselineUniforms)
    {
        auto v=rt->find_uniform_variable(data.cfg.effect.c_str(),u.name.c_str());
        if(!v.handle||!IsUserUniform(rt,v))continue;
        format type=format::unknown;uint32_t rows=0,columns=0,arrayLength=0;
        rt->get_uniform_variable_type(v,&type,&rows,&columns,&arrayLength);
        if(type!=u.type||rows!=u.rows||columns!=u.columns||arrayLength!=u.arrayLength)continue;
        size_t components=static_cast<size_t>(rows)*columns;
        for(size_t i=0;i<std::max(1u,arrayLength);++i)
        {
            const uint32_t* src=u.values.data()+i*components;
            switch(type)
            {
            case format::r32_typeless:
            {
                bool vals[16]={};
                for(size_t j=0;j<components;++j)vals[j]=src[j]!=0;
                rt->set_uniform_value_bool(v,vals,components,i);break;
            }
            case format::r16_float: case format::r32_float:
            {
                float vals[16]={};
                std::memcpy(vals,src,components*sizeof(float));
                rt->set_uniform_value_float(v,vals,components,i);break;
            }
            case format::r16_sint: case format::r32_sint:
            {
                int32_t vals[16]={};
                std::memcpy(vals,src,components*sizeof(int32_t));
                rt->set_uniform_value_int(v,vals,components,i);break;
            }
            case format::r16_uint: case format::r32_uint:
                rt->set_uniform_value_uint(v,src,components,i);break;
            default:break;
            }
        }
    }
}
static void RestoreOriginalDefine(reshade::api::effect_runtime* rt,const BenchRuntimeData& data,const std::string& name)
{
    const auto it=data.originalDefines.find(name);
    const char* value=it!=data.originalDefines.end()&&it->second?it->second->c_str():nullptr;
    rt->set_preprocessor_definition_for_effect(data.cfg.effect.c_str(),name.c_str(),value);
}
static void CompleteBenchmark(reshade::api::effect_runtime* rt,BenchRuntimeData& data)
{
    if(data.baselineCaptured)
    {
        RestoreUniforms(rt,data);
        for(const auto& t:data.baselineTechniques)
        {
            auto handle=rt->find_technique(t.effect.c_str(),t.name.c_str());
            if(handle.handle)rt->set_technique_state(handle,t.enabled);
        }
        rt->set_effects_state(data.originalEffectsEnabled);
        data.baselineCaptured=false;
        std::printf("[ShaderBench] Original preset settings restored.\\n");
    }
    data.state=BenchState::Done;
    WriteDoneFlag(data.cfg.doneFile);
}
static void FinishBenchmark(reshade::api::effect_runtime* rt,BenchRuntimeData& data)
{
    if(data.baselineCaptured&&!data.appliedDefines.empty())
    {
        for(const auto& kv:data.appliedDefines)RestoreOriginalDefine(rt,data,kv.first);
        data.appliedDefines.clear();
        data.reloadedSinceRequest=false;
        data.settleFrames=0;
        data.reloadStartTick=GetTickCount64();
        rt->reload_effect_next_frame(data.cfg.effect.c_str());
        data.state=BenchState::RestoreBaseline;
        return;
    }
    CompleteBenchmark(rt,data);
}

static void HarvestTimers(reshade::api::effect_runtime *runtime, BenchRuntimeData &data)
{
    if (!data.gpuTimerReady)
        return;

    if (data.api == reshade::api::device_api::d3d11)
    {
        ID3D11Device *dev = reinterpret_cast<ID3D11Device *>(runtime->get_device()->get_native());
        if (!dev) return;
        ComPtr<ID3D11DeviceContext> ctx;
        dev->GetImmediateContext(&ctx);
        if (!ctx) return;

        while (data.writeIdx-data.readIdx >= (data.sceneSync.Valid()?1u:3u))
        {
            uint32_t slotIdx = static_cast<uint32_t>(data.readIdx % data.d11Slots.size());
            D3D11QuerySlot &slot = data.d11Slots[slotIdx];
            if (!slot.submitted)
            {
                ++data.readIdx;
                continue;
            }

            D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dj = {};
            uint64_t t0 = 0, t1 = 0;
            HRESULT hr0 = ctx->GetData(slot.disjoint.Get(), &dj, sizeof(dj), D3D11_ASYNC_GETDATA_DONOTFLUSH);
            HRESULT hr1 = ctx->GetData(slot.tsStart.Get(), &t0, sizeof(t0), D3D11_ASYNC_GETDATA_DONOTFLUSH);
            HRESULT hr2 = ctx->GetData(slot.tsEnd.Get(), &t1, sizeof(t1), D3D11_ASYNC_GETDATA_DONOTFLUSH);
            if (hr0 != S_OK || hr1 != S_OK || hr2 != S_OK)
            {
                if(data.sceneSync.Valid() && (FAILED(hr0)||FAILED(hr1)||FAILED(hr2)))
                    data.syncInvalid=true;
                break;
            }

            slot.submitted = false;
            ++data.readIdx;

            if (!dj.Disjoint && dj.Frequency > 0 && t1 >= t0)
            {
                double ms = static_cast<double>(t1 - t0) * 1000.0 / static_cast<double>(dj.Frequency);
                data.samplesMs.push_back(ms);
            }
            else if(data.sceneSync.Valid())data.syncInvalid=true;
        }
    }
    else if (data.api == reshade::api::device_api::d3d12 && data.d12Mapped && data.d12Freq > 0)
    {
        while (data.writeIdx - data.readIdx >= 4)
        {
            uint32_t slotIdx = static_cast<uint32_t>(data.readIdx % kQueryRingSize);
            uint64_t t0 = data.d12Mapped[slotIdx * 2 + 0];
            uint64_t t1 = data.d12Mapped[slotIdx * 2 + 1];
            ++data.readIdx;
            if (t1 >= t0)
            {
                double ms = static_cast<double>(t1 - t0) * 1000.0 / static_cast<double>(data.d12Freq);
                data.samplesMs.push_back(ms);
            }
        }
    }
}

static void FinishCurrentCase(reshade::api::effect_runtime *runtime, BenchRuntimeData &data)
{
    const BenchCase &bc = data.cfg.cases[data.caseIdx];
    if(data.sceneSync.Valid() && (data.syncInvalid || data.syncWarmupSeen!=static_cast<uint32_t>(data.cfg.warmupFrames) ||
        data.samplesMs.size()!=static_cast<size_t>(data.cfg.sampleFrames)))
    {
        std::printf("[ShaderBench] [%zu/%zu] %s -> INCOMPLETE_SYNC (%zu/%d samples, %u/%d warmup)\n",
                    data.caseIdx+1,data.cfg.cases.size(),bc.name.c_str(),data.samplesMs.size(),data.cfg.sampleFrames,data.syncWarmupSeen,data.cfg.warmupFrames);
        WriteCsvRow(runtime,data,bc.name,"INCOMPLETE_SYNC",0,0,0,0,0,data.samplesMs.size());
    }
    else if (data.samplesMs.empty())
    {
        std::printf("[ShaderBench] [%zu/%zu] %-30s -> NO_SAMPLES\n",
                    data.caseIdx + 1, data.cfg.cases.size(), bc.name.c_str());
        std::fflush(stdout);
        WriteCsvRow(runtime, data, bc.name, "NO_SAMPLES", 0, 0, 0, 0, 0, 0);
    }
    else
    {
        std::sort(data.samplesMs.begin(), data.samplesMs.end());
        size_t n = data.samplesMs.size();
        double median = (n % 2 == 1)
            ? data.samplesMs[n / 2]
            : 0.5 * (data.samplesMs[n / 2 - 1] + data.samplesMs[n / 2]);
        double mean = std::accumulate(data.samplesMs.begin(), data.samplesMs.end(), 0.0) / static_cast<double>(n);
        size_t p95Idx = std::min(n - 1, static_cast<size_t>(std::floor(0.95 * static_cast<double>(n))));
        double p95 = data.samplesMs[p95Idx];
        double minV = data.samplesMs.front();
        double maxV = data.samplesMs.back();
        std::printf("[ShaderBench] [%zu/%zu] %-30s -> median=%.4f ms  mean=%.4f ms  p95=%.4f ms  (%zu samples)\n",
                    data.caseIdx + 1, data.cfg.cases.size(), bc.name.c_str(), median, mean, p95, n);
        std::fflush(stdout);
        WriteCsvRow(runtime, data, bc.name, "OK", median, mean, p95, minV, maxV, n);
    }

    ++data.caseIdx;
    if (data.caseIdx >= data.cfg.cases.size())
    {
        std::printf("[ShaderBench] All %zu cases complete! Saved %s\n",
                    data.cfg.cases.size(), data.cfg.outputCsv.c_str());
        std::fflush(stdout);
        FinishBenchmark(runtime,data);
    }
    else
    {
        data.state = BenchState::SetupCase;
    }
}

static void OnInitEffectRuntime(reshade::api::effect_runtime *runtime)
{
    auto &data = *runtime->create_private_data<BenchRuntimeData>();
    try { data.bridgeCapture.init(); } catch (...) { data.bridgeCapture.root.clear(); }
    { std::lock_guard<std::mutex> lock(captureRuntimeMutex); captureRuntimes.push_back(runtime); }
    data.inspection=inspection_zoom::Flag(inspection_zoom::kEnabled) &&
        !inspection_zoom::Flag("SHADER_BENCH_AUTO") &&
        (runtime->get_device()->get_api()==reshade::api::device_api::d3d11 ||
         runtime->get_device()->get_api()==reshade::api::device_api::d3d12);
    char refEnv[8]={};
    data.referenceCapture=GetEnvironmentVariableA("SHADER_BENCH_REFERENCE",refEnv,sizeof(refEnv))==1 && std::strcmp(refEnv,"1")==0;
    if (data.referenceCapture)
    {
        reshade::log::message(reshade::log::level::info,"[ShaderBench] Reference capture mode; timing benchmark disabled.");
        return;
    }

    char autoEnv[16] = {};
    DWORD envLen = GetEnvironmentVariableA("SHADER_BENCH_AUTO", autoEnv, static_cast<DWORD>(sizeof(autoEnv)));
    if (envLen == 0 || std::strcmp(autoEnv, "1") != 0)
    {
        data.enabled = false;
        reshade::log::message(reshade::log::level::info, "[ShaderBench] Interactive mode (SHADER_BENCH_AUTO != 1); add-on idle.");
        return;
    }

    if (!LoadBenchConfig("bench_config.txt", data.cfg))
    {
        data.enabled = false;
        return;
    }

    data.enabled = true;
    char syncEnv[8]={};
    const bool syncRequired=GetEnvironmentVariableA("SHADER_BENCH_SCENE_SYNC",syncEnv,sizeof(syncEnv))>0 && std::strcmp(syncEnv,"1")==0;
    if(syncRequired && !data.sceneSync.Open(false))
    {
        WriteCsvRow(runtime,data,"INITIAL_SYNC","SYNC_FAIL",0,0,0,0,0,0);
        data.state=BenchState::Done;WriteDoneFlag(data.cfg.doneFile);return;
    }
    // Limit allocations and ensure the signed shared frame index cannot overflow.
    if(data.sceneSync.Valid() && (data.cfg.sampleFrames>10000 || data.cfg.warmupFrames>1000000))
    {
        WriteCsvRow(runtime,data,"INITIAL_SYNC","INVALID_CONFIG",0,0,0,0,0,0);
        data.state=BenchState::Done;WriteDoneFlag(data.cfg.doneFile);return;
    }
    InitGpuTimers(runtime, data);
    if(data.sceneSync.Valid() && (!data.gpuTimerReady || data.api!=reshade::api::device_api::d3d11))
    {
        WriteCsvRow(runtime,data,"INITIAL_SYNC","GPU_TIMER_FAIL",0,0,0,0,0,0);
        data.state=BenchState::Done;WriteDoneFlag(data.cfg.doneFile);return;
    }
    data.initStartTick = GetTickCount64();
    data.initialReloadDone = false;
    data.settleFrames = 0;
    data.state = BenchState::WaitInitialLoad;
    std::printf("[ShaderBench] Loaded bench_config.txt (%zu cases). Waiting for ReShade to finish compiling shaders...\n",
                data.cfg.cases.size());
    std::fflush(stdout);
    reshade::log::message(reshade::log::level::info, "[ShaderBench] Loaded bench_config.txt; waiting for ReShade shader compilation.");
}

static void OnDestroyEffectRuntime(reshade::api::effect_runtime *runtime)
{
    { std::lock_guard<std::mutex> lock(captureRuntimeMutex);
      captureRuntimes.erase(std::remove(captureRuntimes.begin(),captureRuntimes.end(),runtime),captureRuntimes.end()); }
    auto *data = runtime->get_private_data<BenchRuntimeData>();
    if (data && data->d12Readback && data->d12Mapped)
    {
        data->d12Readback->Unmap(0, nullptr);
        data->d12Mapped = nullptr;
    }
    if(data)data->zoom12.reset(runtime);
    runtime->destroy_private_data<BenchRuntimeData>();
}

static void OnReloadedEffects(reshade::api::effect_runtime *runtime)
{
    auto *data = runtime->get_private_data<BenchRuntimeData>();
    if (!data || !data->enabled)
        return;

    data->reloadedSinceRequest = true;
    data->initialReloadDone = true;
    data->settleFrames = 0;
}

static void OnBeginEffects(
    reshade::api::effect_runtime *runtime,
    reshade::api::command_list *cmd_list,
    reshade::api::resource_view rtv,
    reshade::api::resource_view)
{
    auto *data = runtime->get_private_data<BenchRuntimeData>();
    if(data) {
        // If effects execute, only their actual begin/end targets may be used.
        data->bypassReady=false;
        data->bypassFrame=benchmark_capture::Image{};
        try { data->bridgeCapture.begin(runtime,cmd_list,rtv,!data->enabled&&!data->referenceCapture&&!data->overlayOpen); }
        catch (...) { data->bridgeCapture.error(); }
    }
    if(!data || !data->enabled)return;
    if(data->sceneSync.Valid())
    {
        if((data->state!=BenchState::Warmup && data->state!=BenchState::Measure) ||
           data->sceneSync.Active()!=data->sceneEpoch)return;
        LONG frame=data->sceneSync.Frame();
        if(frame<data->cfg.warmupFrames || frame>=data->cfg.warmupFrames+data->cfg.sampleFrames)return;
        data->state=BenchState::Measure;
        // Each expected frame is submitted exactly once. Missing/duplicate
        // callbacks invalidate this case rather than substituting other frames.
        if(static_cast<uint64_t>(frame-data->cfg.warmupFrames)!=data->writeIdx || data->activeSlot>=0)
        {
            data->syncInvalid=true;return;
        }
    }
    else if(data->state!=BenchState::Measure)return;

    const size_t capacity=data->sceneSync.Valid()?data->d11Slots.size():kQueryRingSize;
    if (data->gpuTimerReady && (data->sceneSync.Valid()?data->writeIdx<capacity:(data->writeIdx-data->readIdx)<(capacity-1)))
    {
        int slotIdx = static_cast<int>(data->writeIdx % capacity);
        if (data->api == reshade::api::device_api::d3d11)
        {
            ID3D11DeviceContext *ctx = reinterpret_cast<ID3D11DeviceContext *>(cmd_list->get_native());
            if (ctx)
            {
                D3D11QuerySlot &slot = data->d11Slots[slotIdx];
                ctx->Begin(slot.disjoint.Get());
                ctx->End(slot.tsStart.Get());
                slot.open = true;
                data->activeSlot = slotIdx;
            }
        }
        else if (data->api == reshade::api::device_api::d3d12 && data->d12Heap)
        {
            ID3D12GraphicsCommandList *cl = reinterpret_cast<ID3D12GraphicsCommandList *>(cmd_list->get_native());
            if (cl)
            {
                cl->EndQuery(data->d12Heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, static_cast<UINT>(slotIdx * 2 + 0));
                data->activeSlot = slotIdx;
            }
        }
    }
    else if (!data->gpuTimerReady)
    {
        QueryPerformanceCounter(&data->qpcStart);
        data->qpcActive = true;
    }
}

static bool OnOpenOverlay(reshade::api::effect_runtime* runtime,bool open,reshade::api::input_source)
{
    auto* data=runtime->get_private_data<BenchRuntimeData>();
    if(data && data->inspection) {
        data->overlayOpen=open;
        SetEnvironmentVariableA(inspection_zoom::kOverlay,open?"1":nullptr);
    }
    return false;
}

static void ApplyInspectionZoom(reshade::api::effect_runtime* runtime,BenchRuntimeData& data,
    ID3D11DeviceContext* ctx,reshade::api::resource resource)
{
    if(!data.inspection || data.enabled || data.zoomApplied || !ctx || !resource.handle)return;
    inspection_zoom::View view;
    if(!inspection_zoom::ReadView(view))return;
    ComPtr<ID3D11Texture2D> tex;
    uint32_t w=0,h=0;runtime->get_screenshot_width_and_height(&w,&h);
    if(SUCCEEDED(reinterpret_cast<ID3D11Resource*>(resource.handle)->QueryInterface(IID_PPV_ARGS(&tex)))) {
        D3D11_TEXTURE2D_DESC d={};tex->GetDesc(&d);
        if(d.Width==w && d.Height==h && data.zoom.draw(ctx,tex.Get(),view)) {data.zoomApplied=true;return;}
    }
    if(!data.zoomErrorLogged) {
        reshade::log::message(reshade::log::level::warning,"[ShaderBench] Inspection zoom unavailable for this D3D11 target/context.");
        data.zoomErrorLogged=true;
    }
}

static void OnFinishEffects(
    reshade::api::effect_runtime *runtime,
    reshade::api::command_list *cmd_list,
    reshade::api::resource_view rtv,
    reshade::api::resource_view)
{
    auto *data = runtime->get_private_data<BenchRuntimeData>();
    if(data) {
        try { data->bridgeCapture.finish(runtime,cmd_list,rtv,!data->enabled&&!data->referenceCapture&&!data->overlayOpen); }
        catch (...) { data->bridgeCapture.error(); }
    }
    if (data && data->referenceCapture)
    {
        char path[512]={};
        const DWORD n=GetEnvironmentVariableA("SHADER_BENCH_REFERENCE_CAPTURE",path,sizeof(path));
        if (n>0 && n<sizeof(path) && rtv.handle!=0)
        {
            SetEnvironmentVariableA("SHADER_BENCH_REFERENCE_CAPTURE",nullptr);
            bool ok=false;
            try {
                benchmark_capture::Image image;
                ok=benchmark_capture::read(runtime,cmd_list,rtv,benchmark_capture::color_mode(),image) &&
                   benchmark_capture::write_hdrraw(std::filesystem::path(path),image);
            } catch (...) { ok=false; }
            reshade::log::message(ok?reshade::log::level::info:reshade::log::level::error,
                ok?"[ShaderBench] Native post-effect HDR capture saved.":"[ShaderBench] Native HDR capture failed (unsupported target or readback).");
        }
    }
    if(data && data->inspection && !data->enabled && rtv.handle) {
        // Capture above is always unzoomed. ReShade overlay is drawn afterwards.
        if(runtime->get_device()->get_api()==reshade::api::device_api::d3d11)
            ApplyInspectionZoom(runtime,*data,reinterpret_cast<ID3D11DeviceContext*>(cmd_list->get_native()),
                runtime->get_device()->get_resource_from_view(rtv));
        else if(runtime->get_device()->get_api()==reshade::api::device_api::d3d12 && !data->zoomApplied){
            inspection_zoom::View view;
            if(inspection_zoom::ReadView(view)){
                data->zoomApplied=data->zoom12.draw(runtime,cmd_list,runtime->get_device()->get_resource_from_view(rtv),
                    rtv,reshade::api::resource_usage::render_target,view);
                if(!data->zoomApplied&&!data->zoomErrorLogged){
                    reshade::log::message(reshade::log::level::warning,"[ShaderBench] D3D12 inspection zoom unavailable for this effect target.");
                    data->zoomErrorLogged=true;
                }
            }
        }
    }
    if(!data || data->referenceCapture || !data->enabled)return;
    if(data->sceneSync.Valid())
    {
        if((data->state!=BenchState::Warmup && data->state!=BenchState::Measure) ||
           data->sceneSync.Active()!=data->sceneEpoch)return;
        LONG frame=data->sceneSync.Frame();
        if(frame<data->cfg.warmupFrames)
        {
            if(frame>=0 && static_cast<uint32_t>(frame)==data->syncWarmupSeen)++data->syncWarmupSeen;
            else data->syncInvalid=true;
            return;
        }
        if(frame>=data->cfg.warmupFrames+data->cfg.sampleFrames)return;
        if(data->activeSlot<0 || static_cast<uint64_t>(frame-data->cfg.warmupFrames)!=data->writeIdx)
        {
            data->syncInvalid=true;return;
        }
    }
    else if(data->state!=BenchState::Measure)return;

    if (data->gpuTimerReady && data->activeSlot >= 0)
    {
        int slotIdx = data->activeSlot;
        data->activeSlot = -1;

        if (data->api == reshade::api::device_api::d3d11)
        {
            ID3D11DeviceContext *ctx = reinterpret_cast<ID3D11DeviceContext *>(cmd_list->get_native());
            if (ctx && data->d11Slots[slotIdx].open)
            {
                D3D11QuerySlot &slot = data->d11Slots[slotIdx];
                ctx->End(slot.tsEnd.Get());
                ctx->End(slot.disjoint.Get());
                slot.open = false;
                slot.submitted = true;
                ++data->writeIdx;
            }
        }
        else if (data->api == reshade::api::device_api::d3d12 && data->d12Heap && data->d12Readback)
        {
            ID3D12GraphicsCommandList *cl = reinterpret_cast<ID3D12GraphicsCommandList *>(cmd_list->get_native());
            if (cl)
            {
                cl->EndQuery(data->d12Heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, static_cast<UINT>(slotIdx * 2 + 1));
                cl->ResolveQueryData(
                    data->d12Heap.Get(),
                    D3D12_QUERY_TYPE_TIMESTAMP,
                    static_cast<UINT>(slotIdx * 2),
                    2,
                    data->d12Readback.Get(),
                    static_cast<UINT64>(slotIdx) * 2 * sizeof(uint64_t));
                ++data->writeIdx;
            }
        }
    }
    else if (!data->gpuTimerReady && data->qpcActive && data->qpcFreq.QuadPart > 0)
    {
        LARGE_INTEGER now = {};
        QueryPerformanceCounter(&now);
        double ms = static_cast<double>(now.QuadPart - data->qpcStart.QuadPart) * 1000.0 /
                    static_cast<double>(data->qpcFreq.QuadPart);
        data->samplesMs.push_back(ms);
        data->qpcActive = false;
    }
}

static void OnSwapchainPresent(reshade::api::command_queue *queue,reshade::api::swapchain *chain,
                               const reshade::api::rect *,const reshade::api::rect *,uint32_t,const reshade::api::rect *) {
    // No readback (or registry traversal) unless a capture is pending.
    char request[64]={},reference[512]={};
    const bool bridge=GetEnvironmentVariableA("X36_BENCH_CAPTURE_REQUEST",request,sizeof(request))>0;
    const bool manual=GetEnvironmentVariableA("SHADER_BENCH_REFERENCE_CAPTURE",reference,sizeof(reference))>0;
    if(!bridge && !manual)return;
    std::lock_guard<std::mutex> lock(captureRuntimeMutex);
    for(auto *rt:captureRuntimes) {
        if(rt->get_command_queue()!=queue || rt->get_current_back_buffer().handle!=chain->get_current_back_buffer().handle)continue;
        auto *data=rt->get_private_data<BenchRuntimeData>();
        if(!data)continue;
        data->bypassReady=false;
        data->bypassFrame=benchmark_capture::Image{};
        if(rt->get_effects_state() || data->overlayOpen || data->enabled ||
           !((manual&&data->referenceCapture)||(bridge&&!data->bridgeCapture.root.empty()&&!data->referenceCapture)))continue;
        try {
            // Save the original backbuffer BEFORE any ReShade GUI (including FPS text).
            data->bypassReady=benchmark_capture::read_resource(rt,queue->get_immediate_command_list(),
                chain->get_current_back_buffer(),reshade::api::resource_usage::present,
                benchmark_capture::color_mode(),data->bypassFrame);
        }catch(...){data->bypassReady=false;}
        break;
    }
}

static void OnPresent(reshade::api::effect_runtime *runtime)
{
    auto *data = runtime->get_private_data<BenchRuntimeData>();
    if(data && data->bypassReady) {
        // A begin-effects callback would have invalidated this candidate.
        // Confirm global bypass is still active; never mislabel a processed frame.
        if(!runtime->get_effects_state() && !data->overlayOpen && !data->enabled) {
            try {
                if(data->referenceCapture) {
                    char path[512]={};
                    const DWORD n=GetEnvironmentVariableA("SHADER_BENCH_REFERENCE_CAPTURE",path,sizeof(path));
                    if(n>0&&n<sizeof(path)) {
                        SetEnvironmentVariableA("SHADER_BENCH_REFERENCE_CAPTURE",nullptr);
                        const bool ok=benchmark_capture::write_hdrraw(std::filesystem::path(path),data->bypassFrame);
                        reshade::log::message(ok?reshade::log::level::info:reshade::log::level::error,
                            ok?"[ShaderBench] Native bypass HDR capture saved.":"[ShaderBench] Native bypass HDR capture failed.");
                    }
                } else data->bridgeCapture.bypass(data->bypassFrame,true);
            }catch(...){data->bridgeCapture.error();}
        }
        data->bypassReady=false;
        data->bypassFrame=benchmark_capture::Image{};
    }
    if(data && data->inspection && !data->enabled) {
        // ReShade can skip finish_effects when effects are globally disabled.
        // Fall back to the real back buffer only with the overlay closed.
        inspection_zoom::View view;
        if(!data->zoomApplied && !data->overlayOpen && inspection_zoom::ReadView(view)) {
            if(runtime->get_device()->get_api()==reshade::api::device_api::d3d11){
                auto* dev=reinterpret_cast<ID3D11Device*>(runtime->get_device()->get_native());
                ComPtr<ID3D11DeviceContext> ctx;if(dev)dev->GetImmediateContext(&ctx);
                ApplyInspectionZoom(runtime,*data,ctx.Get(),runtime->get_current_back_buffer());
            }else if(runtime->get_device()->get_api()==reshade::api::device_api::d3d12){
                using namespace reshade::api;
                auto* dev=runtime->get_device();const auto back=runtime->get_current_back_buffer();
                const auto desc=dev->get_resource_desc(back);
                resource_view rtv={};
                if(dev->create_resource_view(back,resource_usage::render_target,resource_view_desc(format_to_default_typed(desc.texture.format,0)),&rtv)){
                    data->zoomApplied=data->zoom12.draw(runtime,runtime->get_command_queue()->get_immediate_command_list(),back,rtv,resource_usage::present,view);
                    // D3D12 CPU RTV descriptors are consumed at record time.
                    dev->destroy_resource_view(rtv);
                }
            }
        }
        data->zoomApplied=false;
    }
    if (!data || !data->enabled || data->state == BenchState::Done || data->state == BenchState::Idle)
        return;

    if (data->state == BenchState::WaitInitialLoad)
    {
        auto tech = runtime->find_technique(data->cfg.effect.c_str(), data->cfg.technique.c_str());
        bool techLoaded = (tech.handle != 0);
        ULONGLONG elapsedMs = GetTickCount64() - data->initStartTick;

        // Wait until ReShade finishes compiling shaders (reshade_reloaded_effects fired AND technique exists),
        // or if effects were already loaded before init, wait at least 2 seconds with technique present.
        if ((data->initialReloadDone && techLoaded) || (techLoaded && elapsedMs >= 2000ULL))
        {
            if (++data->settleFrames >= 60)
            {
                std::printf("[ShaderBench] Shader compiled and ready! Starting benchmark (%zu cases)...\n",
                            data->cfg.cases.size());
                std::fflush(stdout);
                CaptureBaseline(runtime,*data);
                data->state = BenchState::SetupCase;
            }
        }
        else if (elapsedMs > 60000ULL)
        {
            std::printf("[ShaderBench] ERROR: Timed out waiting 60s for %s (%s) to compile.\n",
                        data->cfg.effect.c_str(), data->cfg.technique.c_str());
            std::fflush(stdout);
            WriteCsvRow(runtime, *data, "INITIAL_COMPILE", "COMPILE_FAIL", 0, 0, 0, 0, 0, 0);
            data->state = BenchState::Done;
            WriteDoneFlag(data->cfg.doneFile);
        }
        return;
    }

    if(data->state==BenchState::RestoreBaseline)
    {
        if(data->reloadedSinceRequest && ++data->settleFrames>=30)
            CompleteBenchmark(runtime,*data);
        else if(GetTickCount64()-data->reloadStartTick>60000ULL)
        {
            std::fprintf(stderr,"[ShaderBench] Warning: timed out restoring original effect definitions.\\n");
            CompleteBenchmark(runtime,*data);
        }
        return;
    }

    if (data->state == BenchState::SetupCase)
    {
        if (data->caseIdx >= data->cfg.cases.size())
        {
            FinishBenchmark(runtime,*data);
            return;
        }

        const BenchCase &bc = data->cfg.cases[data->caseIdx];
        bool needReload = (bc.defines != data->appliedDefines);
        if (needReload)
        {
            for (const auto &kv : data->appliedDefines)
            {
                if (bc.defines.find(kv.first) == bc.defines.end())
                    RestoreOriginalDefine(runtime,*data,kv.first);
            }
            for (const auto &kv : bc.defines)
            {
                runtime->set_preprocessor_definition_for_effect(data->cfg.effect.c_str(),kv.first.c_str(),kv.second.c_str());
            }
            data->appliedDefines = bc.defines;
            data->reloadedSinceRequest = false;
            data->settleFrames = 0;
            data->reloadStartTick = GetTickCount64();
            runtime->reload_effect_next_frame(data->cfg.effect.c_str());
            data->state = BenchState::WaitReload;
            return;
        }

        data->state = BenchState::ApplyUniforms;
    }

    if (data->state == BenchState::WaitReload)
    {
        bool timedOut = (GetTickCount64() - data->reloadStartTick) > 60000ULL;
        if (data->reloadedSinceRequest)
        {
            if (++data->settleFrames >= 30)
                data->state = BenchState::ApplyUniforms;
        }
        else if (timedOut)
        {
            data->state = BenchState::ApplyUniforms;
        }
        return;
    }

    if (data->state == BenchState::ApplyUniforms)
    {
        const BenchCase &bc = data->cfg.cases[data->caseIdx];
        runtime->set_effects_state(true);

        // Disable all loaded techniques, then enable only our target technique
        runtime->enumerate_techniques(nullptr, [](reshade::api::effect_runtime *rt, reshade::api::effect_technique t) {
            rt->set_technique_state(t, false);
        });

        auto tech = runtime->find_technique(data->cfg.effect.c_str(), data->cfg.technique.c_str());
        if (tech.handle == 0)
        {
            WriteCsvRow(runtime, *data, bc.name, "COMPILE_FAIL", 0, 0, 0, 0, 0, 0);
            ++data->caseIdx;
            if(data->caseIdx>=data->cfg.cases.size())FinishBenchmark(runtime,*data);
            else data->state=BenchState::SetupCase;
            return;
        }

        runtime->set_technique_state(tech, true);

        // Preserve the loaded preset, not the hardcoded shader defaults.
        // Every case starts from the same original user configuration.
        RestoreUniforms(runtime,*data);

        for (const auto &u : bc.uniforms)
            ApplyUniformSetting(runtime, data->cfg.effect, u);

        data->samplesMs.clear();
        data->samplesMs.reserve(static_cast<size_t>(data->cfg.sampleFrames) + 16);
        ResetTimerRing(*data);
        data->warmupLeft = static_cast<uint32_t>(data->cfg.warmupFrames);
        data->measureFrames = 0;
        data->state = BenchState::Warmup;
        if(data->sceneSync.Valid())
        {
            data->syncWarmupSeen=0;data->syncInvalid=false;data->drainStartTick=0;
            // Request the next host frame after applying this case's uniforms.
            // Any callbacks on the current pre-reset frame are ignored.
            data->sceneEpoch=data->sceneSync.RequestReset();
        }
        return;
    }

    if(data->sceneSync.Valid() && (data->state==BenchState::Warmup || data->state==BenchState::Measure))
    {
        if(data->sceneSync.Active()!=data->sceneEpoch)return;
        LONG frame=data->sceneSync.Frame();
        HarvestTimers(runtime,*data);
        // Wait until the host has rendered the entire fixed input interval.
        // This is independent of whether OnPresent runs before or after the
        // effect callbacks for the current frame.
        if(frame>=data->cfg.warmupFrames+data->cfg.sampleFrames)
        {
            if(!data->drainStartTick)data->drainStartTick=GetTickCount64();
            if(data->activeSlot>=0)
            {
                // A begin callback without a matching finish leaves an open
                // query. Do not recycle it or report a successful case.
                const auto& bc=data->cfg.cases[data->caseIdx];
                WriteCsvRow(runtime,*data,bc.name,"GPU_QUERY_UNCLOSED",0,0,0,0,0,data->samplesMs.size());
                FinishBenchmark(runtime,*data);
            }
            else if(data->readIdx==data->writeIdx)
            {
                if(data->writeIdx!=static_cast<uint64_t>(data->cfg.sampleFrames))data->syncInvalid=true;
                FinishCurrentCase(runtime,*data);
            }
            else if(GetTickCount64()-data->drainStartTick>10000ULL)
            {
                // Do not reuse still-pending D3D11 queries in a subsequent case.
                data->syncInvalid=true;
                const auto& bc=data->cfg.cases[data->caseIdx];
                WriteCsvRow(runtime,*data,bc.name,"GPU_QUERY_TIMEOUT",0,0,0,0,0,data->samplesMs.size());
                FinishBenchmark(runtime,*data);
            }
        }
        return;
    }
    if (data->state == BenchState::Warmup)
    {
        if (data->warmupLeft > 0)
            --data->warmupLeft;
        if (data->warmupLeft == 0)
            data->state = BenchState::Measure;
        return;
    }

    if (data->state == BenchState::Measure)
    {
        HarvestTimers(runtime, *data);
        ++data->measureFrames;

        uint32_t maxFrames = static_cast<uint32_t>(data->cfg.sampleFrames) * 3 + 60;
        if (static_cast<int>(data->samplesMs.size()) >= data->cfg.sampleFrames || data->measureFrames >= maxFrames)
        {
            FinishCurrentCase(runtime, *data);
        }
    }
}
} // namespace

BOOL APIENTRY DllMain(HMODULE hModule, DWORD fdwReason, LPVOID)
{
    switch (fdwReason)
    {
    case DLL_PROCESS_ATTACH:
        if (!reshade::register_addon(hModule))
            return FALSE;
        reshade::register_event<reshade::addon_event::init_effect_runtime>(OnInitEffectRuntime);
        reshade::register_event<reshade::addon_event::destroy_effect_runtime>(OnDestroyEffectRuntime);
        reshade::register_event<reshade::addon_event::reshade_reloaded_effects>(OnReloadedEffects);
        reshade::register_event<reshade::addon_event::reshade_begin_effects>(OnBeginEffects);
        reshade::register_event<reshade::addon_event::reshade_finish_effects>(OnFinishEffects);
        reshade::register_event<reshade::addon_event::present>(OnSwapchainPresent);
        reshade::register_event<reshade::addon_event::reshade_present>(OnPresent);
        reshade::register_event<reshade::addon_event::reshade_open_overlay>(OnOpenOverlay);
        break;
    case DLL_PROCESS_DETACH:
        reshade::unregister_addon(hModule);
        break;
    }
    return TRUE;
}
