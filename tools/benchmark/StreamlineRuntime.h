#pragma once
// Optional NVIDIA Streamline 2.14.16 runtime, loaded only when requested.
// No SDK binaries are linked or redistributed by the benchmark.
#include <sl.h>
#include <sl_dlss.h>
#include <sl_dlss_g.h>
#include <sl_reflex.h>
#include <sl_pcl.h>
#include <filesystem>
#include <stdexcept>
namespace bench12 {
class Streamline {
    HMODULE module=nullptr;
    bool initialized=false, fgOn=false;
    std::wstring pluginPath;
    sl::ViewportHandle viewport{0u};
    sl::FrameToken* token=nullptr;
    sl::DLSSMode srMode=sl::DLSSMode::eOff;
    sl::DLSSGOptions fgOptions{};
    uint32_t multiplier=1, outputW=0, outputH=0, rendered=0, presented=0;
    ULONGLONG reportTick=0;
    PFun_slInit* initFn=nullptr;
    PFun_slShutdown* shutdownFn=nullptr;
    PFun_slIsFeatureSupported* supportedFn=nullptr;
    PFun_slSetD3DDevice* deviceFn=nullptr;
    PFun_slUpgradeInterface* upgradeFn=nullptr;
    PFun_slGetFeatureFunction* featureFn=nullptr;
    PFun_slGetNewFrameToken* tokenFn=nullptr;
    PFun_slSetConstants* constantsFn=nullptr;
    PFun_slSetTagForFrame* tagsFn=nullptr;
    PFun_slEvaluateFeature* evaluateFn=nullptr;
    PFun_slDLSSGetOptimalSettings* optimalFn=nullptr;
    PFun_slDLSSSetOptions* srOptionsFn=nullptr;
    PFun_slDLSSGSetOptions* fgOptionsFn=nullptr;
    PFun_slDLSSGGetState* fgStateFn=nullptr;
    PFun_slReflexSetOptions* reflexOptionsFn=nullptr;
    PFun_slReflexSleep* sleepFn=nullptr;
    PFun_slPCLSetMarker* markerFn=nullptr;
    static void result(sl::Result r,const char* name){
        if(r!=sl::Result::eOk){
            std::fprintf(stderr,"[Streamline] %s returned %d\n",name,int(r));
            throw std::runtime_error(name);
        }
    }
    template<class T> void load(T*& dst,const char* name){
        dst=reinterpret_cast<T*>(GetProcAddress(module,name));
        if(!dst)throw std::runtime_error(std::string("Missing Streamline export: ")+name);
    }
    template<class T> void feature(T*& dst,sl::Feature f,const char* name){
        void* p=nullptr;result(featureFn(f,name,p),name);
        dst=reinterpret_cast<T*>(p);
        if(!dst)throw std::runtime_error(name);
    }
    void support(sl::Feature f,const sl::AdapterInfo& a,const char* name){result(supportedFn(f,a),name);}
public:
    bool sr()const{return srMode!=sl::DLSSMode::eOff;}
    bool fg()const{return multiplier>1;}
    bool fgActive()const{return initialized&&fgOn;}
    bool active()const{return initialized;}
    void start(const std::string& mode,uint32_t m,uint32_t w,uint32_t h,bool loadMfgUnlocker=false){
        if(initialized)throw std::runtime_error("Streamline already initialized");
        if(mode=="off")srMode=sl::DLSSMode::eOff;
        else if(mode=="dlaa")srMode=sl::DLSSMode::eDLAA;
        else if(mode=="quality")srMode=sl::DLSSMode::eMaxQuality;
        else if(mode=="balanced")srMode=sl::DLSSMode::eBalanced;
        else if(mode=="performance")srMode=sl::DLSSMode::eMaxPerformance;
        else if(mode=="ultraperformance")srMode=sl::DLSSMode::eUltraPerformance;
        else throw std::runtime_error("Unknown DLSS mode");
        multiplier=m;outputW=w;outputH=h;
        if(!sr()&&!fg())return;
        wchar_t exe[32768];DWORD n=GetModuleFileNameW(nullptr,exe,32768);
        if(!n||n>=32768)throw std::runtime_error("Cannot determine benchmark directory");
        auto root=std::filesystem::path(exe).parent_path();
        if(loadMfgUnlocker){
            // Explicit opt-in only. Do not copy or replace system, ReShade or
            // NVIDIA DLLs. The user supplies the third-party module separately.
            auto mod=(root/L"MFG"/L"version.dll").wstring();
            std::printf("[MFG] Experimental third-party unlocker requested.\n");
            HMODULE unlocker=LoadLibraryExW(mod.c_str(),nullptr,
                LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);
            if(!unlocker){
                std::fprintf(stderr,"[MFG] Load failed: %lu\n",static_cast<unsigned long>(GetLastError()));
                throw std::runtime_error("Cannot load MFG/version.dll. See benchmark README.");
            }
            // Keep it mapped for process lifetime, as its hooks can be live.
            std::printf("[MFG] Module loaded; querying normal Streamline capabilities.\n");
        }
        auto dir=root/L"Streamline";
        pluginPath=dir.wstring();
        auto dll=(dir/L"sl.interposer.dll").wstring();
        // The installer verifies the pinned official SDK archive. Avoid
        // repeated Authenticode validation on each interactive launch.
        // Load only from the executable's Streamline directory, with the
        // restricted dependency search path retained.
        module=LoadLibraryExW(dll.c_str(),nullptr,LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);
        if(!module){
            std::fprintf(stderr,"[Streamline] LoadLibraryExW failed: %lu\n",static_cast<unsigned long>(GetLastError()));
            throw std::runtime_error("Cannot load Streamline runtime. Run Install-Streamline.ps1 first.");
        }
        load(initFn,"slInit");load(shutdownFn,"slShutdown");load(supportedFn,"slIsFeatureSupported");
        load(deviceFn,"slSetD3DDevice");load(upgradeFn,"slUpgradeInterface");load(featureFn,"slGetFeatureFunction");
        load(tokenFn,"slGetNewFrameToken");load(constantsFn,"slSetConstants");load(tagsFn,"slSetTagForFrame");
        load(evaluateFn,"slEvaluateFeature");
        sl::Feature features[4];uint32_t count=0;
        if(sr())features[count++]=sl::kFeatureDLSS;
        if(fg()){features[count++]=sl::kFeatureDLSS_G;features[count++]=sl::kFeatureReflex;features[count++]=sl::kFeaturePCL;}
        const wchar_t* paths[]={pluginPath.c_str()};
        sl::Preferences p{};p.featuresToLoad=features;p.numFeaturesToLoad=count;
        p.pathsToPlugins=paths;p.numPathsToPlugins=1;p.pathToLogsAndData=pluginPath.c_str();
        p.flags=sl::PreferenceFlags::eDisableCLStateTracking|sl::PreferenceFlags::eDisableDebugText|
            sl::PreferenceFlags::eUseManualHooking|sl::PreferenceFlags::eUseDXGIFactoryProxy|sl::PreferenceFlags::eUseFrameBasedResourceTagging;
        p.engine=sl::EngineType::eCustom;p.engineVersion="X36 Benchmark 1.0";
        p.projectId="d91368f1-112b-49c7-8bda-8a01c956ee1f";p.renderAPI=sl::RenderAPI::eD3D12;
        result(initFn(p,sl::kSDKVersion),"slInit");initialized=true;
    }
    void registerDevice(ID3D12Device* d){
        if(!active())return;
        LUID luid=d->GetAdapterLuid();sl::AdapterInfo a{};
        a.deviceLUID=reinterpret_cast<uint8_t*>(&luid);a.deviceLUIDSizeInBytes=sizeof(luid);
        if(sr())support(sl::kFeatureDLSS,a,"DLSS unsupported");
        if(fg()){support(sl::kFeatureDLSS_G,a,"DLSS Frame Generation unsupported");support(sl::kFeatureReflex,a,"Reflex unsupported");}
        result(deviceFn(d),"slSetD3DDevice");
        if(sr()){
            feature(optimalFn,sl::kFeatureDLSS,"slDLSSGetOptimalSettings");
            feature(srOptionsFn,sl::kFeatureDLSS,"slDLSSSetOptions");
        }
        if(fg()){
            feature(fgOptionsFn,sl::kFeatureDLSS_G,"slDLSSGSetOptions");
            feature(fgStateFn,sl::kFeatureDLSS_G,"slDLSSGGetState");
            feature(reflexOptionsFn,sl::kFeatureReflex,"slReflexSetOptions");
            feature(sleepFn,sl::kFeatureReflex,"slReflexSleep");
            feature(markerFn,sl::kFeaturePCL,"slPCLSetMarker");
            sl::ReflexOptions ro{};ro.mode=sl::ReflexMode::eLowLatency;ro.frameLimitUs=0;
            result(reflexOptionsFn(ro),"slReflexSetOptions");
        }
    }
    template<class T> Microsoft::WRL::ComPtr<T> proxy(T* native){
        Microsoft::WRL::ComPtr<T> r;
        if(!active()){r=native;return r;}
        // SDK v2.14.16 constructs device/factory proxies with their own
        // native AddRef. Retain one reference to the returned proxy, or
        // AddRef normally if no proxy was needed. Do not leak a native ref.
        void* ptr=native;
        result(upgradeFn(&ptr),"slUpgradeInterface");
        if(!ptr)throw std::runtime_error("Null Streamline interface");
        if(ptr==native)r=native;
        else r.Attach(static_cast<T*>(ptr));
        return r;
    }
    void configure(uint32_t& rw,uint32_t& rh){
        if(!active())return;
        if(sr()){
            sl::DLSSOptions o{};o.mode=srMode;o.outputWidth=outputW;o.outputHeight=outputH;
            o.colorBuffersHDR=sl::Boolean::eTrue;o.useAutoExposure=sl::Boolean::eTrue;
            sl::DLSSOptimalSettings optimal{};result(optimalFn(o,optimal),"slDLSSGetOptimalSettings");
            if(!optimal.optimalRenderWidth||!optimal.optimalRenderHeight)throw std::runtime_error("Invalid DLSS render dimensions");
            rw=optimal.optimalRenderWidth;rh=optimal.optimalRenderHeight;
            result(srOptionsFn(viewport,o),"slDLSSSetOptions");
            std::printf("[Streamline] DLSS mode=%u, render %ux%u -> %ux%u\n",unsigned(srMode),rw,rh,outputW,outputH);
        }
        if(fg()){
            fgOptions.mode=sl::DLSSGMode::eOff;fgOptions.numBackBuffers=2;
            fgOptions.mvecDepthWidth=rw;fgOptions.mvecDepthHeight=rh;fgOptions.colorWidth=outputW;fgOptions.colorHeight=outputH;
            fgOptions.colorBufferFormat=DXGI_FORMAT_R10G10B10A2_UNORM;
            fgOptions.mvecBufferFormat=DXGI_FORMAT_R16G16_FLOAT;fgOptions.depthBufferFormat=DXGI_FORMAT_R32_FLOAT;
            sl::DLSSGState state{};result(fgStateFn(viewport,state,&fgOptions),"slDLSSGGetState");
            std::printf("[Streamline] SDK maximum FG multiplier: %ux\n",state.numFramesToGenerateMax+1);
            if(multiplier-1>state.numFramesToGenerateMax)throw std::runtime_error("Requested FG multiplier exceeds supported maximum (third-party unlocker may not support this runtime)");
            if(std::min(outputW,outputH)<state.minWidthOrHeight)throw std::runtime_error("FG output resolution too small");
            fgOptions.numFramesToGenerate=multiplier-1;
            // Do not enable until the first frame's temporal inputs are ready.
            result(fgOptionsFn(viewport,fgOptions),"slDLSSGSetOptions(off)");
        }
    }
    void resize(uint32_t w,uint32_t h,uint32_t& rw,uint32_t& rh){
        if(!active())return;
        if(fgOn)throw std::runtime_error("Disable FG before resizing");
        outputW=w;outputH=h;rw=w;rh=h;
        configure(rw,rh);
    }
    void enableFG(bool enable){
        if(!fg()||enable==fgOn)return;
        fgOptions.mode=enable?sl::DLSSGMode::eOn:sl::DLSSGMode::eOff;
        result(fgOptionsFn(viewport,fgOptions),"slDLSSGSetOptions");
        fgOn=enable;
    }
    void begin(){
        if(!active())return;
        result(tokenFn(token,nullptr),"slGetNewFrameToken");
        if(!token)throw std::runtime_error("Null Streamline frame token");
        if(fg())result(sleepFn(*token),"slReflexSleep");
        marker(sl::PCLMarker::eSimulationStart);
    }
    void marker(sl::PCLMarker m){if(fg()&&token)result(markerFn(m,*token),"slPCLSetMarker");}
    void constants(const sl::Constants& c){
        if(active())result(constantsFn(c,*token,viewport),"slSetConstants");
    }
    void temporal(ID3D12GraphicsCommandList* cmd,ID3D12Resource* depth,uint32_t ds,ID3D12Resource* mv,uint32_t ms,
                  ID3D12Resource* input,uint32_t is,ID3D12Resource* output,uint32_t os,uint32_t rw,uint32_t rh){
        if(!active())return;
        sl::Extent in{0,0,rw,rh},out{0,0,outputW,outputH};
        sl::Resource d{sl::ResourceType::eTex2d,depth,ds},m{sl::ResourceType::eTex2d,mv,ms};
        sl::ResourceTag tags[]={ {&d,sl::kBufferTypeDepth,sl::ResourceLifecycle::eValidUntilPresent,&in},
                                 {&m,sl::kBufferTypeMotionVectors,sl::ResourceLifecycle::eValidUntilPresent,&in} };
        result(tagsFn(*token,viewport,tags,2,cmd),"slSetTagForFrame(depth/motion)");
        if(sr()){
            sl::Resource ci{sl::ResourceType::eTex2d,input,is},co{sl::ResourceType::eTex2d,output,os};
            sl::ResourceTag io[]={ {&ci,sl::kBufferTypeScalingInputColor,sl::ResourceLifecycle::eOnlyValidNow,&in},
                                   {&co,sl::kBufferTypeScalingOutputColor,sl::ResourceLifecycle::eOnlyValidNow,&out} };
            result(tagsFn(*token,viewport,io,2,cmd),"slSetTagForFrame(DLSS)");
            const sl::BaseStructure* p[]={&viewport};
            result(evaluateFn(sl::kFeatureDLSS,*token,p,1,cmd),"slEvaluateFeature(DLSS)");
        }
    }
    void afterPresent(double sceneTime,bool paused,bool inspection){
        if(!active())return;
        ++rendered;uint32_t p=1;
        if(fg()){
            sl::DLSSGState state{};result(fgStateFn(viewport,state,nullptr),"slDLSSGGetState");
            p=state.numFramesActuallyPresented;
            if(fgOn&&state.status!=sl::DLSSGStatus::eOk){
                std::fprintf(stderr,"[Streamline] FG status mask 0x%x\n",unsigned(state.status));
                throw std::runtime_error("DLSS-G reported invalid runtime state");
            }
        }
        presented+=p;
        ULONGLONG now=GetTickCount64();
        if(!reportTick)reportTick=now;
        if(now-reportTick>=1000){
            double sec=(now-reportTick)*.001;
            std::printf("[Streamline] Rendered %.2f FPS | SDK presented %.2f FPS | FG requested %ux, active %s | Scene time %.3f s (%s)%s\n",
                rendered/sec,presented/sec,multiplier,fgOn?"yes":"no",sceneTime,paused?"paused":"live",inspection?" | inspection zoom":"");
            rendered=presented=0;reportTick=now;
        }
    }
    void stop()noexcept{
        if(initialized){
            if(fgOn&&fgOptionsFn){fgOptions.mode=sl::DLSSGMode::eOff;fgOptionsFn(viewport,fgOptions);}
            shutdownFn();initialized=false;fgOn=false;
        }
        // Keep module mapped until process exit, because outstanding proxy
        // COM destructors may still execute interposer code.
    }
    ~Streamline(){stop();}
};
inline Streamline* activeStreamline=nullptr;
}
