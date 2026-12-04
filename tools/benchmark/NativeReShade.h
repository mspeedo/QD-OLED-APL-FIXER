#pragma once
// Explicit ReShade runtime integration for the Nsight D3D12 experiment.
// The host owns the swap chain and calls the runtime on its direct queue;
// no ReShade graphics hooks or proxy DLL are required.
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <reshade_api.hpp>
#include <filesystem>
#include <array>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace bench12 {
class NativeReShade {
    using CreateRuntime = bool (*)(reshade::api::device_api,void*,void*,void*,const char*,reshade::api::effect_runtime**);
    using DestroyRuntime = void (*)(reshade::api::effect_runtime*);
    using PresentRuntime = void (*)(reshade::api::effect_runtime*);
    HMODULE module=nullptr;
    CreateRuntime create=nullptr;
    DestroyRuntime destroy=nullptr;
    PresentRuntime present=nullptr;
    reshade::api::effect_runtime* runtime=nullptr;
    // Keep interfaces alive for the lifetime of the non-owning ReShade wrappers.
    Microsoft::WRL::ComPtr<ID3D12Device> device;
    Microsoft::WRL::ComPtr<ID3D12CommandQueue> queue;
    Microsoft::WRL::ComPtr<IDXGISwapChain3> swapchain;
    // ReShade 6.8's native D3D12 swapchain wrapper reads this private-data
    // GUID for the active color space. Hooked mode sets it on SetColorSpace1;
    // the host must set it explicitly when graphics hooks are disabled.
    static constexpr GUID colorSpaceKey={0x018b57e4,0x1493,0x4953,{0xad,0xf2,0xde,0x6d,0x99,0xcc,0x05,0xe5}};
    static std::filesystem::path appDirectory(){
        std::array<wchar_t,32768> path{};
        const DWORD n=GetModuleFileNameW(nullptr,path.data(),static_cast<DWORD>(path.size()));
        if(!n||n>=path.size())throw std::runtime_error("Cannot determine benchmark executable path");
        return std::filesystem::path(path.data()).parent_path();
    }
public:
    NativeReShade()=default;
    NativeReShade(const NativeReShade&)=delete;
    NativeReShade& operator=(const NativeReShade&)=delete;
    ~NativeReShade(){reset();}
    // Run before Streamline initialization and before explicitly loading ReShade.
    static void prepare(){
        const auto dir=appDirectory();
        for(const auto* name:{L"dxgi.dll",L"d3d12.dll",L"d3d11.dll"}){
            if(std::filesystem::exists(dir/name))
                throw std::runtime_error("Native ReShade requires local graphics proxy DLLs renamed/removed before launch (dxgi.dll, d3d12.dll, d3d11.dll)");
        }
        if(!std::filesystem::is_regular_file(dir/L"ReShade64.dll"))
            throw std::runtime_error("Place full-add-on-support ReShade64.dll next to BenchmarkHost12.exe");
        if(GetModuleHandleW(L"ReShade64.dll"))
            throw std::runtime_error("ReShade was already loaded before native initialization; disable external injection");
        if(!SetEnvironmentVariableW(L"RESHADE_DISABLE_GRAPHICS_HOOK",L"1"))
            throw std::runtime_error("Could not disable ReShade graphics hooks");
    }
    void initialize(ID3D12CommandQueue* hostQueue,IDXGISwapChain3* hostSwapchain,DXGI_COLOR_SPACE_TYPE colorSpace){
        reset();
        if(!hostQueue||!hostSwapchain||hostQueue->GetDesc().Type!=D3D12_COMMAND_LIST_TYPE_DIRECT)
            throw std::runtime_error("Native ReShade needs an existing direct queue and swapchain");
        if(!module){
            const auto path=appDirectory()/L"ReShade64.dll";
            module=LoadLibraryExW(path.c_str(),nullptr,LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR|LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
            if(!module)throw std::runtime_error("Cannot load ReShade64.dll (check architecture and dependencies)");
            // Retain the module until process exit, including across resize.
            create=reinterpret_cast<CreateRuntime>(GetProcAddress(module,"ReShadeCreateEffectRuntime"));
            destroy=reinterpret_cast<DestroyRuntime>(GetProcAddress(module,"ReShadeDestroyEffectRuntime"));
            present=reinterpret_cast<PresentRuntime>(GetProcAddress(module,"ReShadeUpdateAndPresentEffectRuntime"));
            if(!create||!destroy||!present)
                throw std::runtime_error("ReShade64.dll lacks explicit effect-runtime exports; use the matching full-add-on-support build");
        }
        // Keep the host-facing Streamline interfaces when present: the host
        // renders to these very back buffers, which may be virtual under FG.
        // Query the exact device interface expected by ReShadeCreateEffectRuntime.
        if(FAILED(hostSwapchain->GetDevice(IID_PPV_ARGS(&device))))
            throw std::runtime_error("Native ReShade could not obtain the swapchain D3D12 device");
        queue=hostQueue;
        swapchain=hostSwapchain;
        if(FAILED(swapchain->SetPrivateData(colorSpaceKey,sizeof(colorSpace),&colorSpace)))
            throw std::runtime_error("Native ReShade could not publish the swapchain HDR color space");
        const auto config=(appDirectory()/L"ReShade.ini").u8string();
        if(!create(reshade::api::device_api::d3d12,device.Get(),queue.Get(),swapchain.Get(),config.c_str(),&runtime)||!runtime)
            throw std::runtime_error("Native ReShade runtime creation failed; inspect ReShade.log");
        std::fprintf(stderr,"[Native ReShade] Explicit D3D12 runtime ready (color space %u, graphics hooks disabled).\n",static_cast<unsigned>(colorSpace));
    }
    bool active()const{return runtime!=nullptr;}
    void render(){
        if(!runtime)return;
        // API call renders effects and submits its immediate list; it does
        // not call DXGI Present. All commands are ordered on the host queue.
        present(runtime);
    }
    void reset()noexcept{
        if(runtime){destroy(runtime);runtime=nullptr;}
        swapchain.Reset();
        queue.Reset();
        device.Reset();
    }
};
}
