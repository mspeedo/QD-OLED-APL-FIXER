#pragma once
// Static native HDR replay. Included by BenchmarkHost.cpp after ReferenceTest.h.
#include <wincodec.h>
#include <shellapi.h>
#include <DirectXPackedVector.h>
#include <filesystem>
#include <limits>
#pragma comment(lib,"windowscodecs.lib")
#pragma comment(lib,"ole32.lib")
#pragma comment(lib,"shell32.lib")

namespace hdr_replay {
namespace fs=std::filesystem;
using DirectX::PackedVector::XMConvertFloatToHalf;
using DirectX::PackedVector::XMConvertHalfToFloat;
struct Image {
    UINT w=0,h=0;
    int mode=0;
    std::vector<unsigned char> bytes;
};
static bool validSize(UINT w,UINT h) {
    return w>0 && h>0 && w<=16384 && h<=16384 && uint64_t(w)*h<=67108864ull;
}
static std::wstring ext(const fs::path& path) {
    auto s=path.extension().wstring();
    for(auto& c:s) c=static_cast<wchar_t>(towlower(c));
    return s;
}
static bool supported(const fs::path& p) {
    const auto e=ext(p);
    return e==L".jxr" || e==L".wdp" || e==L".hdp" || e==L".hdrraw";
}
static float pq(float nits) {
    const float t=std::pow(std::clamp(nits/10000.f,0.f,1.f),2610.f/16384.f);
    return std::pow((3424.f/4096.f+2413.f/128.f*t)/(1.f+2392.f/128.f*t),2523.f/32.f);
}
static bool load(const fs::path& path,int requested,Image& out) {
    Image im;
    if(ext(path)==L".hdrraw") {
        FILE* file=nullptr;
        if(_wfopen_s(&file,path.c_str(),L"rb") || !file) return false;
        char magic[8]; uint32_t f[4]={};
        bool ok=fread(magic,1,8,file)==8 && std::memcmp(magic,"HDRRAW1",8)==0 &&
            fread(f,4,4,file)==4 && validSize(f[0],f[1]) &&
            ((f[2]==1 && f[3]==8)||(f[2]==2 && f[3]==4)) &&
            (!requested || requested==int(f[2]));
        if(ok) {
            im.w=f[0]; im.h=f[1]; im.mode=int(f[2]);
            im.bytes.resize(size_t(im.w)*im.h*f[3]);
            ok=fread(im.bytes.data(),1,im.bytes.size(),file)==im.bytes.size() && fgetc(file)==EOF && !ferror(file);
        }
        fclose(file);
        if(!ok) { std::fprintf(stderr,"Invalid HDRRAW1 or incompatible --mode; native replay requires matching format.\n"); return false; }
    } else {
        ComPtr<IWICImagingFactory> factory;
        ComPtr<IWICBitmapDecoder> decoder;
        ComPtr<IWICBitmapFrameDecode> frame;
        if(FAILED(CoCreateInstance(CLSID_WICImagingFactory,nullptr,CLSCTX_INPROC_SERVER,IID_PPV_ARGS(&factory))) ||
           FAILED(factory->CreateDecoderFromFilename(path.c_str(),nullptr,GENERIC_READ,WICDecodeMetadataCacheOnLoad,&decoder)) ||
           FAILED(decoder->GetFrame(0,&frame)) ||
           FAILED(frame->GetSize(&im.w,&im.h)) || !validSize(im.w,im.h)) return false;
        GUID fmt={};
        if(FAILED(frame->GetPixelFormat(&fmt))) return false;
        // Floating-point RGB without explicit color information conventionally
        // denotes scRGB. Reject integer SDR and ambiguous formats rather than
        // silently interpreting their code values as linear HDR.
        bool half=IsEqualGUID(fmt,GUID_WICPixelFormat64bppRGBAHalf);
        bool supportedFloat=half || IsEqualGUID(fmt,GUID_WICPixelFormat48bppRGBHalf) ||
            IsEqualGUID(fmt,GUID_WICPixelFormat64bppRGBHalf) ||
            IsEqualGUID(fmt,GUID_WICPixelFormat96bppRGBFloat) ||
            IsEqualGUID(fmt,GUID_WICPixelFormat128bppRGBFloat) ||
            IsEqualGUID(fmt,GUID_WICPixelFormat128bppRGBAFloat);
        if(!supportedFloat) {
            std::fprintf(stderr,"Unsupported JXR pixel format: expected straight floating-point scRGB RGB/RGBA, not SDR or unknown encoding.\n"); return false;
        }
        UINT contexts=0;
        if(SUCCEEDED(frame->GetColorContexts(0,nullptr,&contexts)) && contexts)
            std::fprintf(stderr,"[Replay] JXR contains color metadata; replay assumes standard linear scRGB/BT.709 (80 nits per 1.0). ICC transforms are not applied.\n");
        im.mode=requested?requested:1;
        size_t n=size_t(im.w)*im.h;
        // Direct-copy native half data for scRGB. Other floating formats are
        // converted to RGBAFloat using WIC, then quantized once to swap format.
        if(half && im.mode==1) {
            im.bytes.resize(n*8);
            if(FAILED(frame->CopyPixels(nullptr,im.w*8,UINT(im.bytes.size()),im.bytes.data()))) return false;
            for(size_t i=0;i<n;++i) {
                uint16_t rgba[4]; std::memcpy(rgba,im.bytes.data()+i*8,8);
                for(int c=0;c<3;++c) if(!std::isfinite(XMConvertHalfToFloat(rgba[c]))) return false;
                rgba[3]=0x3c00;
                std::memcpy(im.bytes.data()+i*8,rgba,8);
            }
        } else {
            ComPtr<IWICFormatConverter> convert;
            if(FAILED(factory->CreateFormatConverter(&convert)) ||
               FAILED(convert->Initialize(frame.Get(),GUID_WICPixelFormat128bppRGBAFloat,WICBitmapDitherTypeNone,nullptr,0,WICBitmapPaletteTypeCustom))) return false;
            std::vector<float> pixels(n*4);
            if(FAILED(convert->CopyPixels(nullptr,im.w*16,UINT(n*16),reinterpret_cast<BYTE*>(pixels.data())))) return false;
            im.bytes.resize(n*(im.mode==1?8:4));
            size_t clipped=0;
            for(size_t i=0;i<n;++i) {
                float r=pixels[i*4],g=pixels[i*4+1],b=pixels[i*4+2];
                if(!std::isfinite(r)||!std::isfinite(g)||!std::isfinite(b)) return false;
                if(im.mode==1) {
                    if(std::max({std::abs(r),std::abs(g),std::abs(b)})>65504.f) return false;
                    uint16_t rgba[4]={XMConvertFloatToHalf(r),XMConvertFloatToHalf(g),XMConvertFloatToHalf(b),0x3c00};
                    std::memcpy(im.bytes.data()+i*8,rgba,8);
                } else {
                    float v[3]={80.f*(.627404f*r+.329283f*g+.043313f*b),
                                80.f*(.069097f*r+.919540f*g+.011362f*b),
                                80.f*(.016391f*r+.088013f*g+.895595f*b)};
                    uint32_t packed=3u<<30;
                    bool clip=false;
                    for(int c=0;c<3;++c) {
                        if(v[c]<0 || v[c]>10000) clip=true;
                        packed|=uint32_t(std::lround(1023.f*pq(v[c])))<<(10*c);
                    }
                    clipped+=clip;
                    std::memcpy(im.bytes.data()+i*4,&packed,4);
                }
            }
            if(im.mode==2) std::printf("[Replay] scRGB -> BT.2020 PQ10; %zu pixels clipped to representable range.\n",clipped);
        }
    }
    out=std::move(im);
    return true;
}
static DXGI_FORMAT format(int mode) {return mode==1?DXGI_FORMAT_R16G16B16A16_FLOAT:DXGI_FORMAT_R10G10B10A2_UNORM;}
static bool texture(ID3D11Device* dev,const Image& im,ComPtr<ID3D11Texture2D>& out) {
    const UINT pitch=im.w*(im.mode==1?8u:4u);
    if(!validSize(im.w,im.h)||(im.mode!=1&&im.mode!=2)||im.bytes.size()!=size_t(pitch)*im.h) {
        std::fprintf(stderr,"[Replay] Invalid texture input: %ux%u, mode %d, %zu bytes.\n",im.w,im.h,im.mode,im.bytes.size());
        return false;
    }
    D3D11_TEXTURE2D_DESC d={};
    d.Width=im.w; d.Height=im.h; d.MipLevels=1; d.ArraySize=1; d.Format=format(im.mode);
    // Copy-only GPU resource. IMMUTABLE with BindFlags=0 is invalid in
    // D3D11. DEFAULT permits an unbound CopyResource source. The application
    // never modifies it after initialization; no shader view is required.
    d.SampleDesc.Count=1; d.Usage=D3D11_USAGE_DEFAULT;
    D3D11_SUBRESOURCE_DATA init={im.bytes.data(),pitch,0};
    HRESULT hr=dev->CreateTexture2D(&d,&init,&out);
    if(FAILED(hr)) {
        UINT support=0;
        HRESULT check=dev->CheckFormatSupport(d.Format,&support);
        std::fprintf(stderr,"[Replay] CreateTexture2D failed: HRESULT=0x%08lX, %ux%u, DXGI format=%u, pitch=%u, bytes=%zu, format-support=0x%08X (HRESULT=0x%08lX).\n",
            static_cast<unsigned long>(hr),d.Width,d.Height,unsigned(d.Format),pitch,im.bytes.size(),support,static_cast<unsigned long>(check));
        return false;
    }
    return true;
}
static int checkReplayTextures() {
    // Exercise the real GPU upload/copy/readback path on WARP in Windows CI.
    // No monitor, swap chain, ReShade or screenshot file is needed.
    ComPtr<ID3D11Device> dev; ComPtr<ID3D11DeviceContext> ctx;
    D3D_FEATURE_LEVEL level=D3D_FEATURE_LEVEL_11_0;
    HRESULT hr=D3D11CreateDevice(nullptr,D3D_DRIVER_TYPE_WARP,nullptr,0,&level,1,D3D11_SDK_VERSION,&dev,nullptr,&ctx);
    if(FAILED(hr)) {std::fprintf(stderr,"[Replay self-test] WARP device failed: 0x%08lX\n",static_cast<unsigned long>(hr));return 78;}
    for(int mode=1;mode<=2;++mode) {
        Image im; im.w=17; im.h=9; im.mode=mode;
        UINT bpp=mode==1?8u:4u, pitch=im.w*bpp;
        im.bytes.resize(size_t(pitch)*im.h);
        for(size_t i=0;i<size_t(im.w)*im.h;++i) {
            if(mode==1) {
                uint16_t rgba[4]={XMConvertFloatToHalf(-0.25f),XMConvertFloatToHalf(float(i)/16.f),XMConvertFloatToHalf(12.5f),0x3c00};
                std::memcpy(im.bytes.data()+i*bpp,rgba,bpp);
            } else {
                uint32_t v=uint32_t(i%1024)|(341u<<10)|(827u<<20)|(3u<<30);
                std::memcpy(im.bytes.data()+i*bpp,&v,bpp);
            }
        }
        ComPtr<ID3D11Texture2D> source,dest,stage;
        if(!texture(dev.Get(),im,source)) return 78;
        D3D11_TEXTURE2D_DESC d={};source->GetDesc(&d);
        d.BindFlags=D3D11_BIND_RENDER_TARGET;
        if(FAILED(dev->CreateTexture2D(&d,nullptr,&dest)))return 78;
        d.BindFlags=0;d.Usage=D3D11_USAGE_STAGING;d.CPUAccessFlags=D3D11_CPU_ACCESS_READ;
        if(FAILED(dev->CreateTexture2D(&d,nullptr,&stage)))return 78;
        ctx->CopyResource(dest.Get(),source.Get());
        ctx->CopyResource(stage.Get(),dest.Get());
        D3D11_MAPPED_SUBRESOURCE mapped={};
        if(FAILED(ctx->Map(stage.Get(),0,D3D11_MAP_READ,0,&mapped)))return 78;
        bool same=true;
        for(UINT y=0;y<im.h;++y)
            same=same && std::memcmp(static_cast<const unsigned char*>(mapped.pData)+size_t(y)*mapped.RowPitch,im.bytes.data()+size_t(y)*pitch,pitch)==0;
        ctx->Unmap(stage.Get(),0);
        if(!same){std::fprintf(stderr,"[Replay self-test] Pixel mismatch in mode %d.\n",mode);return 78;}
        std::printf("[Replay self-test] %s texture upload, GPU copy and readback are bit exact.\n",mode==1?"scRGB FP16":"PQ10");
    }
    return 0;
}
struct State {
    bool automated=false, capture=false;
    int step=0;
    fs::path drop;
    inspection_zoom::Mouse zoom;
};
static LRESULT CALLBACK proc(HWND hwnd,UINT msg,WPARAM wp,LPARAM lp) {
    if (IsIdleDisplayCommand(msg,wp,lp)) return 0;
    auto* s=reinterpret_cast<State*>(GetWindowLongPtrW(hwnd,GWLP_USERDATA));
    if(s && !s->automated && s->zoom.handle(hwnd,msg,wp,lp))return 0;
    switch(msg) {
    case WM_DESTROY: PostQuitMessage(0); return 0;
    case WM_KEYDOWN:
        if(wp==VK_ESCAPE) {PostQuitMessage(0);return 0;}
        if(s && !s->automated && !(lp&(1L<<30))) {
            if(wp=='K') {s->capture=true;return 0;}
            if(wp==VK_RIGHT || wp==VK_LEFT) {s->step=wp==VK_RIGHT?1:-1;return 0;}
        }
        break;
    case WM_DROPFILES: {
        HDROP drop=reinterpret_cast<HDROP>(wp);
        if(s && !s->automated && DragQueryFileW(drop,0xffffffff,nullptr,0)>0) {
            UINT len=DragQueryFileW(drop,0,nullptr,0);
            std::wstring name(len+1,L'\0');
            DragQueryFileW(drop,0,name.data(),len+1);name.resize(len);s->drop=name;
        }
        DragFinish(drop);return 0;
    }}
    return DefWindowProcW(hwnd,msg,wp,lp);
}
static std::vector<fs::path> list(const fs::path& path) {
    std::vector<fs::path> v;
    std::error_code ec;
    if(fs::is_directory(path,ec)) {
        for(fs::directory_iterator it(path,ec),end;!ec&&it!=end;it.increment(ec))
            if(it->is_regular_file(ec)&&supported(it->path()))v.push_back(it->path());
        std::sort(v.begin(),v.end());
    } else if(supported(path)) v.push_back(path);
    return v;
}
static bool exists(const std::string& p) {return GetFileAttributesA(p.c_str())!=INVALID_FILE_ATTRIBUTES;}
static int run(const std::vector<fs::path>& files,int requested,int fps,bool automated,const std::string& done,int timeout) {
    if(files.empty() || (automated&&files.size()!=1)) {
        std::fprintf(stderr,"Replay requires a supported image; --bench requires one image.\n");return 70;
    }
    HRESULT co=CoInitializeEx(nullptr,COINIT_MULTITHREADED);
    if(FAILED(co)) return 70;
    struct ComCleanup { ~ComCleanup(){CoUninitialize();} } cleanup;
    Image image;
    if(!load(files[0],requested,image)) {std::fprintf(stderr,"Could not decode HDR image.\n");return 71;}
    const UINT w=image.w,h=image.h; const int mode=image.mode;
    std::printf("[Replay] Decoded %ux%u, %s, %zu bytes.\n",w,h,mode==1?"scRGB FP16":"PQ10",image.bytes.size());
    const auto fmt=format(mode);
    const char* modeName=mode==1?"scrgb":"pq";
    BenchSceneSync sync;
    SetEnvironmentVariableA("SHADER_BENCH_AUTO",automated?"1":nullptr);
    SetEnvironmentVariableA("SHADER_BENCH_REFERENCE",automated?nullptr:"1");
    SetEnvironmentVariableA("SHADER_BENCH_REFERENCE_MODE",modeName);
    SetEnvironmentVariableA("SHADER_BENCH_REFERENCE_CAPTURE",nullptr);
    SetEnvironmentVariableA("SHADER_BENCH_SCENE_SYNC",automated?"1":nullptr);
    inspection_zoom::Start(!automated);
    if(automated) {DeleteFileA(done.c_str());if(!sync.Open(true))return 72;}
    HINSTANCE inst=GetModuleHandleW(nullptr);
    WNDCLASSEXW wc={};wc.cbSize=sizeof(wc);wc.hInstance=inst;wc.lpfnWndProc=proc;
    wc.hCursor=LoadCursorW(nullptr,MAKEINTRESOURCEW(32512));wc.lpszClassName=L"QDOLEDNativeHDRReplay";
    if(!RegisterClassExW(&wc)) return 72;
    HWND hwnd=CreateWindowExW(0,wc.lpszClassName,L"HDR Screenshot Replay",WS_POPUP|WS_VISIBLE,
        std::max(0,(GetSystemMetrics(SM_CXSCREEN)-int(w))/2),
        std::max(0,(GetSystemMetrics(SM_CYSCREEN)-int(h))/2),w,h,nullptr,nullptr,inst,nullptr);
    if(!hwnd)return 72;
    State state;state.automated=automated;
    SetWindowLongPtrW(hwnd,GWLP_USERDATA,reinterpret_cast<LONG_PTR>(&state));
    DragAcceptFiles(hwnd,!automated);
    ComPtr<ID3D11Device> dev;ComPtr<ID3D11DeviceContext> ctx;
    D3D_FEATURE_LEVEL level=D3D_FEATURE_LEVEL_11_0;
    if(FAILED(D3D11CreateDevice(nullptr,D3D_DRIVER_TYPE_HARDWARE,nullptr,0,&level,1,D3D11_SDK_VERSION,&dev,nullptr,&ctx)))return 73;
    ComPtr<IDXGIFactory2> factory;
    if(FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))))return 73;
    DXGI_SWAP_CHAIN_DESC1 d={};d.Width=w;d.Height=h;d.Format=fmt;d.SampleDesc.Count=1;
    d.BufferUsage=DXGI_USAGE_RENDER_TARGET_OUTPUT;d.BufferCount=2;d.Scaling=DXGI_SCALING_STRETCH;
    d.SwapEffect=DXGI_SWAP_EFFECT_FLIP_DISCARD;d.AlphaMode=DXGI_ALPHA_MODE_IGNORE;
    ComPtr<IDXGISwapChain1> chain;ComPtr<IDXGISwapChain3> chain3;
    if(FAILED(factory->CreateSwapChainForHwnd(dev.Get(),hwnd,&d,nullptr,nullptr,&chain))||FAILED(chain.As(&chain3)))return 74;
    factory->MakeWindowAssociation(hwnd,DXGI_MWA_NO_ALT_ENTER);
    const auto cs=mode==1?DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709:DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
    UINT support=0;
    if(FAILED(chain3->CheckColorSpaceSupport(cs,&support)) || !(support&DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT) ||
       FAILED(chain3->SetColorSpace1(cs))) {
        std::fprintf(stderr,"HDR swap-chain color space unsupported; enable Windows HDR.\n");return 74;
    }
    ComPtr<ID3D11Texture2D> source;
    if(!texture(dev.Get(),image,source))return 75;
    image.bytes.clear();image.bytes.shrink_to_fit();
    std::vector<fs::path> playlist=files;
    size_t index=0;
    auto title=[&](){
        std::wstring text=L"HDR Replay | "+playlist[index].filename().wstring()+L" | "+
            std::to_wstring(w)+L"x"+std::to_wstring(h)+(mode==1?L" scRGB":L" PQ")+
            L" | Left/Right: image | K: capture | Wheel: zoom | Drag: pan | Z: reset | Esc: exit";
        SetWindowTextW(hwnd,text.c_str());std::wprintf(L"[Replay] %ls\n",text.c_str());
    };
    title();
    std::string captureDir;unsigned captureIndex=0;
    auto switchTo=[&](const fs::path& file) {
        Image next;
        if(!load(file,mode,next)||next.w!=w||next.h!=h) {
            std::fprintf(stderr,"[Replay] Cannot switch: image must match original dimensions and native mode. Launch separately for other resolutions.\n");return false;
        }
        ComPtr<ID3D11Texture2D> tex;
        if(!texture(dev.Get(),next,tex))return false;
        source=tex;captureDir.clear();captureIndex=0;return true;
    };
    ULONGLONG start=GetTickCount64();
    LARGE_INTEGER freq={},next={};QueryPerformanceFrequency(&freq);QueryPerformanceCounter(&next);
    if(fps>0)timeBeginPeriod(1);
    struct TimerCleanup{int fps;~TimerCleanup(){if(fps>0)timeEndPeriod(1);}} timer{fps};
    LONG epoch=0,frame=0;
    MSG msg={};
    for(;;) {
        while(PeekMessageW(&msg,nullptr,0,0,PM_REMOVE)) {
            if(msg.message==WM_QUIT)return automated?10:0;
            TranslateMessage(&msg);DispatchMessageW(&msg);
        }
        if(automated&&exists(done))return 0;
        if(timeout>0&&GetTickCount64()-start>ULONGLONG(timeout)*1000)return 11;
        if(IsIconic(hwnd)){Sleep(20);continue;}
        if(!state.drop.empty()) {
            auto added=list(state.drop);state.drop.clear();
            if(!added.empty()&&switchTo(added[0])){playlist=std::move(added);index=0;title();}
        }
        if(state.step) {
            const size_t j=(index+playlist.size()+(state.step>0?1:playlist.size()-1))%playlist.size();
            state.step=0;
            if(j!=index&&switchTo(playlist[j])){index=j;title();}
        }
        if(sync.Valid()) {
            LONG req=sync.Requested();if(req!=epoch){epoch=req;frame=0;}
            sync.Publish(epoch,frame++);
        }
        // Recreate the exact original input before every effects execution.
        ctx->OMSetRenderTargets(0,nullptr,nullptr);
        ComPtr<ID3D11Texture2D> back;
        if(FAILED(chain->GetBuffer(0,IID_PPV_ARGS(&back))))return 76;
        ctx->CopyResource(back.Get(),source.Get());back.Reset();
        std::string output;
        if(state.capture) {
            state.capture=false;
            if(captureDir.empty()) {
                // Unique directory per first capture/image; never created at startup.
                captureDir=ReferenceDirectory();
                if(!captureDir.empty() && !SaveReferenceNative(dev.Get(),ctx.Get(),source.Get(),mode,captureDir+"\\input.hdrraw")) {
                    RemoveDirectoryA(captureDir.c_str());captureDir.clear();
                }
            }
            if(!captureDir.empty()) {
                char name[64];std::snprintf(name,sizeof(name),"\\result_image_%03u.hdrraw",++captureIndex);
                output=captureDir+name;
                SetEnvironmentVariableA("SHADER_BENCH_REFERENCE_CAPTURE",output.c_str());
            } else std::fprintf(stderr,"[Replay] Cannot create capture directory or save input.\n");
        }
        HRESULT hr=chain->Present(0,0);
        if(!output.empty()) {
            SetEnvironmentVariableA("SHADER_BENCH_REFERENCE_CAPTURE",nullptr);
            if(exists(output))std::printf("[Replay] Captured %s\n",output.c_str());
            else std::fprintf(stderr,"[Replay] No output; check ReShade full add-on and effects.\n");
        }
        if(FAILED(hr))return 77;
        if(fps>0 && freq.QuadPart>0) {
            next.QuadPart+=freq.QuadPart/fps;
            LARGE_INTEGER now;QueryPerformanceCounter(&now);
            if(now.QuadPart>=next.QuadPart)next=now;
            else {
                double ms=(next.QuadPart-now.QuadPart)*1000.0/freq.QuadPart;
                if(ms>2)Sleep(DWORD(ms-1.5));
                do {QueryPerformanceCounter(&now);}while(now.QuadPart<next.QuadPart);
            }
        }
    }
}
} // namespace hdr_replay

static bool TryRunHdrReplay(int& code) {
    using namespace hdr_replay;
    int argc=0; LPWSTR* argv=CommandLineToArgvW(GetCommandLineW(),&argc);
    if(!argv)return false;
    if(argc==2 && std::wcscmp(argv[1],bench_options::check_replay.wide)==0) {
        LocalFree(argv);code=checkReplayTextures();return true;
    }
    fs::path path;bool requestedReplay=false,automated=false,invalid=false;
    int mode=0,fps=120,timeout=0;std::string done="bench_done.flag";
    for(int i=1;i<argc;++i) {
        std::wstring a=argv[i];
        if(a==bench_options::image.wide||a==bench_options::image_folder.wide) {
            requestedReplay=true;if(i+1<argc)path=argv[++i];else invalid=true;
        } else if(i==1&&supported(fs::path(a))) {requestedReplay=true;path=a;}
        else if(a==bench_options::bench.wide)automated=true;
        else if(a==bench_options::reference_test.wide)invalid=true;
        else if(a==bench_options::mode.wide&&i+1<argc) {
            std::wstring m=argv[++i];if(m==L"scrgb")mode=1;else if(m==L"pq")mode=2;else invalid=true;
        } else if(a==bench_options::fps.wide&&i+1<argc)fps=std::max(0,_wtoi(argv[++i]));
        else if(a==bench_options::timeout.wide&&i+1<argc)timeout=std::max(0,_wtoi(argv[++i]));
        else if(a==bench_options::done_file.wide&&i+1<argc) {
            try {done=fs::path(argv[++i]).string();}catch(...){invalid=true;}
        }
    }
    LocalFree(argv);
    if(!requestedReplay)return false;
    if(invalid||path.empty()){std::fprintf(stderr,"Invalid HDR replay arguments.\n");code=70;return true;}
    try {code=run(list(path),mode,fps,automated,done,automated&&timeout==0?300:timeout);}
    catch(const std::exception& e){std::fprintf(stderr,"HDR replay: %s\n",e.what());code=70;}
    return true;
}
