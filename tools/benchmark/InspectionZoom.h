#pragma once
// Inspection-only native-pixel zoom. Input is owned by the host window;
// the addon displays the crop after effects and after native HDR capture.
#include <d3d11_1.h>
#include <d3dcompiler.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <wrl/client.h>
#pragma comment(lib, "d3dcompiler.lib")

namespace inspection_zoom {
using Microsoft::WRL::ComPtr;
static constexpr const char* kEnabled="SHADER_BENCH_INSPECTION";
static constexpr const char* kView="SHADER_BENCH_ZOOM_VIEW";
static constexpr const char* kOverlay="SHADER_BENCH_ZOOM_OVERLAY";

struct View {
    double x=0, y=0, scale=1;
    double span() const { return 1.0/scale; }
    void clamp() {
        x=std::clamp(x,0.0,1.0-span());
        y=std::clamp(y,0.0,1.0-span());
    }
    void wheel(double notches,double u,double v) {
        const double prev=span();
        scale=std::clamp(scale*std::pow(1.25,notches),1.0,16.0);
        x+=u*(prev-span()); y+=v*(prev-span()); clamp();
    }
    void pan(double du,double dv) {
        x-=du*span(); y-=dv*span(); clamp();
    }
    void reset() { x=y=0; scale=1; }
};
static bool Flag(const char* name) {
    char v[8]={};
    return GetEnvironmentVariableA(name,v,sizeof(v))==1 && v[0]=='1';
}
static void Start(bool interactive) {
    SetEnvironmentVariableA(kEnabled,interactive?"1":nullptr);
    SetEnvironmentVariableA(kView,nullptr);
    SetEnvironmentVariableA(kOverlay,nullptr);
}
struct Mouse {
    View view;
    bool dragging=false;
    POINT last={};
    void publish() const {
        if(view.scale<=1.0) {SetEnvironmentVariableA(kView,nullptr);return;}
        // Integer encoding avoids dependence on the Windows decimal locale.
        char s[96]={};
        std::snprintf(s,sizeof(s),"%d %d %d",
            int(std::lround(view.x*1000000.0)),
            int(std::lround(view.y*1000000.0)),
            int(std::lround(view.span()*1000000.0)));
        SetEnvironmentVariableA(kView,s);
    }
    void stop(HWND hwnd) {
        dragging=false;
        if(GetCapture()==hwnd) ReleaseCapture();
    }
    static POINT clientPoint(LPARAM lp) {
        return {static_cast<short>(LOWORD(lp)),static_cast<short>(HIWORD(lp))};
    }
    bool handle(HWND hwnd,UINT msg,WPARAM wp,LPARAM lp) {
        if(msg==WM_CAPTURECHANGED) {dragging=false;return false;}
        if(msg==WM_CANCELMODE || msg==WM_KILLFOCUS) {stop(hwnd);return false;}
        if(Flag(kOverlay)) {if(dragging)stop(hwnd);return false;}
        RECT rect={};
        if(!GetClientRect(hwnd,&rect) || rect.right<=0 || rect.bottom<=0)return false;
        const double w=rect.right,h=rect.bottom;
        if(msg==WM_KEYDOWN && wp=='Z' && !(lp&(1L<<30))) {
            stop(hwnd);view.reset();publish();return true;
        }
        if(msg==WM_MOUSEWHEEL) {
            POINT p=clientPoint(lp);if(!ScreenToClient(hwnd,&p))return false;
            if(p.x<0 || p.y<0 || p.x>=rect.right || p.y>=rect.bottom)return false;
            view.wheel(static_cast<short>(HIWORD(wp))/double(WHEEL_DELTA),
                (p.x+0.5)/w,(p.y+0.5)/h);
            if(view.scale<=1.0)stop(hwnd);
            publish();return true;
        }
        if(msg==WM_LBUTTONDOWN && view.scale>1.0) {
            last=clientPoint(lp);SetCapture(hwnd);dragging=GetCapture()==hwnd;return true;
        }
        if(msg==WM_LBUTTONUP && dragging) {stop(hwnd);return true;}
        if(msg==WM_MOUSEMOVE && dragging) {
            if(!(wp&MK_LBUTTON)) {stop(hwnd);return false;}
            const POINT p=clientPoint(lp);
            view.pan((p.x-last.x)/w,(p.y-last.y)/h);last=p;publish();return true;
        }
        return false;
    }
};
static bool ReadView(View& view) {
    char s[96]={};const DWORD n=GetEnvironmentVariableA(kView,s,sizeof(s));
    if(!n || n>=sizeof(s))return false;
    int x=0,y=0,z=0;
    if(std::sscanf(s,"%d %d %d",&x,&y,&z)!=3 || z<62500 || z>=1000000)return false;
    view.scale=1000000.0/z;view.x=x/1000000.0;view.y=y/1000000.0;view.clamp();
    return true;
}

static constexpr const char* kShader=R"HLSL(
Texture2D<float4> image : register(t0);
cbuffer Zoom : register(b0) { float4 crop; };
float4 VS(uint id : SV_VertexID) : SV_Position {
    float2 uv=float2((id==2)?2.0:0.0,(id==1)?2.0:0.0);
    return float4(uv*float2(2,-2)+float2(-1,1),0,1);
}
float4 PS(float4 pos : SV_Position) : SV_Target {
    uint w,h;image.GetDimensions(w,h);
    uint2 p=min(uint2(pos.xy*crop.z+crop.xy),uint2(w-1,h-1));
    return image.Load(int3(p,0));
}
)HLSL";
static DXGI_FORMAT TypedFormat(DXGI_FORMAT f) {
    switch(f) {
    case DXGI_FORMAT_R10G10B10A2_TYPELESS: case DXGI_FORMAT_R10G10B10A2_UNORM:
        return DXGI_FORMAT_R10G10B10A2_UNORM;
    case DXGI_FORMAT_R16G16B16A16_TYPELESS: case DXGI_FORMAT_R16G16B16A16_FLOAT:
        return DXGI_FORMAT_R16G16B16A16_FLOAT;
    case DXGI_FORMAT_R8G8B8A8_TYPELESS: case DXGI_FORMAT_R8G8B8A8_UNORM:
        return DXGI_FORMAT_R8G8B8A8_UNORM;
    case DXGI_FORMAT_B8G8R8A8_TYPELESS: case DXGI_FORMAT_B8G8R8A8_UNORM:
        return DXGI_FORMAT_B8G8R8A8_UNORM;
    default:return DXGI_FORMAT_UNKNOWN;
    }
}
class Renderer {
    ComPtr<ID3D11Device> device_;
    ComPtr<ID3DDeviceContextState> state_;
    ComPtr<ID3D11VertexShader> vs_;
    ComPtr<ID3D11PixelShader> ps_;
    ComPtr<ID3D11Buffer> constants_;
    ComPtr<ID3D11RasterizerState> rasterizer_;
    ComPtr<ID3D11Texture2D> copy_;
    ComPtr<ID3D11ShaderResourceView> srv_;
    UINT width_=0,height_=0;
    DXGI_FORMAT format_=DXGI_FORMAT_UNKNOWN;
    bool init(ID3D11Device* dev) {
        if(device_.Get()==dev && state_ && vs_ && ps_ && constants_ && rasterizer_)return true;
        *this=Renderer{};
        ComPtr<ID3D11Device1> d1;
        if(FAILED(dev->QueryInterface(IID_PPV_ARGS(&d1))))return false;
        const D3D_FEATURE_LEVEL level=dev->GetFeatureLevel();
        if(FAILED(d1->CreateDeviceContextState(0,&level,1,D3D11_SDK_VERSION,
            __uuidof(ID3D11Device),nullptr,&state_)))return false;
        ComPtr<ID3DBlob> v,p,errors;
        if(FAILED(D3DCompile(kShader,std::strlen(kShader),"InspectionZoom",nullptr,nullptr,"VS","vs_5_0",
            D3DCOMPILE_OPTIMIZATION_LEVEL3,0,&v,&errors)))return false;
        errors.Reset();
        if(FAILED(D3DCompile(kShader,std::strlen(kShader),"InspectionZoom",nullptr,nullptr,"PS","ps_5_0",
            D3DCOMPILE_OPTIMIZATION_LEVEL3,0,&p,&errors)))return false;
        if(FAILED(dev->CreateVertexShader(v->GetBufferPointer(),v->GetBufferSize(),nullptr,&vs_)) ||
           FAILED(dev->CreatePixelShader(p->GetBufferPointer(),p->GetBufferSize(),nullptr,&ps_)))return false;
        D3D11_BUFFER_DESC b={};b.ByteWidth=16;b.Usage=D3D11_USAGE_DEFAULT;b.BindFlags=D3D11_BIND_CONSTANT_BUFFER;
        if(FAILED(dev->CreateBuffer(&b,nullptr,&constants_)))return false;
        D3D11_RASTERIZER_DESC rs={};rs.FillMode=D3D11_FILL_SOLID;rs.CullMode=D3D11_CULL_NONE;rs.DepthClipEnable=TRUE;
        if(FAILED(dev->CreateRasterizerState(&rs,&rasterizer_)))return false;
        device_=dev;return true;
    }
public:
    bool draw(ID3D11DeviceContext* ctx,ID3D11Texture2D* target,const View& view) {
        if(!ctx || !target || view.scale<=1.0)return false;
        D3D11_TEXTURE2D_DESC desc={};target->GetDesc(&desc);
        const auto fmt=TypedFormat(desc.Format);
        if(fmt==DXGI_FORMAT_UNKNOWN || desc.ArraySize!=1 || desc.MipLevels!=1 ||
           desc.SampleDesc.Count!=1 || !desc.Width || !desc.Height)return false;
        ComPtr<ID3D11Device> dev;ctx->GetDevice(&dev);
        ComPtr<ID3D11DeviceContext1> c1;
        if(FAILED(ctx->QueryInterface(IID_PPV_ARGS(&c1))) || !init(dev.Get()))return false;
        if(!copy_ || !srv_ || width_!=desc.Width || height_!=desc.Height || format_!=fmt) {
            copy_.Reset();srv_.Reset();
            D3D11_TEXTURE2D_DESC d={};d.Width=desc.Width;d.Height=desc.Height;
            d.MipLevels=d.ArraySize=1;d.Format=fmt;d.SampleDesc.Count=1;
            d.Usage=D3D11_USAGE_DEFAULT;d.BindFlags=D3D11_BIND_SHADER_RESOURCE;
            if(FAILED(dev->CreateTexture2D(&d,nullptr,&copy_)) ||
               FAILED(dev->CreateShaderResourceView(copy_.Get(),nullptr,&srv_)))return false;
            width_=d.Width;height_=d.Height;format_=fmt;
        }
        // Never keep a reference to a swap-chain buffer across frames/ResizeBuffers.
        D3D11_RENDER_TARGET_VIEW_DESC rd={};rd.Format=fmt;rd.ViewDimension=D3D11_RTV_DIMENSION_TEXTURE2D;
        ComPtr<ID3D11RenderTargetView> rtv;
        if(FAILED(dev->CreateRenderTargetView(target,&rd,&rtv)))return false;

        // Isolate every D3D11 pipeline binding, including UAVs and shader stages.
        // Restore the exact previous state before returning to ReShade/host.
        ComPtr<ID3DDeviceContextState> previous;
        c1->SwapDeviceContextState(state_.Get(),&previous);
        ctx->ClearState();
        ctx->CopyResource(copy_.Get(),target);
        const float crop[4]={float(view.x*width_),float(view.y*height_),float(view.span()),0};
        ctx->UpdateSubresource(constants_.Get(),0,nullptr,crop,0,0);
        D3D11_VIEWPORT vp={0,0,float(width_),float(height_),0,1};
        ctx->RSSetViewports(1,&vp);
        ctx->RSSetState(rasterizer_.Get());
        ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx->VSSetShader(vs_.Get(),nullptr,0);
        ctx->PSSetShader(ps_.Get(),nullptr,0);
        ID3D11ShaderResourceView* srv=srv_.Get();ctx->PSSetShaderResources(0,1,&srv);
        ID3D11Buffer* cb=constants_.Get();ctx->PSSetConstantBuffers(0,1,&cb);
        ID3D11RenderTargetView* out=rtv.Get();ctx->OMSetRenderTargets(1,&out,nullptr);
        ctx->Draw(3,0);
        ctx->ClearState(); // Do not retain the current back buffer in the zoom state.
        c1->SwapDeviceContextState(previous.Get(),nullptr);
        return true;
    }
};

#ifdef INSPECTION_ZOOM_HOST
// WARP validates the same renderer used by the addon, without a display or ReShade.
static int SelfTest() {
    View v;v.wheel(4,0.4,0.6);
    if(std::abs(v.x+0.4*v.span()-0.4)>1e-8 ||
       std::abs(v.y+0.6*v.span()-0.6)>1e-8)return 81;
    v.pan(100,-100);if(v.x!=0 || std::abs(v.y-(1-v.span()))>1e-8)return 81;
    v.wheel(-100,0.5,0.5);if(v.scale!=1 || v.x!=0 || v.y!=0)return 81;
    ComPtr<ID3D11Device> dev;ComPtr<ID3D11DeviceContext> ctx;
    const D3D_FEATURE_LEVEL level=D3D_FEATURE_LEVEL_11_0;
    if(FAILED(D3D11CreateDevice(nullptr,D3D_DRIVER_TYPE_WARP,nullptr,0,&level,1,
        D3D11_SDK_VERSION,&dev,nullptr,&ctx)))return 82;
    Renderer renderer;
    const DXGI_FORMAT formats[]={DXGI_FORMAT_R10G10B10A2_UNORM,DXGI_FORMAT_R16G16B16A16_FLOAT,DXGI_FORMAT_R8G8B8A8_UNORM};
    for(auto fmt:formats) {
        const bool fp=fmt==DXGI_FORMAT_R16G16B16A16_FLOAT;
        const UINT bpp=fp?8:4;
        uint64_t pixels[64]={};
        unsigned char bytes[64*8]={};
        for(UINT i=0;i<64;++i) {
            pixels[i]=fp?(uint64_t(0x3c00)<<48)|(uint64_t(0xb800+i)<<32)|(uint64_t(0x3800+i)<<16)|(0x3c00+i):
                (0xc0000000u|(i<<20)|(i<<10)|i);
            std::memcpy(bytes+i*bpp,&pixels[i],bpp);
        }
        D3D11_TEXTURE2D_DESC d={};d.Width=d.Height=8;d.MipLevels=d.ArraySize=1;
        d.Format=fmt;d.SampleDesc.Count=1;d.Usage=D3D11_USAGE_DEFAULT;d.BindFlags=D3D11_BIND_RENDER_TARGET;
        D3D11_SUBRESOURCE_DATA init={bytes,8*bpp,0};
        ComPtr<ID3D11Texture2D> target,stage;
        if(FAILED(dev->CreateTexture2D(&d,&init,&target)))return 83;
        ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_POINTLIST);
        View z;z.x=0.25;z.y=0.125;z.scale=2;
        if(!renderer.draw(ctx.Get(),target.Get(),z))return 84;
        D3D11_PRIMITIVE_TOPOLOGY topology;ctx->IAGetPrimitiveTopology(&topology);
        if(topology!=D3D11_PRIMITIVE_TOPOLOGY_POINTLIST)return 85;
        d.Usage=D3D11_USAGE_STAGING;d.BindFlags=0;d.CPUAccessFlags=D3D11_CPU_ACCESS_READ;
        if(FAILED(dev->CreateTexture2D(&d,nullptr,&stage)))return 86;
        ctx->CopyResource(stage.Get(),target.Get());
        D3D11_MAPPED_SUBRESOURCE m={};
        if(FAILED(ctx->Map(stage.Get(),0,D3D11_MAP_READ,0,&m)))return 87;
        bool ok=true;
        for(UINT y=0;y<8;++y)for(UINT x=0;x<8;++x) {
            const UINT i=(1+y/2)*8+2+x/2;
            if(std::memcmp(static_cast<const unsigned char*>(m.pData)+y*m.RowPitch+x*bpp,bytes+i*bpp,bpp)!=0)ok=false;
        }
        ctx->Unmap(stage.Get(),0);
        if(!ok)return 88;
    }
    std::printf("[InspectionZoom] WARP point-sampled PQ/scRGB/SDR, cursor anchor, pan clamp and pipeline restore OK.\n");
    return 0;
}
#endif
} // namespace inspection_zoom
