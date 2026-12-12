#pragma once
// Reference-test-only helpers. Native swap-chain files preserve the exact
// pre-ReShade signal (PQ packed RGB10A2 or scRGB RGBA16F).
static const char *g_ReferenceHLSL = R"HLSL(
float4 PSReferenceSum(FullscreenPSIn i) : SV_Target
{
    int3 p = int3(int2(i.pos.xy), 0);
    // Each SSAA sample already includes its own subpixel projection.
    return float4(g_PostTex0.Load(p).rgb + LakeSunGlints(i.uv) + g_PostTex1.Load(p).rgb, 1.0);
}
float4 PSReferenceOutput(FullscreenPSIn i) : SV_Target
{
    float3 nits = MapHDRPeak(g_PostTex0.Load(int3(int2(i.pos.xy),0)).rgb * g_TestParams.w, g_ExtraParams.w);
    if (g_SunColorNits.w > 1.5) return float4(LinearToPQ(nits / 10000.0), 1.0);
    return float4(BT2020To709(nits) / 80.0, 1.0);
}
float3 ReferenceDecodePQ(float3 code)
{
    float3 u = pow(saturate(code), 1.0 / 78.84375);
    return 10000.0 * pow(max(u - 0.8359375, 0.0.xxx) / max(18.8515625 - 18.6875*u, float3(1e-6,1e-6,1e-6)), 1.0 / 0.1593017578125);
}
float4 PSReferenceDifference(FullscreenPSIn i) : SV_Target
{
    int3 p = int3(int2(i.pos.xy),0);
    float3 a = g_PostTex0.Load(p).rgb, b = g_PostTex1.Load(p).rgb;
    bool pq = g_SunColorNits.w > 1.5;
    float dy = pq ? dot(ReferenceDecodePQ(a)-ReferenceDecodePQ(b),float3(0.2627,0.6780,0.0593))
                  : 80.0*dot(a-b,float3(0.2126,0.7152,0.0722));
    float v = min(200.0,4.0*abs(dy));
    return float4(pq ? LinearToPQ((v/10000.0).xxx) : (v/80.0).xxx,1.0);
}
)HLSL";

static std::string ReferenceDirectory()
{
    SYSTEMTIME t = {}; GetLocalTime(&t);
    char name[128];
    std::snprintf(name,sizeof(name),"reference_%04u%02u%02u_%02u%02u%02u_%lu",
        unsigned(t.wYear),unsigned(t.wMonth),unsigned(t.wDay),unsigned(t.wHour),
        unsigned(t.wMinute),unsigned(t.wSecond),static_cast<unsigned long>(GetCurrentProcessId()));
    if (CreateDirectoryA(name,nullptr)) return name;
    if (GetLastError()!=ERROR_ALREADY_EXISTS) return {};
    for (unsigned i=1;i<1000;++i) {
        std::string unique=std::string(name)+"_"+std::to_string(i);
        if (CreateDirectoryA(unique.c_str(),nullptr)) return unique;
        if (GetLastError()!=ERROR_ALREADY_EXISTS) return {};
    }
    return {};
}

static bool SaveReferenceNative(ID3D11Device *dev, ID3D11DeviceContext *ctx,
                                ID3D11Texture2D *tex, int mode, const std::string &path)
{
    D3D11_TEXTURE2D_DESC desc={}; tex->GetDesc(&desc);
    const uint32_t bpp = mode==2 ? 4u : 8u;
    if ((mode==2 && desc.Format!=DXGI_FORMAT_R10G10B10A2_UNORM && desc.Format!=DXGI_FORMAT_R10G10B10A2_TYPELESS) ||
        (mode==1 && desc.Format!=DXGI_FORMAT_R16G16B16A16_FLOAT && desc.Format!=DXGI_FORMAT_R16G16B16A16_TYPELESS) ||
        (mode!=1 && mode!=2)) return false;
    desc.Usage=D3D11_USAGE_STAGING; desc.BindFlags=0;
    desc.CPUAccessFlags=D3D11_CPU_ACCESS_READ; desc.MiscFlags=0;
    ComPtr<ID3D11Texture2D> staging;
    if (FAILED(dev->CreateTexture2D(&desc,nullptr,&staging))) return false;
    ctx->CopyResource(staging.Get(),tex);
    D3D11_MAPPED_SUBRESOURCE map={};
    if (FAILED(ctx->Map(staging.Get(),0,D3D11_MAP_READ,0,&map))) return false;
    const std::string tmp=path+".tmp";
    FILE *f=nullptr;
    bool ok=fopen_s(&f,tmp.c_str(),"wb")==0 && f!=nullptr;
    if (ok)
    {
        const char magic[8]={'H','D','R','R','A','W','1',0};
        const uint32_t fields[4]={desc.Width,desc.Height,static_cast<uint32_t>(mode),bpp};
        ok=std::fwrite(magic,1,8,f)==8 && std::fwrite(fields,4,4,f)==4;
        for (UINT y=0;ok && y<desc.Height;++y)
        {
            const auto *row=static_cast<const unsigned char*>(map.pData)+size_t(y)*map.RowPitch;
            ok=std::fwrite(row,1,size_t(desc.Width)*bpp,f)==size_t(desc.Width)*bpp;
        }
        ok=(std::fclose(f)==0)&&ok;
    }
    ctx->Unmap(staging.Get(),0);
    if (ok) ok=MoveFileExA(tmp.c_str(),path.c_str(),MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH)!=0;
    if (!ok) DeleteFileA(tmp.c_str());
    return ok;
}
