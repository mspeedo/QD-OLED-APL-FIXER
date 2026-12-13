#pragma once
// Read the actual SDR presentation target before handing it to the compositor.
// This path is only used for an explicit D3D11 software render.
#include <wincodec.h>
#pragma comment(lib,"windowscodecs.lib")
#pragma comment(lib,"ole32.lib")

static bool SaveTwilightPng(ID3D11Device* device, ID3D11DeviceContext* ctx, ID3D11Texture2D* image) {
    D3D11_TEXTURE2D_DESC desc={};
    image->GetDesc(&desc);
    desc.Usage=D3D11_USAGE_STAGING;
    desc.BindFlags=0;
    desc.CPUAccessFlags=D3D11_CPU_ACCESS_READ;
    ComPtr<ID3D11Texture2D> staging;
    if(FAILED(device->CreateTexture2D(&desc,nullptr,&staging)))return false;
    ctx->CopyResource(staging.Get(),image);
    D3D11_MAPPED_SUBRESOURCE map={};
    if(FAILED(ctx->Map(staging.Get(),0,D3D11_MAP_READ,0,&map)))return false;
    std::vector<BYTE> pixels(size_t(desc.Width)*desc.Height*4);
    for(UINT y=0;y<desc.Height;++y){
        BYTE* row=pixels.data()+size_t(y)*desc.Width*4;
        std::memcpy(row,static_cast<BYTE*>(map.pData)+size_t(y)*map.RowPitch,desc.Width*4);
        for(UINT x=0;x<desc.Width;++x)std::swap(row[4*x],row[4*x+2]);
    }
    ctx->Unmap(staging.Get(),0);
    HRESULT init=CoInitializeEx(nullptr,COINIT_MULTITHREADED);
    if(FAILED(init)&&init!=RPC_E_CHANGED_MODE)return false;
    bool ok=[&](){
        ComPtr<IWICImagingFactory> factory;
        ComPtr<IWICStream> stream;
        ComPtr<IWICBitmapEncoder> encoder;
        ComPtr<IWICBitmapFrameEncode> frame;
        WICPixelFormatGUID fmt=GUID_WICPixelFormat32bppBGRA;
        return SUCCEEDED(CoCreateInstance(CLSID_WICImagingFactory,nullptr,CLSCTX_INPROC_SERVER,IID_PPV_ARGS(&factory))) &&
            SUCCEEDED(factory->CreateStream(&stream)) &&
            SUCCEEDED(stream->InitializeFromFilename(L"TwilightLake.png",GENERIC_WRITE)) &&
            SUCCEEDED(factory->CreateEncoder(GUID_ContainerFormatPng,nullptr,&encoder)) &&
            SUCCEEDED(encoder->Initialize(stream.Get(),WICBitmapEncoderNoCache)) &&
            SUCCEEDED(encoder->CreateNewFrame(&frame,nullptr)) && SUCCEEDED(frame->Initialize(nullptr)) &&
            SUCCEEDED(frame->SetSize(desc.Width,desc.Height)) && SUCCEEDED(frame->SetPixelFormat(&fmt)) &&
            IsEqualGUID(fmt,GUID_WICPixelFormat32bppBGRA) &&
            SUCCEEDED(frame->WritePixels(desc.Height,desc.Width*4,UINT(pixels.size()),pixels.data())) &&
            SUCCEEDED(frame->Commit()) && SUCCEEDED(encoder->Commit());
    }();
    if(SUCCEEDED(init))CoUninitialize();
    return ok;
}
