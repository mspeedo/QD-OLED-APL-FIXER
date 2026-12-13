#pragma once
#include "NativeD3D12RT.h"

namespace bench12 {
// Execute the production DXIL denoiser without DXR hardware or Streamline.
// An odd extent exercises partial workgroups and clamped apron loads.
inline int TestRtFilter() {
    struct Vertex { float norm[3]; };
    const std::vector<Vertex> vertices = {{{1,0,0}},{{0,1,0}},{{0,0,1}}};
    RtNormals normals;
    for (unsigned i = 0; i < 6; ++i) {
        normals.append(i, vertices, {2,0,1});
        const auto& tri = normals.records.at(normals.records[i][0]);
        if (normals.records[i][0] != 6+i || (tri[0] >> 20) != 1023 ||
            (tri[1] & 1023) != 1023 || ((tri[2] >> 10) & 1023) != 1023)
            throw std::runtime_error("BLAS normal table mismatch");
    }

    ComPtr<Device> dev;
    ComPtr<Context> ctx;
    check(Create(true, &dev, &ctx), "RT filter WARP device");
    auto& core = *dev->core;
    auto root = createRtRoot(core.device.Get());
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
    pd.pRootSignature = root.Get();
    pd.CS = {g_CS_RtDenoise, sizeof(g_CS_RtDenoise)};
    ComPtr<ID3D12PipelineState> pso;
    check(core.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso)), "RT filter PSO");

    constexpr UINT w = 17, h = 9;
    using Pixel = std::array<float, 4>;
    std::array<Pixel, w*h> raw{}, history{}, direct{}, ambient{};
    std::array<float, w*h> depth{}, previous{};
    for (UINT i=0; i<w*h; ++i) {
        UINT x = i % w;
        depth[i] = x == 0 ? 1.f : 0.5f;
        previous[i] = x == 3 ? 1.f : depth[i];
        direct[i][3] = x < 8 ? 128.f : -129.f;
        ambient[i][3] = 128.f;
        raw[i] = {x < 8 ? 0.25f : 0.75f, 0.5f, 1.f, 1.f};
        history[i] = {raw[i][0] + 0.02f, 0.5f, 1.f, 1.f};
    }
    D3D11_TEXTURE2D_DESC td = {};
    td.Width=w; td.Height=h; td.MipLevels=td.ArraySize=td.SampleDesc.Count=1;
    td.BindFlags=D3D11_BIND_SHADER_RESOURCE;
    auto makeInput = [&](auto& data) {
        td.Format = sizeof(data[0]) == 4 ? DXGI_FORMAT_R32_FLOAT : DXGI_FORMAT_R32G32B32A32_FLOAT;
        D3D11_SUBRESOURCE_DATA src = {data.data(), UINT(w*sizeof(data[0])), 0};
        ComPtr<Texture> tex; ComPtr<View> view;
        check(dev->CreateTexture2D(&td, &src, &tex), "RT test input");
        check(dev->CreateShaderResourceView(tex.Get(), nullptr, &view), "RT test SRV");
        tex->barrier(D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        return view;
    };
    ComPtr<View> inputs[] = {makeInput(depth), makeInput(history), makeInput(previous),
                             makeInput(raw), makeInput(direct), makeInput(ambient)};
    ComPtr<Texture> out, staging;
    td.BindFlags=D3D11_BIND_UNORDERED_ACCESS;
    check(dev->CreateTexture2D(&td, nullptr, &out), "RT test output");
    td.BindFlags=0; td.CPUAccessFlags=D3D11_CPU_ACCESS_READ; td.Usage=D3D11_USAGE_STAGING;
    check(dev->CreateTexture2D(&td, nullptr, &staging), "RT test staging");

    RtCBData cb = {};
    cb.rtDims[0]=float(w); cb.rtDims[1]=float(h); cb.rtDims[2]=1.f/w; cb.rtDims[3]=1.f/h;
    cb.zenithNits[3]=0.75f; cb.horizonNits[3]=1.5f; // depth 0.5 -> Z = 1
    for (int i=0; i<16; i+=5) cb.invViewProj[i]=cb.prevViewProjJit[i]=1;
    for (UINT reset : {1u,0u}) {
        cb.rtParams[2]=reset;
        auto constants = core.allocate(256);
        std::memcpy(constants.page->cpu + constants.offset, &cb, sizeof(cb));
        UINT base = core.descriptors(8);
        for (UINT i=0; i<6; ++i)
            core.device->CopyDescriptorsSimple(1,core.cpu(base+i),inputs[i]->handle(),D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        D3D12_UNORDERED_ACCESS_VIEW_DESC u = {};
        u.Format=td.Format; u.ViewDimension=D3D12_UAV_DIMENSION_TEXTURE2D;
        for (UINT i=6; i<8; ++i)
            core.device->CreateUnorderedAccessView(out->native.Get(),nullptr,&u,core.cpu(base+i));
        out->barrier(D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        core.list->SetComputeRootSignature(root.Get());
        core.list->SetComputeRootConstantBufferView(0,constants.page->resource->GetGPUVirtualAddress()+constants.offset);
        core.list->SetComputeRootDescriptorTable(2,core.gpu(base));
        core.list->SetComputeRootDescriptorTable(3,core.gpu(base+6));
        core.list->SetPipelineState(pso.Get());
        core.list->Dispatch((w+15)/16,(h+15)/16,1);
        ctx->CopyResource(staging.Get(),out.Get());
        D3D11_MAPPED_SUBRESOURCE m = {};
        check(ctx->Map(staging.Get(),0,D3D11_MAP_READ,0,&m),"RT test readback");
        bool ok=true;
        for (UINT y=0; y<h; ++y) {
            auto row = reinterpret_cast<const Pixel*>(static_cast<unsigned char*>(m.pData)+y*m.RowPitch);
            for (UINT x=0; x<w; ++x) {
                Pixel expected = x ? raw[y*w+x] : Pixel{0,0,0,1};
                if (x && !reset && x!=3) expected[0]+=0.02f*(x<8?0.86f:0.62f);
                for (int c=0; c<4; ++c)
                    ok &= std::abs(row[x][c]-expected[c]) < 0.0001f;
            }
        }
        ctx->Unmap(staging.Get(),0);
        if (!ok) throw std::runtime_error("RT filter readback mismatch");
    }
    std::printf("RT normals and WARP filter passed: odd extent, sky, foliage, reset, history, disocclusion.\n");
    return 0;
}
} // namespace bench12
