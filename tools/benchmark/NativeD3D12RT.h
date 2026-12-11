#pragma once
// Native D3D12 DXR 1.1 (RayQuery) + Dedicated Async Compute Queue Engine.
// Deterministic per-frame RNG & fenced synchronization for repeatable A/B testing.
#include "NativeD3D12.h"
#include <cmath>
#include <cstring>

#ifdef BENCH_DXR
#include "RtTraceSceneDXIL.h"
#include "RtWaterReflDXIL.h"
#include "RtDenoiseDXIL.h"
#include "RtAsyncOverlapDXIL.h"
#endif

namespace bench12 {

struct alignas(16) RtCBData {
    float invViewProj[16];
    float prevViewProjNoJit[16];
    float camPos[4];       // xyz = camPos, w = animTime
    float sunDir[4];       // xyz = sunDir, w = lightingMode
    float sunColorNits[4]; // rgb = sun nits, w = waterY
    float zenithNits[4];   // rgb = zenith sky nits, w = zn
    float horizonNits[4];  // rgb = horizon sky nits, w = zf
    float rtDims[4];       // xy = w, h; zw = 1/w, 1/h
    uint32_t rtParams[4];  // x = rtMode (1..3), y = frameIndex, z = resetHistory, w = reservoirCount
};

struct RtBoulderInst { float posScale[4], rotTint[4]; };
struct RtTreeInst    { float posScale[4], rotTint[4]; };

class RayTracingEngine {
    struct AsyncFrameSlot {
        ComPtr<ID3D12CommandAllocator> mainAlloc;
        ComPtr<ID3D12CommandAllocator> overlapAlloc;
        ComPtr<ID3D12DescriptorHeap>   heap;
        ComPtr<ID3D12Resource>         cbUpload;
        unsigned char*                 cbCpu = nullptr;
        UINT64                         fenceVal = 0;
        ~AsyncFrameSlot() {
            if (cbCpu && cbUpload) cbUpload->Unmap(0, nullptr);
        }
    };

    static constexpr UINT64 kReservoirCount = 8ull * 1024ull * 1024ull; // 8M float4 = 128 MB working set
    static constexpr UINT   kAsyncHeapDescs = 64;

    std::shared_ptr<Core> core_;
    ComPtr<ID3D12Device5> dev5_;
    ComPtr<ID3D12CommandQueue> computeQueue_;
    ComPtr<ID3D12GraphicsCommandList4> mainList_;
    ComPtr<ID3D12GraphicsCommandList4> overlapList_;
    ComPtr<ID3D12Fence> rtFence_;
    HANDLE rtEvent_ = nullptr;
    UINT64 rtSerial_ = 0;
    std::array<AsyncFrameSlot, 3> slots_;
    UINT slotIdx_ = 0;

    ComPtr<ID3D12RootSignature> rtRoot_;
    ComPtr<ID3D12PipelineState> psoTrace_, psoWater_, psoDenoise_, psoOverlap_;

    // Acceleration structures
    ComPtr<ID3D12Resource> blasTerrain_, blasBoulder_, blasHeroTree_, blasFarTree_;
    ComPtr<ID3D12Resource> tlas_, tlasScratch_, tlasInstances_;
    UINT tlasInstanceCount_ = 0;
    bool asBuilt_ = false;

    // 128 MB reservoir buffer (Compute-only, permanently UAV)
    ComPtr<ID3D12Resource> reservoirBuf_;
    D3D12_CPU_DESCRIPTOR_HANDLE reservoirUavCpu_{};
    UINT reservoirUavSlot_ = 0;
    bool reservoirSlotOwned_ = false;

    // Per-resolution RT textures
    UINT width_ = 0, height_ = 0;
    ComPtr<Texture> depthCopy_[2];
    ComPtr<Texture> rawLight_;
    ComPtr<Texture> lightHist_[2];
    ComPtr<Texture> metaTex_;
    ComPtr<Texture> waterRefl_;

    // Direct-queue SRVs for PSComposite and PSWaterMain
    ComPtr<View> lightHistSrv_[2];
    ComPtr<View> metaSrv_;
    ComPtr<View> waterReflSrv_;

    // CPU descriptors for Compute bindings (allocated from core_->srv)
    UINT depthSrvSlot_[2] = {}, histSrvSlot_[2] = {}, rawSrvSlot_ = 0;
    UINT rawUavSlot_ = 0, histUavSlot_[2] = {}, metaUavSlot_ = 0, waterUavSlot_ = 0;
    bool texDescsOwned_ = false;

    UINT histWriteIdx_ = 0;
    UINT depthWriteIdx_ = 0;
    UINT frameIndex_ = 0;
    bool historyValid_ = false;
    bool supported_ = false;
    bool initialized_ = false;
    UINT64 pendingRtDoneFence_ = 0;
    int lastRtMode_ = 0;

    void waitFenceCpu(UINT64 v) {
        if (!v || !rtFence_) return;
        UINT64 done = rtFence_->GetCompletedValue();
        if (done == UINT64_MAX) throw std::runtime_error("DXR GPU removed");
        if (done < v) {
            check(rtFence_->SetEventOnCompletion(v, rtEvent_), "DXR fence event");
            if (WaitForSingleObject(rtEvent_, 30000) != WAIT_OBJECT_0)
                throw std::runtime_error("DXR fence timeout");
        }
    }

    ComPtr<ID3D12Resource> createUavBuffer(UINT64 bytes, D3D12_RESOURCE_STATES initState) {
        D3D12_RESOURCE_DESC d = bufferDesc(align(bytes, 256));
        d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        return core_->resource(D3D12_HEAP_TYPE_DEFAULT, d, initState);
    }

    void releaseTexDescriptors() {
        if (!texDescsOwned_ || !core_) return;
        core_->srv.release(depthSrvSlot_[0]); core_->srv.release(depthSrvSlot_[1]);
        core_->srv.release(histSrvSlot_[0]);  core_->srv.release(histSrvSlot_[1]);
        core_->srv.release(rawSrvSlot_);
        core_->srv.release(rawUavSlot_);
        core_->srv.release(histUavSlot_[0]);  core_->srv.release(histUavSlot_[1]);
        core_->srv.release(metaUavSlot_);
        core_->srv.release(waterUavSlot_);
        texDescsOwned_ = false;
    }

    void writeComputeTable(ID3D12DescriptorHeap* heap, UINT baseSlot,
                           D3D12_CPU_DESCRIPTOR_HANDLE t1, D3D12_CPU_DESCRIPTOR_HANDLE t2,
                           D3D12_CPU_DESCRIPTOR_HANDLE t3, D3D12_CPU_DESCRIPTOR_HANDLE t4,
                           D3D12_CPU_DESCRIPTOR_HANDLE u0, D3D12_CPU_DESCRIPTOR_HANDLE u1,
                           D3D12_CPU_DESCRIPTOR_HANDLE u2, D3D12_CPU_DESCRIPTOR_HANDLE u3) {
        D3D12_CPU_DESCRIPTOR_HANDLE src[8] = { t1, t2, t3, t4, u0, u1, u2, u3 };
        SIZE_T basePtr = heap->GetCPUDescriptorHandleForHeapStart().ptr;
        UINT stride = core_->descriptorStride;
        for (UINT i = 0; i < 8; ++i) {
            D3D12_CPU_DESCRIPTOR_HANDLE dst = { basePtr + SIZE_T(baseSlot + i) * stride };
            core_->device->CopyDescriptorsSimple(1, dst, src[i], D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        }
    }

    ComPtr<ID3D12Resource> buildBlas(ID3D12GraphicsCommandList4* cl4,
                                     ID3D12Resource* vb, UINT vCount, UINT vStride,
                                     ID3D12Resource* ib, UINT iCount,
                                     std::vector<ComPtr<ID3D12Resource>>& scratchKeep) {
        D3D12_RAYTRACING_GEOMETRY_DESC geom = {};
        geom.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
        geom.Flags = D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE;
        geom.Triangles.VertexBuffer.StartAddress = vb->GetGPUVirtualAddress();
        geom.Triangles.VertexBuffer.StrideInBytes = vStride;
        geom.Triangles.VertexCount = vCount;
        geom.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
        geom.Triangles.IndexBuffer = ib->GetGPUVirtualAddress();
        geom.Triangles.IndexCount = iCount;
        geom.Triangles.IndexFormat = DXGI_FORMAT_R32_UINT;

        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS inputs = {};
        inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
        inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
        inputs.NumDescs = 1;
        inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
        inputs.pGeometryDescs = &geom;

        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO info = {};
        dev5_->GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &info);

        auto scratch = createUavBuffer(std::max<UINT64>(info.ScratchDataSizeInBytes, 256), D3D12_RESOURCE_STATE_COMMON);
        auto blas = createUavBuffer(std::max<UINT64>(info.ResultDataMaxSizeInBytes, 256), D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE);
        scratchKeep.push_back(scratch);

        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC build = {};
        build.Inputs = inputs;
        build.ScratchAccelerationStructureData = scratch->GetGPUVirtualAddress();
        build.DestAccelerationStructureData = blas->GetGPUVirtualAddress();
        cl4->BuildRaytracingAccelerationStructure(&build, 0, nullptr);

        D3D12_RESOURCE_BARRIER uav = {};
        uav.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        uav.UAV.pResource = blas.Get();
        cl4->ResourceBarrier(1, &uav);
        return blas;
    }

    template<class TreeVertT>
    ComPtr<ID3D12Resource> buildTreeBlas(ID3D12GraphicsCommandList4* cl4,
                                         ID3D12Resource* vb, const std::vector<TreeVertT>& verts, UINT vStride,
                                         const std::vector<uint32_t>& allIndices,
                                         std::vector<ComPtr<ID3D12Resource>>& scratchKeep,
                                         ComPtr<ID3D12Resource>& woodIbOut, ComPtr<ID3D12Resource>& leafIbOut) {
        std::vector<uint32_t> woodIdx, leafIdx;
        woodIdx.reserve(allIndices.size() / 4);
        leafIdx.reserve(allIndices.size());
        for (size_t i = 0; i + 2 < allIndices.size(); i += 3) {
            uint32_t i0 = allIndices[i], i1 = allIndices[i + 1], i2 = allIndices[i + 2];
            if (verts[i0].part[0] >= 0.5f) {
                leafIdx.push_back(i0); leafIdx.push_back(i1); leafIdx.push_back(i2);
            } else {
                woodIdx.push_back(i0); woodIdx.push_back(i1); woodIdx.push_back(i2);
            }
        }

        auto uploadIdx = [&](const std::vector<uint32_t>& idx) -> ComPtr<ID3D12Resource> {
            UINT64 bytes = UINT64(idx.size()) * sizeof(uint32_t);
            auto buf = core_->resource(D3D12_HEAP_TYPE_DEFAULT, bufferDesc(align(std::max<UINT64>(bytes, 16), 256)), D3D12_RESOURCE_STATE_COPY_DEST);
            auto up = core_->allocate(bytes);
            std::memcpy(up.page->cpu + up.offset, idx.data(), size_t(bytes));
            cl4->CopyBufferRegion(buf.Get(), 0, up.page->resource.Get(), up.offset, bytes);
            D3D12_RESOURCE_BARRIER b = {};
            b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b.Transition = { buf.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                             D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE };
            cl4->ResourceBarrier(1, &b);
            return buf;
        };

        std::vector<D3D12_RAYTRACING_GEOMETRY_DESC> geoms;
        if (!woodIdx.empty()) {
            woodIbOut = uploadIdx(woodIdx);
            D3D12_RAYTRACING_GEOMETRY_DESC g = {};
            g.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
            g.Flags = D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE;
            g.Triangles.VertexBuffer.StartAddress = vb->GetGPUVirtualAddress();
            g.Triangles.VertexBuffer.StrideInBytes = vStride;
            g.Triangles.VertexCount = static_cast<UINT>(verts.size());
            g.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
            g.Triangles.IndexBuffer = woodIbOut->GetGPUVirtualAddress();
            g.Triangles.IndexCount = static_cast<UINT>(woodIdx.size());
            g.Triangles.IndexFormat = DXGI_FORMAT_R32_UINT;
            geoms.push_back(g);
        }
        if (!leafIdx.empty()) {
            leafIbOut = uploadIdx(leafIdx);
            D3D12_RAYTRACING_GEOMETRY_DESC g = {};
            g.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
            g.Flags = D3D12_RAYTRACING_GEOMETRY_FLAG_NONE; // non-opaque 3D leaves -> alpha cutout in RayQuery
            g.Triangles.VertexBuffer.StartAddress = vb->GetGPUVirtualAddress();
            g.Triangles.VertexBuffer.StrideInBytes = vStride;
            g.Triangles.VertexCount = static_cast<UINT>(verts.size());
            g.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
            g.Triangles.IndexBuffer = leafIbOut->GetGPUVirtualAddress();
            g.Triangles.IndexCount = static_cast<UINT>(leafIdx.size());
            g.Triangles.IndexFormat = DXGI_FORMAT_R32_UINT;
            geoms.push_back(g);
        }

        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS inputs = {};
        inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
        inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
        inputs.NumDescs = static_cast<UINT>(geoms.size());
        inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
        inputs.pGeometryDescs = geoms.data();

        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO info = {};
        dev5_->GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &info);

        auto scratch = createUavBuffer(std::max<UINT64>(info.ScratchDataSizeInBytes, 256), D3D12_RESOURCE_STATE_COMMON);
        auto blas = createUavBuffer(std::max<UINT64>(info.ResultDataMaxSizeInBytes, 256), D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE);
        scratchKeep.push_back(scratch);

        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC build = {};
        build.Inputs = inputs;
        build.ScratchAccelerationStructureData = scratch->GetGPUVirtualAddress();
        build.DestAccelerationStructureData = blas->GetGPUVirtualAddress();
        cl4->BuildRaytracingAccelerationStructure(&build, 0, nullptr);

        D3D12_RESOURCE_BARRIER uav = {};
        uav.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        uav.UAV.pResource = blas.Get();
        cl4->ResourceBarrier(1, &uav);
        return blas;
    }

public:
    RayTracingEngine() = default;
    ~RayTracingEngine() { shutdown(); }

    bool supported() const { return supported_; }
    bool ready() const { return initialized_ && supported_ && asBuilt_ && width_ > 0 && height_ > 0; }

    void shutdown() noexcept {
        try {
            if (computeQueue_ && rtFence_) {
                check(computeQueue_->Signal(rtFence_.Get(), ++rtSerial_), "DXR shutdown signal");
                waitFenceCpu(rtSerial_);
            }
            if (core_) core_->idle();
        } catch (...) {}
        releaseTexDescriptors();
        if (reservoirSlotOwned_ && core_) {
            core_->srv.release(reservoirUavSlot_);
            reservoirSlotOwned_ = false;
        }
        lightHistSrv_[0].Reset(); lightHistSrv_[1].Reset();
        metaSrv_.Reset(); waterReflSrv_.Reset();
        depthCopy_[0].Reset(); depthCopy_[1].Reset();
        rawLight_.Reset(); lightHist_[0].Reset(); lightHist_[1].Reset();
        metaTex_.Reset(); waterRefl_.Reset();
        reservoirBuf_.Reset();
        tlas_.Reset(); tlasScratch_.Reset(); tlasInstances_.Reset();
        blasTerrain_.Reset(); blasBoulder_.Reset(); blasHeroTree_.Reset(); blasFarTree_.Reset();
        psoTrace_.Reset(); psoWater_.Reset(); psoDenoise_.Reset(); psoOverlap_.Reset();
        rtRoot_.Reset();
        mainList_.Reset(); overlapList_.Reset();
        for (auto& s : slots_) {
            if (s.cbCpu && s.cbUpload) { s.cbUpload->Unmap(0, nullptr); s.cbCpu = nullptr; }
            s.cbUpload.Reset(); s.heap.Reset(); s.mainAlloc.Reset(); s.overlapAlloc.Reset();
        }
        computeQueue_.Reset();
        rtFence_.Reset();
        if (rtEvent_) { CloseHandle(rtEvent_); rtEvent_ = nullptr; }
        dev5_.Reset();
        core_.reset();
        initialized_ = false;
        asBuilt_ = false;
    }

    void resetHistory() {
        historyValid_ = false;
        frameIndex_ = 0;
    }

    bool init(const std::shared_ptr<Core>& core) {
        core_ = core;
#ifndef BENCH_DXR
        std::printf("[DXR] Binary built without DXR SM 6.5 shaders; raytracing unavailable.\n");
        supported_ = false;
        return false;
#else
        if (!core_ || !core_->device) return false;
        if (FAILED(core_->device.As(&dev5_)) || !dev5_) {
            std::printf("[DXR] ID3D12Device5 unavailable; raytracing disabled.\n");
            supported_ = false;
            return false;
        }
        D3D12_FEATURE_DATA_D3D12_OPTIONS5 opts5 = {};
        if (FAILED(dev5_->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, &opts5, sizeof(opts5))) ||
            opts5.RaytracingTier < D3D12_RAYTRACING_TIER_1_1) {
            std::printf("[DXR] GPU does not support DXR Tier 1.1 (tier=%u); raytracing disabled.\n", unsigned(opts5.RaytracingTier));
            supported_ = false;
            return false;
        }
        D3D12_FEATURE_DATA_SHADER_MODEL sm = { D3D_SHADER_MODEL_6_5 };
        if (FAILED(dev5_->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm))) ||
            sm.HighestShaderModel < D3D_SHADER_MODEL_6_5) {
            std::printf("[DXR] GPU does not support Shader Model 6.5; raytracing disabled.\n");
            supported_ = false;
            return false;
        }

        // Dedicated Async Compute Queue
        D3D12_COMMAND_QUEUE_DESC cqDesc = {};
        cqDesc.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
        cqDesc.Priority = D3D12_COMMAND_QUEUE_PRIORITY_NORMAL;
        check(dev5_->CreateCommandQueue(&cqDesc, IID_PPV_ARGS(&computeQueue_)), "DXR async compute queue");
        computeQueue_->SetName(L"DXR Async Compute Queue");

        check(dev5_->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&rtFence_)), "DXR fence");
        rtEvent_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (!rtEvent_) throw std::runtime_error("DXR fence event");

        for (auto& s : slots_) {
            check(dev5_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&s.mainAlloc)), "DXR compute alloc");
            check(dev5_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&s.overlapAlloc)), "DXR overlap alloc");
            D3D12_DESCRIPTOR_HEAP_DESC hd = {};
            hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
            hd.NumDescriptors = kAsyncHeapDescs;
            hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
            check(dev5_->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&s.heap)), "DXR compute heap");
            s.cbUpload = core_->resource(D3D12_HEAP_TYPE_UPLOAD, bufferDesc(256), D3D12_RESOURCE_STATE_GENERIC_READ);
            D3D12_RANGE no = { 0, 0 };
            check(s.cbUpload->Map(0, &no, reinterpret_cast<void**>(&s.cbCpu)), "DXR CB map");
        }
        check(dev5_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, slots_[0].mainAlloc.Get(), nullptr, IID_PPV_ARGS(&mainList_)), "DXR main list");
        check(mainList_->Close(), "DXR main list close");
        check(dev5_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, slots_[0].overlapAlloc.Get(), nullptr, IID_PPV_ARGS(&overlapList_)), "DXR overlap list");
        check(overlapList_->Close(), "DXR overlap list close");

        // Shared Compute Root Signature:
        // [0] Root CBV (b0), [1] Root SRV TLAS (t0), [2] SRV Table (t1..t4), [3] UAV Table (u0..u3), Static Sampler s0
        D3D12_DESCRIPTOR_RANGE srvRange = {};
        srvRange.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
        srvRange.NumDescriptors = 4;
        srvRange.BaseShaderRegister = 1;
        srvRange.OffsetInDescriptorsFromTableStart = 0;

        D3D12_DESCRIPTOR_RANGE uavRange = {};
        uavRange.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
        uavRange.NumDescriptors = 4;
        uavRange.BaseShaderRegister = 0;
        uavRange.OffsetInDescriptorsFromTableStart = 0;

        D3D12_ROOT_PARAMETER params[4] = {};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
        params[0].Descriptor = { 0, 0 };
        params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        params[1].Descriptor = { 0, 0 };
        params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[2].DescriptorTable = { 1, &srvRange };
        params[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        params[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[3].DescriptorTable = { 1, &uavRange };
        params[3].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        D3D12_STATIC_SAMPLER_DESC samp = {};
        samp.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
        samp.AddressU = samp.AddressV = samp.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        samp.MaxLOD = D3D12_FLOAT32_MAX;
        samp.ShaderRegister = 0;
        samp.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        D3D12_ROOT_SIGNATURE_DESC rsDesc = {};
        rsDesc.NumParameters = 4;
        rsDesc.pParameters = params;
        rsDesc.NumStaticSamplers = 1;
        rsDesc.pStaticSamplers = &samp;

        ComPtr<ID3DBlob> sigBlob, errBlob;
        HRESULT hr = D3D12SerializeRootSignature(&rsDesc, D3D_ROOT_SIGNATURE_VERSION_1, &sigBlob, &errBlob);
        if (FAILED(hr) && errBlob) std::fprintf(stderr, "[DXR] RootSig: %s\n", (char*)errBlob->GetBufferPointer());
        check(hr, "DXR root signature serialize");
        check(dev5_->CreateRootSignature(0, sigBlob->GetBufferPointer(), sigBlob->GetBufferSize(), IID_PPV_ARGS(&rtRoot_)), "DXR root signature");

        auto makePso = [&](const unsigned char* bc, size_t sz, ComPtr<ID3D12PipelineState>& out, const char* label) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
            pd.pRootSignature = rtRoot_.Get();
            pd.CS = { bc, sz };
            check(dev5_->CreateComputePipelineState(&pd, IID_PPV_ARGS(&out)), label);
        };
        makePso(g_CS_RtTraceScene,   sizeof(g_CS_RtTraceScene),   psoTrace_,   "DXR PSO TraceScene");
        makePso(g_CS_RtWaterRefl,    sizeof(g_CS_RtWaterRefl),    psoWater_,   "DXR PSO WaterRefl");
        makePso(g_CS_RtDenoise,      sizeof(g_CS_RtDenoise),      psoDenoise_, "DXR PSO Denoise");
        makePso(g_CS_RtAsyncOverlap, sizeof(g_CS_RtAsyncOverlap), psoOverlap_, "DXR PSO AsyncOverlap");

        // 128 MB persistent ReSTIR-style reservoir buffer for realistic L2/VRAM contention
        reservoirBuf_ = createUavBuffer(kReservoirCount * 16ull, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        reservoirUavSlot_ = core_->srv.take();
        reservoirSlotOwned_ = true;
        reservoirUavCpu_ = core_->srv.at(reservoirUavSlot_);
        D3D12_UNORDERED_ACCESS_VIEW_DESC resUav = {};
        resUav.Format = DXGI_FORMAT_UNKNOWN;
        resUav.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        resUav.Buffer.NumElements = UINT(kReservoirCount);
        resUav.Buffer.StructureByteStride = 16;
        dev5_->CreateUnorderedAccessView(reservoirBuf_.Get(), nullptr, &resUav, reservoirUavCpu_);

        supported_ = true;
        initialized_ = true;
        std::printf("[DXR] DXR Tier 1.1 + Dedicated Async Compute Queue initialized (128 MB reservoir pool).\n");
        return true;
#endif
    }

    template<class BldInstT, class TreeVertT, class TreeInstT>
    void buildSceneAS(Buffer* vbTer, UINT terVCount, UINT terVStride, Buffer* ibTer, UINT terICount,
                      Buffer* vbBld, UINT bldVCount, UINT bldVStride, Buffer* ibBld, UINT bldICount,
                      const std::vector<BldInstT>& boulders,
                      Buffer* vbBH, const std::vector<TreeVertT>& bhV, UINT bhVStride, const std::vector<uint32_t>& bhI,
                      const std::vector<TreeInstT>& broadHero,
                      Buffer* vbBF, const std::vector<TreeVertT>& bfV, UINT bfVStride, const std::vector<uint32_t>& bfI,
                      const std::vector<TreeInstT>& broadFar) {
        if (!supported_ || !initialized_) return;
        // Finish all pending immutable vertex/index buffer uploads first
        core_->sync();
        core_->ensure();

        ComPtr<ID3D12GraphicsCommandList4> cl4;
        check(core_->list.As(&cl4), "DXR command list 4");

        std::vector<ComPtr<ID3D12Resource>> scratchKeep;
        ComPtr<ID3D12Resource> heroWoodIb, heroLeafIb, farWoodIb, farLeafIb;
        blasTerrain_  = buildBlas(cl4.Get(), vbTer->native.Get(), terVCount, terVStride, ibTer->native.Get(), terICount, scratchKeep);
        blasBoulder_  = buildBlas(cl4.Get(), vbBld->native.Get(), bldVCount, bldVStride, ibBld->native.Get(), bldICount, scratchKeep);
        blasHeroTree_ = buildTreeBlas(cl4.Get(), vbBH->native.Get(), bhV, bhVStride, bhI, scratchKeep, heroWoodIb, heroLeafIb);
        blasFarTree_  = buildTreeBlas(cl4.Get(), vbBF->native.Get(), bfV, bfVStride, bfI, scratchKeep, farWoodIb,  farLeafIb);
        scratchKeep.push_back(heroWoodIb); scratchKeep.push_back(heroLeafIb);
        scratchKeep.push_back(farWoodIb);  scratchKeep.push_back(farLeafIb);

        // Build TLAS instances matching exact raster world transforms
        std::vector<D3D12_RAYTRACING_INSTANCE_DESC> descs;
        descs.reserve(1 + boulders.size() + broadHero.size() + broadFar.size());

        // Instance 0: Terrain (identity, InstanceID = 0)
        {
            D3D12_RAYTRACING_INSTANCE_DESC inst = {};
            inst.Transform[0][0] = 1.0f; inst.Transform[1][1] = 1.0f; inst.Transform[2][2] = 1.0f;
            inst.InstanceID = 0;
            inst.InstanceMask = 0xFF;
            inst.Flags = D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE;
            inst.AccelerationStructure = blasTerrain_->GetGPUVirtualAddress();
            descs.push_back(inst);
        }

        // Boulders (InstanceID = 1)
        for (const auto& b : boulders) {
            float s = b.posScale[3];
            float cy = std::cos(b.rotTint[0]), sy = std::sin(b.rotTint[0]);
            float cp = std::cos(b.rotTint[1]), sp = std::sin(b.rotTint[1]);
            D3D12_RAYTRACING_INSTANCE_DESC inst = {};
            inst.Transform[0][0] =  s * cy;      inst.Transform[0][1] = -s * sy * sp; inst.Transform[0][2] = -s * sy * cp; inst.Transform[0][3] = b.posScale[0];
            inst.Transform[1][0] =  0.0f;        inst.Transform[1][1] =  s * cp;      inst.Transform[1][2] = -s * sp;      inst.Transform[1][3] = b.posScale[1];
            inst.Transform[2][0] =  s * sy;      inst.Transform[2][1] =  s * cy * sp; inst.Transform[2][2] =  s * cy * cp; inst.Transform[2][3] = b.posScale[2];
            inst.InstanceID = 1;
            inst.InstanceMask = 0xFF;
            inst.Flags = D3D12_RAYTRACING_INSTANCE_FLAG_NONE;
            inst.AccelerationStructure = blasBoulder_->GetGPUVirtualAddress();
            descs.push_back(inst);
        }

        // Trees (InstanceID = 2)
        auto addTrees = [&](const std::vector<TreeInstT>& list, ID3D12Resource* blas) {
            for (const auto& t : list) {
                float s = t.posScale[3];
                float c = std::cos(t.rotTint[0]), sn = std::sin(t.rotTint[0]);
                float sy = t.rotTint[1];
                D3D12_RAYTRACING_INSTANCE_DESC inst = {};
                inst.Transform[0][0] =  s * c;  inst.Transform[0][1] = 0.0f;   inst.Transform[0][2] = -s * sn; inst.Transform[0][3] = t.posScale[0];
                inst.Transform[1][0] =  0.0f;   inst.Transform[1][1] = s * sy; inst.Transform[1][2] =  0.0f;   inst.Transform[1][3] = t.posScale[1];
                inst.Transform[2][0] =  s * sn; inst.Transform[2][1] = 0.0f;   inst.Transform[2][2] =  s * c;  inst.Transform[2][3] = t.posScale[2];
                inst.InstanceID = 2;
                inst.InstanceMask = 0xFF;
                inst.Flags = D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE;
                inst.AccelerationStructure = blas->GetGPUVirtualAddress();
                descs.push_back(inst);
            }
        };
        addTrees(broadHero, blasHeroTree_.Get());
        addTrees(broadFar,  blasFarTree_.Get());

        tlasInstanceCount_ = static_cast<UINT>(descs.size());
        UINT64 instBytes = UINT64(descs.size()) * sizeof(D3D12_RAYTRACING_INSTANCE_DESC);
        tlasInstances_ = core_->resource(D3D12_HEAP_TYPE_UPLOAD, bufferDesc(align(instBytes, 256)), D3D12_RESOURCE_STATE_GENERIC_READ);
        void* pInst = nullptr;
        D3D12_RANGE no = { 0, 0 };
        check(tlasInstances_->Map(0, &no, &pInst), "DXR TLAS instances map");
        std::memcpy(pInst, descs.data(), size_t(instBytes));
        tlasInstances_->Unmap(0, nullptr);

        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS tlasIn = {};
        tlasIn.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
        tlasIn.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE |
                       D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE;
        tlasIn.NumDescs = tlasInstanceCount_;
        tlasIn.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
        tlasIn.InstanceDescs = tlasInstances_->GetGPUVirtualAddress();

        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO tlasInfo = {};
        dev5_->GetRaytracingAccelerationStructurePrebuildInfo(&tlasIn, &tlasInfo);

        UINT64 scratchBytes = std::max<UINT64>(std::max(tlasInfo.ScratchDataSizeInBytes, tlasInfo.UpdateScratchDataSizeInBytes), 256);
        tlasScratch_ = createUavBuffer(scratchBytes, D3D12_RESOURCE_STATE_COMMON);
        tlas_ = createUavBuffer(std::max<UINT64>(tlasInfo.ResultDataMaxSizeInBytes, 256), D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE);

        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC tlasBuild = {};
        tlasBuild.Inputs = tlasIn;
        tlasBuild.ScratchAccelerationStructureData = tlasScratch_->GetGPUVirtualAddress();
        tlasBuild.DestAccelerationStructureData = tlas_->GetGPUVirtualAddress();
        cl4->BuildRaytracingAccelerationStructure(&tlasBuild, 0, nullptr);

        D3D12_RESOURCE_BARRIER uav = {};
        uav.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        uav.UAV.pResource = tlas_.Get();
        cl4->ResourceBarrier(1, &uav);

        // Wait for BLAS + initial TLAS build to finish before rendering
        core_->sync();
        asBuilt_ = true;

        UINT64 totalInstTris = UINT64(terICount / 3)
            + UINT64(bldICount / 3) * boulders.size()
            + UINT64(bhI.size() / 3) * broadHero.size()
            + UINT64(bfI.size() / 3) * broadFar.size();
        std::printf("[DXR] Built 4 BLAS + TLAS (%u instances, %.2fM virtual raytraced triangles).\n",
                    tlasInstanceCount_, double(totalInstTris) / 1e6);
    }

    bool resize(Device* dev, UINT w, UINT h) {
        if (!supported_ || !initialized_ || !w || !h) return false;
        if (w == width_ && h == height_) return true;

        if (computeQueue_ && rtFence_) {
            check(computeQueue_->Signal(rtFence_.Get(), ++rtSerial_), "DXR resize sync");
            waitFenceCpu(rtSerial_);
        }
        core_->idle();
        releaseTexDescriptors();

        auto makeTex = [&](DXGI_FORMAT fmt, UINT bindFlags, ComPtr<Texture>& out) -> bool {
            D3D11_TEXTURE2D_DESC td = {};
            td.Width = w; td.Height = h; td.MipLevels = 1; td.ArraySize = 1;
            td.Format = fmt; td.SampleDesc.Count = 1;
            td.Usage = D3D11_USAGE_DEFAULT; td.BindFlags = bindFlags;
            return SUCCEEDED(dev->CreateTexture2D(&td, nullptr, out.ReleaseAndGetAddressOf()));
        };

        if (!makeTex(DXGI_FORMAT_R32_FLOAT, D3D11_BIND_SHADER_RESOURCE, depthCopy_[0])) return false;
        if (!makeTex(DXGI_FORMAT_R32_FLOAT, D3D11_BIND_SHADER_RESOURCE, depthCopy_[1])) return false;
        if (!makeTex(DXGI_FORMAT_R16G16B16A16_FLOAT, D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS, rawLight_)) return false;
        if (!makeTex(DXGI_FORMAT_R16G16B16A16_FLOAT, D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS, lightHist_[0])) return false;
        if (!makeTex(DXGI_FORMAT_R16G16B16A16_FLOAT, D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS, lightHist_[1])) return false;
        if (!makeTex(DXGI_FORMAT_R16G16B16A16_FLOAT, D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS, metaTex_)) return false;
        if (!makeTex(DXGI_FORMAT_R16G16B16A16_FLOAT, D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS, waterRefl_)) return false;

        // Direct-queue SRVs for PSComposite and PSWaterMain
        if (FAILED(dev->CreateShaderResourceView(lightHist_[0].Get(), nullptr, lightHistSrv_[0].ReleaseAndGetAddressOf()))) return false;
        if (FAILED(dev->CreateShaderResourceView(lightHist_[1].Get(), nullptr, lightHistSrv_[1].ReleaseAndGetAddressOf()))) return false;
        if (FAILED(dev->CreateShaderResourceView(metaTex_.Get(), nullptr, metaSrv_.ReleaseAndGetAddressOf()))) return false;
        if (FAILED(dev->CreateShaderResourceView(waterRefl_.Get(), nullptr, waterReflSrv_.ReleaseAndGetAddressOf()))) return false;

        // Compute SRV/UAV descriptors in CPU staging heap
        auto makeSrv = [&](ID3D12Resource* res, DXGI_FORMAT fmt) -> UINT {
            UINT slot = core_->srv.take();
            D3D12_SHADER_RESOURCE_VIEW_DESC s = {};
            s.Format = fmt;
            s.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            s.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            s.Texture2D.MipLevels = 1;
            dev5_->CreateShaderResourceView(res, &s, core_->srv.at(slot));
            return slot;
        };
        auto makeUav = [&](ID3D12Resource* res, DXGI_FORMAT fmt) -> UINT {
            UINT slot = core_->srv.take();
            D3D12_UNORDERED_ACCESS_VIEW_DESC u = {};
            u.Format = fmt;
            u.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
            dev5_->CreateUnorderedAccessView(res, nullptr, &u, core_->srv.at(slot));
            return slot;
        };

        depthSrvSlot_[0] = makeSrv(depthCopy_[0]->native.Get(), DXGI_FORMAT_R32_FLOAT);
        depthSrvSlot_[1] = makeSrv(depthCopy_[1]->native.Get(), DXGI_FORMAT_R32_FLOAT);
        histSrvSlot_[0]  = makeSrv(lightHist_[0]->native.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT);
        histSrvSlot_[1]  = makeSrv(lightHist_[1]->native.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT);
        rawSrvSlot_      = makeSrv(rawLight_->native.Get(),     DXGI_FORMAT_R16G16B16A16_FLOAT);

        rawUavSlot_      = makeUav(rawLight_->native.Get(),     DXGI_FORMAT_R16G16B16A16_FLOAT);
        histUavSlot_[0]  = makeUav(lightHist_[0]->native.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT);
        histUavSlot_[1]  = makeUav(lightHist_[1]->native.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT);
        metaUavSlot_     = makeUav(metaTex_->native.Get(),      DXGI_FORMAT_R16G16B16A16_FLOAT);
        waterUavSlot_    = makeUav(waterRefl_->native.Get(),    DXGI_FORMAT_R16G16B16A16_FLOAT);
        texDescsOwned_ = true;

        width_ = w;
        height_ = h;
        resetHistory();
        return true;
    }

    // Phase 1 (called on Direct Queue right after Main Opaque MRT):
    // Copies depth to rtDepthCopy, transitions shared RT outputs to COMMON, splits Direct list
    // with a fence signal, and kicks DXR 1.1 RayTrace + WaterRefl + SVGF Denoise on Async Compute!
    void kickAsyncRayTracing(Context* ctx, Texture* sceneDepth, const RtCBData& cbIn, int rtMode, bool forceReset) {
        if (!ready() || rtMode <= 0) return;

        if (rtMode != lastRtMode_ || forceReset) {
            historyValid_ = false;
            lastRtMode_ = rtMode;
            if (forceReset) frameIndex_ = 0;
        }

        const UINT curDepth = depthWriteIdx_;
        const UINT prevDepth = 1u - depthWriteIdx_;
        const UINT curHist = histWriteIdx_;
        const UINT prevHist = 1u - histWriteIdx_;

        // Direct queue: copy depth buffer into non-depth R32F copy for Async Compute,
        // and transition shared textures back to COMMON before handing off to Compute.
        ctx->CopyResource(depthCopy_[curDepth].Get(), sceneDepth);
        depthCopy_[curDepth]->barrier(D3D12_RESOURCE_STATE_COMMON);
        lightHist_[curHist]->barrier(D3D12_RESOURCE_STATE_COMMON);
        lightHist_[prevHist]->barrier(D3D12_RESOURCE_STATE_COMMON);
        metaTex_->barrier(D3D12_RESOURCE_STATE_COMMON);
        waterRefl_->barrier(D3D12_RESOURCE_STATE_COMMON);

        // Submit Direct Phase 1 and signal rtStartVal; reset Direct list onto midAllocator for Sky+Clouds
        UINT64 rtStartVal = ++rtSerial_;
        core_->splitCommandList(1, rtFence_.Get(), rtStartVal, nullptr, 0);

        // Prepare Async Compute slot (wait if this 3-frame slot is still in flight)
        auto& slot = slots_[slotIdx_];
        waitFenceCpu(slot.fenceVal);

        RtCBData cb = cbIn;
        cb.rtDims[0] = float(width_);
        cb.rtDims[1] = float(height_);
        cb.rtDims[2] = 1.0f / float(width_);
        cb.rtDims[3] = 1.0f / float(height_);
        cb.rtParams[0] = uint32_t(rtMode);
        cb.rtParams[1] = frameIndex_;
        cb.rtParams[2] = historyValid_ ? 0u : 1u;
        cb.rtParams[3] = uint32_t(kReservoirCount);
        std::memcpy(slot.cbCpu, &cb, sizeof(cb));

        check(slot.mainAlloc->Reset(), "DXR mainAlloc reset");
        check(mainList_->Reset(slot.mainAlloc.Get(), nullptr), "DXR mainList reset");

        ID3D12DescriptorHeap* heaps[] = { slot.heap.Get() };
        mainList_->SetDescriptorHeaps(1, heaps);
        mainList_->SetComputeRootSignature(rtRoot_.Get());
        mainList_->SetComputeRootConstantBufferView(0, slot.cbUpload->GetGPUVirtualAddress());
        mainList_->SetComputeRootShaderResourceView(1, tlas_->GetGPUVirtualAddress());

        // Real per-frame TLAS update (exercises BVH update cache traffic like modern AAA engines)
        {
            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC upd = {};
            upd.Inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
            upd.Inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE |
                               D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE |
                               D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
            upd.Inputs.NumDescs = tlasInstanceCount_;
            upd.Inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
            upd.Inputs.InstanceDescs = tlasInstances_->GetGPUVirtualAddress();
            upd.SourceAccelerationStructureData = tlas_->GetGPUVirtualAddress();
            upd.DestAccelerationStructureData = tlas_->GetGPUVirtualAddress();
            upd.ScratchAccelerationStructureData = tlasScratch_->GetGPUVirtualAddress();
            mainList_->BuildRaytracingAccelerationStructure(&upd, 0, nullptr);
            D3D12_RESOURCE_BARRIER uav = {};
            uav.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
            uav.UAV.pResource = tlas_.Get();
            mainList_->ResourceBarrier(1, &uav);
        }

        const UINT gx = (width_ + 7u) / 8u;
        const UINT gy = (height_ + 7u) / 8u;
        auto nullS = core_->srv.at(core_->nullSRV);
        auto nullU = core_->srv.at(core_->nullUAV);
        D3D12_GPU_DESCRIPTOR_HANDLE heapGpu = slot.heap->GetGPUDescriptorHandleForHeapStart();
        UINT stride = core_->descriptorStride;

        // Pass A: CS_RtTraceScene (DXR 1.1 shadows + RTAO + 1-2 bounce GI) + CS_RtWaterRefl
        writeComputeTable(slot.heap.Get(), 0,
                          core_->srv.at(depthSrvSlot_[curDepth]), nullS, nullS, nullS,
                          core_->srv.at(rawUavSlot_), core_->srv.at(waterUavSlot_),
                          core_->srv.at(metaUavSlot_), reservoirUavCpu_);

        mainList_->SetComputeRootDescriptorTable(2, { heapGpu.ptr + UINT64(0) * stride });
        mainList_->SetComputeRootDescriptorTable(3, { heapGpu.ptr + UINT64(4) * stride });

        mainList_->SetPipelineState(psoTrace_.Get());
        mainList_->Dispatch(gx, gy, 1);

        mainList_->SetPipelineState(psoWater_.Get());
        mainList_->Dispatch(gx, gy, 1);

        // Barrier: rawLight_ UAV -> NON_PIXEL_SHADER_RESOURCE, metaTex_ UAV barrier
        D3D12_RESOURCE_BARRIER midBar[2] = {};
        midBar[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        midBar[0].Transition = { rawLight_->native.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                 D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE };
        midBar[1].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        midBar[1].UAV.pResource = metaTex_->native.Get();
        mainList_->ResourceBarrier(2, midBar);

        // Pass B: CS_RtDenoise (Temporal + 5x5 A-Trous spatial + reservoir update)
        writeComputeTable(slot.heap.Get(), 8,
                          core_->srv.at(depthSrvSlot_[curDepth]),
                          core_->srv.at(histSrvSlot_[prevHist]),
                          core_->srv.at(depthSrvSlot_[prevDepth]),
                          core_->srv.at(rawSrvSlot_),
                          core_->srv.at(histUavSlot_[curHist]), nullU,
                          core_->srv.at(metaUavSlot_), reservoirUavCpu_);

        mainList_->SetComputeRootDescriptorTable(2, { heapGpu.ptr + UINT64(8) * stride });
        mainList_->SetComputeRootDescriptorTable(3, { heapGpu.ptr + UINT64(12) * stride });
        mainList_->SetPipelineState(psoDenoise_.Get());
        mainList_->Dispatch(gx, gy, 1);

        // Explicit UAV -> COMMON transitions before handing results back to Direct Queue
        D3D12_RESOURCE_BARRIER endBar[3] = {};
        endBar[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        endBar[0].Transition = { lightHist_[curHist]->native.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                 D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON };
        endBar[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        endBar[1].Transition = { metaTex_->native.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                 D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON };
        endBar[2].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        endBar[2].Transition = { waterRefl_->native.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                 D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON };
        mainList_->ResourceBarrier(3, endBar);

        check(mainList_->Close(), "DXR mainList close");

        // Async Compute waits for Direct's depth copy, runs RT + Denoise, and signals rtDone
        check(computeQueue_->Wait(rtFence_.Get(), rtStartVal), "DXR compute wait");
        ID3D12CommandList* cList[] = { mainList_.Get() };
        computeQueue_->ExecuteCommandLists(1, cList);
        pendingRtDoneFence_ = ++rtSerial_;
        check(computeQueue_->Signal(rtFence_.Get(), pendingRtDoneFence_), "DXR compute signal done");

        // Optional Phase C (high / pathtraced): post-denoise Async Compute reservoir + probe overlap
        // Runs on computeQueue right after rtDone, overlapping Bloom + HDR Present + ReShade!
        UINT64 slotDoneFence = pendingRtDoneFence_;
        if (rtMode >= 2) {
            check(slot.overlapAlloc->Reset(), "DXR overlapAlloc reset");
            check(overlapList_->Reset(slot.overlapAlloc.Get(), nullptr), "DXR overlapList reset");
            overlapList_->SetDescriptorHeaps(1, heaps);
            overlapList_->SetComputeRootSignature(rtRoot_.Get());
            overlapList_->SetComputeRootConstantBufferView(0, slot.cbUpload->GetGPUVirtualAddress());
            overlapList_->SetComputeRootShaderResourceView(1, tlas_->GetGPUVirtualAddress());

            writeComputeTable(slot.heap.Get(), 16,
                              nullS, nullS, nullS, nullS,
                              nullU, nullU, nullU, reservoirUavCpu_);
            overlapList_->SetComputeRootDescriptorTable(2, { heapGpu.ptr + UINT64(16) * stride });
            overlapList_->SetComputeRootDescriptorTable(3, { heapGpu.ptr + UINT64(20) * stride });
            overlapList_->SetPipelineState(psoOverlap_.Get());
            UINT groups = (rtMode >= 3) ? 4096u : 1536u;
            overlapList_->Dispatch(groups, 1, 1);

            D3D12_RESOURCE_BARRIER resUav = {};
            resUav.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
            resUav.UAV.pResource = reservoirBuf_.Get();
            overlapList_->ResourceBarrier(1, &resUav);

            check(overlapList_->Close(), "DXR overlapList close");
            ID3D12CommandList* oList[] = { overlapList_.Get() };
            computeQueue_->ExecuteCommandLists(1, oList);
            slotDoneFence = ++rtSerial_;
            check(computeQueue_->Signal(rtFence_.Get(), slotDoneFence), "DXR overlap signal");
        }

        slot.fenceVal = slotDoneFence;
    }

    // Phase 2 (called on Direct Queue right after Sky + Clouds finishes):
    // Splits Direct list onto finalAllocator with a GPU Wait on Async Compute's rtDone fence.
    void syncBeforeComposite() {
        if (!pendingRtDoneFence_) return;
        core_->splitCommandList(2, nullptr, 0, rtFence_.Get(), pendingRtDoneFence_);
        pendingRtDoneFence_ = 0;

        // Reflect COMMON state handed back from Async Compute
        lightHist_[histWriteIdx_]->state = D3D12_RESOURCE_STATE_COMMON;
        metaTex_->state = D3D12_RESOURCE_STATE_COMMON;
        waterRefl_->state = D3D12_RESOURCE_STATE_COMMON;
    }

    View* currentLightSrv() const { return lightHistSrv_[histWriteIdx_].Get(); }
    View* currentMetaSrv()  const { return metaSrv_.Get(); }
    View* currentWaterSrv() const { return waterReflSrv_.Get(); }

    void endFrame() {
        histWriteIdx_ = 1u - histWriteIdx_;
        depthWriteIdx_ = 1u - depthWriteIdx_;
        slotIdx_ = (slotIdx_ + 1u) % UINT(slots_.size());
        historyValid_ = true;
        ++frameIndex_;
    }
};

} // namespace bench12
