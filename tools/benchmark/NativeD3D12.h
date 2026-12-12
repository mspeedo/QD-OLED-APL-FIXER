#pragma once
// Native D3D12 scene backend. D3D11 descriptors are used solely as legacy
// scene-state descriptions; no D3D11 device, context or D3D11On12 is used.
#include <d3d12.h>
#include <d3d12sdklayers.h>
#include <dxgi1_6.h>
#include <atomic>
#include <memory>
#include <map>
#include <mutex>
#include <tuple>
#include <stdexcept>
#include <sstream>
#include <limits>
#include <cassert>
#include "NativeReShade.h"
#ifdef BENCH_STREAMLINE
#include "StreamlineRuntime.h"
#endif
namespace bench12 {
using Microsoft::WRL::ComPtr;
inline void check(HRESULT hr,const char* op){
    if(FAILED(hr)){std::fprintf(stderr,"[D3D12] %s: 0x%08lX\n",op,(unsigned long)hr);throw std::runtime_error(op);}
}
struct Ref : IUnknown {
    std::atomic<ULONG> refs{1};
    virtual ~Ref()=default;
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID id,void** out) override {
        if(!out)return E_POINTER;*out=nullptr;
        if(id!=__uuidof(IUnknown))return E_NOINTERFACE;
        *out=static_cast<IUnknown*>(this);AddRef();return S_OK;
    }
    ULONG STDMETHODCALLTYPE AddRef() override {return ++refs;}
    ULONG STDMETHODCALLTYPE Release() override {ULONG n=--refs;if(!n)delete this;return n;}
};
template<class T> ComPtr<T> adopt(T* p){ComPtr<T> x;x.Attach(p);return x;}
inline D3D12_HEAP_PROPERTIES heap(D3D12_HEAP_TYPE t){
    D3D12_HEAP_PROPERTIES p={};p.Type=t;p.CreationNodeMask=p.VisibleNodeMask=1;return p;
}
inline D3D12_RESOURCE_DESC bufferDesc(UINT64 size){
    D3D12_RESOURCE_DESC d={};d.Dimension=D3D12_RESOURCE_DIMENSION_BUFFER;d.Width=size;d.Height=1;
    d.DepthOrArraySize=d.MipLevels=1;d.SampleDesc.Count=1;d.Layout=D3D12_TEXTURE_LAYOUT_ROW_MAJOR;return d;
}
inline UINT64 align(UINT64 v,UINT64 a){return (v+a-1)&~(a-1);}
struct Page{
    ComPtr<ID3D12Resource> resource;unsigned char* cpu=nullptr;UINT64 size=0,used=0;
    ~Page(){if(cpu)resource->Unmap(0,nullptr);}
};
struct Slice{std::shared_ptr<Page> page;UINT64 offset=0;};
struct Frame{
    ComPtr<ID3D12CommandAllocator> allocator,midAllocator,finalAllocator;
    ComPtr<ID3D12DescriptorHeap> shaderHeap;
    UINT cursor=0;UINT64 fence=0;
    std::vector<ComPtr<ID3D12Resource>> keep;
    std::vector<std::shared_ptr<Page>> pages,readPages;
    std::map<std::array<UINT64,16>,UINT> tables;
};
struct CpuHeap {
    ComPtr<ID3D12DescriptorHeap> heap;UINT stride=0,capacity=0,next=0;std::vector<UINT> free;
    void init(ID3D12Device* d,D3D12_DESCRIPTOR_HEAP_TYPE type,UINT n){
        D3D12_DESCRIPTOR_HEAP_DESC desc={};desc.Type=type;desc.NumDescriptors=n;
        check(d->CreateDescriptorHeap(&desc,IID_PPV_ARGS(&heap)),"CPU descriptor heap");
        stride=d->GetDescriptorHandleIncrementSize(type);capacity=n;
    }
    UINT take(){if(!free.empty()){UINT n=free.back();free.pop_back();return n;}if(next==capacity)throw std::runtime_error("CPU descriptor exhaustion");return next++;}
    D3D12_CPU_DESCRIPTOR_HANDLE at(UINT i)const{return {heap->GetCPUDescriptorHandleForHeapStart().ptr+SIZE_T(i)*stride};}
    void release(UINT i){free.push_back(i);}
};
struct Core{
    static constexpr UINT DescriptorCount=262144;
    ComPtr<ID3D12Device> device;
#ifdef BENCH_STREAMLINE
    // SL's queue proxy keeps a non-owning pointer to its creating device
    // proxy. Destroy the queue before the proxy (reverse member order).
    ComPtr<ID3D12Device> streamDevice;
#endif
    ComPtr<ID3D12CommandQueue> queue;ComPtr<ID3D12GraphicsCommandList> list;
    ComPtr<ID3D12Fence> fence;HANDLE event=nullptr;UINT64 serial=0;
    std::array<Frame,3> frames;UINT index=0,descriptorStride=0;bool open=false;
    CpuHeap srv,rtv,dsv;UINT nullSRV=0,nullUAV=0;
    ComPtr<ID3D12RootSignature> graphicsRoot,computeRoot;
    std::recursive_mutex mutex;
    float textureMipBias=-.35f;
    std::vector<std::shared_ptr<D3D12_RESOURCE_STATES>> bufferStates;
    ~Core(){try{idle();}catch(...){}
#ifdef BENCH_STREAMLINE
        if(activeStreamline)activeStreamline->stop();
#endif
        if(event)CloseHandle(event);}
    ComPtr<ID3D12Resource> resource(D3D12_HEAP_TYPE t,const D3D12_RESOURCE_DESC& d,D3D12_RESOURCE_STATES state){
        auto h=heap(t);ComPtr<ID3D12Resource> r;check(device->CreateCommittedResource(&h,D3D12_HEAP_FLAG_NONE,&d,state,nullptr,IID_PPV_ARGS(&r)),"CreateCommittedResource");return r;
    }
    void wait(UINT64 v){
        if(!v)return;UINT64 done=fence->GetCompletedValue();if(done==UINT64_MAX)throw std::runtime_error("GPU removed");
        if(done<v){check(fence->SetEventOnCompletion(v,event),"fence event");if(WaitForSingleObject(event,30000)!=WAIT_OBJECT_0)throw std::runtime_error("GPU fence timeout");}
        if(fence->GetCompletedValue()==UINT64_MAX)throw std::runtime_error("GPU removed");
    }
    void init(bool warp){
        ComPtr<IDXGIFactory4> factory;check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)),"factory");
        ComPtr<IDXGIAdapter> adapter;
        if(warp)check(factory->EnumWarpAdapter(IID_PPV_ARGS(&adapter)),"WARP");
        else{
            ComPtr<IDXGIFactory6> f6;if(SUCCEEDED(factory.As(&f6)))for(UINT i=0;;++i){
                ComPtr<IDXGIAdapter1> a;if(FAILED(f6->EnumAdapterByGpuPreference(i,DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,IID_PPV_ARGS(&a))))break;
                DXGI_ADAPTER_DESC1 desc={};a->GetDesc1(&desc);
                if(!(desc.Flags&DXGI_ADAPTER_FLAG_SOFTWARE)&&SUCCEEDED(D3D12CreateDevice(a.Get(),D3D_FEATURE_LEVEL_11_0,__uuidof(ID3D12Device),nullptr))){adapter=a;break;}
            }
        }
        check(D3D12CreateDevice(adapter.Get(),D3D_FEATURE_LEVEL_11_0,IID_PPV_ARGS(&device)),"D3D12CreateDevice");
        D3D12_COMMAND_QUEUE_DESC q={};q.Type=D3D12_COMMAND_LIST_TYPE_DIRECT;
#ifdef BENCH_STREAMLINE
        if(activeStreamline&&activeStreamline->active()){
            std::fprintf(stderr,"[Streamline] Registering native D3D12 device.\n");
            activeStreamline->registerDevice(device.Get());
            streamDevice=activeStreamline->proxy(device.Get());
            check(streamDevice->CreateCommandQueue(&q,IID_PPV_ARGS(&queue)),"Streamline direct queue");
            std::fprintf(stderr,"[Streamline] Device proxy and direct queue initialized.\n");
        }else
#endif
        check(device->CreateCommandQueue(&q,IID_PPV_ARGS(&queue)),"direct queue");queue->SetName(L"Benchmark scene and presentation");
        check(device->CreateFence(0,D3D12_FENCE_FLAG_NONE,IID_PPV_ARGS(&fence)),"fence");event=CreateEventW(nullptr,FALSE,FALSE,nullptr);if(!event)throw std::runtime_error("fence event");
        for(auto& f:frames){
            check(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,IID_PPV_ARGS(&f.allocator)),"allocator");
            check(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,IID_PPV_ARGS(&f.midAllocator)),"mid allocator");
            check(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,IID_PPV_ARGS(&f.finalAllocator)),"final allocator");
            D3D12_DESCRIPTOR_HEAP_DESC h={};h.Type=D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;h.NumDescriptors=DescriptorCount;h.Flags=D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
            check(device->CreateDescriptorHeap(&h,IID_PPV_ARGS(&f.shaderHeap)),"shader heap");
        }
        check(device->CreateCommandList(0,D3D12_COMMAND_LIST_TYPE_DIRECT,frames[0].allocator.Get(),nullptr,IID_PPV_ARGS(&list)),"list");
        check(list->Close(),"initial close");
        descriptorStride=device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        srv.init(device.Get(),D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,4096);rtv.init(device.Get(),D3D12_DESCRIPTOR_HEAP_TYPE_RTV,1024);dsv.init(device.Get(),D3D12_DESCRIPTOR_HEAP_TYPE_DSV,256);
        nullSRV=srv.take();D3D12_SHADER_RESOURCE_VIEW_DESC ns={};ns.Format=DXGI_FORMAT_R32G32B32A32_FLOAT;ns.ViewDimension=D3D12_SRV_DIMENSION_TEXTURE2D;ns.Shader4ComponentMapping=D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;ns.Texture2D.MipLevels=1;
        device->CreateShaderResourceView(nullptr,&ns,srv.at(nullSRV));
        nullUAV=srv.take();D3D12_UNORDERED_ACCESS_VIEW_DESC nu={};nu.Format=DXGI_FORMAT_R32_UINT;nu.ViewDimension=D3D12_UAV_DIMENSION_BUFFER;nu.Buffer.NumElements=1;device->CreateUnorderedAccessView(nullptr,nullptr,&nu,srv.at(nullUAV));
        roots();
    }
    void roots(){
        D3D12_DESCRIPTOR_RANGE range={};range.RangeType=D3D12_DESCRIPTOR_RANGE_TYPE_SRV;range.NumDescriptors=16;range.OffsetInDescriptorsFromTableStart=0;
        D3D12_ROOT_PARAMETER p[3]={};for(UINT i=0;i<2;++i){p[i].ParameterType=D3D12_ROOT_PARAMETER_TYPE_CBV;p[i].ShaderVisibility=i?D3D12_SHADER_VISIBILITY_PIXEL:D3D12_SHADER_VISIBILITY_VERTEX;}
        p[2].ParameterType=D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;p[2].DescriptorTable={1,&range};p[2].ShaderVisibility=D3D12_SHADER_VISIBILITY_PIXEL;
        D3D12_STATIC_SAMPLER_DESC s[3]={};
        for(UINT i=0;i<3;++i){s[i].ShaderRegister=i;s[i].ShaderVisibility=D3D12_SHADER_VISIBILITY_PIXEL;s[i].MaxLOD=D3D12_FLOAT32_MAX;s[i].MaxAnisotropy=1;s[i].ComparisonFunc=D3D12_COMPARISON_FUNC_ALWAYS;s[i].AddressU=s[i].AddressV=s[i].AddressW=D3D12_TEXTURE_ADDRESS_MODE_CLAMP;}
        s[0].Filter=D3D12_FILTER_ANISOTROPIC;s[0].MaxAnisotropy=16;s[0].MipLODBias=textureMipBias;s[0].AddressU=s[0].AddressV=s[0].AddressW=D3D12_TEXTURE_ADDRESS_MODE_WRAP;
        s[1].Filter=D3D12_FILTER_MIN_MAG_MIP_LINEAR;
        s[2].Filter=D3D12_FILTER_COMPARISON_MIN_MAG_LINEAR_MIP_POINT;s[2].ComparisonFunc=D3D12_COMPARISON_FUNC_LESS_EQUAL;s[2].AddressU=s[2].AddressV=s[2].AddressW=D3D12_TEXTURE_ADDRESS_MODE_BORDER;s[2].BorderColor=D3D12_STATIC_BORDER_COLOR_OPAQUE_WHITE;
        auto create=[&](D3D12_ROOT_SIGNATURE_DESC& d,ComPtr<ID3D12RootSignature>& out){
            ComPtr<ID3DBlob> b,e;HRESULT hr=D3D12SerializeRootSignature(&d,D3D_ROOT_SIGNATURE_VERSION_1,&b,&e);
            if(FAILED(hr)&&e)std::fprintf(stderr,"%s\n",(char*)e->GetBufferPointer());check(hr,"root signature serialize");
            check(device->CreateRootSignature(0,b->GetBufferPointer(),b->GetBufferSize(),IID_PPV_ARGS(&out)),"root signature");
        };
        D3D12_ROOT_SIGNATURE_DESC d={};d.NumParameters=3;d.pParameters=p;d.NumStaticSamplers=3;d.pStaticSamplers=s;d.Flags=D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;create(d,graphicsRoot);
        range.RangeType=D3D12_DESCRIPTOR_RANGE_TYPE_UAV;range.NumDescriptors=1;p[0]={};p[0].ParameterType=D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;p[0].DescriptorTable={1,&range};p[0].ShaderVisibility=D3D12_SHADER_VISIBILITY_ALL;
        d={};d.NumParameters=1;d.pParameters=p;create(d,computeRoot);
    }
    Frame& current(){return frames[index];}
    void ensure(){
        if(open)return;auto& f=current();wait(f.fence);f.keep.clear();f.readPages.clear();f.tables.clear();f.cursor=0;
        f.pages.erase(std::remove_if(f.pages.begin(),f.pages.end(),[](auto& p){return p.use_count()>1;}),f.pages.end());
        for(auto& p:f.pages)p->used=0;
        check(f.allocator->Reset(),"allocator reset");
        check(f.midAllocator->Reset(),"mid allocator reset");
        check(f.finalAllocator->Reset(),"final allocator reset");
        check(list->Reset(f.allocator.Get(),nullptr),"list reset");
        ID3D12DescriptorHeap* h[]={f.shaderHeap.Get()};list->SetDescriptorHeaps(1,h);open=true;
    }
    void splitCommandList(int nextPhase,ID3D12Fence* sigFence=nullptr,UINT64 sigVal=0,ID3D12Fence* waitFence=nullptr,UINT64 waitVal=0){
        ensure();
        check(list->Close(),"mid list close");
        ID3D12CommandList* c[]={list.Get()};queue->ExecuteCommandLists(1,c);
        for(auto& s:bufferStates)*s=D3D12_RESOURCE_STATE_COMMON;bufferStates.clear();
        if(sigFence&&sigVal)check(queue->Signal(sigFence,sigVal),"mid signal");
        if(waitFence&&waitVal)check(queue->Wait(waitFence,waitVal),"mid wait");
        auto& f=current();
        ID3D12CommandAllocator* nextAlloc=(nextPhase==1)?f.midAllocator.Get():f.finalAllocator.Get();
        check(list->Reset(nextAlloc,nullptr),"mid list reset");
        ID3D12DescriptorHeap* h[]={f.shaderHeap.Get()};list->SetDescriptorHeaps(1,h);
    }
    void retain(ID3D12Resource* r){if(r)current().keep.emplace_back(r);}
    void retain(const Slice& s){if(s.page)current().readPages.push_back(s.page);}
    void submit(){
        if(!open)return;check(list->Close(),"list close");ID3D12CommandList* c[]={list.Get()};queue->ExecuteCommandLists(1,c);for(auto& s:bufferStates)*s=D3D12_RESOURCE_STATE_COMMON;bufferStates.clear();open=false;
    }
    void advance(bool sync){
        check(queue->Signal(fence.Get(),++serial),"queue signal");current().fence=serial;if(sync)wait(serial);index=(index+1)%UINT(frames.size());
    }
    void idle(){if(!queue||!fence)return;submit();advance(true);for(auto& f:frames){wait(f.fence);f.keep.clear();f.readPages.clear();f.tables.clear();}}
    void sync(){submit();advance(true);}
    Slice allocate(UINT64 n,UINT64 a=256){
        ensure();auto& f=current();for(auto& p:f.pages){UINT64 at=align(p->used,a);if(at+n<=p->size){p->used=at+n;return {p,at};}}
        auto p=std::make_shared<Page>();p->size=std::max<UINT64>(4ull*1024*1024,align(n,65536));p->resource=resource(D3D12_HEAP_TYPE_UPLOAD,bufferDesc(p->size),D3D12_RESOURCE_STATE_GENERIC_READ);
        D3D12_RANGE no={0,0};check(p->resource->Map(0,&no,reinterpret_cast<void**>(&p->cpu)),"upload map");p->used=n;f.pages.push_back(p);return {p,0};
    }
    UINT descriptors(UINT n){auto& f=current();if(f.cursor+n>DescriptorCount)throw std::runtime_error("GPU descriptor heap exhausted");UINT a=f.cursor;f.cursor+=n;return a;}
    D3D12_CPU_DESCRIPTOR_HANDLE cpu(UINT i){return {current().shaderHeap->GetCPUDescriptorHandleForHeapStart().ptr+SIZE_T(i)*descriptorStride};}
    D3D12_GPU_DESCRIPTOR_HANDLE gpu(UINT i){return {current().shaderHeap->GetGPUDescriptorHandleForHeapStart().ptr+UINT64(i)*descriptorStride};}
};
struct Resource:Ref{
    std::shared_ptr<Core> core;ComPtr<ID3D12Resource> native;
    D3D12_RESOURCE_STATES state=D3D12_RESOURCE_STATE_COMMON;
    std::shared_ptr<D3D12_RESOURCE_STATES> bufferState;
    D3D11_TEXTURE2D_DESC tex={};D3D11_BUFFER_DESC buf={};bool staging=false,backbuffer=false;
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint={};UINT64 stagingBytes=0,readFence=0;Slice dynamic;
    explicit Resource(std::shared_ptr<Core> c):core(std::move(c)){}
    void GetDesc(D3D11_TEXTURE2D_DESC* d){*d=tex;}
    ID3D12Resource* gpuResource()const{return dynamic.page?dynamic.page->resource.Get():native.Get();}
    D3D12_GPU_VIRTUAL_ADDRESS address()const{return gpuResource()->GetGPUVirtualAddress()+dynamic.offset;}
    void barrier(D3D12_RESOURCE_STATES to){
        core->ensure();if(dynamic.page||staging)return;
        auto& current=bufferState?*bufferState:state;
        core->retain(native.Get());if(current==to)return;
        if(bufferState)core->bufferStates.push_back(bufferState);
        D3D12_RESOURCE_BARRIER b={};b.Type=D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;b.Transition={native.Get(),D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,current,to};
        core->list->ResourceBarrier(1,&b);current=to;
    }
};
using Texture=Resource;using Buffer=Resource;
struct View:Ref{
    inline static std::atomic<UINT64> nextId{1};const UINT64 id=nextId++;
    ComPtr<Resource> resource;CpuHeap* heap=nullptr;UINT slot=0;DXGI_FORMAT format=DXGI_FORMAT_UNKNOWN;bool readOnly=false;
    ~View(){if(heap)heap->release(slot);}
    D3D12_CPU_DESCRIPTOR_HANDLE handle()const{return heap->at(slot);}
};
struct Shader:Ref{std::string name;std::vector<unsigned char> code;D3D12_SHADER_BYTECODE bytecode()const{return {code.data(),code.size()};}};
struct Layout:Ref{std::vector<D3D12_INPUT_ELEMENT_DESC> elements;};
template<class D>struct State:Ref{D desc={};};
using Raster=State<D3D11_RASTERIZER_DESC>;using Depth=State<D3D11_DEPTH_STENCIL_DESC>;using Blend=State<D3D11_BLEND_DESC>;using Sampler=State<D3D11_SAMPLER_DESC>;
struct Device:Ref{
    std::shared_ptr<Core> core;
    explicit Device(std::shared_ptr<Core> c):core(std::move(c)){}
    HRESULT CreateBuffer(const D3D11_BUFFER_DESC* d,const D3D11_SUBRESOURCE_DATA* data,Buffer** out){
        try{
            std::lock_guard<std::recursive_mutex> lock(core->mutex);auto r=adopt(new Buffer(core));r->buf=*d;
            if(d->Usage==D3D11_USAGE_DYNAMIC){
                r->dynamic=core->allocate(align(std::max<UINT>(d->ByteWidth,256),256));if(data)std::memcpy(r->dynamic.page->cpu+r->dynamic.offset,data->pSysMem,d->ByteWidth);
            }else{
                auto desc=bufferDesc(d->ByteWidth);if(d->BindFlags&D3D11_BIND_UNORDERED_ACCESS)desc.Flags=D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
                r->state=data?D3D12_RESOURCE_STATE_COPY_DEST:D3D12_RESOURCE_STATE_COMMON;r->native=core->resource(D3D12_HEAP_TYPE_DEFAULT,desc,r->state);r->bufferState=std::make_shared<D3D12_RESOURCE_STATES>(r->state);
                if(data){auto s=core->allocate(d->ByteWidth);core->bufferStates.push_back(r->bufferState);std::memcpy(s.page->cpu+s.offset,data->pSysMem,d->ByteWidth);core->retain(r->native.Get());core->list->CopyBufferRegion(r->native.Get(),0,s.page->resource.Get(),s.offset,d->ByteWidth);}
            }
            *out=r.Detach();return S_OK;
        }catch(...){return E_FAIL;}
    }
    HRESULT CreateTexture2D(const D3D11_TEXTURE2D_DESC* d,const D3D11_SUBRESOURCE_DATA* data,Texture** out){
        try{
            std::lock_guard<std::recursive_mutex> lock(core->mutex);auto r=adopt(new Texture(core));r->tex=*d;
            D3D12_RESOURCE_DESC nd={};nd.Dimension=D3D12_RESOURCE_DIMENSION_TEXTURE2D;nd.Width=d->Width;nd.Height=d->Height;nd.DepthOrArraySize=UINT16(d->ArraySize);nd.MipLevels=UINT16(d->MipLevels);nd.Format=d->Format;nd.SampleDesc=d->SampleDesc;
            if(d->BindFlags&D3D11_BIND_RENDER_TARGET)nd.Flags|=D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
            if(d->BindFlags&D3D11_BIND_DEPTH_STENCIL)nd.Flags|=D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
            if(d->BindFlags&D3D11_BIND_UNORDERED_ACCESS)nd.Flags|=D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
            if(d->Usage==D3D11_USAGE_STAGING){
                r->staging=true;core->device->GetCopyableFootprints(&nd,0,1,0,&r->footprint,nullptr,nullptr,&r->stagingBytes);r->native=core->resource(D3D12_HEAP_TYPE_READBACK,bufferDesc(r->stagingBytes),D3D12_RESOURCE_STATE_COPY_DEST);
            }else{
                r->state=data?D3D12_RESOURCE_STATE_COPY_DEST:D3D12_RESOURCE_STATE_COMMON;r->native=core->resource(D3D12_HEAP_TYPE_DEFAULT,nd,r->state);
                if(data){
                    UINT n=d->MipLevels*d->ArraySize;std::vector<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> fp(n);std::vector<UINT> rows(n);std::vector<UINT64> bytes(n);UINT64 total=0;
                    core->device->GetCopyableFootprints(&nd,0,n,0,fp.data(),rows.data(),bytes.data(),&total);auto s=core->allocate(total,D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
                    for(UINT m=0;m<n;++m){
                        for(UINT y=0;y<rows[m];++y)std::memcpy(s.page->cpu+s.offset+fp[m].Offset+size_t(y)*fp[m].Footprint.RowPitch,static_cast<const unsigned char*>(data[m].pSysMem)+size_t(y)*data[m].SysMemPitch,size_t(bytes[m]));
                        D3D12_TEXTURE_COPY_LOCATION a={};a.pResource=s.page->resource.Get();a.Type=D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;a.PlacedFootprint=fp[m];a.PlacedFootprint.Offset+=s.offset;
                        D3D12_TEXTURE_COPY_LOCATION b={};b.pResource=r->native.Get();b.Type=D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;b.SubresourceIndex=m;
                        core->list->CopyTextureRegion(&b,0,0,0,&a,nullptr);
                    }core->retain(r->native.Get());
                }
            }*out=r.Detach();return S_OK;
        }catch(...){return E_FAIL;}
    }
    HRESULT CreateShaderResourceView(Resource* r,const D3D11_SHADER_RESOURCE_VIEW_DESC* d,View** out){
        if(!r)return E_INVALIDARG;auto v=adopt(new View);v->resource=r;v->heap=&core->srv;v->slot=v->heap->take();v->format=d?d->Format:r->tex.Format;
        D3D12_SHADER_RESOURCE_VIEW_DESC s={};s.Format=v->format;s.ViewDimension=D3D12_SRV_DIMENSION_TEXTURE2D;s.Shader4ComponentMapping=D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;s.Texture2D.MipLevels=d?d->Texture2D.MipLevels:r->tex.MipLevels;s.Texture2D.MostDetailedMip=d?d->Texture2D.MostDetailedMip:0;core->device->CreateShaderResourceView(r->native.Get(),&s,v->handle());*out=v.Detach();return S_OK;
    }
    HRESULT CreateRenderTargetView(Resource* r,const D3D11_RENDER_TARGET_VIEW_DESC* d,View** out){
        if(!r)return E_INVALIDARG;auto v=adopt(new View);v->resource=r;v->heap=&core->rtv;v->slot=v->heap->take();v->format=d?d->Format:r->tex.Format;
        D3D12_RENDER_TARGET_VIEW_DESC s={};s.Format=v->format;s.ViewDimension=D3D12_RTV_DIMENSION_TEXTURE2D;core->device->CreateRenderTargetView(r->native.Get(),&s,v->handle());*out=v.Detach();return S_OK;
    }
    HRESULT CreateDepthStencilView(Resource* r,const D3D11_DEPTH_STENCIL_VIEW_DESC* d,View** out){
        if(!r||!d)return E_INVALIDARG;auto v=adopt(new View);v->resource=r;v->heap=&core->dsv;v->slot=v->heap->take();v->format=d->Format;v->readOnly=(d->Flags&D3D11_DSV_READ_ONLY_DEPTH)!=0;
        D3D12_DEPTH_STENCIL_VIEW_DESC s={};s.Format=v->format;s.ViewDimension=D3D12_DSV_DIMENSION_TEXTURE2D;s.Flags=v->readOnly?D3D12_DSV_FLAG_READ_ONLY_DEPTH:D3D12_DSV_FLAG_NONE;core->device->CreateDepthStencilView(r->native.Get(),&s,v->handle());*out=v.Detach();return S_OK;
    }
    HRESULT CreateUnorderedAccessView(Resource* r,const D3D11_UNORDERED_ACCESS_VIEW_DESC* d,View** out){
        if(!r||!d)return E_INVALIDARG;auto v=adopt(new View);v->resource=r;v->heap=&core->srv;v->slot=v->heap->take();v->format=d->Format;D3D12_UNORDERED_ACCESS_VIEW_DESC s={};s.Format=d->Format;s.ViewDimension=D3D12_UAV_DIMENSION_BUFFER;s.Buffer.NumElements=d->Buffer.NumElements;s.Buffer.StructureByteStride=r->buf.StructureByteStride;s.Buffer.FirstElement=d->Buffer.FirstElement;core->device->CreateUnorderedAccessView(r->native.Get(),nullptr,&s,v->handle());*out=v.Detach();return S_OK;
    }
    HRESULT shader(const void* data,SIZE_T n,Shader** out){if(!data||!n)return E_INVALIDARG;auto s=adopt(new Shader);auto p=static_cast<const unsigned char*>(data);s->code.assign(p,p+n);*out=s.Detach();return S_OK;}
    HRESULT CreateVertexShader(const void* p,SIZE_T n,void*,Shader** o){return shader(p,n,o);}
    HRESULT CreatePixelShader(const void* p,SIZE_T n,void*,Shader** o){return shader(p,n,o);}
    HRESULT CreateComputeShader(const void* p,SIZE_T n,void*,Shader** o){return shader(p,n,o);}
    HRESULT CreateInputLayout(const D3D11_INPUT_ELEMENT_DESC* d,UINT n,const void*,SIZE_T,Layout** out){
        auto l=adopt(new Layout);for(UINT i=0;i<n;++i)l->elements.push_back({d[i].SemanticName,d[i].SemanticIndex,d[i].Format,d[i].InputSlot,d[i].AlignedByteOffset,D3D12_INPUT_CLASSIFICATION(d[i].InputSlotClass),d[i].InstanceDataStepRate});*out=l.Detach();return S_OK;
    }
    template<class T,class D>HRESULT make(const D* d,T** out){auto v=adopt(new T);v->desc=*d;*out=v.Detach();return S_OK;}
    HRESULT CreateSamplerState(const D3D11_SAMPLER_DESC* d,Sampler** o){return make(d,o);}
    HRESULT CreateRasterizerState(const D3D11_RASTERIZER_DESC* d,Raster** o){return make(d,o);}
    HRESULT CreateDepthStencilState(const D3D11_DEPTH_STENCIL_DESC* d,Depth** o){return make(d,o);}
    HRESULT CreateBlendState(const D3D11_BLEND_DESC* d,Blend** o){return make(d,o);}
};
struct Context:Ref{
    std::shared_ptr<Core> core;
    ComPtr<Shader> vs,ps,cs;ComPtr<Layout> layout;ComPtr<Raster> raster;ComPtr<Depth> depth;ComPtr<Blend> blend;
    std::array<ComPtr<View>,16> srvs;std::array<ComPtr<View>,8> rtvs;ComPtr<View> dsv,uav;
    std::array<ComPtr<Buffer>,2> vb;std::array<UINT,2> stride{},offset{};ComPtr<Buffer> ib,vcb,pcb;
    UINT ibOffset=0,rtCount=0,mask=~0u;DXGI_FORMAT ibFormat=DXGI_FORMAT_R32_UINT;
    D3D12_VIEWPORT viewport={};D3D_PRIMITIVE_TOPOLOGY topology=D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
    using Key=std::tuple<const Shader*,const Shader*,const Layout*,const Raster*,const Depth*,const Blend*,UINT,std::array<DXGI_FORMAT,8>,DXGI_FORMAT,UINT>;
    std::map<Key,ComPtr<ID3D12PipelineState>> graphics;std::map<const Shader*,ComPtr<ID3D12PipelineState>> compute;
    explicit Context(std::shared_ptr<Core> c):core(std::move(c)){}
    void clearBindings(){for(auto& v:rtvs)v.Reset();for(auto& v:srvs)v.Reset();dsv.Reset();uav.Reset();rtCount=0;}
    void OMSetRenderTargets(UINT n,View* const* r,View* d){rtCount=n;for(UINT i=0;i<8;++i)rtvs[i]=i<n?r[i]:nullptr;dsv=d;}
    void PSSetShaderResources(UINT first,UINT n,View* const* v){for(UINT i=0;i<n&&first+i<16;++i)srvs[first+i]=v[i];}
    void RSSetViewports(UINT n,const D3D11_VIEWPORT* v){if(n)viewport={v->TopLeftX,v->TopLeftY,v->Width,v->Height,v->MinDepth,v->MaxDepth};}
    void OMSetBlendState(Blend* b,const float*,UINT m){blend=b;mask=m;}
    void OMSetDepthStencilState(Depth* d,UINT){depth=d;}
    void IASetInputLayout(Layout* l){layout=l;}
    void IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY t){topology=D3D_PRIMITIVE_TOPOLOGY(t);}
    void RSSetState(Raster* r){raster=r;}
    void PSSetConstantBuffers(UINT,UINT n,Buffer* const* b){if(n)pcb=b[0];}
    void VSSetConstantBuffers(UINT,UINT n,Buffer* const* b){if(n)vcb=b[0];}
    void PSSetSamplers(UINT,UINT,Sampler* const*){} // the three scene samplers are fixed in the native root signature
    void VSSetShader(Shader* s,void*,UINT){vs=s;}void PSSetShader(Shader* s,void*,UINT){ps=s;}void CSSetShader(Shader* s,void*,UINT){cs=s;}
    void CSSetUnorderedAccessViews(UINT,UINT n,View* const* v,const UINT*){if(n)uav=v[0];}
    void IASetVertexBuffers(UINT first,UINT n,Buffer* const* b,const UINT* s,const UINT* o){for(UINT i=0;i<n&&i+first<2;++i){vb[first+i]=b[i];stride[first+i]=s[i];offset[first+i]=o[i];}}
    void IASetIndexBuffer(Buffer* b,DXGI_FORMAT f,UINT o){ib=b;ibFormat=f;ibOffset=o;}
    HRESULT Map(Resource* r,UINT,D3D11_MAP kind,UINT flags,D3D11_MAPPED_SUBRESOURCE* m){
        if(!r)return E_INVALIDARG;try{
            if(kind==D3D11_MAP_WRITE_DISCARD&&r->buf.Usage==D3D11_USAGE_DYNAMIC){r->dynamic=core->allocate(align(std::max<UINT>(r->buf.ByteWidth,256),256));m->pData=r->dynamic.page->cpu+r->dynamic.offset;m->RowPitch=r->buf.ByteWidth;m->DepthPitch=m->RowPitch;return S_OK;}
            if(kind==D3D11_MAP_READ&&r->staging){
                if(flags&D3D11_MAP_FLAG_DO_NOT_WAIT){if(core->fence->GetCompletedValue()<r->readFence)return DXGI_ERROR_WAS_STILL_DRAWING;}else if(core->fence->GetCompletedValue()<r->readFence)core->sync();
                D3D12_RANGE range={0,size_t(r->stagingBytes)};void* p=nullptr;HRESULT hr=r->native->Map(0,&range,&p);if(FAILED(hr))return hr;
                m->pData=static_cast<unsigned char*>(p)+r->footprint.Offset;m->RowPitch=r->footprint.Footprint.RowPitch;m->DepthPitch=m->RowPitch*r->tex.Height;return S_OK;
            }return E_INVALIDARG;
        }catch(...){return E_FAIL;}
    }
    void Unmap(Resource* r,UINT){if(r&&r->staging){D3D12_RANGE no={0,0};r->native->Unmap(0,&no);}}
    void CopyResource(Resource* dst,Resource* src){
        if(!dst||!src||dst==src)throw std::runtime_error("invalid copy");
        src->barrier(D3D12_RESOURCE_STATE_COPY_SOURCE);dst->barrier(D3D12_RESOURCE_STATE_COPY_DEST);
        if(dst->staging){
            core->retain(dst->native.Get());D3D12_TEXTURE_COPY_LOCATION a={};a.pResource=src->native.Get();a.Type=D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            D3D12_TEXTURE_COPY_LOCATION b={};b.pResource=dst->native.Get();b.Type=D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;b.PlacedFootprint=dst->footprint;
            core->list->CopyTextureRegion(&b,0,0,0,&a,nullptr);dst->readFence=core->serial+1;
        }else core->list->CopyResource(dst->native.Get(),src->native.Get());
    }
    void ClearRenderTargetView(View* v,const float c[4]){v->resource->barrier(D3D12_RESOURCE_STATE_RENDER_TARGET);core->list->ClearRenderTargetView(v->handle(),c,0,nullptr);}
    void ClearDepthStencilView(View* v,UINT flags,float d,UINT8 s){v->resource->barrier(D3D12_RESOURCE_STATE_DEPTH_WRITE);core->list->ClearDepthStencilView(v->handle(),D3D12_CLEAR_FLAGS(flags),d,s,0,nullptr);}
    ID3D12PipelineState* pipeline(){
        std::array<DXGI_FORMAT,8> formats={};for(UINT i=0;i<rtCount;++i)formats[i]=rtvs[i]->format;
        const DXGI_FORMAT df=dsv?dsv->format:DXGI_FORMAT_UNKNOWN;
        Key k={vs.Get(),ps.Get(),layout.Get(),raster.Get(),depth.Get(),blend.Get(),rtCount,formats,df,mask};
        auto it=graphics.find(k);if(it!=graphics.end())return it->second.Get();
        if(!vs)throw std::runtime_error("missing vertex shader");
        D3D12_GRAPHICS_PIPELINE_STATE_DESC p={};p.pRootSignature=core->graphicsRoot.Get();p.VS=vs->bytecode();if(ps)p.PS=ps->bytecode();
        if(layout)p.InputLayout={layout->elements.data(),UINT(layout->elements.size())};
        p.SampleMask=mask;p.SampleDesc.Count=1;p.PrimitiveTopologyType=D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        p.NumRenderTargets=rtCount;for(UINT i=0;i<rtCount;++i)p.RTVFormats[i]=formats[i];p.DSVFormat=df;
        auto& r=p.RasterizerState;r.FillMode=D3D12_FILL_MODE_SOLID;r.CullMode=D3D12_CULL_MODE_BACK;r.DepthClipEnable=TRUE;
        if(raster){auto& d=raster->desc;r.FillMode=D3D12_FILL_MODE(d.FillMode);r.CullMode=D3D12_CULL_MODE(d.CullMode);r.FrontCounterClockwise=d.FrontCounterClockwise;r.DepthBias=d.DepthBias;r.DepthBiasClamp=d.DepthBiasClamp;r.SlopeScaledDepthBias=d.SlopeScaledDepthBias;r.DepthClipEnable=d.DepthClipEnable;r.MultisampleEnable=d.MultisampleEnable;r.AntialiasedLineEnable=d.AntialiasedLineEnable;}
        auto& dep=p.DepthStencilState;dep.DepthEnable=dsv&&(!depth||depth->desc.DepthEnable);dep.DepthWriteMask=depth?D3D12_DEPTH_WRITE_MASK(depth->desc.DepthWriteMask):D3D12_DEPTH_WRITE_MASK_ALL;dep.DepthFunc=depth?D3D12_COMPARISON_FUNC(depth->desc.DepthFunc):D3D12_COMPARISON_FUNC_LESS;
        if(!dep.DepthEnable){dep.DepthWriteMask=D3D12_DEPTH_WRITE_MASK_ZERO;dep.DepthFunc=D3D12_COMPARISON_FUNC_ALWAYS;}
        dep.StencilReadMask=dep.StencilWriteMask=0xff;dep.FrontFace=dep.BackFace={D3D12_STENCIL_OP_KEEP,D3D12_STENCIL_OP_KEEP,D3D12_STENCIL_OP_KEEP,D3D12_COMPARISON_FUNC_ALWAYS};
        for(UINT i=0;i<8;++i){
            auto& b=p.BlendState.RenderTarget[i];b.SrcBlend=D3D12_BLEND_ONE;b.DestBlend=D3D12_BLEND_ZERO;b.BlendOp=D3D12_BLEND_OP_ADD;b.SrcBlendAlpha=D3D12_BLEND_ONE;b.DestBlendAlpha=D3D12_BLEND_ZERO;b.BlendOpAlpha=D3D12_BLEND_OP_ADD;b.LogicOp=D3D12_LOGIC_OP_NOOP;b.RenderTargetWriteMask=D3D12_COLOR_WRITE_ENABLE_ALL;
            if(blend){auto& d=blend->desc.RenderTarget[blend->desc.IndependentBlendEnable?i:0];b.BlendEnable=d.BlendEnable;b.RenderTargetWriteMask=d.RenderTargetWriteMask;if(!d.BlendEnable)continue;b.SrcBlend=D3D12_BLEND(d.SrcBlend);b.DestBlend=D3D12_BLEND(d.DestBlend);b.BlendOp=D3D12_BLEND_OP(d.BlendOp);b.SrcBlendAlpha=D3D12_BLEND(d.SrcBlendAlpha);b.DestBlendAlpha=D3D12_BLEND(d.DestBlendAlpha);b.BlendOpAlpha=D3D12_BLEND_OP(d.BlendOpAlpha);b.RenderTargetWriteMask=d.RenderTargetWriteMask;}
        }
        // Each MRT has its own format (HDR RGBA, RG motion, scalar depth).
        // Explicit per-target descriptors avoid inheriting color blending
        // or channel state from the first render target.
        p.BlendState.IndependentBlendEnable=rtCount>1||(blend&&blend->desc.IndependentBlendEnable);
        p.BlendState.AlphaToCoverageEnable=blend&&blend->desc.AlphaToCoverageEnable;
        ComPtr<ID3D12InfoQueue> info;
        core->device.As(&info);
        const UINT64 first=info?info->GetNumStoredMessagesAllowedByRetrievalFilter():0;
        ComPtr<ID3D12PipelineState> obj;
        HRESULT hr=core->device->CreateGraphicsPipelineState(&p,IID_PPV_ARGS(&obj));
        if(FAILED(hr)){
            std::fprintf(stderr,"[D3D12] PSO failure VS=%s PS=%s RT count=%u DSV=%u independentBlend=%d\n",
                vs->name.c_str(),ps?ps->name.c_str():"(none)",rtCount,unsigned(df),p.BlendState.IndependentBlendEnable);
            for(UINT i=0;i<rtCount;++i)std::fprintf(stderr,"  RT%u format=%u blend=%d mask=%u\n",i,unsigned(formats[i]),p.BlendState.RenderTarget[i].BlendEnable,unsigned(p.BlendState.RenderTarget[i].RenderTargetWriteMask));
            if(info)for(UINT64 i=first;i<info->GetNumStoredMessagesAllowedByRetrievalFilter();++i){
                SIZE_T bytes=0;if(FAILED(info->GetMessage(i,nullptr,&bytes))||!bytes)continue;
                std::vector<unsigned char> data(bytes);auto* msg=reinterpret_cast<D3D12_MESSAGE*>(data.data());
                if(SUCCEEDED(info->GetMessage(i,msg,&bytes)))std::fprintf(stderr,"[D3D12 debug] %s\n",msg->pDescription);
            }
            else std::fprintf(stderr,"[D3D12] Debug messages unavailable; use --debug-d3d12 with Windows Graphics Tools installed.\n");
        }
        check(hr,"graphics PSO");auto result=obj.Get();graphics.emplace(k,std::move(obj));return result;
    }
    void prepare(bool indexed){
        core->ensure();auto* cl=core->list.Get();std::array<UINT64,16> handles={},keys={};
        for(UINT i=0;i<rtCount;++i)rtvs[i]->resource->barrier(D3D12_RESOURCE_STATE_RENDER_TARGET);
        if(dsv)dsv->resource->barrier(dsv->readOnly?D3D12_RESOURCE_STATES(D3D12_RESOURCE_STATE_DEPTH_READ|D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE):D3D12_RESOURCE_STATE_DEPTH_WRITE);
        for(UINT i=0;i<16;++i){
            auto* v=srvs[i].Get();if(v){
                for(UINT j=0;v&&j<rtCount;++j)if(rtvs[j]->resource.Get()==v->resource.Get())v=nullptr;
                if(v&&dsv&&dsv->resource.Get()==v->resource.Get()&&!dsv->readOnly)v=nullptr;
            }
            if(v&&(!dsv||v->resource.Get()!=dsv->resource.Get()))v->resource->barrier(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
            handles[i]=v?v->handle().ptr:core->srv.at(core->nullSRV).ptr;keys[i]=v?v->id:0;
        }
        auto& f=core->current();auto it=f.tables.find(keys);UINT start;
        if(it==f.tables.end()){start=core->descriptors(16);for(UINT i=0;i<16;++i)core->device->CopyDescriptorsSimple(1,core->cpu(start+i),{SIZE_T(handles[i])},D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);f.tables.emplace(keys,start);}else start=it->second;
        cl->SetGraphicsRootSignature(core->graphicsRoot.Get());cl->SetPipelineState(pipeline());cl->SetGraphicsRootDescriptorTable(2,core->gpu(start));
        if(vcb){core->retain(vcb->dynamic);core->retain(vcb->gpuResource());cl->SetGraphicsRootConstantBufferView(0,vcb->address());}
        if(pcb){core->retain(pcb->dynamic);core->retain(pcb->gpuResource());cl->SetGraphicsRootConstantBufferView(1,pcb->address());}
        D3D12_CPU_DESCRIPTOR_HANDLE outs[8]={};for(UINT i=0;i<rtCount;++i)outs[i]=rtvs[i]->handle();auto dh=dsv?dsv->handle():D3D12_CPU_DESCRIPTOR_HANDLE{};
        cl->OMSetRenderTargets(rtCount,outs,FALSE,dsv?&dh:nullptr);
        cl->RSSetViewports(1,&viewport);D3D12_RECT rect={LONG(viewport.TopLeftX),LONG(viewport.TopLeftY),LONG(viewport.TopLeftX+viewport.Width),LONG(viewport.TopLeftY+viewport.Height)};cl->RSSetScissorRects(1,&rect);
        cl->IASetPrimitiveTopology(topology);
        if(layout){
            D3D12_VERTEX_BUFFER_VIEW views[2]={};for(UINT i=0;i<2;++i)if(vb[i]){vb[i]->barrier(D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER);core->retain(vb[i]->dynamic);core->retain(vb[i]->gpuResource());views[i]={vb[i]->address()+offset[i],vb[i]->buf.ByteWidth-offset[i],stride[i]};}
            cl->IASetVertexBuffers(0,2,views);
        }
        if(indexed){if(!ib)throw std::runtime_error("missing index buffer");ib->barrier(D3D12_RESOURCE_STATE_INDEX_BUFFER);core->retain(ib->dynamic);D3D12_INDEX_BUFFER_VIEW view={ib->address()+ibOffset,ib->buf.ByteWidth-ibOffset,ibFormat};cl->IASetIndexBuffer(&view);}
    }
    void Draw(UINT n,UINT first){prepare(false);core->list->DrawInstanced(n,1,first,0);}
    // Valid only for consecutive indexed draws with identical bindings.
    ID3D12GraphicsCommandList* BeginIndexedBatch(){prepare(true);return core->list.Get();}
    void DrawIndexed(UINT n,UINT first,INT base){DrawIndexedInstanced(n,1,first,base,0);}
    void DrawIndexedInstanced(UINT n,UINT count,UINT first,INT base,UINT start){prepare(true);core->list->DrawIndexedInstanced(n,count,first,base,start);}
    void Dispatch(UINT x,UINT y,UINT z){
        if(!cs||!uav)throw std::runtime_error("missing compute shader or UAV");core->ensure();uav->resource->barrier(D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        auto it=compute.find(cs.Get());if(it==compute.end()){D3D12_COMPUTE_PIPELINE_STATE_DESC d={};d.pRootSignature=core->computeRoot.Get();d.CS=cs->bytecode();ComPtr<ID3D12PipelineState> p;check(core->device->CreateComputePipelineState(&d,IID_PPV_ARGS(&p)),"compute PSO");it=compute.emplace(cs.Get(),std::move(p)).first;}
        UINT slot=core->descriptors(1);core->device->CopyDescriptorsSimple(1,core->cpu(slot),uav->handle(),D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        auto* cl=core->list.Get();cl->SetComputeRootSignature(core->computeRoot.Get());cl->SetPipelineState(it->second.Get());cl->SetComputeRootDescriptorTable(0,core->gpu(slot));cl->Dispatch(x,y,z);
        D3D12_RESOURCE_BARRIER b={};b.Type=D3D12_RESOURCE_BARRIER_TYPE_UAV;b.UAV.pResource=uav->resource->native.Get();cl->ResourceBarrier(1,&b);
    }
};
struct Swapchain:Ref{
    // Keep the factory proxy alive until after the swapchain is released.
#ifdef BENCH_STREAMLINE
    ComPtr<IDXGIFactory2> streamFactory;
#endif
    ComPtr<Context> context;ComPtr<IDXGISwapChain3> native;std::array<ComPtr<Texture>,2> buffers;DXGI_SWAP_CHAIN_DESC1 desc={};
    NativeReShade nativeReShade;
    ~Swapchain(){try{if(context){context->clearBindings();context->core->idle();}}catch(...){}nativeReShade.reset();}
    HRESULT init(IDXGIFactory2* f,Context* c,HWND wnd,const DXGI_SWAP_CHAIN_DESC1& d){
        context=c;desc=d;ComPtr<IDXGISwapChain1> sc;
#ifdef BENCH_STREAMLINE
        if(activeStreamline&&activeStreamline->active()){
            std::fprintf(stderr,"[Streamline] Upgrading DXGI factory.\n");
            streamFactory=activeStreamline->proxy(f);f=streamFactory.Get();
            std::fprintf(stderr,"[Streamline] Creating swapchain through factory proxy.\n");
        }
#endif
        HRESULT hr=f->CreateSwapChainForHwnd(c->core->queue.Get(),wnd,&d,nullptr,nullptr,&sc);
        if(FAILED(hr)){std::fprintf(stderr,"[D3D12] CreateSwapChainForHwnd: 0x%08lX\n",(unsigned long)hr);return hr;}
        std::fprintf(stderr,"[D3D12] Swapchain created. Querying IDXGISwapChain3.\n");
        hr=sc.As(&native);if(FAILED(hr))return hr;
        std::fprintf(stderr,"[D3D12] Acquiring swapchain back buffers.\n");
        return rebuild();
    }
    HRESULT rebuild(){
        native->GetDesc1(&desc);if(desc.BufferCount!=2)return E_FAIL;
        for(UINT i=0;i<2;++i){auto t=adopt(new Texture(context->core));HRESULT hr=native->GetBuffer(i,IID_PPV_ARGS(&t->native));if(FAILED(hr))return hr;t->tex.Width=desc.Width;t->tex.Height=desc.Height;t->tex.Format=desc.Format;t->tex.MipLevels=t->tex.ArraySize=1;t->tex.SampleDesc=desc.SampleDesc;t->tex.Usage=D3D11_USAGE_DEFAULT;t->tex.BindFlags=D3D11_BIND_RENDER_TARGET;t->state=D3D12_RESOURCE_STATE_PRESENT;t->backbuffer=true;buffers[i]=std::move(t);}return S_OK;
    }
    HRESULT GetBuffer(UINT,Texture** out){auto* t=buffers[native->GetCurrentBackBufferIndex()].Get();if(!t)return E_FAIL;t->AddRef();*out=t;return S_OK;}
    HRESULT Present(UINT interval,UINT flags){
        auto& c=*context->core;
        buffers[native->GetCurrentBackBufferIndex()]->barrier(D3D12_RESOURCE_STATE_PRESENT);
        c.submit();
        nativeReShade.render();
        HRESULT hr=native->Present(interval,flags);c.advance(false);check(hr,"Present");return hr;
    }
    HRESULT ResizeBuffers(UINT n,UINT w,UINT h,DXGI_FORMAT fmt,UINT flags){
        context->clearBindings();context->core->idle();nativeReShade.reset();for(auto& b:buffers)b.Reset();HRESULT hr=native->ResizeBuffers(n,w,h,fmt,flags);HRESULT rr=rebuild();return FAILED(hr)?hr:rr;
    }
};
inline HRESULT Create(bool warp,Device** d,Context** c){
    try{auto core=std::make_shared<Core>();core->init(warp);*d=new Device(core);*c=new Context(core);return S_OK;}catch(...){return E_FAIL;}
}
inline bool saveNative(Device* dev,Context* ctx,Texture* tex,int mode,const std::string& path){
    D3D11_TEXTURE2D_DESC d={};tex->GetDesc(&d);const UINT bpp=mode==1?8:4;
    if((mode==1&&d.Format!=DXGI_FORMAT_R16G16B16A16_FLOAT)||(mode==2&&d.Format!=DXGI_FORMAT_R10G10B10A2_UNORM)||(mode!=1&&mode!=2))return false;
    d.Usage=D3D11_USAGE_STAGING;d.BindFlags=0;d.CPUAccessFlags=D3D11_CPU_ACCESS_READ;d.MiscFlags=0;
    ComPtr<Texture> staging;if(FAILED(dev->CreateTexture2D(&d,nullptr,&staging)))return false;ctx->CopyResource(staging.Get(),tex);
    D3D11_MAPPED_SUBRESOURCE m={};if(FAILED(ctx->Map(staging.Get(),0,D3D11_MAP_READ,0,&m)))return false;
    const auto tmp=path+".tmp";FILE* f=nullptr;bool ok=fopen_s(&f,tmp.c_str(),"wb")==0&&f;
    if(ok){const char magic[8]={'H','D','R','R','A','W','1',0};uint32_t fields[]={d.Width,d.Height,uint32_t(mode),bpp};ok=fwrite(magic,1,8,f)==8&&fwrite(fields,4,4,f)==4;
        for(UINT y=0;ok&&y<d.Height;++y)ok=fwrite(static_cast<unsigned char*>(m.pData)+size_t(y)*m.RowPitch,1,size_t(d.Width)*bpp,f)==size_t(d.Width)*bpp;
        ok=fclose(f)==0&&ok;}ctx->Unmap(staging.Get(),0);if(ok)ok=MoveFileExA(tmp.c_str(),path.c_str(),MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH)!=0;if(!ok)DeleteFileA(tmp.c_str());return ok;
}

inline int SelfTest(){
    ComPtr<Device> d;ComPtr<Context> c;check(Create(true,&d,&c),"WARP backend");
    for(DXGI_FORMAT fmt:{DXGI_FORMAT_R16G16B16A16_FLOAT,DXGI_FORMAT_R10G10B10A2_UNORM}){
        D3D11_TEXTURE2D_DESC td={};td.Width=17;td.Height=9;td.MipLevels=td.ArraySize=1;td.Format=fmt;td.SampleDesc.Count=1;td.BindFlags=D3D11_BIND_RENDER_TARGET;
        ComPtr<Texture> color,stage;ComPtr<View> rtv;
        check(d->CreateTexture2D(&td,nullptr,&color),"test target");check(d->CreateRenderTargetView(color.Get(),nullptr,&rtv),"test RTV");
        td.BindFlags=0;td.Usage=D3D11_USAGE_STAGING;td.CPUAccessFlags=D3D11_CPU_ACCESS_READ;check(d->CreateTexture2D(&td,nullptr,&stage),"test readback");
        const char* source="float4 vs(uint id:SV_VertexID):SV_Position {float2 p=float2((id<<1)&2,id&2);return float4(p*float2(2,-2)+float2(-1,1),0,1);} float4 ps():SV_Target{return float4(1,0,1,1);}";
        ComPtr<ID3DBlob> vb,pb,err;check(D3DCompile(source,strlen(source),"backend-test",nullptr,nullptr,"vs","vs_5_0",0,0,&vb,&err),"test VS");
        check(D3DCompile(source,strlen(source),"backend-test",nullptr,nullptr,"ps","ps_5_0",0,0,&pb,&err),"test PS");
        ComPtr<Shader> vs,ps;check(d->CreateVertexShader(vb->GetBufferPointer(),vb->GetBufferSize(),nullptr,&vs),"test VS object");check(d->CreatePixelShader(pb->GetBufferPointer(),pb->GetBufferSize(),nullptr,&ps),"test PS object");
        D3D11_BUFFER_DESC cb={};cb.ByteWidth=256;cb.BindFlags=D3D11_BIND_CONSTANT_BUFFER;cb.Usage=D3D11_USAGE_DYNAMIC;cb.CPUAccessFlags=D3D11_CPU_ACCESS_WRITE;
        ComPtr<Buffer> constants;check(d->CreateBuffer(&cb,nullptr,&constants),"test CB");Buffer* bs[]={constants.Get()};c->VSSetConstantBuffers(0,1,bs);c->PSSetConstantBuffers(0,1,bs);
        D3D11_MAPPED_SUBRESOURCE m={};check(c->Map(constants.Get(),0,D3D11_MAP_WRITE_DISCARD,0,&m),"test CB map");std::memset(m.pData,0,256);c->Unmap(constants.Get(),0);
        D3D11_VIEWPORT vp={0,0,17,9,0,1};c->RSSetViewports(1,&vp);
        D3D11_RASTERIZER_DESC rd={};rd.FillMode=D3D11_FILL_SOLID;rd.CullMode=D3D11_CULL_NONE;rd.DepthClipEnable=TRUE;ComPtr<Raster> rs;check(d->CreateRasterizerState(&rd,&rs),"test raster");c->RSSetState(rs.Get());
        View* rt[]={rtv.Get()};c->OMSetRenderTargets(1,rt,nullptr);c->VSSetShader(vs.Get(),nullptr,0);c->PSSetShader(ps.Get(),nullptr,0);c->Draw(3,0);
        c->OMSetRenderTargets(0,nullptr,nullptr);c->CopyResource(stage.Get(),color.Get());check(c->Map(stage.Get(),0,D3D11_MAP_READ,0,&m),"test map");
        bool ok=true;for(UINT y=0;y<9;++y)for(UINT x=0;x<17;++x){
            auto* p=static_cast<unsigned char*>(m.pData)+size_t(y)*m.RowPitch+x*(fmt==DXGI_FORMAT_R16G16B16A16_FLOAT?8:4);
            if(fmt==DXGI_FORMAT_R16G16B16A16_FLOAT){const uint16_t expected[]={0x3c00,0,0x3c00,0x3c00};ok=ok&&memcmp(p,expected,8)==0;}
            else {const uint32_t expected=1023u|(1023u<<20)|(3u<<30);ok=ok&&memcmp(p,&expected,4)==0;}
        }c->Unmap(stage.Get(),0);if(!ok)throw std::runtime_error("native HDR triangle readback mismatch");
        std::printf("Native D3D12 WARP HDR draw + readback passed (format %u).\n",unsigned(fmt));
        // Prevent PSO keys referring to freed shader object addresses in this isolated test.
        c->core->idle();c->graphics.clear();c->clearBindings();
    }return 0;
}
} // namespace bench12
