#pragma once
// D3D12 scene timestamps and named GPU ranges. ReShade is measured separately.
namespace bench12 {
class SceneProfiler {
public:
    enum Pass { NearShadow, FarShadow, TerrainRock, Trees, Grass, Flowers, AO, Composite, Sky, Water, TAA, Bloom, HDR, L2Flush, Count };
private:
    struct Slot {UINT64 fence=0;unsigned generation=0;};
    std::array<Slot,8> slots{};
    ComPtr<ID3D12QueryHeap> queries;
    ComPtr<ID3D12Resource> readback;
    std::shared_ptr<Core> core;
    UINT64 frequency=0;unsigned generation=0,active=UINT_MAX,next=0;
    bool enabled=false,failed=false,markers=false,rangeOpen=false;
    int rtMode=0;
    std::array<double,Count> sums{};double total=0;unsigned samples=0,frames=0,drops=0;
    ULONGLONG last=0;
    static constexpr const char* names[Count]={"Near shadow","Far shadow","Terrain + rock","Trees","Grass","Flowers","GTAO + blur","Composite","Sky + clouds","Water","TAA / copy","Bloom","HDR output","L2 flush"};
    const char* displayName(UINT i)const{
        if(rtMode&&i==AO)return rtMode==1?"DXR Med + Sky":rtMode==2?"DXR High + Sky":"DXR PT + Sky";
        if(rtMode&&i==Sky)return "Sky (overlapped)";
        return names[i];
    }
    void clear(){sums.fill(0);total=0;samples=frames=drops=0;}
    void collect(){
        const UINT64 done=core->fence->GetCompletedValue();if(done==UINT64_MAX){failed=true;return;}
        for(UINT i=0;i<slots.size();++i){auto& s=slots[i];if(!s.fence||s.fence>done)continue;
            s.fence=0;if(s.generation!=generation)continue;
            size_t offset=size_t(i)*(Count+1)*sizeof(UINT64);D3D12_RANGE r={offset,offset+(Count+1)*sizeof(UINT64)};
            void* ptr=nullptr;if(FAILED(readback->Map(0,&r,&ptr))){failed=true;return;}
            std::array<UINT64,Count+1> v{};std::memcpy(v.data(),static_cast<unsigned char*>(ptr)+offset,sizeof(v));
            D3D12_RANGE no={0,0};readback->Unmap(0,&no);bool valid=true;
            for(UINT k=1;k<=Count;++k)if(v[k]<v[k-1])valid=false;
            if(!valid){++drops;continue;}double ms=1000.0/double(frequency);
            for(UINT k=0;k<Count;++k)sums[k]+=(v[k+1]-v[k])*ms;
            total+=(v[Count]-v[0])*ms;++samples;
        }
    }
    void marker(const char* label){core->ensure();core->list->BeginEvent(1,label,UINT(std::strlen(label)));rangeOpen=true;}
public:
    void SetRtMode(int mode){
        if(mode==rtMode)return;
        // Never attribute samples from a previous workload to the new preset.
        rtMode=mode; ++generation; clear(); last=GetTickCount64();
    }
    void CloseMarkerBeforeSplit(){if(markers&&rangeOpen){core->list->EndEvent();rangeOpen=false;}}
    void SetEnabled(bool on,Device* device){
        if(!core){core=device->core;wchar_t v[8]={};markers=GetEnvironmentVariableW(L"X36_NSIGHT_MARKERS",v,8)>0&&v[0]==L'1';}
        if(on==enabled)return;enabled=on;++generation;clear();last=GetTickCount64();
        if(on&&!queries&&!failed){
            D3D12_QUERY_HEAP_DESC q={};q.Type=D3D12_QUERY_HEAP_TYPE_TIMESTAMP;q.Count=UINT(slots.size())*(Count+1);
            if(FAILED(core->device->CreateQueryHeap(&q,IID_PPV_ARGS(&queries)))||FAILED(core->queue->GetTimestampFrequency(&frequency))||!frequency){failed=true;return;}
            try{readback=core->resource(D3D12_HEAP_TYPE_READBACK,bufferDesc(UINT64(q.Count)*sizeof(UINT64)),D3D12_RESOURCE_STATE_COPY_DEST);}catch(...){failed=true;}
        }
    }
    void Begin(Context*){
        if(markers)marker(displayName(0));
        if(!enabled||failed||!queries)return;
        ++frames;collect();active=UINT_MAX;for(UINT i=0;i<slots.size();++i)if(!slots[i].fence){active=i;break;}
        if(active==UINT_MAX){++drops;return;}core->ensure();slots[active].generation=generation;next=0;
        core->list->EndQuery(queries.Get(),D3D12_QUERY_TYPE_TIMESTAMP,active*(Count+1));
    }
    void EndPass(Context*,Pass pass){
        if(markers&&rangeOpen){core->list->EndEvent();rangeOpen=false;if(UINT(pass)+1<Count)marker(displayName(UINT(pass)+1));}
        if(active==UINT_MAX)return;if(next!=UINT(pass)){failed=true;return;}++next;
        core->list->EndQuery(queries.Get(),D3D12_QUERY_TYPE_TIMESTAMP,active*(Count+1)+next);
    }
    void End(Context*){
        if(rangeOpen){core->list->EndEvent();rangeOpen=false;}
        if(active==UINT_MAX)return;
        if(next==Count){UINT first=active*(Count+1);core->list->ResolveQueryData(queries.Get(),D3D12_QUERY_TYPE_TIMESTAMP,first,Count+1,readback.Get(),UINT64(first)*sizeof(UINT64));slots[active].fence=core->serial+1;core->retain(readback.Get());}
        else failed=true;active=UINT_MAX;
    }
    bool Format(wchar_t* out,size_t cap){
        if(!enabled)return false;if(failed){swprintf_s(out,cap,L"D3D12 scene GPU profiler unavailable.");return true;}
        ULONGLONG now=GetTickCount64(),dt=now-last;if(dt<500)return false;
        int n=samples?swprintf_s(out,cap,L"D3D12 scene GPU: %.2f ms (%.0f FPS equivalent)\r\nHost FPS %.1f | %u samples | %u skipped\r\nPre-ReShade only\r\n\r\n",total/samples,total>0?1000.0*samples/total:0.0,1000.0*frames/double(dt),samples,drops):swprintf_s(out,cap,L"Waiting for D3D12 timestamps...");
        if(n<0)return false;size_t used=size_t(n);
        if(samples)for(UINT i=0;i<Count&&used<cap;++i){n=swprintf_s(out+used,cap-used,L"%-20hs %7.3f ms\r\n",displayName(i),sums[i]/samples);if(n<0)break;used+=size_t(n);}
        clear();last=now;return true;
    }
    ~SceneProfiler(){if(core)try{core->idle();}catch(...){}}
};
} // namespace bench12
