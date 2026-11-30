#pragma once
// Interactive scene GPU pass profiler. All query creation/collection is opt-in;
// no flushes, waits, readbacks of image data, or ReShade effect timing.
#include <d3d11.h>
#include <wrl/client.h>
#include <array>
#include <cwchar>

class SceneGpuProfiler
{
public:
    enum Pass { NearShadow, FarShadow, TerrainRock, Trees, Grass, Flowers,
                AO, Composite, Sky, Water, TAA, Bloom, HDR, L2Flush, Count };
private:
    using Query = Microsoft::WRL::ComPtr<ID3D11Query>;
    struct Slot {
        Query disjoint;
        std::array<Query,Count+1> stamp;
        bool pending=false;
        unsigned generation=0;
        unsigned next=0;
    };
    std::array<Slot,8> slots_{};
    Slot* active_=nullptr;
    bool enabled_=false,ready_=false,failed_=false;
    unsigned generation_=0;
    size_t cursor_=0;
    std::array<double,Count> sums_{};
    double total_=0.0;
    unsigned samples_=0,dropped_=0,frames_=0;
    ULONGLONG lastReport_=0;
    static constexpr const wchar_t* names_[Count]={
        L"Near shadow",L"Far shadow",L"Terrain + rock",L"Trees",L"Grass",
        L"Flowers",L"GTAO + blur",L"Composite",L"Sky + clouds",L"Water",
        L"TAA / copy",L"Bloom",L"HDR output",L"L2 flush"
    };
    void ClearStats()
    {
        sums_.fill(0.0);total_=0.0;samples_=0;dropped_=0;frames_=0;
    }
    bool Allocate(ID3D11Device* device)
    {
        D3D11_QUERY_DESC d={D3D11_QUERY_TIMESTAMP_DISJOINT,0};
        D3D11_QUERY_DESC t={D3D11_QUERY_TIMESTAMP,0};
        for(auto& s:slots_)
        {
            if(FAILED(device->CreateQuery(&d,s.disjoint.GetAddressOf())))return false;
            for(auto& q:s.stamp)
                if(FAILED(device->CreateQuery(&t,q.GetAddressOf())))return false;
        }
        return true;
    }
    void Collect(ID3D11DeviceContext* ctx)
    {
        for(auto& s:slots_)
        {
            if(!s.pending)continue;
            D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dj={};
            HRESULT hr=ctx->GetData(s.disjoint.Get(),&dj,sizeof(dj),D3D11_ASYNC_GETDATA_DONOTFLUSH);
            if(hr==S_FALSE)continue;
            if(FAILED(hr)){failed_=true;return;}
            std::array<UINT64,Count+1> v={};
            bool complete=true;
            for(size_t i=0;i<v.size();++i)
            {
                hr=ctx->GetData(s.stamp[i].Get(),&v[i],sizeof(v[i]),D3D11_ASYNC_GETDATA_DONOTFLUSH);
                if(FAILED(hr)){failed_=true;return;}
                if(hr!=S_OK){complete=false;break;}
            }
            if(!complete)continue;
            s.pending=false;
            if(s.generation!=generation_)continue;
            if(dj.Disjoint||!dj.Frequency){++dropped_;continue;}
            bool monotonic=true;
            for(size_t i=1;i<v.size();++i)if(v[i]<v[i-1])monotonic=false;
            if(!monotonic){++dropped_;continue;}
            double ms=1000.0/static_cast<double>(dj.Frequency);
            for(size_t i=0;i<Count;++i)sums_[i]+=static_cast<double>(v[i+1]-v[i])*ms;
            total_+=static_cast<double>(v[Count]-v[0])*ms;
            ++samples_;
        }
    }
public:
    void SetEnabled(bool enabled,ID3D11Device* device)
    {
        if(enabled==enabled_)return;
        enabled_=enabled;
        ++generation_;
        ClearStats();
        lastReport_=GetTickCount64();
        if(enabled&&!ready_&&!failed_)
        {
            ready_=Allocate(device);
            failed_=!ready_;
        }
    }
    void Begin(ID3D11DeviceContext* ctx)
    {
        if(!enabled_||!ready_||failed_)return;
        ++frames_;
        Collect(ctx);
        if(failed_)return;
        for(size_t i=0;i<slots_.size();++i)
        {
            size_t idx=(cursor_+i)%slots_.size();
            auto& s=slots_[idx];
            if(s.pending)continue;
            cursor_=(idx+1)%slots_.size();
            active_=&s;s.generation=generation_;s.next=0;
            ctx->Begin(s.disjoint.Get());
            ctx->End(s.stamp[0].Get());
            return;
        }
        ++dropped_;
    }
    void EndPass(ID3D11DeviceContext* ctx,Pass pass)
    {
        if(!active_)return;
        // Explicitly numbered boundaries detect instrumentation mistakes.
        if(active_->next!=static_cast<unsigned>(pass)){failed_=true;return;}
        ++active_->next;
        ctx->End(active_->stamp[active_->next].Get());
    }
    void End(ID3D11DeviceContext* ctx)
    {
        if(!active_)return;
        ctx->End(active_->disjoint.Get());
        active_->pending=true;
        if(active_->next!=Count)failed_=true;
        active_=nullptr;
    }
    bool Format(wchar_t* out,size_t cap)
    {
        if(!enabled_)return false;
        if(failed_)
        {
            swprintf_s(out,cap,L"GPU profiler unavailable (D3D11 query failure).");
            return true;
        }
        ULONGLONG now=GetTickCount64(),dt=now-lastReport_;
        if(dt<500)return false;
        if(!samples_)
        {
            swprintf_s(out,cap,L"GPU profiler: waiting for valid timestamps...");
            lastReport_=now;ClearStats();return true;
        }
        double avg=total_/samples_;
        int n=swprintf_s(out,cap,L"Scene GPU: %.2f ms  (%.0f FPS equivalent)\r\nHost frame rate: %.1f FPS | %u GPU samples | %u skipped\r\n120 FPS budget: 8.33 ms | pre-ReShade only\r\n\r\n",
                         avg,avg>0?1000.0/avg:0.0,1000.0*frames_/static_cast<double>(dt),samples_,dropped_);
        if(n<0)return false;
        size_t used=static_cast<size_t>(n);
        for(size_t i=0;i<Count&&used<cap;++i)
        {
            n=swprintf_s(out+used,cap-used,L"%-20ls %7.3f ms\r\n",names_[i],sums_[i]/samples_);
            if(n<0)break;
            used+=static_cast<size_t>(n);
        }
        ClearStats();lastReport_=now;
        return true;
    }
};
