#pragma once
// Same-process host/add-on protocol. A per-PID mapping avoids file polling,
// works across DLL boundaries, and is released automatically at process exit.
#include <windows.h>
#include <cstdio>

struct BenchSceneState
{
    volatile LONG request;
    volatile LONG active;
    volatile LONG frame;
};

class BenchSceneSync
{
    HANDLE mapping_ = nullptr;
    BenchSceneState* state_ = nullptr;
    static void Name(wchar_t (&name)[96])
    {
        swprintf_s(name, L"Local\\QD-OLED-BenchScene-v1-%lu", GetCurrentProcessId());
    }
public:
    BenchSceneSync() = default;
    BenchSceneSync(const BenchSceneSync&) = delete;
    BenchSceneSync& operator=(const BenchSceneSync&) = delete;
    ~BenchSceneSync()
    {
        if(state_) UnmapViewOfFile(state_);
        if(mapping_) CloseHandle(mapping_);
    }
    bool Open(bool host)
    {
        wchar_t name[96]={}; Name(name);
        mapping_=host?CreateFileMappingW(INVALID_HANDLE_VALUE,nullptr,PAGE_READWRITE,0,sizeof(BenchSceneState),name)
                     :OpenFileMappingW(FILE_MAP_ALL_ACCESS,FALSE,name);
        if(!mapping_)return false;
        state_=static_cast<BenchSceneState*>(MapViewOfFile(mapping_,FILE_MAP_ALL_ACCESS,0,0,sizeof(BenchSceneState)));
        if(!state_)return false;
        if(host)
        {
            InterlockedExchange(&state_->request,0);
            InterlockedExchange(&state_->active,0);
            InterlockedExchange(&state_->frame,0);
        }
        return true;
    }
    bool Valid() const {return state_!=nullptr;}
    LONG RequestReset(){return InterlockedIncrement(&state_->request);}
    LONG Requested() const{return InterlockedCompareExchange(&state_->request,0,0);}
    LONG Active() const{return InterlockedCompareExchange(&state_->active,0,0);}
    LONG Frame() const{return InterlockedCompareExchange(&state_->frame,0,0);}
    void Publish(LONG epoch,LONG frame)
    {
        InterlockedExchange(&state_->frame,frame);
        InterlockedExchange(&state_->active,epoch);
    }
};
