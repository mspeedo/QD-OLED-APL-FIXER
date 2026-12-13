#pragma once
// Lossless native-target capture via the public ReShade 6.8 add-on API.
// Used only on demand; no shader passes or timestamp changes.
#include <filesystem>
#include <fstream>
#include <vector>
#include <cstdint>
#include <cstring>

namespace benchmark_capture {
using namespace reshade::api;
namespace fs = std::filesystem;
struct Image {
    uint32_t width=0,height=0,format=0,color=0;
    std::vector<uint8_t> pixels;
    bool matches(const Image &other) const {
        return width==other.width && height==other.height && format==other.format &&
               color==other.color && pixels.size()==other.pixels.size();
    }
};
inline bool read_resource(effect_runtime *rt, command_list *cmd, resource source,
                          resource_usage state,uint32_t color, Image &image) {
    auto *dev=rt->get_device();
    auto *queue=rt->get_command_queue();
    if (!dev || !queue || !source.handle || cmd!=queue->get_immediate_command_list()) return false;
    if (dev->get_api()!=device_api::d3d11 && dev->get_api()!=device_api::d3d12) return false;
    const auto desc=dev->get_resource_desc(source);
    if (desc.type!=resource_type::texture_2d || desc.texture.depth_or_layers!=1 ||
        desc.texture.levels!=1 || desc.texture.samples!=1) return false;
    const auto fmt=format_to_default_typed(desc.texture.format,0);
    uint32_t code=0,stride=0;
    switch(fmt) {
    case format::r10g10b10a2_unorm:code=1;stride=4;break;
    case format::b10g10r10a2_unorm:code=2;stride=4;break;
    case format::r16g16b16a16_float:code=3;stride=8;break;
    case format::r8g8b8a8_unorm:code=4;stride=4;break;
    case format::b8g8r8a8_unorm:code=5;stride=4;break;
    default:return false;
    }
    if (!((color==1&&(code==1||code==2)) || (color==2&&code==3) ||
          (color==3&&(code==4||code==5)))) return false;
    uint32_t w=0,h=0;rt->get_screenshot_width_and_height(&w,&h);
    if (desc.texture.width!=w || desc.texture.height!=h || !w || !h) return false;
    const uint64_t row=uint64_t(w)*stride,bytes=row*h;
    if (!bytes || bytes>128ull*1024*1024) return false;
    image.pixels.resize(static_cast<size_t>(bytes));
    resource staging={};
    if (!dev->create_resource(resource_desc(w,h,1,1,fmt,1,memory_heap::readback,resource_usage::copy_dest),
                              nullptr,resource_usage::copy_dest,&staging)) return false;
    // Effect callbacks use render_target; swapchain present uses present.
    cmd->barrier(source,state,resource_usage::copy_source);
    cmd->copy_texture_region(source,0,nullptr,staging,0,nullptr);
    cmd->barrier(source,resource_usage::copy_source,state);
    queue->flush_immediate_command_list();
    queue->wait_idle();
    subresource_data mapped={};
    bool ok=dev->map_texture_region(staging,0,nullptr,map_access::read_only,&mapped);
    if (ok) {
        ok=mapped.data && mapped.row_pitch>=row;
        if(ok) for(uint32_t y=0;y<h;++y)
            std::memcpy(image.pixels.data()+size_t(y)*row,
                        static_cast<const uint8_t*>(mapped.data)+size_t(y)*mapped.row_pitch,size_t(row));
        dev->unmap_texture_region(staging,0);
    }
    dev->destroy_resource(staging);
    if(ok){image.width=w;image.height=h;image.format=code;image.color=color;}
    return ok;
}
inline bool read(effect_runtime *rt, command_list *cmd,resource_view rtv,
                 uint32_t color,Image &image) {
    return rtv.handle && read_resource(rt,cmd,rt->get_device()->get_resource_from_view(rtv),
                                       resource_usage::render_target,color,image);
}
inline uint32_t color_mode() {
    char mode[16]={};
    GetEnvironmentVariableA("SHADER_BENCH_REFERENCE_MODE",mode,sizeof(mode));
    if(!std::strcmp(mode,"pq"))return 1;
    if(!std::strcmp(mode,"scrgb"))return 2;
    if(!std::strcmp(mode,"sdr"))return 3;
    return 0;
}
inline bool write(const fs::path &path,const void *data,size_t bytes) {
    std::ofstream out(path,std::ios::binary|std::ios::trunc);
    out.write(static_cast<const char*>(data),static_cast<std::streamsize>(bytes));
    out.close();return bool(out);
}
inline bool write_hdrraw(const fs::path &path,Image &img) {
    // Match the existing HDRRAW1 packed PQ/scRGB format.
    if(img.color!=1 && img.color!=2)return false;
    if(img.format==2) {
        for(size_t i=0;i<img.pixels.size();i+=4) {
            uint32_t v=0;std::memcpy(&v,img.pixels.data()+i,4);
            v=((v&1023u)<<20)|((v>>20)&1023u)|(v&0xc00ffc00u);
            std::memcpy(img.pixels.data()+i,&v,4);
        }
    }
    const uint32_t header[]={img.width,img.height,img.color==1?2u:1u,img.color==1?4u:8u};
    std::ofstream out(path,std::ios::binary|std::ios::trunc);
    out.write("HDRRAW1\0",8);
    out.write(reinterpret_cast<const char*>(header),sizeof(header));
    out.write(reinterpret_cast<const char*>(img.pixels.data()),img.pixels.size());
    out.close();return bool(out);
}
struct Request {
    fs::path root,folder;
    uint32_t mode=0,frame=0;
    resource_view target={};
    Image before;
    void init() {
        wchar_t dir[32768]={};
        const DWORD n=GetEnvironmentVariableW(L"X36_BENCH_CAPTURE_DIR",dir,DWORD(sizeof(dir)/sizeof(dir[0])));
        if(!n || n>=sizeof(dir)/sizeof(dir[0]))return;
        root=dir;
        if(!fs::is_directory(root)){root.clear();return;}
        const std::string pid=std::to_string(GetCurrentProcessId());
        if(!write(root/"ready.txt",pid.data(),pid.size()))root.clear();
    }
    void error() noexcept {
        try {
            if(mode && !folder.empty()) {
                const char msg[]="Benchmark frame capture failed or unavailable";
                write(folder/"error.txt",msg,sizeof(msg)-1);
            }
        } catch (...) {}
        mode=0;target={};before=Image{};
    }
    bool arm(bool allowed) {
        if(root.empty())return false;
        if(mode)error(); // unmatched begin/end callback; never pair different frames
        char request[64]={};
        const DWORD n=GetEnvironmentVariableA("X36_BENCH_CAPTURE_REQUEST",request,sizeof(request));
        if(!n || n>=sizeof(request))return false;
        SetEnvironmentVariableA("X36_BENCH_CAPTURE_REQUEST",nullptr);
        unsigned id=0,stage=0;char extra=0;
        if(sscanf_s(request,"%u %u %c",&id,&stage,&extra,1u)!=2 || !id || stage<1 || stage>3)return false;
        folder=root/("capture-"+std::to_string(id));mode=stage;++frame;
        if(!fs::is_directory(folder)||!allowed){error();return false;}
        return true;
    }
    void begin(effect_runtime *rt,command_list *cmd,resource_view rtv,bool allowed) {
        if(!arm(allowed))return;
        target=rtv;
        try {
            if((mode&1) && !read(rt,cmd,rtv,color_mode(),before)){error();return;}
        }catch(...){error();}
    }
    void complete(const Image &first,const Image &last,bool bypass) {
        try {
            if(mode==3 && !first.matches(last)){error();return;}
            const Image &meta=(mode&1)?first:last;
            if(meta.pixels.empty() ||
               ((mode&1)&&!write(folder/"before.raw",first.pixels.data(),first.pixels.size())) ||
               ((mode&2)&&!write(folder/"after.raw",last.pixels.data(),last.pixels.size()))){error();return;}
            if(bypass && !write(folder/"bypass.txt","1",1)){error();return;}
            std::ofstream manifest(folder/"capture.tmp");
            manifest<<meta.width<<' '<<meta.height<<' '<<meta.format<<' '<<meta.color<<' '
                    <<meta.pixels.size()<<' '<<frame<<' '<<mode<<'\n';
            manifest.close();
            if(!manifest || !MoveFileExW((folder/"capture.tmp").c_str(),(folder/"capture.txt").c_str(),MOVEFILE_REPLACE_EXISTING)){
                error();return;
            }
            mode=0;target={};before=Image{};
        }catch(...){error();}
    }
    void finish(effect_runtime *rt,command_list *cmd,resource_view rtv,bool allowed) {
        if(!mode)return;
        try {
            if(!allowed || target.handle!=rtv.handle){error();return;}
            Image after;
            if((mode&2) && !read(rt,cmd,rtv,color_mode(),after)){error();return;}
            complete(before,after,false);
        }catch(...){error();}
    }
    void bypass(const Image &image,bool allowed) {
        if(arm(allowed))complete(image,image,true);
    }
};
}
