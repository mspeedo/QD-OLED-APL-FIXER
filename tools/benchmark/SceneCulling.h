#pragma once

// Row-vector D3D clip convention, -w<=x,y<=w, 0<=z<=w. Expand the
// unjittered receiver frustum by one pixel to cover every TAA phase.
struct CullPlane { float x,y,z,w,normalLength; };
using CullPlanes=std::array<CullPlane,6>;
static CullPlanes MakeCullPlanes(const Mat4& m,float padX=0,float padY=0)
{
    CullPlanes p={};
    for(int k=0;k<6;++k)
    {
        float a[4]={};
        for(int j=0;j<4;++j)
        {
            if(k<4) a[j]=(1+(k<2?padX:padY))*m.m[j][3]+((k&1)?-1.0f:1.0f)*m.m[j][k/2];
            else a[j]=k==4?m.m[j][2]:m.m[j][3]-m.m[j][2];
        }
        p[k]={a[0],a[1],a[2],a[3],std::sqrt(a[0]*a[0]+a[1]*a[1]+a[2]*a[2])};
    }
    return p;
}

struct DrawVolume {
    CullPlanes planes;
    const CullPlanes* receivers=nullptr;
    Vec3 sun{};
    const Mat4* nearMap=nullptr;

    // Bounds are a box plus an optional sphere. For shadow passes, sweep
    // the caster away from the sun, clipping its path to the view frustum.
    // An offscreen tree can still project a shadow onto a visible surface.
    bool visible(Vec3 c,Vec3 e,float radius=0) const {
        auto support=[&](const CullPlane& p) {
            return std::fabs(p.x)*e.x+std::fabs(p.y)*e.y+std::fabs(p.z)*e.z+radius*p.normalLength;
        };
        auto distance=[&](const CullPlane& p) {return p.x*c.x+p.y*c.y+p.z*c.z+p.w;};
        for(const auto& p:planes)
            if(distance(p)+support(p)<-.02f*p.normalLength) return false;
        if(!receivers) return true;

        // This valley's lake bed and buried rocks are above -12 m. Allow
        // 0.4 m for PCF footprints (including the 4K fallback) and bias.
        constexpr float guard=.40f;
        float start=0, end=(c.y+e.y+radius+guard+12.f)/sun.y;
        for(const auto& p:*receivers) {
            float h=distance(p)+support(p)+guard*p.normalLength;
            float slope=p.x*sun.x+p.y*sun.y+p.z*sun.z;
            if(slope>0) end=std::min(end,h/slope);
            else if(slope<0) start=std::max(start,h/slope);
            else if(h<0) return false;
            if(start>end) return false;
        }
        if(!nearMap) return true;

        // Far pass only. The orthographic XY footprint is constant along
        // the sun ray. Skip it only if the entire possible receiver interval
        // lies inside the near-only region of SampleShadowCSM (2 * .43).
        for(int j=0;j<3;++j) {
            const auto& m=nearMap->m;
            Vec3 axis={m[0][j],m[1][j],m[2][j]};
            float r=support({axis.x,axis.y,axis.z,0,Length(axis)})+guard*Length(axis);
            float pos=Dot(axis,c)+m[3][j];
            if(j<2) {
                if(std::fabs(pos)+r>=.86f) return true;
            } else {
                float dz=-Dot(axis,sun);
                if(pos+start*dz-r<=0 || pos+end*dz+r>=1) return true;
            }
        }
        return false;
    }
};

struct DrawRange {
    UINT first,count;
    Vec3 center,extent;
};

// Terrain blocks are contiguous in the shared index buffer. Preserve
// triangle order within a block and use the same buffer for the DXR BLAS.
static DrawRange IndexRange(const std::vector<TerrainVertex>& v,const std::vector<uint32_t>& idx,
                            UINT first,UINT count)
{
    Vec3 mn={1e9f,1e9f,1e9f},mx={-1e9f,-1e9f,-1e9f};
    for(UINT k=first;k<first+count;++k) {
        const auto& p=v[idx[k]].pos;
        mn.x=std::min(mn.x,p[0]); mn.y=std::min(mn.y,p[1]); mn.z=std::min(mn.z,p[2]);
        mx.x=std::max(mx.x,p[0]); mx.y=std::max(mx.y,p[1]); mx.z=std::max(mx.z,p[2]);
    }
    return {first,count,(mn+mx)*.5f,(mx-mn)*.5f};
}

static void DrawVisibleRanges(ID3D11DeviceContext* ctx, const std::vector<DrawRange>& ranges,
                              const DrawVolume& volume, UINT indicesPerInstance=0)
{
    // Only the offsets and counts vary within this batch. Bind D3D12 state
    // on the first visible range and reuse it until this function returns.
#ifdef BENCH_NATIVE_D3D12
    ID3D12GraphicsCommandList* batch=nullptr;
#else
    auto* batch=ctx;
#endif
    auto draw=[&](UINT offset,UINT length) {
#ifdef BENCH_NATIVE_D3D12
        if(!batch) batch=ctx->BeginIndexedBatch();
#endif
        if(indicesPerInstance) batch->DrawIndexedInstanced(indicesPerInstance,length,0,0,offset);
        else batch->DrawIndexedInstanced(length,1,offset,0,0);
    };
    UINT first=0,count=0;
    for(const auto& r:ranges) {
        if(volume.visible(r.center,r.extent)) {
            if(!count) first=r.first;
            count+=r.count;
        } else if(count) {
            draw(first,count);
            count=0;
        }
    }
    if(count) draw(first,count);
}
