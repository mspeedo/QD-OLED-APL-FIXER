#pragma once
// Static scenery shares the indexed terrain draw, both shadow cascades,
// motion output, and terrain acceleration structure. No new render passes.
namespace alpine {
enum Material { Cedar=1, Trim, Slate, Masonry, Glass, Metal, Plank, Needles, Trunk, Shutter };
struct Mesh {
    std::vector<TerrainVertex>& v;
    std::vector<uint32_t>& idx;
    uint32_t vertex(Vec3 p, Vec3 n, float u, float w, Material mat, float tint) {
        v.push_back({{p.x,p.y,p.z},{n.x,n.y,n.z},{u,w},{-float(mat),tint}});
        return uint32_t(v.size()-1);
    }
    // Bake local sky visibility once, using the same oriented solids that
    // generate the walls, eaves, trim and dock. Keep trees out of this bake.
    struct Solid {
        Vec3 c,axis[3],extent;
        Vec3 local(Vec3 d) const { return {Dot(d,axis[0]),Dot(d,axis[1]),Dot(d,axis[2])}; }
    };
    std::vector<Solid> blockers;
    static constexpr int samples=32;
    static constexpr float reach=2.2f;
    struct Candidate {
        const Solid* box;
        Vec3 inv[samples];
    };
    void bake(size_t first) {
        std::vector<Candidate> nearby;
        nearby.reserve(blockers.size());
        Vec3 planeNormal{};
        float planeOffset=0;
        for(size_t i=first;i<v.size();++i) {
            TerrainVertex& vert=v[i];
            Vec3 n={vert.norm[0],vert.norm[1],vert.norm[2]};
            Vec3 p=Vec3{vert.pos[0],vert.pos[1],vert.pos[2]}+n*.004f;
            // Each planar grid has a constant normal. Reuse its ray basis
            // and reciprocal directions across all vertices in the grid.
            if(Dot(n,planeNormal)<.999999f || std::fabs(Dot(p,n)-planeOffset)>.0001f) {
                planeNormal=n;
                planeOffset=Dot(p,n);
                nearby.clear();
                Vec3 u=Normalize(Cross(n,std::fabs(n.y)<.9f ? Vec3{0,1,0}:Vec3{1,0,0}));
                Vec3 w=Cross(n,u),rays[samples];
                for(int j=0;j<samples;++j) {
                    float t=(j+.5f)/samples,a=j*2.399963f;
                    rays[j]=n*std::sqrt(1-t)+(u*std::cos(a)+w*std::sin(a))*std::sqrt(t);
                }
                auto inv=[](float d){return 1.f/(std::fabs(d)<1e-6f ? std::copysign(1e-6f,d):d);};
                for(const Solid& box:blockers) {
                    Vec3 h=box.extent,q=box.local(n);
                    float radius=std::fabs(q.x)*h.x+std::fabs(q.y)*h.y+std::fabs(q.z)*h.z;
                    float dist=Dot(box.c-p,n);
                    if(dist+radius<=0 || dist-radius>reach) continue;
                    nearby.emplace_back();
                    Candidate& cand=nearby.back();
                    cand.box=&box;
                    for(int j=0;j<samples;++j) {
                        Vec3 d=box.local(rays[j]);
                        cand.inv[j]={inv(d.x),inv(d.y),inv(d.z)};
                    }
                }
            }
            float nearest[samples];
            std::fill_n(nearest,samples,reach);
            for(const auto& cand:nearby) {
                Vec3 d=cand.box->local(cand.box->c-p),h=cand.box->extent;
                if(std::fabs(d.x)>h.x+reach || std::fabs(d.y)>h.y+reach || std::fabs(d.z)>h.z+reach) continue;
                Vec3 lo=d-h,hi=d+h;
                for(int j=0;j<samples;++j) {
                    Vec3 r=cand.inv[j];
                    float a=lo.x*r.x,b=hi.x*r.x,c=lo.y*r.y,e=hi.y*r.y,f=lo.z*r.z,g=hi.z*r.z;
                    float enter=std::max(std::max(std::min(a,b),std::min(c,e)),std::min(f,g));
                    float exit=std::min(std::min(std::max(a,b),std::max(c,e)),std::max(f,g));
                    if(enter>=0 && enter<=exit) nearest[j]=std::min(nearest[j],enter);
                }
            }
            float blocked=0;
            for(float d:nearest) blocked+=1-SmoothstepF(.04f,reach,d);
            // Fractional tag preserves the integer material used for DXR.
            vert.meta[0]-=.4f*blocked/samples;
        }
    }
    void face(Vec3 center,Vec3 u,Vec3 w,Material mat,float tint) {
        Vec3 n=Normalize(Cross(u,w));
        float a=Length(u)*2,b=Length(w)*2;
        int nx=mat==Trunk ? 1 : int(std::ceil(a/.15f));
        int ny=mat==Trunk ? 1 : int(std::ceil(b/.15f));
        uint32_t stride=uint32_t(nx+1);
        for(int y=0;y<=ny;++y) for(int x=0;x<=nx;++x) {
            float s=float(x)/nx,t=float(y)/ny;
            Vec3 p=center+u*(2*s-1)+w*(2*t-1);
            uint32_t k=vertex(p,n,s*a,t*b,mat,tint);
            if(x && y) idx.insert(idx.end(),{k-stride-1,k-stride,k,k-stride-1,k,k-1});
        }
    }
    void solid(Vec3 c,Vec3 u,Vec3 h,Vec3 w,Material mat,float tint=1) {
        if(mat!=Trunk) blockers.push_back({c,{Normalize(u),Normalize(h),Normalize(w)},{Length(u),Length(h),Length(w)}});
        face(c+w,u,h,mat,tint); face(c-w,u*(-1),h,mat,tint);
        face(c+h,w,u,mat,tint); face(c-h,u,w,mat,tint);
        face(c+u,h,w,mat,tint); face(c-u,w,h,mat,tint);
    }
    void box(Vec3 c,float x,float y,float z,Material mat,float tint=1) {
        solid(c,{x*.5f,0,0},{0,y*.5f,0},{0,0,z*.5f},mat,tint);
    }
    void beam(Vec3 a,Vec3 b,float width,float height,Material mat,float tint=1) {
        Vec3 d=(b-a)*0.5f;
        Vec3 side=Normalize(Cross(d,{0,1,0}));
        solid((a+b)*0.5f,d,Normalize(Cross(side,d))*(height*0.5f),side*(width*0.5f),mat,tint);
    }
    void chalet() {
        auto local=[&](float x,float y,float z,float w,float h,float d,Material mat,float tint=1.f) {
            box({lodgeX+x,apron+y,lodgeZ+z},w,h,d,mat,tint);
        };
        local(0,0.11f,0,8.36f,0.82f,5.96f,Masonry);
        local(0,2.01f,0,8,3.0f,5.7f,Cedar);
        // Gable walls built from sawn courses, exposed roof beams and
        // overhanging pitched slate panels. The ridge runs front to back.
        for(int i=0;i<12;++i)
            local(0,3.60f+i*.19f,0,8.0f-(i+.5f)*.65f,.193f,5.69f,Cedar,.85f+.14f*Hash21CPU(i,7));
        auto P=[](float x,float y,float z){return Vec3{lodgeX+x,apron+y,lodgeZ+z};};
        for(float s:{-1.f,1.f}) {
            beam(P(0,5.94f,0),P(s*4.86f,3.09f,0),7.66f,.18f,Slate);
            for(float z:{-3.85f,3.85f})
                beam(P(0,5.94f,z),P(s*4.90f,3.07f,z),.14f,.27f,Trim);
            for(int i=0;i<7;++i) {
                float x=s*(.6f+i*.65f);
                local(x,5.72f-.586f*std::fabs(x),0,.15f,.20f,7.58f,Trim);
            }
            local(s*3.92f,1.98f,-2.89f,.23f,3.1f,.20f,Trim);
            for(float z:{-1.42f,1.42f}) {
                local(s*4.02f,2.0f,z,.08f,1.43f,1.21f,Trim);
                local(s*4.07f,2.0f,z,.04f,1.27f,1.04f,Glass);
                local(s*4.11f,2.0f,z,.07f,1.30f,.065f,Trim);
                local(s*4.11f,2.0f,z,.07f,.065f,1.10f,Trim);
            }
        }
        local(0,5.99f,0,.32f,.18f,7.86f,Metal);
        local(2.36f,5.16f,.92f,.78f,2.65f,.79f,Masonry);
        local(2.36f,6.52f,.92f,.98f,.15f,.99f,Slate);
        local(2.36f,6.73f,.92f,.49f,.31f,.49f,Metal);
        auto window=[&](float x,float y,float size) {
            local(x,y,-2.89f,size+.23f,size+.25f,.12f,Trim);
            local(x,y,-2.97f,size,size,.06f,Glass,.88f+.22f*Hash21CPU(x,y));
            local(x,y,-3.02f,.064f,size,.07f,Trim);
            local(x,y,-3.02f,size,.067f,.07f,Trim);
            local(x,y-size*.5f-.125f,-3.04f,size+.37f,.12f,.33f,Plank);
            for(float s:{-1.f,1.f}) {
                float edge=x+s*(size*.72f+.14f);
                local(edge,y,-2.93f,size*.39f,size+.08f,.095f,Shutter);
                for(float h:{-.34f,.34f})local(edge,y+h*size,-3.0f,size*.39f,.045f,.06f,Metal);
            }
        };
        window(-2.44f,2.00f,1.21f); window(2.44f,2.00f,1.21f); window(0,4.35f,.83f);
        local(0,1.66f,-2.92f,1.38f,2.29f,.19f,Trim);
        local(0,1.61f,-3.025f,1.10f,2.14f,.06f,Shutter);
        local(0,2.18f,-3.07f,.61f,.54f,.06f,Glass);
        local(.38f,1.47f,-3.12f,.08f,.16f,.13f,Metal);
        local(0,.40f,-3.40f,8.64f,.24f,1.20f,Plank);
        for(int i=0;i<3;++i) local(0,.08f+.155f*i,-4.75f+.30f*i,1.92f,.18f,.31f,Masonry);
        for(float s:{-1.f,1.f}) {
            for(int i=0;i<=10;++i) local(s*(1.12f+i*.295f),.96f,-3.92f,.10f,.94f,.10f,Trim);
            local(s*2.60f,1.46f,-3.92f,3.20f,.14f,.18f,Plank);
            local(s*3.82f,1.91f,-3.64f,.18f,2.90f,.18f,Trim);
        }
    }
    void landing() {
        for(int i=0;i<43;++i) {
            float x=3.12f+i*.244f;
            box({x,.664f,16},.234f,.114f,1.96f,Plank,.71f+.43f*Hash21CPU(i,2.7f));
        }
        for(float s:{-1.f,1.f}) {
            box({8.24f,.46f,16+s*.74f},10.53f,.29f,.16f,Trim);
            for(int j=0;j<=5;++j) {
                float x=3.4f+j*1.94f,z=16+s*1.04f;
                box({x,-.65f,z},.21f,3.97f,.21f,Plank);
                box({x,1.32f,z},.24f,.09f,.24f,Metal);
                box({x,.98f,z},.218f,.08f,.218f,Trim);
                box({x,.43f,16+s*.82f},.23f,.22f,.48f,Trim);
            }
        }
        // Split rail fence follows the outside bend of the approach.
        Vec3 last{};
        for(int j=0;j<=8;++j) {
            float z=-11.0f+j*2.64f,x=pathX(z)-1.48f;
            Vec3 foot={x,TerrainHeightCPU(x,z),z};
            box(foot+Vec3{0,.42f,0},.135f,1.36f,.135f,Plank,.76f);
            if(j) for(float h:{.46f,.90f})beam(last+Vec3{0,h,0},foot+Vec3{0,h,0},.08f,.14f,Plank,.86f);
            last=foot;
        }
    }
    // Individual drooping branch fans. Staggered tips form open silhouettes
    // and let low sunlight through between whorls on the higher slopes.
    void spruce(Vec3 base,float height,float seed) {
        box(base+Vec3{0,height*.43f,0},height*.026f,height*.94f,height*.026f,Trunk);
        for(int k=0;k<72;++k) {
            float r=Hash21CPU(seed,k+1.f),q=Hash21CPU(k+8.f,seed);
            float t=(k+.5f)/72, a=k*2.399963f+seed+r*.52f;
            Vec3 f={std::cos(a),0,std::sin(a)},s={-f.z,0,f.x},up={0,1,0};
            float len=height*(.185f-.163f*t)*(.68f+.49f*q);
            Vec3 root=base+up*(height*(.19f+.80f*t));
            Vec3 mid=root+f*(.58f*len)-up*(len*(.14f+.20f*r));
            Vec3 tip=root+f*len-up*(len*(.17f+.22f*r));
            Vec3 crest=mid+up*(.23f*len),low=mid-up*(.16f*len);
            float tint=(.57f+.38f*t+.23f*r);
            auto add=[&](Vec3 p,Vec3 n,float light,float u,float vCoord) {
                return vertex(p,Normalize(n),u,vCoord,Needles,tint*light);
            };
            uint32_t b=add(root,up,.46f,.5f,.96f);
            add(crest,up+f,.90f,.5f,.49f); add(tip,up+f*2,1.3f,.5f,.04f);
            add(mid-s*(len*.31f),f-s+up*.33f,.92f,.08f,.49f);
            add(mid+s*(len*.31f),f+s+up*.33f,.92f,.92f,.49f);
            add(low,f-up,.50f,.5f,.49f);
            for(unsigned edge:{3u,4u}) {
                uint32_t l=b+edge,top=b+1,bot=b+5;
                if(edge==4)std::swap(top,bot);
                idx.insert(idx.end(),{b,top,l,l,top,b+2,b,l,bot,l,b+2,bot});
            }
        }
    }
};
} // namespace alpine
