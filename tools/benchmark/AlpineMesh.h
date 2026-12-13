#pragma once
// Static scenery shares the indexed terrain draw, both shadow cascades,
// motion output, and terrain acceleration structure. No new render passes.
namespace alpine {
enum Material { Cedar=1, Trim, Slate, Masonry, Lamp, Metal, Plank, Needles, Trunk, Shutter, Linen, Flagstone, Rope };
// Sculpt the exposed right wall in the shared grid before building draw
// bounds and the DXR mesh. Leave the walkable shelves and shoreline fixed.
inline void carveCliff(std::vector<TerrainVertex>& grid,int stride) {
    constexpr Vec3 outward={-.86f,0,-.51f};
    std::vector<float> mask(grid.size());
    for(size_t k=0;k<grid.size();++k) {
        auto& v=grid[k];
        float x=v.pos[0],y=v.pos[1],z=v.pos[2];
        if(x<12 || y<3 || z<0)continue;
        Vec3 n={v.norm[0],v.norm[1],v.norm[2]};
        float exposed=SmoothstepF(12,28,x)*SmoothstepF(3,10,y)*SmoothstepF(0,22,z)*
            (1-SmoothstepF(.36f,.68f,n.y))*SmoothstepF(.16f,.74f,Dot(n,outward));
        if(exposed<=0)continue;
        // Beds dip along the face. Long vertical joints carve the shelves
        // into buttresses, while the lips project beyond the lower courses.
        float along=.86f*z-.51f*x;
        float bed=y+.18f*along+2.7f*Noise2DCPU(along*.068f,y*.061f);
        float fault=Noise2DCPU(along*.16f+bed*.036f,bed*.047f);
        float ledge=Noise2DCPU(along*.063f,bed*.29f);
        float split=1-SmoothstepF(.012f,.135f,std::fabs(fault-.49f));
        float shelf=SmoothstepF(.30f,.65f,ledge);
        float relief=.18f+.91f*shelf-.59f*split+.42f*(fault-.5f)
                     +.22f*(Noise2DCPU(along*.58f,y*.54f)-.5f);
        v.pos[0]+=outward.x*relief*exposed;
        v.pos[2]+=outward.z*relief*exposed;
        v.meta[0]*=1-exposed*(.26f*split+.09f*(1-shelf));
        mask[k]=exposed;
    }
    // Six neighbouring triangles in the same winding as BuildTerrainMesh.
    // Reconstruct from the displaced positions, including downward-facing lips.
    auto point=[&](int k) {
        const auto& p=grid[k].pos;
        return Vec3{p[0],p[1],p[2]};
    };
    const int ring[]={stride,1,1-stride,-stride,-1,stride-1,stride};
    for(int j=1;j<stride-1;++j) for(int i=1;i<stride-1;++i) {
        int k=j*stride+i;
        float weight=mask[k];
        for(int t=0;t<6;++t)weight=std::max(weight,mask[k+ring[t]]*.55f);
        if(weight==0)continue;
        Vec3 p=point(k),sum={};
        for(int t=0;t<6;++t)
            sum=sum+Cross(point(k+ring[t])-p,point(k+ring[t+1])-p);
        auto& v=grid[k];
        Vec3 old={v.norm[0],v.norm[1],v.norm[2]};
        if(Dot(sum,sum)<1e-8f)continue;
        Vec3 n=Normalize(old*(1-weight)+Normalize(sum)*weight);
        v.norm[0]=n.x;v.norm[1]=n.y;v.norm[2]=n.z;
    }
}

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
    void flatFace(Vec3 center,Vec3 u,Vec3 w,Material mat,float tint) {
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
    void face(Vec3 center,Vec3 u,Vec3 w,Material mat,float tint) {
        Vec3 n=Normalize(Cross(u,w));
        // Profile only the exterior siding. Match courses around openings and
        // continue the same relief over the stepped boards of the gables.
        Vec3 wall=center-Vec3{lodgeX,apron,lodgeZ};
        if(mat!=Cedar || std::fabs(n.y)>.01f ||
           (wall.z*n.z<2.84f && wall.x*n.x<3.99f)) {
            flatFace(center,u,w,mat,tint);
            return;
        }
        Vec3 up={0,1,0};
        Vec3 across=Cross(up,n)*(std::fabs(u.y)>.001f ? Length(w):Length(u));
        float half=std::fabs(u.y)+std::fabs(w.y);
        float lo=center.y-half,hi=center.y+half;
        constexpr float pitch=.19f,datum=apron+3.51f;
        for(int k=int(std::floor((lo-datum)/pitch));datum+k*pitch<hi;++k) {
            float y=datum+k*pitch;
            float crown=.029f+.009f*Hash21CPU(float(k),13);
            const float level[]={0,.027f,.087f,.158f,pitch};
            const float depth[]={0,.024f,crown,.023f,0};
            for(int j=0;j<4;++j) {
                float a=std::max(lo,y+level[j]),b=std::min(hi,y+level[j+1]);
                if(b-a<.00001f) continue;
                auto point=[&](float h) {
                    float f=(h-y-level[j])/(level[j+1]-level[j]);
                    return center+up*(h-center.y)+n*LerpF(depth[j],depth[j+1],f);
                };
                Vec3 p=point(a),q=point(b);
                flatFace((p+q)*.5f,across,(q-p)*.5f,mat,tint);
            }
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
    void chalet(std::vector<TerrainVertex>& panes) {
        auto local=[&](float x,float y,float z,float w,float h,float d,Material mat,float tint=1.f) {
            box({lodgeX+x,apron+y,lodgeZ+z},w,h,d,mat,tint);
        };
        auto P=[](float x,float y,float z){return Vec3{lodgeX+x,apron+y,lodgeZ+z};};
        // The pane is only in the transparent draw. Shadow maps and the
        // acceleration structure both see the actual opening and interior.
        auto pane=[&](Vec3 center,Vec3 normal,float width,float height) {
            Vec3 up={0,1,0},right=Cross(up,normal);
            for(int corner:{0,1,2,0,2,3}) {
                float u=(corner==1 || corner==2)?1.f:0.f,t=corner>=2?1.f:0.f;
                Vec3 pos=center+right*((u-.5f)*width)+up*((t-.5f)*height);
                panes.push_back({{pos.x,pos.y,pos.z},{normal.x,normal.y,normal.z},{u,t},{width,height}});
            }
        };
        // Openings are shared by all four jambs, the glass and mullions.
        auto frame=[&](Vec3 center,Vec3 normal,float width,float height,float trim) {
            auto part=[&](float x,float y,float w,float h,float depth,float d) {
                Vec3 pos=center+Cross({0,1,0},normal)*x+Vec3{0,y,0}+normal*d;
                if(normal.x==0) box(pos,w,h,depth,Trim);
                else box(pos,depth,h,w,Trim);
            };
            for(float sign:{-1.f,1.f}) {
                part(sign*(width+trim)*.5f,0,trim,height,.24f,-.07f);
                part(0,sign*(height+trim)*.5f,width+2*trim,trim,.24f,-.07f);
            }
            if(width>.7f) {
                part(0,0,.055f,height,.069f,.025f);
                part(0,0,width,.055f,.069f,.025f);
            }
            pane(center,normal,width,height);
        };
        local(0,0.11f,0,8.36f,.82f,5.96f,Masonry);
        local(0,2.01f,2.75f,8,3,.20f,Cedar);
        local(0,3.46f,0,7.64f,.10f,5.33f,Plank);
        // Split the front wall at both windows and at the door.
        for(float s:{-1.f,1.f}) {
            local(s*3.5225f,2.01f,-2.75f,.955f,3,.20f,Cedar);
            local(s*1.2625f,2.01f,-2.75f,1.145f,3,.20f,Cedar);
            local(s*2.44f,.9525f,-2.75f,1.21f,.885f,.20f,Cedar);
            local(s*2.44f,3.0575f,-2.75f,1.21f,.905f,.20f,Cedar);
            local(s*3.90f,.9375f,0,.20f,.855f,5.30f,Cedar);
            local(s*3.90f,3.0725f,0,.20f,.875f,5.30f,Cedar);
            local(s*3.90f,2,0,.20f,1.27f,1.80f,Cedar);
            for(float z:{-1.f,1.f})
                local(s*3.90f,2,z*2.295f,.20f,1.27f,.71f,Cedar);
        }
        local(0,3.1575f,-2.75f,1.38f,.705f,.20f,Cedar);
        // Separate gables leave an open loft behind the upper window.
        for(int i=0;i<12;++i) {
            float y=3.605f+i*.19f,w=8.0f-(i+.5f)*.65f,tint=.85f+.14f*Hash21CPU(i,7);
            local(0,y,2.745f,w,.19f,.2f,Cedar,tint);
            if(i>=2 && i<=6) {
                for(float s:{-1.f,1.f}) local(s*(w+.83f)*.25f,y,-2.745f,(w-.83f)*.5f,.19f,.2f,Cedar,tint);
            } else local(0,y,-2.745f,w,.19f,.2f,Cedar,tint);
        }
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
                local(s*4.06f,1.29f,z,.31f,.10f,1.34f,Plank);
                for(float edge:{-1.f,1.f})
                    local(s*3.63f,2,z+edge*.46f,.07f,1.53f,.29f,Linen);
            }
        }
        local(0,5.99f,0,.32f,.18f,7.86f,Metal);
        local(2.36f,5.16f,.92f,.78f,2.65f,.79f,Masonry);
        local(2.36f,6.52f,.92f,.98f,.15f,.99f,Slate);
        // Open flue. The transparent volume starts at its rim.
        Vec3 mouth=P(2.36f,6.885f,.92f);
        for(float sign:{-1.f,1.f}) {
            box(mouth+Vec3{sign*.22f,-.155f,0},.05f,.31f,.49f,Metal);
            box(mouth+Vec3{0,-.155f,sign*.22f},.39f,.31f,.05f,Metal);
        }
        auto window=[&](float x,float y,float size) {
            for(float side:{-1.f,1.f})
                local(x+side*size*.43f,y,-2.55f,size*.26f,size+.29f,.08f,Linen,.85f+.12f*side);
            local(x,y-size*.5f-.125f,-3.04f,size+.37f,.12f,.33f,Plank);
            for(float s:{-1.f,1.f}) {
                float edge=x+s*(size*.72f+.14f);
                float board=size*.13f;
                for(int j=-1;j<=1;++j)
                    local(edge+j*board,y,-2.93f,board-.008f,size+.08f,.095f,Shutter,.87f+.22f*Hash21CPU(edge,j));
                local(edge,y,-2.87f,size*.39f,size+.08f,.04f,Trim);
                for(float h:{-.34f,.34f})local(edge,y+h*size,-3.0f,size*.39f,.045f,.06f,Metal);
            }
        };
        window(-2.44f,2.00f,1.21f); window(2.44f,2.00f,1.21f); window(0,4.35f,.83f);
        // A glazed upper door panel, with solid stiles and rails.
        for(float s:{-1.f,1.f}) {
            local(s*.615f,1.66f,-2.92f,.15f,2.29f,.19f,Trim);
            local(s*.4225f,2.18f,-3.00f,.235f,.54f,.12f,Shutter);
        }
        local(0,1.21f,-2.96f,1.08f,1.40f,.06f,Trim);
        for(int j=0;j<6;++j)
            local((j-2.5f)*.18f,1.21f,-3.025f,.172f,1.40f,.07f,Shutter,.9f+.2f*Hash21CPU(j,3));
        for(float y:{.62f,1.84f})local(0,y,-3.075f,1.07f,.105f,.045f,Trim);
        local(0,2.6275f,-3.00f,1.08f,.355f,.12f,Shutter);
        for(const auto& g:glazing)
            frame(P(g.x,g.y,g.z),{g.nx,0,g.nz},g.width,g.height,g.trim);

        // A small front face bounds a depth-clipped smoke volume. UV holds
        // the inlet-relative position. Draw with the glass, outside the BLAS.
        for(int corner:{0,1,2,0,2,3}) {
            Vec3 q={(corner==1||corner==2)?-5.8f:2.4f,corner>=2?7.4f:-.8f,-2.f};
            Vec3 pos=mouth+q;
            panes.push_back({{pos.x,pos.y,pos.z},{0,0,-1},{q.x,q.y},{-1,q.z}});
        }

        // Tapered linen shades with dark metal caps, set back from the panes.
        auto shade=[&](float x,float y,float z,float radius) {
            Vec3 c=P(x,y,z);
            box(c+Vec3{0,.146f,0},radius*1.16f,.034f,radius*1.16f,Metal);
            for(int j=0;j<12;++j) {
                auto rim=[](int k) {
                    float a=float(k%12)*.52359878f;
                    return Vec3{std::cos(a),0,std::sin(a)};
                };
                Vec3 a=rim(j),b=rim(j+1),n=Normalize(a+b+Vec3{0,radius*2.7f,0});
                uint32_t first=uint32_t(v.size());
                for(int k=0;k<4;++k) {
                    Vec3 d=(k&1)?b:a;
                    Vec3 p=c+d*(k<2?radius:radius*.60f)+Vec3{0,k<2?-.14f:.14f,0};
                    vertex(p,n,float(j+(k&1))*.08f,k<2?0.f:.28f,Lamp,1);
                }
                idx.insert(idx.end(),{first,first+2,first+1,first+1,first+2,first+3});
            }
        };
        // Freestanding lamps, cabinets and shelving give the openings
        // several depth layers and an actual source for the warm light.
        for(float s:{-1.f,1.f}) {
            float x=s*2.44f-.32f;
            local(x,1.02f,-1.34f,1.1f,1,.62f,Trim);
            local(x,1.54f,-1.34f,1.21f,.09f,.69f,Plank);
            local(x+s*.36f,1.73f,-1.14f,.055f,.31f,.055f,Metal);
            shade(x+s*.36f,1.95f,-1.14f,.205f);
            for(float h:{1.23f,1.89f,2.55f}) {
                local(s*2,h,2.36f,2.90f,.084f,.43f,Plank);
                for(int j=0;j<10;j++) {
                    float q=Hash21CPU(j,h),height=.22f+.30f*q;
                    local(s*2-1.28f+j*.14f,h+.043f+height*.5f,2.34f,.12f,height,.28f,
                          j%3==0 ? Shutter : Cedar,.52f+.50f*q);
                }
            }
        }
        local(-.74f,4.98f,-.85f,.035f,.8f,.035f,Metal);
        shade(-.74f,4.46f,-.85f,.20f);
        local(1.34f,3.16f,.85f,.038f,.54f,.038f,Metal);
        shade(1.34f,2.76f,.85f,.26f);
        local(.38f,1.47f,-3.12f,.08f,.16f,.13f,Metal);
        local(0,.40f,-3.40f,8.64f,.24f,1.20f,Plank);
        for(int i=0;i<3;++i) local(0,.08f+.155f*i,-4.75f+.30f*i,1.92f,.18f,.31f,Masonry);
        for(float s:{-1.f,1.f}) {
            for(int i=0;i<=10;++i) local(s*(1.12f+i*.295f),.96f,-3.92f,.10f,.94f,.10f,Trim);
            local(s*2.60f,1.46f,-3.92f,3.20f,.14f,.18f,Plank);
            local(s*3.82f,1.91f,-3.64f,.18f,2.90f,.18f,Trim);
        }
    }
    // Scattered weathered slabs sit almost flush with the path. Fit the
    // perimeter to the terrain triangles and let soil cover parts of the rim.
    template<class Ground>
    void trailStones(Ground ground) {
        struct Slab {float z,offset,width,length;};
        constexpr Slab stones[]={
            {-16.3f,.29f,.30f,.19f},{-15.98f,.15f,.14f,.10f},
            {-13.3f,-.37f,.33f,.21f},{-12.86f,-.28f,.47f,.36f},
            {-12.74f,.17f,.25f,.19f},{-8.3f,.38f,.46f,.28f},
            {-4.6f,-.06f,.54f,.39f},{-4.1f,-.31f,.29f,.23f},
            {1.7f,.13f,.61f,.48f},{1.86f,-.36f,.28f,.18f},
            {5.14f,-.32f,.53f,.31f},{8.9f,.22f,.61f,.40f},
            {12.37f,-.21f,.54f,.34f},{12.81f,.24f,.49f,.31f},
            {13.77f,.12f,.72f,.39f},{14.31f,-.13f,.81f,.51f},
            {14.85f,.18f,.76f,.47f},{14.78f,-.46f,.38f,.33f},
            {15.33f,-.22f,.74f,.45f},{15.38f,.41f,.42f,.38f},
            {15.83f,.08f,.96f,.49f}
        };
        for(auto s:stones) {
            float x=pathX(s.z)+s.offset;
            float seed=Hash21CPU(s.z,23),yaw=(seed-.5f)*.7f;
            Vec3 up=TerrainNormalCPU(x,s.z);
            Vec3 center={x,ground(x,s.z),s.z};
            float height=.011f+.016f*Hash21CPU(16,x);
            auto add=[&](Vec3 p,Vec3 n,float value) {
                return vertex(p,n,p.x,p.z,Flagstone,value*(.88f+.22f*seed));
            };
            uint32_t hub=add(center+Vec3{0,height,0},up,1);
            constexpr uint32_t sides=10;
            for(uint32_t k=0;k<sides;++k) {
                float a=(k+.55f*Hash21CPU(float(k),x))*6.2831853f/sides;
                float r=.41f+.14f*Hash21CPU(s.z,float(k));
                float u=std::cos(a)*s.width*r,w=-std::sin(a)*s.length*r;
                Vec3 delta={u*std::cos(yaw)-w*std::sin(yaw),0,u*std::sin(yaw)+w*std::cos(yaw)};
                Vec3 side=Normalize(delta);
                Vec3 top=center+delta*.72f,rim=center+delta;
                float chip=Hash21CPU(x+float(k),s.z);
                top.y=ground(top.x,top.z)+height*(.35f+.63f*chip);
                rim.y=ground(rim.x,rim.z)-.006f-.018f*chip;
                add(top,Normalize(up+side*.11f),.92f);
                add(rim,Normalize(up+side*.46f),.65f);
            }
            for(uint32_t k=0;k<sides;++k) {
                uint32_t a=hub+1+2*k,b=hub+1+2*((k+1)%sides);
                idx.insert(idx.end(),{hub,a,b,a,a+1,b,b,a+1,b+1});
            }
        }
    }
    // A hanging rope follows a catenary between equal-height holes in
    // adjacent posts. Sink the end rings into the wood to hide the cuts.
    void dockRope(float left,float right,float z,float tension) {
        constexpr int spans=14, sides=8;
        constexpr float radius=.033f, anchor=1.16f;
        const float half=.5f*(right-left)-.075f;
        const float mid=.5f*(right+left);
        const float end=std::cosh(half/tension);
        for(int i=0;i<=spans;++i) {
            float x=half*(2.f*i/spans-1.f);
            float slope=std::sinh(x/tension);
            Vec3 center={mid+x,anchor+tension*(std::cosh(x/tension)-end),z};
            Vec3 up=Normalize({-slope,1,0});
            float arc=tension*slope;
            for(int j=0;j<=sides;++j) {
                float turn=float(j)/sides, a=turn*6.2831853f;
                Vec3 n=up*std::cos(a)+Vec3{0,0,std::sin(a)};
                uint32_t k=vertex(center+n*radius,n,arc,turn,Rope,1.f);
                if(i && j) {
                    uint32_t prev=k-(sides+1);
                    idx.insert(idx.end(),{prev-1,prev,k,prev-1,k,k-1});
                }
            }
        }
    }
    void landing() {
        for(int i=0;i<43;++i) {
            float x=3.12f+i*.244f;
            box({x,.664f,16},.234f,.114f,1.96f,Plank,.71f+.43f*Hash21CPU(i,2.7f));
        }
        for(float s:{-1.f,1.f}) {
            box({8.24f,.46f,16+s*.74f},10.53f,.29f,.16f,Trim);
            constexpr float spacing=1.94f;
            for(int j=0;j<=5;++j) {
                float x=3.4f+j*spacing,z=16+s*1.04f;
                if(j) dockRope(x-spacing,x,z,1.77f+.66f*Hash21CPU(j,3+s));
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
