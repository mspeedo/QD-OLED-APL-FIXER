#pragma once
// Calibrated 16:9 layout. Landmark coordinates are converted to metres
// during mesh generation. No reference image or projection texture is used.
namespace twilight {
constexpr float focal = 1080.f, height = 2.2f;
inline Vec3 at(float x, float y, float z) {
    return {(x-768.f)*z/focal, height+(432.f-y)*z/focal, z};
}
inline void camera(int mode, float t, Vec3& eye, Vec3& target) {
    eye={0,height,0};
    if(mode!=1){
        float a=t*.24f;
        eye=eye+Vec3{1.23f*std::sin(a),.19f*std::sin(2*a),.57f*(1-std::cos(a))};
    }
    target={0,height,22.f};
}

enum Surface { Ring, Mountain, Bank, Wood, Glass, Stone, Boat, Balloon, Leaves, Grass,
    Lake, Sky, Roof, Masonry, Bark, Petals, Lamp, Needles, Metal, Basket, Flame, Planks, Door, DistantPine,
    VillageWall, VillageRoof, VillageLight, Canopy, Sward };
struct Mesh {
    std::vector<TerrainVertex>& verts;
    std::vector<uint32_t>& ids;
    uint32_t seed=32749;
    float rand01(){ seed=1664525u*seed+1013904223u; return (seed>>8)*(1.f/16777216.f); }
    static constexpr float tau=6.28318530718f;
    uint32_t vertex(Vec3 p, Vec3 n, Surface m, float k=1) {
        auto id=uint32_t(verts.size());
        verts.push_back({{p.x,p.y,p.z},{n.x,n.y,n.z},{0,0},{float(m),k}});
        return id;
    }
    void quad(Vec3 a,Vec3 b,Vec3 c,Vec3 d,Surface m,float k=1){
        auto n=Normalize(Cross(b-a,d-a));
        uint32_t i=vertex(a,n,m,k);
        vertex(b,n,m,k);vertex(c,n,m,k);vertex(d,n,m,k);
        ids.insert(ids.end(),{i,i+1,i+2,i,i+2,i+3});
    }
    void panel(float x,float y,float x1,float y1,float z,Surface m,float k=1){
        quad(at(x,y,z),at(x1,y,z),at(x1,y1,z),at(x,y1,z),m,k);
    }
    void tube(Vec3 a,Vec3 b,float ra,float rb,Surface m,int sides=8) {
        Vec3 w=Normalize(b-a);
        Vec3 u=Normalize(Cross(w,std::abs(w.z)<.87f?Vec3{0,0,1}:Vec3{0,1,0}));
        Vec3 v=Cross(w,u);
        uint32_t base=uint32_t(verts.size());
        for(int i=0;i<sides;i++){
            float angle=tau*i/sides;
            Vec3 n=u*std::cos(angle)+v*std::sin(angle);
            vertex(a+n*ra,n,m); vertex(b+n*rb,n,m);
            uint32_t s=base+i*2,t=base+((i+1)%sides)*2;
            ids.insert(ids.end(),{s,t,t+1,s,t+1,s+1});
            if(i>0 && i<sides-1)ids.insert(ids.end(),{base,s,t,base+1,t+1,s+1});
        }
    }
    void beam(float x,float y,float x1,float y1,float z,float radius,Surface m=Wood){
        tube(at(x,y,z),at(x1,y1,z),radius*z/focal,radius*z/focal,m);
    }
    // A solid extrusion: front and rear rectangles are specified separately
    // because both the house and the jetty are oblique to the optical axis.
    void block(float x,float y,float X,float Y,float z,float dx,float dy,float rear,Surface m){
        Vec3 a=at(x,y,z),b=at(X,y,z),c=at(X,Y,z),d=at(x,Y,z);
        Vec3 e=at(x+dx,y+dy,rear),f=at(X+dx,y+dy,rear);
        Vec3 g=at(X+dx,Y+dy,rear),h=at(x+dx,Y+dy,rear);
        quad(a,b,c,d,m);quad(e,f,g,h,m);quad(a,b,f,e,m);quad(d,c,g,h,m);
        quad(a,d,h,e,m);quad(b,c,g,f,m);
    }
    void oval(float x,float y,float z,float rx,float ry,float rz,Surface m,int rings=10,int sides=18){
        Vec3 p=at(x,y,z);
        uint32_t base=uint32_t(verts.size());
        bool boulder=m==Stone && rx>=34;
        if(boulder){
            // Preserve the smaller stones' positions when changing tessellation.
            for(int i=0;i<(rings+1)*sides;i++)rand01();
            rings=24;sides=44;
        }
        for(int j=0;j<=rings;++j){
            float a=(float(j)/rings-.5f)*tau*.5f;
            for(int i=0;i<sides;i++){
                float b=tau*i/sides;
                Vec3 n={std::cos(a)*std::cos(b),std::sin(a),std::cos(a)*std::sin(b)};
                float s=1;
                if(boulder){
                    // Weathered facets with broad fracture planes and a sloping cap.
                    if(!j || j==rings)n={0,j?1.f:-1.f,0};
                    float u=n.x+.47f*n.z,v=n.y-.34f*n.z;
                    float mass=FbmCPU(x+u*1.72f,z+v*1.84f,4);
                    float joint=std::abs(Noise2DCPU(x+u*3,z+v*2)-.5f);
                    s=.93f+.32f*(mass-.46f)+.10f*std::min(.4f,joint*3);
                    Vec3 q=n*s;
                    q.y=std::min(q.y,.78f+.16f*q.x*std::sin(x)-.14f*q.z);
                    q.x=ClampF(q.x,-.84f+.17f*q.y,.88f-.28f*q.y);
                    q.y+=.13f*q.x*std::cos(z)+.014f*std::sin(17*u+13*v);
                    uint32_t id=vertex(p+Vec3{q.x*rx*z/focal,q.y*ry*z/focal,q.z*rz},n,m);
                    verts[id].uv[0]=1-SmoothstepF(.005f,.06f,joint);
                }else if(m==Stone){
                    s=.85f+.25f*rand01();
                    n.y=std::copysign(std::pow(std::abs(n.y),.77f),n.y);
                    n.x+=n.y*.18f*std::sin(x);
                }
                if(m==Stone && (j==0||j==rings))s=1;
                if(!boulder)vertex(p+Vec3{n.x*rx*z/focal,n.y*ry*z/focal,n.z*rz}*s,n,m);
                if(j){
                    auto l=base+(j-1)*sides+i,r=base+(j-1)*sides+(i+1)%sides;
                    uint32_t k=sides;
                    ids.insert(ids.end(),{l,r,r+k,l,r+k,l+k});
                }
            }
        }
    }
    void lantern(float x,float y,float z,float scale){
        float r=.081f*scale;
        Vec3 center=at(x,y,z),u={0,r,0};
        tube(center-u*1.04f,center+u,r*.72f,r*.83f,Lamp,8);
        tube(center-u*1.28f,center-u*1.04f,r*.93f,r,Metal,8);
        tube(center+u,center+u*1.54f,r*1.18f,r*.39f,Metal,8);
        tube(center+u*1.5f,center+u*1.82f,r*.33f,r*.24f,Metal,8);
        for(int i=0;i<5;i++){
            float a=i*tau/5;
            Vec3 v={r*std::cos(a),0,r*std::sin(a)};
            tube(center+v*.78f-u,center+v*.92f+u,r*.069f,r*.069f,Metal,5);
        }
    }
    void house(){
        // All architectural components share the same rigid, metric frame.
        // Match the existing reference composition without screen-aligned
        // windows, door, furniture or skewed rectangular extrusions.
        const Vec3 origin={5.94f,.87f,22.f};
        const Vec3 right={.8660254f,0,-.5f},back={.5f,0,.8660254f};
        auto pt=[&](float x,float y,float z){return origin+right*x+Vec3{0,y,0}+back*z;};
        auto solid=[&](float x,float y,float z,float X,float Y,float Z,Surface m,float k=1.f){
            Vec3 a=pt(x,y,z),b=pt(X,y,z),c=pt(X,Y,z),d=pt(x,Y,z);
            Vec3 e=pt(x,y,Z),f=pt(X,y,Z),g=pt(X,Y,Z),h=pt(x,Y,Z);
            quad(a,d,c,b,m,k);quad(e,f,g,h,m,k);quad(a,b,f,e,m,k);
            quad(d,h,g,c,m,k);quad(a,e,h,d,m,k);quad(b,c,g,f,m,k);
        };
        auto bar=[&](float x,float y,float z,float X,float Y,float Z,float r,Surface m=Wood){
            tube(pt(x,y,z),pt(X,Y,Z),r,r,m,6);
        };
        constexpr float w=2.58f,d=6.9f,h=2.85f,peak=5.28f;
        solid(-w-.14f,-.36f,-.15f,w+.14f,.08f,d+.12f,Masonry);
        solid(-w,0,0,w,h,d,Wood);
        quad(pt(-w,h,0),pt(0,peak,0),pt(w,h,0),pt(0,h,0),Wood);
        quad(pt(w,h,d),pt(0,peak,d),pt(-w,h,d),pt(0,h,d),Wood);
        for(float s:{-1.f,1.f}){
            quad(pt(s*(w+.25f),h-.10f,-.37f),pt(0,peak+.10f,-.37f),
                 pt(0,peak+.10f,d+.40f),pt(s*(w+.25f),h-.10f,d+.40f),Roof);
            bar(s*(w+.25f),h-.10f,-.40f,0,peak+.10f,-.40f,.075f);
            for(int j=1;j<17;j++){
                float a=j/17.f;
                bar(s*(w+.25f)*a,LerpF(peak+.10f,h-.10f,a),-.37f,
                    s*(w+.25f)*a,LerpF(peak+.10f,h-.10f,a),d+.40f,.025f,Roof);
            }
        }
        // Real solid trim surrounds the inset glazing in either wall plane.
        auto window=[&](float u,float v,float width,float height,int cols,bool side=false){
            auto face=[&](float a,float b,float depth){return side?pt(w+depth,b,a):pt(a,b,-depth);};
            auto trim=[&](float a,float b,float A,float B,float inset,float out,Surface m){
                Vec3 p=face(a,b,inset),q=face(A,b,inset),r=face(A,B,inset),s=face(a,B,inset);
                Vec3 P=face(a,b,out),Q=face(A,b,out),R=face(A,B,out),S=face(a,B,out);
                quad(P,Q,R,S,m);quad(p,q,Q,P,m);quad(q,r,R,Q,m);quad(r,s,S,R,m);quad(s,p,P,S,m);
            };
            quad(face(u,v,.017f),face(u+width,v,.017f),face(u+width,v+height,.017f),face(u,v+height,.017f),Glass);
            float f=.055f;
            trim(u-f,v-f,u+width+f,v,.008f,.108f,Wood);
            trim(u-f,v+height,u+width+f,v+height+f,.008f,.088f,Wood);
            trim(u-f,v,u,v+height,.008f,.088f,Wood);
            trim(u+width,v,u+width+f,v+height,.008f,.088f,Wood);
            for(int i=1;i<cols;i++){
                float a=u+width*i/cols;
                trim(a-.020f,v,a+.020f,v+height,.018f,.067f,Wood);
            }
            trim(u,v+height*.51f-.020f,u+width,v+height*.51f+.020f,.018f,.067f,Wood);
        };
        window(-.38f,3.54f,.53f,.78f,2);
        window(-.57f,1.10f,.66f,1.06f,2);
        window(.40f,1.10f,1.05f,1.06f,3);
        window(3.55f,1.11f,.86f,1.08f,3,true);
        // Door leaf and trim share the front wall normal.
        solid(-1.78f,.08f,-.075f,-.96f,2.14f,-.011f,Door);
        for(float x:{-1.83f,-.96f})solid(x,.035f,-.13f,x+.065f,2.21f,-.004f,Wood);
        solid(-1.83f,2.14f,-.13f,-.895f,2.21f,-.004f,Wood);
        solid(-1.83f,.035f,-.13f,-.895f,.11f,-.004f,Wood);
        quad(pt(-1.65f,1.53f,-.084f),pt(-1.08f,1.53f,-.084f),
             pt(-1.08f,1.98f,-.084f),pt(-1.65f,1.98f,-.084f),Glass);
        for(float x:{-1.65f,-1.365f,-1.08f})solid(x-.018f,1.51f,-.12f,x+.018f,2.0f,-.079f,Wood);
        for(float y:{1.51f,1.98f})solid(-1.67f,y,-.12f,-1.06f,y+.035f,-.079f,Wood);
        bar(-1.08f,1.02f,-.11f,-.95f,1.02f,-.18f,.022f,Metal);
        for(int j=0;j<20;j++){
            float x=-w+.13f+j*.25f;
            float top=peak-(peak-h)*std::abs(x)/w;
            if(top>h+.12f && (x<-.45f || x>.22f))
                solid(x,h,-.052f,x+.044f,top-.08f,-.008f,Wood);
        }
        // Level veranda, real sloping roof and vertical support posts.
        constexpr float left=-3.13f,rightEdge=2.95f,front=-3.20f;
        solid(left,-.17f,front,rightEdge,.045f,.045f,Planks);
        quad(pt(left-.14f,2.47f,front-.16f),pt(rightEdge+.14f,2.47f,front-.16f),
             pt(rightEdge+.14f,3.05f,.13f),pt(left-.14f,3.05f,.13f),Roof);
        bar(left-.14f,2.43f,front-.16f,rightEdge+.14f,2.43f,front-.16f,.10f);
        for(int j=0;j<16;j++){
            float x=left+(rightEdge-left)*j/15.f;
            bar(x,2.38f,front,x,2.99f,.09f,.045f);
        }
        for(float x:{left+.12f,-1.20f,1.02f,rightEdge-.12f}){
            solid(x-.095f,.04f,front+.04f,x+.095f,2.43f,front+.23f,Wood);
            bar(x,2.02f,front+.14f,x+.40f,2.43f,front+.14f,.047f);
            solid(x-.13f,-.30f,front,x+.13f,.06f,front+.27f,Masonry);
        }
        for(int bay=0;bay<2;bay++){
            float a=bay? .75f:left+.13f,b=bay?rightEdge-.13f:-1.55f;
            bar(a,.85f,front+.12f,b,.85f,front+.12f,.050f);
            bar(a,.20f,front+.12f,b,.20f,front+.12f,.031f);
            for(int j=0;j<10;j++){
                float x=LerpF(a,b,j/9.f);
                bar(x,.20f,front+.12f,x,.83f,front+.12f,.026f);
            }
        }
        for(int j=0;j<4;j++){
            float z=front-.26f*(j+1);
            solid(-1.48f-.08f*j,-.19f-.17f*j,z,.69f+.08f*j,.03f-.17f*j,z+.30f,Planks);
        }
        // Four independent chair legs, horizontal slatted seat and tilted backrest.
        const float cx=-.58f,cz=-2.05f,cs=.98480775f,sn=.17364818f;
        auto chair=[&](float x,float y,float z){return pt(cx+cs*x-sn*z,.045f+y,cz+sn*x+cs*z);};
        for(float x:{-.235f,.235f})for(float z:{-.20f,.22f}){
            tube(chair(x,0,z),chair(x,.45f,z),.032f,.028f,Wood,6);
            if(z>0)tube(chair(x,.45f,z),chair(x,.94f,z+.115f),.029f,.024f,Wood,6);
        }
        for(int j=0;j<6;j++){
            float x=-.255f+j*.088f;
            quad(chair(x,.465f,-.235f),chair(x+.080f,.465f,-.235f),
                 chair(x+.080f,.465f,.255f),chair(x,.465f,.255f),Wood);
            quad(chair(x,.435f,-.235f),chair(x+.080f,.435f,-.235f),
                 chair(x+.080f,.465f,-.235f),chair(x,.465f,-.235f),Wood);
        }
        for(float y:{.61f,.80f,.94f}){
            float z=.22f+(y-.45f)*.235f;
            quad(chair(-.265f,y-.05f,z),chair(.265f,y-.05f,z),
                 chair(.265f,y+.036f,z+.02f),chair(-.265f,y+.036f,z+.02f),Wood);
        }
        for(float z:{-.20f,.22f})tube(chair(-.235f,.17f,z),chair(.235f,.17f,z),.023f,.023f,Wood,5);
        for(float x:{-.235f,.235f})tube(chair(x,.17f,-.20f),chair(x,.17f,.22f),.023f,.023f,Wood,5);
        // Chimney, projecting cap, masonry courses and porch lamp.
        solid(2.42f,-.20f,-2.36f,3.04f,4.52f,-1.68f,Masonry);
        solid(2.34f,4.49f,-2.44f,3.12f,4.66f,-1.60f,Masonry);
        solid(2.33f,-.30f,-2.44f,3.13f,.09f,-1.60f,Masonry);
        for(int j=0;j<24;j++){
            float y=.11f+j*.18f;
            solid(2.41f,y,-2.38f,3.05f,y+.15f,-1.66f,Masonry);
        }
        Vec3 lamp=pt(-2.10f,1.86f,-.22f);
        lantern(768+lamp.x*focal/lamp.z,432+(height-lamp.y)*focal/lamp.z,lamp.z,1.22f);
        bar(-2.10f,2.13f,-.08f,-2.10f,1.96f,-.22f,.022f,Metal);
        for(int j=0;j<4;j++)for(int i=0;i<8-j;i++)
            bar(w+.10f+i*.12f,.14f+j*.13f,1.23f+j*.035f,w+.10f+i*.12f,.14f+j*.13f,1.85f,.060f);
    }
    void pier(){
        block(388,528,818,544,15.8f,33,-7,18.3f,Planks);
        for(int j=0;j<44;j++){
            float x=390+j*9.8f;
            quad(at(x,527,15.8f),at(x+9.3f,527,15.8f),at(x+40,519,18.3f),at(x+31,519,18.3f),Planks);
        }
        for(float x:{396.f,429.f,501.f,529.f,541.f,565.f,604.f,617.f,687.f,746.f,775.f}){
            bool nearSide=x==396||x==501||x==565||x==617||x==775;
            float z=nearSide?15.7f:18.4f;
            bool lampPost=x==396||x==617;
            beam(x,lampPost?515.f:nearSide?506.f:495.f,x,592,z,nearSide?8.f:6.f);
            for(int j=0;j<4;j++)beam(x-7,518+j*2.f,x+7,519+j*2.f,z-.13f,.85f);
        }
        beam(744,401,744,532,16.3f,4.8f);beam(707,405,749,409,16.2f,3.8f);
        beam(723,407,744,437,16.2f,2.4f);beam(714,405,714,425,16.2f,.85f);
        for(Vec3 l:{Vec3{398,508,15.6f},Vec3{618,510,15.6f},Vec3{714,434,16.1f}}){
            lantern(l.x,l.y,l.z-.12f,1.12f);
        }
        // Tapered coopered barrel with iron hoops.
        Vec3 cask=at(723,525,17.41f);
        Vec3 up={0,1,0};
        tube(cask,cask+up*.26f,.204f,.236f,Wood,16);
        tube(cask+up*.26f,cask+up*.54f,.236f,.204f,Wood,16);
        for(float h:{.03f,.14f,.39f,.50f}){
            float r=.249f-.12f*std::abs(h-.26f);
            tube(cask+up*h,cask+up*(h+.021f),r,r,Metal,16);
        }
        for(int j=0;j<2;j++){
            // Rope tails have a short catenary-like sag at the tie points.
            Vec3 a=at(j?775:617,517,15.57f),b=at(j?756:616,j?561:552,14.85f);
            auto rope=[&](float t){return a+(b-a)*t-Vec3{0,.43f*t*(1-t),0};};
            for(int i=0;i<14;i++)tube(rope(i/14.f),rope((i+1)/14.f),.013f,.013f,Planks,5);
        }
        auto ring=[](float a){return at(529+15*std::cos(a),544+18*std::sin(a),15.39f);};
        for(int j=0;j<32;j++)tube(ring(j*tau/32),ring((j+1)*tau/32),.059f,.059f,(j%8<2)?Planks:Ring);
        // Lapstrake dinghy, hollow all the way to the keel. Sheer rises
        // towards each end. The inner rim and thwarts move with the hull.
        auto hull=[](float a,float h){
            float s=std::sin(a),c=std::cos(a);
            float z=14.85f+.79f*s*(1-.46f*h);
            Vec3 p=at(685+74*c*(1-.13f*h),559+6*c-4*c*c+32*h,z);
            p.y+=s*.095f;
            return p;
        };
        for(int j=0;j<56;j++){
            float a=j*tau/56,b=(j+1)*tau/56;
            for(int i=0;i<5;i++){
                float h=i*.2f;
                quad(hull(a,h),hull(b,h),hull(b,h+.2f),hull(a,h+.2f),Boat);
                tube(hull(a,h),hull(b,h),i?.009f:.024f,i?.009f:.024f,Boat,5);
            }
            quad(hull(a,1),hull(b,1),at(685,591,14.85f),at(685,591,14.85f),Boat);
        }
        for(float x:{644.f,686.f,727.f})block(x-3,565,x+4,569,14.24f,2,-13,15.42f,Boat);
    }
    void aerostat(){
        // Gored envelope, skirt, burner, suspension and basket.
        constexpr float depth=122;
        constexpr int slices=96;
        const Vec2 profile[]={{95,.2f},{97,18},{104,34},{116,45},{130,50},{144,50},
                              {158,45},{172,35},{187,20},{195,14},{199,11}};
        uint32_t first=uint32_t(verts.size());
        for(int j=0;j<11;j++)for(int i=0;i<slices;i++){
            float a=i*tau/slices;
            float r=profile[j].y*depth/focal*(.99f-.013f*std::cos(16*a));
            Vec3 n={std::cos(a),0,std::sin(a)};
            vertex(at(396,profile[j].x,depth)+n*r,
                   Normalize(n+Vec3{0,(142.f-profile[j].x)*.023f,0}),Balloon);
            verts.back().uv[0]=float(i)/slices;
            verts.back().uv[1]=(profile[j].x-95.f)*.01f;
            if(j){
                auto l=first+(j-1)*slices+i,rgt=first+(j-1)*slices+(i+1)%slices;
                ids.insert(ids.end(),{l,rgt,rgt+slices,l,rgt+slices,l+slices});
            }
        }
        for(float s:{-1.f,1.f})beam(396+10*s,198,396+6*s,218,depth,.52f,Basket);
        block(389,214,405,225,121,1,-1,123,Basket);
        oval(396,201,122,4,5,.25f,Flame);
    }
    // The village, trees and ground all sample the same triangulated slope.
    struct Range {
        int nx,nz;
        float start,end;
        uint32_t first;
    };
    float ground(const Range& r,float x,float z) const {
        float col=ClampF((x/z+1.32f)*r.nx/2.64f,0.f,r.nx-.001f);
        float row=ClampF((z-r.start)*r.nz/(r.end-r.start),0.f,r.nz-.001f);
        int i=int(col),j=int(row);
        uint32_t a=r.first+j*(r.nx+1)+i,b=a+r.nx+1;
        float v=row-j,u=col-i;
        // Correct for the widening grid cells as z increases.
        float nextZ=r.start+(j+1)*(r.end-r.start)/r.nz;
        float split=v*nextZ/z;
        auto y=[&](uint32_t k){return verts[k].pos[1];};
        if(u<=split) return (1-v)*y(a)+v*LerpF(y(b),y(b+1),u/std::max(split,.00001f));
        return v*y(b+1)+(1-v)*LerpF(y(a),y(a+1),(u-split)/(1-split));
    }
    struct Lot { float x,z,r,w,d,c,s; };
    static bool occupied(const std::vector<Lot>& lots,float x,float z,float radius){
        for(const auto& l:lots){
            float dx=x-l.x,dz=z-l.z;
            if(dx*dx+dz*dz<(l.r+radius)*(l.r+radius))return true;
        }
        return false;
    }
    void chalet(Vec3 p,float yaw,float w,float d,float h,bool chapel=false){
        Vec3 right={std::cos(yaw),0,std::sin(yaw)},back={-right.z,0,right.x};
        auto pt=[&](float x,float y,float z){return p+right*x+Vec3{0,y,0}+back*z;};
        float peak=h+(chapel?.39f:w*(.56f+.42f*rand01()));
        float plaster=chapel?1.8f:.45f+.74f*rand01();
        float tiles=rand01();
        for(float s:{-1.f,1.f}){
            float e=s*w,g=s*d;
            // Store height above the foundation and distance from the eaves.
            uint32_t wallStart=uint32_t(verts.size());
            quad(pt(-w,-.32f,g),pt(w,-.32f,g),pt(w,h,g),pt(-w,h,g),VillageWall,plaster);
            quad(pt(e,-.32f,-d),pt(e,-.32f,d),pt(e,h,d),pt(e,h,-d),VillageWall,plaster*.81f);
            for(uint32_t l=0;l<8;l++){
                auto& v=verts[wallStart+l];
                v.uv[0]=l%4>=2?h:-.32f;
                v.uv[1]=h;
            }
            quad(pt(-w,h,g),pt(w,h,g),pt(0,peak,g),pt(0,peak,g),VillageWall,plaster*.76f);
            for(uint32_t l=8;l<12;l++){
                auto& v=verts[wallStart+l];
                v.uv[0]=l>=10?peak:h;
                v.uv[1]=peak;
            }
            float edge=e*1.21f;
            quad(pt(edge,h-.04f,-d-.09f),pt(edge,h-.04f,d+.09f),
                 pt(0,peak+.03f,d+.09f),pt(0,peak+.03f,-d-.09f),VillageRoof,tiles);
            if(s<0)tube(pt(-w,h,g-.014f),pt(w,h,g-.014f),.018f,.018f,Wood,4);
        }
        // Regular sills on each storey, but with independent room occupancy.
        int floors=h>.58f?2:1;
        float glow=chapel?1.64f:.49f+1.06f*rand01();
        float sideSign=Dot(p,right)<0?1.f:-1.f;
        float frontSign=Dot(p,back)<0?1.f:-1.f;
        float front=frontSign*d;
        auto facade=[&](float u,float y,float offset,bool side){
            return side?pt(sideSign*(w+offset),y,u):pt(u,y,frontSign*(d+offset));
        };
        auto faceRect=[&](float u,float y,float U,float Y,float offset,bool side,Surface m,float tint){
            quad(facade(u,y,offset,side),facade(U,y,offset,side),
                 facade(U,Y,offset,side),facade(u,Y,offset,side),m,tint);
        };
        auto frame=[&](float u,float y,float r,float halfH,bool side,bool lit,float glow){
            float f=std::min(.015f,r*.27f);
            faceRect(u-r-f,y-halfH-f,u+r+f,y+halfH+f,.006f,side,VillageRoof,.15f);
            faceRect(u-r,y-halfH,u+r,y+halfH,.011f,side,lit?VillageLight:VillageRoof,lit?glow:.075f);
            // Outward frame, pane divider and sill use the exact same wall plane.
            for(float x:{u-r-f,u+r})faceRect(x,y-halfH-f,x+f,y+halfH+f,.026f,side,VillageRoof,.34f);
            for(float b:{y-halfH-f,y+halfH})faceRect(u-r-f,b,u+r+f,b+f,.027f,side,VillageRoof,.34f);
            faceRect(u-.0045f,y-halfH,u+.0045f,y+halfH,.025f,side,VillageRoof,.14f);
            faceRect(u-r-f*1.6f,y-halfH-f*1.5f,u+r+f*1.6f,y-halfH-f*.45f,.039f,side,VillageRoof,.48f);
            quad(facade(u-r-f*1.6f,y-halfH-f*.45f,.005f,side),
                 facade(u+r+f*1.6f,y-halfH-f*.45f,.005f,side),
                 facade(u+r+f*1.6f,y-halfH-f*.45f,.039f,side),
                 facade(u-r-f*1.6f,y-halfH-f*.45f,.039f,side),VillageRoof,.48f);
        };
        float doorW=std::min(.052f,w*.16f),doorH=std::min(.213f,h*.58f);
        faceRect(-doorW,-.025f,doorW,doorH,.014f,false,VillageRoof,.17f);
        if(!chapel && h>.51f){
            for(float b:{.25f,.35f})tube(pt(-w,b,front+.08f*frontSign),pt(w,b,front+.08f*frontSign),.016f,.016f,Wood,4);
            for(int j=-2;j<=2;j++)tube(pt(j*w*.49f,.25f,front+.08f*frontSign),pt(j*w*.49f,.35f,front+.08f*frontSign),.011f,.011f,Wood,3);
        }
        for(int j=0;j<floors;j++){
            float y=h*(j+.56f)/floors,r=.043f+.015f*rand01();
            for(float s:{-1.f,1.f}){
                float halfH=std::min(.067f,h/floors*.23f);
                bool frontLit=rand01()<.76f || chapel;
                frame(w*.53f*s,y,std::min(r,w*.18f),halfH,false,frontLit,glow);
                bool sideLit=rand01()<.65f || chapel;
                frame(d*s*.49f,y,std::min(r,d*.18f),halfH,true,sideLit,.7f*glow);
            }
        }
        if(!chapel){
            if(rand01()<.67f)tube(pt(-w*.54f,h,0),pt(-w*.54f,peak+.12f,0),.064f,.061f,Masonry,4);
            if(rand01()<.38f)frame(0,h+std::min(.057f,(peak-h)*.35f),std::min(.036f,w*.14f),std::min(.038f,(peak-h)*.18f),false,true,.58f*glow);
            return;
        }
        // Belfry on the lake side, with a projecting cornice and slate spire.
        Vec3 b=pt(0,0,-d);
        for(float s:{-1.f,1.f}){
            float e=s*.185f;
            quad(pt(e,-.16f,-d-.2f),pt(e,-.16f,-d+.2f),pt(e,1.14f,-d+.2f),pt(e,1.14f,-d-.2f),VillageWall,2.4f);
            quad(pt(-.185f,-.16f,-d+e),pt(.185f,-.16f,-d+e),pt(.185f,1.14f,-d+e),pt(-.185f,1.14f,-d+e),VillageWall,2.6f);
            float x=.088f*s;
            quad(pt(x-.036f,.81f,-d-.22f),pt(x+.036f,.81f,-d-.22f),
                 pt(x+.036f,1.06f,-d-.22f),pt(x-.036f,1.06f,-d-.22f),VillageLight,2.4f);
        }
        tube(b+Vec3{0,1.13f,0},b+Vec3{0,1.19f,0},.28f,.28f,Masonry,8);
        tube(b+Vec3{0,1.19f,0},b+Vec3{0,1.71f,0},.29f,.018f,Roof,8);
    }
    void village(const Range& valley,std::vector<Lot>& lots){
        auto build=[&](float x,float z,float yaw,float scale,bool church){
            scale*=.81f;
            float w=church?.52f:scale*(.29f+.23f*rand01());
            float d=church?.71f:scale*(.34f+.24f*rand01());
            float radius=std::sqrt(w*w+d*d);
            float y=ground(valley,x,z);
            if(y<.115f || occupied(lots,x,z,radius+.12f))return;
            float grade=std::abs(ground(valley,x+w,z)-ground(valley,x-w,z))
                       +std::abs(ground(valley,x,z+d)-ground(valley,x,z-d));
            if(!church && grade>.36f)return;
            lots.push_back({x,z,radius,w,d,std::cos(yaw),std::sin(yaw)});
            chalet({x,y,z},yaw,w,d,church?.49f:scale*(.29f+.14f*rand01()+(rand01()<.24f?.23f:0)),church);
        };
        build(-36.27f,68.6f,.37f,1,true);
        // Small settlements on a winding waterfront road and elevated lanes.
        for(Vec3 group:{Vec3{-57,62,7},Vec3{-43,59,5},Vec3{-35.7f,58.4f,5.4f},
                        Vec3{-36,67.1f,5.2f},Vec3{-26.6f,61.1f,3.8f},Vec3{-21,68.7f,4.3f},
                        Vec3{-16.9f,58.8f,2.9f},Vec3{-10,63.4f,3.6f},Vec3{-5.7f,59.7f,1.8f}}){
            for(int side:{-1,1}){
                for(float dx=-group.z+rand01();dx<group.z;dx+=1.38f+rand01()*.87f){
                    float x=group.x+dx;
                    float z=group.y+.77f*std::sin(.46f*x)+side*(.91f+.33f*rand01());
                    float yaw=.34f*std::cos(.46f*x)+.44f*(rand01()-.5f);
                    if(rand01()<.28f)yaw+=1.57f;
                    build(x,z,yaw,.74f+.43f*rand01(),false);
                }
            }
        }
        for(int i=0;i<13;i++){
            float x=-43.f+i*2.35f+.81f*std::sin(i*4.87f),z=56.95f+.51f*std::sin(x*.73f);
            if(i==6 || i==10 || i==11)continue;
            float y=ground(valley,x,z);
            if(y<.06f || occupied(lots,x,z,.14f))continue;
            tube({x,y-.08f,z},{x,y+.22f,z},.02f,.017f,Metal,4);
            tube({x,y+.22f,z},{x,y+.294f,z},.039f,.046f,VillageLight,5);
        }
    }
    // Detailed radial branch skirts around the village.
    void spruce(Vec3 base,float h,float tint){
        constexpr int tiers=3,sides=6;
        float width=h*(.166f+.135f*rand01()),turn=tau*rand01();
        Vec3 lean={h*(rand01()-.5f)*.136f,h,0};
        for(int j=0;j<tiers;j++){
            float u=float(j)/tiers;
            uint32_t first=vertex(base+lean*std::min(1.f,u+1.55f/tiers),
                                  {0,1,0},DistantPine,tint*(1.12f+.25f*u));
            for(int k=0;k<sides;k++){
                float a=turn+tau*k/sides;
                Vec3 dir={std::cos(a),0,std::sin(a)};
                Vec3 v=base+lean*(u*.81f+.126f*rand01()-.055f)
                       +dir*(width*(1-.79f*u)*(.68f+.53f*rand01()));
                vertex(v,dir,DistantPine,tint*(.48f+.32f*u+.19f*rand01()));
                ids.insert(ids.end(),{first,first+1+k,first+1+(k+1)%sides});
            }
            turn+=1.34f;
        }
    }
    void gardens(const Range& r,const std::vector<Lot>& lots){
        uint32_t saved=seed;
        for(const auto& l:lots){
            // Bake contact falloff around the rotated foundation into ground vertices.
            for(int j=0;j<=r.nz;j++){
                float z=LerpF(r.start,r.end,float(j)/r.nz);
                if(std::abs(z-l.z)>l.r+1)continue;
                int mid=int((l.x/z+1.32f)*r.nx/2.64f);
                for(int i=std::max(0,mid-17);i<=std::min(r.nx,mid+17);i++){
                    auto& v=verts[r.first+j*(r.nx+1)+i];
                    float x=v.pos[0]-l.x,dz=z-l.z;
                    float dx=std::max(0.f,std::abs(x*l.c+dz*l.s)-l.w);
                    float dy=std::max(0.f,std::abs(dz*l.c-x*l.s)-l.d);
                    v.uv[1]=std::max(v.uv[1],1-SmoothstepF(.02f,.56f,std::sqrt(dx*dx+dy*dy)));
                }
            }
            for(int k=0;k<135;k++){
                float u=(rand01()*2-1)*(l.w+.56f),v=(rand01()*2-1)*(l.d+.56f);
                if(std::abs(u)<l.w && std::abs(v)<l.d)continue;
                float x=l.x+l.c*u-l.s*v,z=l.z+l.s*u+l.c*v;
                float y=ground(r,x,z);
                if(y<.03f)continue;
                float h=.049f+.115f*rand01();
                for(int a=-1;a<=1;a++){
                    Vec3 root={x+.038f*a,y-.023f,z};
                    Vec3 side={.033f,0,.013f*a};
                    uint32_t id=vertex(root-side,{0,0,-1},DistantPine,.46f);
                    vertex(root+side,{0,0,-1},DistantPine,.46f);
                    vertex(root+Vec3{.04f*a,h*(.72f+.47f*rand01()),0},{0,1,0},DistantPine,1.49f);
                    ids.insert(ids.end(),{id,id+1,id+2});
                }
            }
        }
        seed=saved;
    }
    // Low round alder thickets around the houses break up the shore.
    void thickets(const Range& r,const std::vector<Lot>& lots){
        for(int j=0;j<1750;j++){
            float x=-63+rand01()*61,z=55.25f+14.75f*rand01();
            float y=ground(r,x,z);
            if(y<.022f || occupied(lots,x,z,.13f))continue;
            float stand=Noise2DCPU(.72f*x,.9f*z);
            if(stand<.34f)continue;
            float h=(.13f+.55f*stand)*(.49f+.73f*rand01())*(z<58?.64f:1.f);
            for(int k=0;k<3;k++){
                float xx=x+.22f*std::sin(k*2.4f);
                float sz=h*(k?.77f:1.f);
                uint32_t first=vertex({xx,y+sz,z},{0,1,0},DistantPine,1.27f);
                for(int q=0;q<7;q++){
                    float a=tau*q/7;
                    Vec3 dir={std::cos(a),.28f,std::sin(a)};
                    vertex(Vec3{xx,y+.28f*sz,z}+dir*(sz*(.42f+.18f*rand01())),dir,DistantPine,.93f);
                    vertex(Vec3{xx,y-.21f*sz,z}+dir*(sz*.51f),dir,DistantPine,.49f);
                    uint32_t i=first+1+2*q,n=first+1+2*((q+1)%7);
                    ids.insert(ids.end(),{first,i,n,i,i+1,n,n,i+1,n+1});
                }
            }
        }
    }
    // A continuous, locally varying timberline shared by ground and trees.
    // Above it the exposed crags remain visible through the valley mist.
    static float timberline(float x,float z){
        return 12.35f+4.8f*(Noise2DCPU(.057f*x,.081f*z)-.5f)
                     +1.31f*(Noise2DCPU(.31f*x,.24f*z)-.5f);
    }
    void forest(const Range& r,int layer,const std::vector<Lot>& lots){
        if(layer==0){
            // Preserve clearings around the buildings and the lights on the lake.
            constexpr float cell=.42f;
            for(float row=r.start+.05f;row<r.end;row+=cell){
                for(float col=-1.13f*row;col<.14f*row;col+=cell){
                    float x=col+cell*rand01(),z=std::min(row+cell*rand01(),r.end-.001f);
                    float y=ground(r,x,z);
                    if(y<.19f)continue;
                    float stand=Noise2DCPU(x*.34f,z*.32f);
                    float grove=.59f*Noise2DCPU(x*.11f,z*.15f)+.41f*stand;
                    float density=SmoothstepF(.16f,.60f,grove)*(.15f+.85f*SmoothstepF(57,66,z));
                    if(z<72 && occupied(lots,x,z,.27f))continue;
                    if(rand01()>density)continue;
                    float h=(.34f+rand01()*.61f)*(.52f+.97f*grove)*(.61f+.64f*SmoothstepF(57,69,z));
                    spruce({x,y-.054f,z},h,.58f+.49f*rand01()+.27f*stand);
                }
            }
            return;
        }

        // Stagger the rows along the hillside. Change crown size with the
        // stand, not the probability of each tree surviving in isolation.
        float spacing=layer==1?.254f:layer==2?.234f:.258f;
        float stride=layer==1?.54f:layer==2?.49f:.55f;
        for(float row=r.start;row<r.end;row+=stride){
            float offset=rand01()*spacing;
            for(float col=-1.11f*row+offset;col<.115f*row;col+=spacing){
                float x=col+spacing*(.12f+.76f*rand01());
                float z=std::min(row+stride*(.09f+.82f*rand01()),r.end-.001f);
                float y=ground(r,x,z);
                if(y<.16f)continue;
                float margin=timberline(x,z)-y;
                if(margin<0)continue;
                float stand=.64f*Noise2DCPU(.15f*x,.21f*z)+.36f*Noise2DCPU(.69f*x,.44f*z);
                float taper=.64f+.36f*SmoothstepF(0,1.58f,margin);
                float h=(.58f+.43f*stand+.36f*rand01())*taper;
                float tint=.53f+.36f*stand+.32f*rand01();
                // Each crown is a closed silhouette from every azimuth, including
                // the water view. Four shared facets suffice for the far stands.
                float radius=spacing*(.83f+.31f*rand01())*(.87f+.13f*taper);
                float angle=tau*rand01();
                Vec3 u={std::cos(angle),0,std::sin(angle)},v={-u.z,0,u.x};
                Vec3 root={x,y-.086f,z};
                uint32_t tip=vertex(root+Vec3{.096f*(rand01()-.5f),h,0},{0,1,0},DistantPine,tint*1.41f);
                vertex(root+u*radius,u,DistantPine,tint*.72f);
                vertex(root+v*radius,v,DistantPine,tint*.60f);
                vertex(root-u*radius,u*(-1.f),DistantPine,tint*.65f);
                vertex(root-v*radius,v*(-1.f),DistantPine,tint*.55f);
                ids.insert(ids.end(),{tip,tip+1,tip+2,tip,tip+2,tip+3,
                                      tip,tip+3,tip+4,tip,tip+4,tip+1});
            }
        }
    }
    void mountains(){
        // Hillside, wooded spur, high forest and glacial headwall.
        // Each layer has its own skyline and real occlusion in both views.
        constexpr Vec3 heights[]={
            {-1100,334,372},{-340,330,372},{0,337,344},{97,359,368},
            {143,356,370},{225,379,381},{279,393,397},{313,390,400},
            {368,379,406},{409,385,414},{450,390,421},{510,385,401},
            {562,366,395},{613,356,388},{658,363,378},{718,346,375},
            {792,359,364},{965,374,396},{1200,325,360},{1660,355,389},{2900,329,369}
        };
        Range ranges[]={{1080,76,55,81,0},{1110,55,82,111,0},
                        {1300,69,112,150,0},{1470,88,152,211,0}};
        std::vector<Lot> lots;
        for(int layer=0;layer<4;layer++){
            Range& r=ranges[layer];
            r.first=uint32_t(verts.size());
            for(int j=0;j<=r.nz;j++){
                float u=float(j)/r.nz;
                float z=LerpF(r.start,r.end,u);
                for(int i=0;i<=r.nx;i++){
                    float a=2.64f*i/r.nx-1.32f;
                    float x=z*a,bearing=768.f+a*focal;
                    int slot=1;
                    while(slot<20 && heights[slot].x<bearing)++slot;
                    auto lo=heights[slot-1],hi=heights[slot];
                    float f=ClampF((bearing-lo.x)/(hi.x-lo.x),0,1);
                    float ridge=layer==3?LerpF(lo.y,hi.y,f):LerpF(lo.z,hi.z,f);
                    float broad=FbmCPU(x*.084f,z*.07f,4)-.46f;
                    float n=FbmCPU(x*.26f,z*.19f,4)-.46f;
                    float fine=FbmCPU(x*.88f,z*.67f,3)-.44f;
                    float y=0;
                    if(layer==0){
                        float bank=2.14f+.61f*std::sin(x*.14f)+1.15f*SmoothstepF(18,55,-x);
                        float kx=(x+36.3f)*.21f,kz=(z-68.6f)*.24f;
                        float churchHill=.66f*std::exp(-kx*kx-kz*kz);
                        y=-.12f+u*bank+churchHill+(.21f+1.34f*u)*broad+
                          (.09f+.58f*u)*n+.19f*fine;
                    }else{
                        if(layer==1)ridge=442-55*SmoothstepF(215,845,810-bearing)
                                          -21*SmoothstepF(510,950,bearing)+4*std::sin(bearing*.015f);
                        float crest=height+r.end*(432-ridge)/focal;
                        // Oblique flutes, projecting spurs and branching gullies.
                        float fold=Noise2DCPU(.176f*x+.129f*z+.91f*n,.063f*z);
                        float spur=1-std::abs(2*fold-1);
                        float relief=1.94f*broad+1.05f*n+.47f*fine+.95f*(spur-.54f);
                        float amp=layer==3?3.5f:1.55f;
                        y=LerpF(-.46f,crest,std::pow(u,1.18f))+amp*u*(1.26f-.83f*u)*relief;
                    }
                    uint32_t id=vertex({x,y,z},{0,1,0},Mountain,layer/3.f);
                    verts[id].uv[0]=layer<2?0.f:SmoothstepF(-.93f,.73f,y-timberline(x,z));
                    if(i&&j){
                        uint32_t a0=r.first+(j-1)*(r.nx+1)+i-1,b0=a0+r.nx+1;
                        ids.insert(ids.end(),{a0,b0,b0+1,a0,b0+1,a0+1});
                    }
                }
            }
            if(layer==0){village(r,lots);gardens(r,lots);thickets(r,lots);}
            forest(r,layer,lots);
        }
    }
    static float waterline(float z){
        constexpr Vec2 keys[]={{2,-2},{5.4f,-.5f},{6.7f,1.3f},{9.5f,3.8f},{12.4f,4.52f},
            {14.6f,4.18f},{15.7f,1.8f},{19,.27f},{26,-.84f},{35,-1.9f},{56,-3.3f}};
        for(int j=1;j<11;j++)if(z<=keys[j].x){
            auto a=keys[j-1],b=keys[j];
            return LerpF(a.y,b.y,ClampF((z-a.x)/(b.x-a.x),0,1))+.091f*std::sin(z*3);
        }
        return -3.3f;
    }
    static float terrain(float x,float z){
        float d=x-waterline(z);
        // Keep the foreshore low enough to expose the water-worn boulders.
        float shelf=SmoothstepF(5.15f,10.75f,z);
        float h=std::min(.105f+.785f*shelf,(.13f+.21f*shelf)*d);
        float away=SmoothstepF(0,3,std::max({3.f-x,x-11.f,18.f-z,z-28.f}));
        return h+away*(.20f*(FbmCPU(x*.9f,z*.91f,4)-.48f)+.024f*shelf*std::max(0.f,d-4));
    }
    // A continuous lower storey below the wildflowers, including the ground
    // under the eaves and beyond the firefly clearing. No alpha-tested cards.
    void groundCover(){
        uint32_t saved=seed;
        seed=519287u;
        for(float row=3.15f;row<56.f;){
            // Keep the apparent blade density approximately constant in depth.
            float cell=.071f+.042f*SmoothstepF(7,16,row)+.098f*SmoothstepF(18,30,row)
                       +.14f*SmoothstepF(30,53,row);
            float start=waterline(row)-.23f;
            float limit=std::min(start+40.5f,1.08f*row+2.55f);
            for(float col=start;col<limit;col+=cell){
                float x=col+cell*rand01(),z=row+cell*rand01();
                float y=terrain(x,z);
                if(y<.027f)continue;
                // Only omit the hidden interior of the cabin. Taper the lawn
                // where people walk up the steps instead of removing the turf.
                float cabinX=.8660254f*(x-5.94f)-.5f*(z-22.f);
                float cabinZ=.5f*(x-5.94f)+.8660254f*(z-22.f);
                if(cabinZ>.10f && cabinZ<6.8f && std::abs(cabinX)<2.48f)continue;
                float path=SmoothstepF(.36f,.91f,std::abs(x-3.72f+.19f*std::sin(z*1.9f)));
                float wear=(1-path)*SmoothstepF(14.7f,17.4f,z)*(1-SmoothstepF(18.9f,20.1f,z));
                float under=Noise2DCPU(.78f*x,.81f*z);
                float vigor=.48f*under+.52f*Noise2DCPU(3.21f*x,2.77f*z);
                float length=(.088f+.138f*vigor+.042f*rand01())*(1-.65f*wear);
                length*=.69f+.31f*SmoothstepF(.03f,.25f,y)+.52f*SmoothstepF(21,36,z);
                float yaw=rand01()*tau;
                int count=row<20?5:4;
                for(int j=0;j<count;j++){
                    float a=yaw+j*2.39996f;
                    float h=length*(.62f+.55f*rand01());
                    Vec3 out={std::cos(a),0,std::sin(a)};
                    Vec3 p=Vec3{x,y-.014f,z}+out*(cell*.28f);
                    float bend=.22f+.47f*rand01();
                    Vec3 tip=p+out*(bend*h)+Vec3{(.37f*under-.17f)*h,h,0};
                    float w=cell*(.094f+.065f*rand01());
                    Vec3 side=Vec3{-out.z,0,out.x}*w;
                    Vec3 normal=Normalize(out+Vec3{0,.54f,0});
                    float tint=.65f+.41f*vigor+.32f*rand01();
                    uint32_t i=vertex(p-side,normal,Sward,0);
                    vertex(p+side,normal,Sward,0);
                    vertex(tip,normal,Sward,1);
                    for(int k=0;k<3;k++)verts[i+k].uv[0]=tint;
                    ids.insert(ids.end(),{i,i+1,i+2});
                }
            }
            row+=cell;
        }
        seed=saved;
    }
    void meadow(){
        const int nx=100,nz=260;
        uint32_t base=uint32_t(verts.size());
        for(int j=0;j<=nz;j++){
            float z=2+j*.21f;
            for(int i=0;i<=nx;i++){
                float x=waterline(z)-.7f+.115f*i+.003f*i*i;
                float y=terrain(x,z);
                Vec3 n=Normalize({y-terrain(x+.05f,z),.05f,y-terrain(x,z+.05f)});
                vertex({x,y,z},n,Bank);
                if(i&&j){
                    uint32_t a=base+(j-1)*(nx+1)+i-1,b=a+nx+1;
                    ids.insert(ids.end(),{a,b,b+1,a,b+1,a+1});
                }
            }
        }
        groundCover();
        // Taller seed grasses and flowering plants above the short lawn.
        for(int i=0;i<49700;i++){
            float z=3.45f+rand01()*21.55f,x=waterline(z)+.1f+rand01()*12;
            if(x>1.47f*z || (x>1.5f && x<11.f && z>18) ||
               (x>2.7f && x<4.8f && z>15.9f)) continue;
            float y=terrain(x,z);
            if(y<.039f)continue;
            float height=(.05f+.17f*rand01())*(.63f+.57f*Noise2DCPU(x,z));
            for(int j=0;j<3;j++){
                float a=rand01()*tau;
                Vec3 p={x+.07f*std::cos(a),y-.026f,z+.07f*std::sin(a)};
                Vec3 lean={.33f*std::cos(a),1,.33f*std::sin(a)};
                Vec3 side=Vec3{-std::sin(a),0,std::cos(a)}*.009f;
                Vec3 top=p+lean*height;
                quad(p-side,p+side,top+side*.035f,top-side*.035f,Grass,.55f+.45f*rand01());
            }
            if(rand01()<.024f)flower({x,y,z},height*1.6f,rand01());
            if((x>3.9f && z<11) && rand01()<.014f){
                Vec3 base={x,y,z};
                float stalk=.26f+rand01()*.35f;
                for(int s=0;s<7;s++)
                    flower(base+Vec3{rand01()*.04f,s*.031f,rand01()*.036f},stalk,.44f);
            }
        }
        for(float x:{918.f,941.f,1051.f,1125.f,1159.f}){
            Vec3 p=at(x,511,17.55f);p.y=terrain(p.x,p.z);
            tube(p,p+Vec3{0,.32f,0},.17f,.25f,Basket,12);
            for(int j=0;j<46;j++){
                float a=j*2.399f;
                Vec3 root=p+Vec3{(rand01()-.5f)*.35f,.28f,(rand01()-.5f)*.33f};
                Vec3 stem=Vec3{std::cos(a)*.32f,.11f+.27f*rand01(),std::sin(a)*.32f};
                Vec3 w=Vec3{-stem.z,0,stem.x}*.23f;
                quad(root,root+stem*.7f+w,root+stem,root+stem*.43f-w,Leaves,.91f);
                flower(root+stem*.55f,.13f+.36f*rand01(),.16f);
            }
        }
    }
    void flower(Vec3 p,float h,float tint){
        Vec3 top=p+Vec3{.07f*std::sin(p.x*42),h,.06f*std::sin(p.z*54)};
        tube(p,top,.005f,.003f,Grass,3);
        float r=(.013f+.047f*h)*(h>.49f?.78f:1.f);
        for(int j=0;j<5;j++){
            float a=tau*j/5;
            Vec3 u={r*std::cos(a),r*std::sin(a),.33f*r*std::sin(3*a)};
            Vec3 v={-u.y*.43f,u.x*.43f,.36f*r};
            quad(top,top+u*.63f+v,top+u*1.16f-Vec3{0,0,r*.39f},top+u*.63f-v,Petals,tint);
        }
    }
    void oak(Vec3 a,Vec3 b,float radius,int level){
        tube(a,b,radius,radius*.60f,Bark,level>2?12:5);
        if(level){
            Vec3 f=Normalize(b-a);
            for(int j=0;j<3;j++){
                Vec3 d=Normalize(f+Vec3{1.8f*rand01()-.9f,rand01()-.47f,1.7f*rand01()-.85f});
                Vec3 root=a+(b-a)*(.58f+.42f*rand01());
                oak(root,root+d*(Length(b-a)*(.49f+.25f*rand01())),radius*.56f,level-1);
            }
        }else for(int j=0;j<21;j++){
            Vec3 p=b+Vec3{rand01()-.5f,rand01()-.5f,rand01()-.5f}*.51f;
            float a0=tau*rand01(),r=.033f+rand01()*.045f;
            Vec3 u={r*std::cos(a0),r*std::sin(a0),r*(rand01()-.5f)};
            Vec3 w={-u.y*.53f,u.x*.53f,r*(rand01()-.5f)};
            float tint=.69f+.58f*rand01();
            quad(p-u,p-u*.23f+w,p+u*.44f+w*.81f,p+u,Leaves,tint);
            quad(p-u,p-u*.23f-w,p+u*.44f-w*.81f,p+u,Leaves,tint);
        }
    }
    // A branch ends in overlapping sprays of leaves at different depths.
    // Bend each leaf around the midrib and bake the crown's inner shade.
    void spray(Vec3 center,float size,float light){
        for(int j=0;j<68;j++){
            float a=2.39996f*j+rand01()*.34f;
            float y=2*rand01()-1,rad=std::sqrt(1-y*y);
            Vec3 dir={rad*std::cos(a),y,rad*std::sin(a)};
            Vec3 p=center+dir*(size*(.35f+.65f*rand01()));
            Vec3 mid=Normalize(dir+Vec3{rand01()-.5f,.7f*rand01()-.64f,rand01()-.5f});
            float len=.106f+.092f*rand01();
            Vec3 u=mid*len;
            Vec3 w=Normalize(Cross(mid,{.31f,1,rand01()-.5f}))*(len*.55f);
            float shade=light*(.65f+.57f*rand01()+.18f*y);
            Vec3 tip=p+u-Vec3{0,.064f,0};
            Vec3 ridge=p+Vec3{0,.028f,0};
            uint32_t first=vertex(p-u,dir,Canopy,shade);
            vertex(p+w,dir,Canopy,shade*.79f);
            vertex(tip,dir,Canopy,shade);
            vertex(p-w,dir,Canopy,shade*.86f);
            vertex(ridge,dir,Canopy,shade*1.14f);
            for(uint32_t k=0;k<4;k++)ids.insert(ids.end(),{first+k,first+(k+1)%4,first+4});
        }
    }
    void broadleaf(Vec3 foot,float h,float radius){
        Vec3 fork=foot+Vec3{.32f*rand01()-.14f,h*.39f,.21f};
        tube(foot,fork,.023f*h,.016f*h,Bark,9);
        for(int j=0;j<13;j++){
            float a=j*2.39996f;
            float level=(j+.5f)/13;
            Vec3 out={std::cos(a),0,std::sin(a)},side={-out.z,0,out.x};
            Vec3 limb=fork+out*(radius*(.54f-.36f*level))+Vec3{0,h*(.041f+.29f*level),0};
            tube(fork,limb,.013f*h,.007f*h,Bark,6);
            for(int k=0;k<5;k++){
                float spread=radius*(.52f-.21f*level);
                Vec3 end=limb+out*(spread*(.43f+.59f*rand01()))+side*(spread*(k-2)*.49f)
                       +Vec3{0,h*(.018f+.112f*level+.14f*rand01()),0};
                tube(limb,end,.041f,.009f,Bark,4);
                spray(end,.43f+.26f*rand01(),.47f+.58f*level);
            }
        }
        spray(fork+Vec3{0,h*.53f,0},.69f,1.10f);
    }
    void shore(){
        mountains();
        seed=1457361889u; // Keep meadow and near trees independent of the valley layout.
        meadow();
        auto fir=[&](Vec3 foot,float h,int count){
            tube(foot,foot+Vec3{0,h,0},h*.011f,.004f,Bark,7);
            for(int j=0;j<count;j++){
                float t=.1f+.89f*(j+rand01())/count;
                float angle=j*2.39996f+rand01()*.93f;
                Vec3 f={std::cos(angle),0,std::sin(angle)},s={-f.z,0,f.x},up={0,1,0};
                float r=h*(.198f-.17f*t)*(.69f+.64f*rand01());
                Vec3 p=foot+up*(h*t),q=p+f*r-up*(r*(.09f+.29f*rand01()));
                tube(p,q,r*.028f,.004f,Bark,3);
                for(int k=0;k<4;k++){
                    Vec3 c=p+(q-p)*(.21f+.18f*k);
                    float w=r*(.33f-.057f*k);
                    Vec3 side=(k%2==0?s:s*(-1.f))*w;
                    Vec3 b=c+side+f*(.36f*r)-up*(.14f*r);
                    Vec3 tip=q+side*.28f+up*(.06f*r);
                    float tint=.61f+.51f*rand01();
                    quad(c-up*.09f*r,c+up*.115f*r,b,tip,Needles,tint);
                    quad(c+up*.09f*r,b-up*.11f*r,tip,q,Needles,tint);
                }
            }
        };
        for(Vec3 t:{Vec3{846,181,34},Vec3{938,204,36},Vec3{995,155,33},Vec3{1076,133,35}}){
            Vec3 p=at(t.x,t.y,t.z);
            fir({p.x,.72f,p.z},p.y-.72f,263);
        }
        for(int i=0;i<85;i++){
            float x=rand01()*36,z=30+rand01()*20;
            fir({x,terrain(x,z)-.1f,z},3.5f+rand01()*5.4f,95);
        }
        Vec3 trunk=at(1542,593,8.9f);trunk.y=terrain(trunk.x,trunk.z)-.23f;
        Vec3 fork=at(1494,104,9.3f);
        // Lobed, slightly twisted bole with a root flare. Keep the same
        // angular samples along the trunk so the silhouette stays continuous.
        constexpr int rings=34,sides=52;
        uint32_t first=uint32_t(verts.size());
        for(int j=0;j<=rings;j++){
            float u=float(j)/rings;
            Vec3 center=trunk+(fork-trunk)*u+Vec3{.186f*std::sin(u*3.14f),
                0,.053f*std::sin(u*6.28f)};
            for(int i=0;i<sides;i++){
                float a=tau*i/sides;
                Vec3 n={std::cos(a),0,std::sin(a)};
                float ridge=std::sin(a*9+2.7f*u)+.53f*std::sin(a*19+u*5);
                float r=.425f-.087f*u+.025f*ridge+.36f*std::exp(-11*u)*(1+.37f*ridge);
                vertex(center+n*r,Normalize(n+Vec3{0,.10f,-.03f}),Bark);
                if(j){
                    uint32_t l=first+(j-1)*sides+i,k=first+(j-1)*sides+(i+1)%sides;
                    ids.insert(ids.end(),{l,k,k+sides,l,k+sides,l+sides});
                }
            }
        }
        for(int j=0;j<9;j++){
            float a=tau*j/9;
            Vec3 toe=trunk+Vec3{std::cos(a)*1.24f,0,std::sin(a)*1.24f};
            toe.y=terrain(toe.x,toe.z)-.04f;
            tube(trunk+Vec3{0,.64f,0},toe,.25f,.055f,Bark,7);
        }
        oak(fork,at(1490,-117,9.75f),.34f,4);
        oak(fork,at(1339,-16,10.4f),.21f,4);
        Vec3 elbow=at(1339,-16,10.4f),branch=at(1055,-28,11.15f),tip=at(833,38,11.9f);
        tube(elbow,branch,.141f,.082f,Bark);
        tube(branch,tip,.082f,.034f,Bark);
        oak(tip,at(710,42,12.15f),.033f,2);
        for(int j=0;j<7;j++){
            float a=(j+.5f)/7.f;
            Vec3 root=branch+(tip-branch)*a;
            oak(root,root+Vec3{-.84f,rand01()*1.05f-.77f,rand01()-.5f},.043f,2);
        }
        Vec3 offshoot=at(916,108,11.28f);
        tube(branch,offshoot,.052f,.026f,Bark);
        oak(offshoot,at(879,148,11.6f),.026f,2);
        oak(offshoot,at(821,127,11.7f),.025f,2);
        // Secondary oak limbs cross the brightest sky at the top.
        for(int i=1;i<8;i++){
            Vec3 start=elbow+(branch-elbow)*(i/8.f);
            oak(start,start+Vec3{-.82f,.34f*std::cos(i*3.1f),.33f},.036f,2);
        }
        // Keep the firefly clearing open, with lower boughs behind it.
        seed=672184u;
        for(Vec3 t:{Vec3{1285,181,31},Vec3{1392,154,29},Vec3{1474,187,27},
                    Vec3{1580,130,32},Vec3{1651,244,23},Vec3{1824,176,28},
                    Vec3{1423,259,24.8f},Vec3{1512,269,22.4f},Vec3{1742,215,32}}){
            Vec3 top=at(t.x,t.y,t.z);
            Vec3 foot={top.x,terrain(top.x,top.z)-.09f,top.z};
            broadleaf(foot,top.y-foot.y,2.14f+.61f*rand01());
        }
        // Understorey behind the lights, leaving a gap between the oaks.
        for(int j=0;j<36;j++){
            float z=23+4*rand01(),x=z*(.56f+.47f*rand01());
            Vec3 root={x,terrain(x,z)-.06f,z};
            float h=.57f+1.24f*rand01();
            for(int k=0;k<4;k++){
                Vec3 end=root+Vec3{.63f*std::sin(k*2.4f),h*(.56f+.43f*rand01()),.51f*std::cos(k*2.4f)};
                tube(root,end,.023f,.006f,Bark,4);
                spray(end,.49f,.48f+.31f*rand01());
            }
        }
        seed=129486u;
        for(Vec3 r:{Vec3{819,551,18},Vec3{853,570,16.6f},Vec3{908,581,15.9f},
                    Vec3{958,571,15.4f},Vec3{997,579,15},Vec3{1057,580,14.5f},
                    Vec3{1144,542,14},Vec3{1126,605,13.4f},Vec3{1382,637,10.8f},
                    Vec3{1502,694,8.9f},Vec3{1164,765,6.55f},Vec3{1285,812,5.7f},
                    Vec3{1500,831,5.4f},Vec3{961,865,5.23f},Vec3{759,801,6.35f},
                    Vec3{908,742,7.55f},Vec3{1020,736,7.6f},Vec3{1650,788,5.61f},Vec3{1801,857,5.2f}}){
            float s=r.z<11? (r.x>1050?110.f:51.f):r.x>1070?60.f:36.f;
            oval(r.x,r.y,r.z,s,s*(.53f+.29f*rand01()),s*r.z/focal*.66f,Stone);
            for(int i=0;i<5;i++){
                float z=r.z+rand01()*.53f-.35f;
                float x=r.x+(rand01()-.5f)*3.2f*s;
                float y=432+(2.2f-std::max(0.f,terrain((x-768)*z/focal,z)))*focal/z;
                float rad=s*(.17f+.33f*rand01());
                oval(x,y,z,rad,rad*.75f,z*rad/focal*.8f,Stone,7,10);
            }
        }
    }
    void water(){
        // Geometric waves in the near field. Geometrically spaced rows keep
        // a similar projected size down to the distant village.
        constexpr int nx=300,nz=172;
        uint32_t base=uint32_t(verts.size());
        for(int j=0;j<=nz;j++){
            float z=1.6f*std::pow(36.f,float(j)/nz);
            for(int i=0;i<=nx;i++){
                vertex({(2.f*i/nx-1)*1.95f*z,0,z},{0,1,0},Lake);
                if(j&&i){
                    uint32_t a=base+(j-1)*(nx+1)+i-1,b=a+nx+1;
                    ids.insert(ids.end(),{a,b,b+1,a,b+1,a+1});
                }
            }
        }
    }
};
} // namespace twilight
