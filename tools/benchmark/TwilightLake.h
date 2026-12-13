#pragma once
// Twilight Lake. Single-view reconstruction in metres, +Z forward. Author
// landmarks in the calibrated source camera, then render from the live one.
// The source image supplies baked light and material detail in the rest pose.
namespace twilight {
constexpr float focal = 1080.f, height = 2.2f;
inline Vec3 at(float x, float y, float z) {
    return {(x-768.f)*z/focal, height+(432.f-y)*z/focal, z};
}
inline void camera(int mode, float t, Vec3& eye, Vec3& target) {
    eye={0,height,0};
    if(mode!=1){
        float a=t*.24f;
        eye=eye+Vec3{.31f*std::sin(a),.060f*std::sin(2*a),.16f*(1-std::cos(a))};
    }
    target={0,height,22.f};
}

inline ComPtr<ID3D11ShaderResourceView> load(ID3D11Device* device) {
    // Uncompressed RGBA8 level zero, independent of installed image codecs.
    std::vector<uint8_t> pixels(1536*864*4);
    FILE* file=nullptr;
    if(fopen_s(&file,"Textures/TwilightLake.rgba","rb") || !file)
        throw std::runtime_error("Missing Textures/TwilightLake.rgba. Start run_twilight.bat from the extracted package.");
    const auto got=std::fread(pixels.data(),1,pixels.size(),file);
    bool ok=got==pixels.size() && std::fgetc(file)==EOF;
    std::fclose(file);
    if(!ok) throw std::runtime_error("Twilight Lake needs a 1536 by 864 RGBA8 texture.");
    return UploadMipChain(device,BuildMipChainCPU(1536,864,std::move(pixels)));
}

enum Surface { Solid, Distance, Bank, Wood, Glass, Stone, Boat, Balloon, Leaves, Grass, Lake };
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
        for(int j=0;j<=rings;++j){
            float a=(float(j)/rings-.5f)*tau*.5f;
            for(int i=0;i<sides;i++){
                float b=tau*i/sides;
                Vec3 n={std::cos(a)*std::cos(b),std::sin(a),std::cos(a)*std::sin(b)};
                float s=m==Stone?.86f+.23f*rand01():1;
                vertex(p+Vec3{n.x*rx*z/focal,n.y*ry*z/focal,n.z*rz}*s,n,m);
                if(j){
                    auto l=base+(j-1)*sides+i,r=base+(j-1)*sides+(i+1)%sides;
                    uint32_t k=sides;
                    ids.insert(ids.end(),{l,r,r+k,l,r+k,l+k});
                }
            }
        }
    }
    void house(){
        // Cabin walls, recessed windows, timber jambs and roof planes.
        block(937,361,1190,498,22,157,-9,27.8f,Wood);
        quad(at(1190,344,22),at(1348,370,27.8f),at(1348,492,27.8f),at(1190,498,22),Wood);
        Vec3 ridge=at(1024,236,21.8f),back=at(1260,280,29);
        Vec3 left=at(920,370,21.8f),right=at(1173,363,21.8f);
        quad(left,ridge,right,at(1048,372,21.8f),Wood);
        quad(left,ridge,back,at(1142,385,29),Stone);
        quad(ridge,back,at(1383,376,29),right,Stone);
        beam(921,369,1024,235,21.68f,5);beam(1024,235,1173,362,21.68f,5);
        for(int j=1;j<17;j++){
            float a=j/17.f;
            tube(ridge+(right-ridge)*a,back+(at(1383,376,29)-back)*a,.038f,.04f,Stone);
        }
        auto window=[&](float x,float y,float w,float h,float z,int cols){
            panel(x,y,x+w,y+h,z,Glass);
            for(int i=0;i<=cols;i++)beam(x+w*i/cols,y,x+w*i/cols,y+h,z-.08f,(i==0||i==cols)?2.4f:1.1f);
            for(int j=0;j<=2;j++)beam(x,y+j*h/2,x+w,y+j*h/2,z-.09f,j==1?1.2f:2.5f);
        };
        window(1028,284,24,33,21.61f,2);
        window(1038,382,32,55,21.9f,2);window(1083,377,54,60,21.9f,3);
        window(1265,384,36,52,24.3f,3);
        block(979,383,1017,480,21.7f,0,0,22,Wood);
        for(int j=0;j<4;j++)beam(978+13.f*j,385,978+13.f*j,480,21.58f,1.3f);
        // Veranda with open bays, steps, railings and chair.
        quad(at(837,372,18.9f),at(1171,311,18.9f),at(1182,337,22),at(930,346,22),Wood);
        beam(837,372,1171,311,18.85f,6);
        block(862,483,1161,495,18.7f,37,-12,22,Wood);
        for(float x:{871.f,950.f,1073.f,1163.f}){
            float y=373-(x-837)*.175f;
            beam(x,y,x,490,18.94f,5);
            beam(x,y+36,x+22,y+3,18.96f,2.4f);
        }
        for(float x:{868.f,1067.f}){
            beam(x,449,x+99,444,18.73f,2.6f);
            for(int j=0;j<11;j++)beam(x+9*j,449-j*.5f,x+9*j,485,18.78f,1.5f);
        }
        for(int j=0;j<4;j++)block(967-5.f*j,484+8.f*j,1027+4.f*j,492+8.f*j,18.5f-.25f*j,0,-4,18.8f-.25f*j,Wood);
        for(float x:{993.f,1019.f}){
            beam(x,481,x+10,433,19.5f,1.6f);beam(x-4,478,x+5,481,19.48f,1.5f);
        }
        for(int i=0;i<6;i++)beam(1001+i*4.8f,458,1006+i*4.8f,435,19.55f,.83f);
        beam(1001,434,1031,434,19.45f,2);beam(992,461,1024,461,19.46f,2);
        // Tapered chimney and individual courses of masonry.
        block(1155,218,1190,495,18.5f,21,5,19.6f,Stone);
        block(1148,215,1194,224,18.4f,20,1,19.6f,Stone);
        for(int j=0;j<29;j++){
            float w=std::max(0.f,j-15.f)*1.3f;
            block(1155-w*.3f,225+9.4f*j,1191+w,233.8f+9.4f*j,18.43f,22,4,19.55f,Stone);
        }
        for(int j=0;j<4;j++)for(int i=0;i<8-j;i++)
            tube(at(1244+8.f*i+j*4,490-9.f*j,22.1f),at(1260+8.f*i+j*4,483-9.f*j,23.2f),.084f,.09f,Wood);
    }
    void pier(){
        block(388,528,773,544,15.8f,33,-7,18.3f,Wood);
        for(int j=0;j<39;j++){
            float x=390+j*9.8f;
            quad(at(x,527,15.8f),at(x+9.3f,527,15.8f),at(x+40,519,18.3f),at(x+31,519,18.3f),Wood);
        }
        for(float x:{396.f,429.f,501.f,529.f,541.f,565.f,604.f,617.f,687.f,746.f,775.f}){
            bool nearSide=x==396||x==501||x==565||x==617||x==775;
            float z=nearSide?15.7f:18.4f;
            beam(x,nearSide?506.f:495.f,x,592,z,nearSide?8.f:6.f);
            for(int j=0;j<4;j++)beam(x-7,518+j*2.f,x+7,519+j*2.f,z-.13f,.85f);
        }
        beam(744,401,744,532,16.3f,4.8f);beam(707,405,749,409,16.2f,3.8f);
        beam(723,407,744,437,16.2f,2.4f);beam(714,405,714,425,16.2f,.85f);
        for(Vec3 l:{Vec3{398,508,15.6f},Vec3{618,510,15.6f},Vec3{714,434,16.1f}}){
            block(l.x-5,l.y-7,l.x+5,l.y+7,l.z,2,-1,l.z+.16f,Glass);
            beam(l.x-7,l.y-8,l.x+7,l.y-8,l.z-.02f,1.9f);
            beam(l.x-7,l.y+8,l.x+7,l.y+8,l.z-.02f,1.9f);
        }
        auto ring=[](float a){return at(529+15*std::cos(a),544+18*std::sin(a),15.39f);};
        for(int j=0;j<32;j++)tube(ring(j*tau/32),ring((j+1)*tau/32),.059f,.059f,Solid);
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
            vertex(at(396,profile[j].x,depth)+n*r,n,Balloon);
            if(j){
                auto l=first+(j-1)*slices+i,rgt=first+(j-1)*slices+(i+1)%slices;
                ids.insert(ids.end(),{l,rgt,rgt+slices,l,rgt+slices,l+slices});
            }
        }
        for(float s:{-1.f,1.f})beam(396+10*s,198,396+6*s,218,depth,.52f,Balloon);
        block(389,214,405,225,121,1,-1,123,Balloon);
        oval(396,201,122,4,5,.25f,Balloon);
    }
    void shore(){
        // Distance bands follow the contours between the successive ridges.
        panel(-1400,-980,2950,482,249,Distance);
        const Vec2 ridge[]={{-1250,312},{0,337},{104,360},{150,357},{281,396},{370,380},
          {434,393},{516,380},{606,356},{656,363},{723,348},{788,361},{1080,356},{2900,310}};
        for(int i=1;i<15;i++){
            auto a=ridge[i-1],b=ridge[i];
            quad(at(a.x,a.y,164),at(b.x,b.y,164),at(b.x,474,155),at(a.x,474,155),Distance);
        }
        for(int i=-42;i<74;i++){
            float x=i*36.f,y=408+16*std::sin(x*.004f)+.03f*x;
            float yy=408+16*std::sin((x+36)*.004f)+.03f*(x+36);
            quad(at(x,y,82),at(x+36,yy,82),at(x+36,476,55),at(x,476,55),Distance);
        }
        // Village at the far shore, with a church tower.
        block(189,421,197,440,64,3,0,65,Glass);beam(193,410,193,422,64,1.1f);
        for(int i=0;i<80;i++){
            float x=rand01()*670,y=439+26*rand01();
            block(x,y,x+4+rand01()*11,y+7,56+rand01()*5,2,-1,62,Distance);
        }
        // Forest behind the cabin and dark foliage framing the right edge.
        panel(790,342,2680,496,38,Distance);
        for(Vec3 t:{Vec3{846,181,34},Vec3{938,204,36},Vec3{995,155,33},Vec3{1076,133,35}}){
            beam(t.x,t.y+7,t.x,485,t.z,4);
            for(int i=1;i<=27;i++){
                float y=t.y+i*9,r=4+2.6f*i;
                for(int j=0;j<8;j++){
                    float a=j*tau/8+rand01()*.35f;
                    Vec3 p=at(t.x,y,t.z),q=at(t.x+std::cos(a)*r,y+r*.48f,t.z+std::sin(a)*r*.026f);
                    tube(p,q,.064f,.014f,Leaves,4);
                    quad(p+Vec3{0,.39f,0},q+Vec3{-.21f,0,0},q+Vec3{.21f,-.21f,0},p,Leaves);
                }
            }
        }
        for(int i=0;i<22;i++)oval(1280+i*31.f,305+rand01()*68,32,93,164,1.8f,Leaves);
        // Right shore slopes from the far lawn down into the foreground.
        const Vec3 line[]={{706,494,35},{731,511,26},{783,556,19},{891,583,15.7f},
          {1080,595,14.6f},{1163,623,12.44f},{1199,681,9.54f},{1084,735,7.84f},
          {964,789,6.65f},{873,825,6.04f},{510,850,5.68f},{-280,1120,3.45f},{-1250,1550,2.13f}};
        for(int i=1;i<13;i++){
            Vec3 a=line[i-1],b=line[i];
            auto land=[](Vec3 c,float d){
                Vec3 p=at(c.x,c.y,c.z);
                p.x+=d; p.y+=std::min(d*.29f,.92f); return p;
            };
            for(float d:{0.f,1.f,3.5f}){
                float e=d==0?1.f:d==1?3.5f:48.f;
                quad(land(a,d),land(b,d),land(b,e),land(a,e),Bank);
            }
        }
        for(Vec3 r:{Vec3{819,551,18},Vec3{853,570,16.6f},Vec3{908,581,15.9f},
                    Vec3{958,571,15.4f},Vec3{997,579,15},Vec3{1057,580,14.5f},
                    Vec3{1144,542,14},Vec3{1126,605,13.4f},Vec3{1382,637,10.8f},
                    Vec3{1502,694,8.9f},Vec3{1164,765,6.55f},Vec3{1285,812,5.7f},
                    Vec3{1500,831,5.4f},Vec3{961,865,5.23f},Vec3{759,801,6.35f},
                    Vec3{908,742,7.55f},Vec3{1020,736,7.6f},Vec3{625,878,5.23f}}){
            float s=r.z<11? (r.x>1050?104.f:51.f):r.x>1070?59.f:36.f;
            oval(r.x,r.y,r.z,s,s*(.42f+.43f*rand01()),s*r.z/focal*.66f,Stone);
        }
        // Near trunk and limbs are separate from the forest, so their
        // silhouettes travel faster than the horizon during a dolly.
        tube(at(1542,593,8.9f),at(1476,-55,9.8f),.51f,.35f,Wood,18);
        tube(at(1492,101,9.65f),at(1355,-13,10.4f),.25f,.10f,Wood);
        tube(at(1379,-24,10.5f),at(888,45,11.8f),.14f,.047f,Wood);
        for(int i=0;i<38;i++){
            float x=633+rand01()*865,y=rand01()*50-8;
            if(x>1075&&x<1335)y-=50;
            float z=9+rand01()*4;
            tube(at(x+110,y-53,z),at(x,y,z),.055f,.012f,Leaves);
            oval(x,y,z,42,37+rand01()*47,.27f,Leaves,6,9);
        }
        for(int i=0;i<7200;i++){
            bool close=i<4400;
            float x=close?1130+rand01()*615:790+rand01()*830;
            float y=close?638+rand01()*277:508+rand01()*45;
            float z=close?2300/(y-432):16.4f+rand01()*2;
            float h=(close?19:5)*(.2f+1.6f*rand01()),w=.42f+h*.028f;
            float bend=h*(rand01()-.46f)*.7f;
            quad(at(x-w,y,z),at(x+w,y,z),at(x+bend+.12f,y-h,z),at(x+bend-.12f,y-h,z),Grass,rand01());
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
