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
    Lake, Sky, Roof, Masonry, Bark, Petals, Lamp, Needles, Metal, Basket, Flame, Planks, Door, DistantPine };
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
                float s=m==Stone?.85f+.25f*rand01():1;
                if(m==Stone){
                    n.y=std::copysign(std::pow(std::abs(n.y),.77f),n.y);
                    n.x+=n.y*.18f*std::sin(x);
                }
                if(m==Stone && (j==0||j==rings))s=1;
                vertex(p+Vec3{n.x*rx*z/focal,n.y*ry*z/focal,n.z*rz}*s,n,m);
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
        block(935,486,1215,515,21.8f,136,-11,27.8f,Masonry);
        // Cabin walls, recessed windows, timber jambs and roof planes.
        block(937,361,1190,498,22,157,-9,27.8f,Wood);
        quad(at(1190,344,22),at(1348,370,27.8f),at(1348,492,27.8f),at(1190,498,22),Wood);
        Vec3 ridge=at(1024,236,21.8f),back=at(1260,280,29);
        Vec3 left=at(920,370,21.8f),right=at(1173,363,21.8f);
        quad(left,ridge,right,at(1048,372,21.8f),Wood);
        quad(left,ridge,back,at(1142,385,29),Roof);
        quad(ridge,back,at(1383,376,29),right,Roof);
        beam(921,369,1024,235,21.68f,5);beam(1024,235,1173,362,21.68f,5);
        for(int j=1;j<17;j++){
            float a=j/17.f;
            tube(ridge+(right-ridge)*a,back+(at(1383,376,29)-back)*a,.038f,.04f,Roof);
        }
        auto window=[&](float x,float y,float w,float h,float z,int cols){
            panel(x,y,x+w,y+h,z,Glass);
            block(x-3,y+h,x+w+3,y+h+3,z-.13f,0,-.8f,z+.015f,Wood);
            block(x-3,y-3,x+w+3,y,z-.12f,0,1,z+.02f,Wood);
            for(int i=0;i<=cols;i++)beam(x+w*i/cols,y,x+w*i/cols,y+h,z-.08f,(i==0||i==cols)?2.4f:1.1f);
            for(int j=0;j<=2;j++)beam(x,y+j*h/2,x+w,y+j*h/2,z-.09f,j==1?1.2f:2.5f);
        };
        window(1028,284,24,33,21.61f,2);
        window(1038,382,32,55,21.9f,2);window(1083,377,54,60,21.9f,3);
        // The side window follows the oblique wall in depth.
        auto side=[](float x,float y){return at(x,y,1.f/((1347-x)/(157*22.f)+(x-1190)/(157*27.8f))-.16f);};
        quad(side(1265,384),side(1301,384),side(1301,436),side(1265,436),Glass);
        for(int j=0;j<=3;j++)tube(side(1265+j*12.f,384),side(1265+j*12.f,436),.045f,.045f,Wood);
        for(float y:{384.f,410.f,436.f})tube(side(1265,y),side(1301,y),.04f,.04f,Wood);
        block(979,383,1017,480,21.7f,0,0,22,Door);
        window(985,393,25,26,21.51f,2);
        oval(1010,448,21.5f,2.1f,2.1f,.04f,Metal,5,8);
        beam(964,365,964,388,19.65f,.85f,Metal);
        lantern(964,394,19.6f,1.22f);
        // Mortised porch beams, joists and exposed gable battens.
        for(int j=0;j<20;j++){
            float x=936+10.3f*j;
            float top=242+std::abs(x-1024)*(x<1024?1.26f:.87f);
            if(top<345 && (x<1025 || x>1054))
                block(x,top,x+2.7f,354,21.64f,.4f,1,21.83f,Wood);
        }
        for(int j=0;j<15;j++){
            float x=845+j*21.7f;
            float y=373-(x-837)*.175f;
            tube(at(x,y+5,18.79f),at(x+36,354,21.89f),.048f,.059f,Wood,5);
        }
        for(float x:{946.f,1071.f,1161.f}){
            float y=373-(x-837)*.175f;
            beam(x,y+35,x-23,y+5,18.85f,2.1f);
            tube(at(x,y+7,18.93f),at(x+30,355,21.79f),.067f,.077f,Wood);
        }
        for(float x:{874.f,943.f,1081.f,1152.f})beam(x,489,x,517,19,4.4f);
        for(int j=0;j<4;j++)beam(978+13.f*j,385,978+13.f*j,480,21.58f,1.3f);
        // Veranda with open bays, steps, railings and chair.
        quad(at(837,372,18.9f),at(1171,311,18.9f),at(1182,337,22),at(930,346,22),Roof);
        beam(837,372,1171,311,18.85f,6);
        for(int row=1;row<=6;row++){
            float f=row/7.f;
            Vec3 a=at(837,372,18.9f),b=at(1171,311,18.9f);
            tube(a+(at(930,346,22)-a)*f,b+(at(1182,337,22)-b)*f,.023f,.023f,Roof,5);
        }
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
        block(993,459,1025,463,19.1f,0,-2,19.55f,Wood);
        for(float x:{994.f,1024.f}){
            beam(x,461,x,482,19.1f,1.5f);
            tube(at(x,481,19.1f),at(x,479,19.55f),.032f,.032f,Wood);
        }
        // Tapered chimney and individual courses of masonry.
        block(1155,218,1190,495,18.5f,21,5,19.6f,Masonry);
        block(1148,215,1194,224,18.4f,20,1,19.6f,Masonry);
        block(1146,489,1215,519,18.29f,20,-7,19.7f,Masonry);
        for(int j=0;j<29;j++){
            float w=std::max(0.f,j-15.f)*1.3f;
            block(1155-w*.3f,225+9.4f*j,1191+w,233.8f+9.4f*j,18.43f,22,4,19.55f,Masonry);
        }
        for(int j=0;j<4;j++)for(int i=0;i<8-j;i++)
            tube(at(1244+8.f*i+j*4,490-9.f*j,22.1f),at(1260+8.f*i+j*4,483-9.f*j,23.2f),.084f,.09f,Wood);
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
    // Three overlapping, displaced mountain ranges. The skyline descends
    // towards the gap where the sun sets. Each ridge has a real front slope.
    void mountains(){
        for(int layer=0;layer<3;layer++){
            const int nx=1220,nz=35;
            // Each control point is a bearing in the original framing and
            // the elevation of the silhouette there. Interpolate the ridge
            // in 3D and displace the slopes below it with coherent erosion.
            constexpr Vec3 heights[]={
                {-1100,334,372},{-340,330,372},{0,337,361},{97,359,375},
                {143,356,370},{225,379,381},{279,393,397},{313,390,400},
                {368,379,406},{409,385,414},{450,390,421},{510,385,401},
                {562,366,395},{613,356,388},{658,363,378},{718,346,375},
                {792,359,364},{965,374,396},{1200,325,360},{1660,355,389},{2900,329,369}
            };
            uint32_t base=uint32_t(verts.size());
            float depth=layer==0?83.f:layer==1?141.f:211.f;
            for(int j=0;j<=nz;j++){
                float u=float(j)/nz;
                for(int i=0;i<=nx;i++){
                    float a=(float(i)/nx-.5f)*3.36f;
                    float z=depth-(1-u)*(layer==0?28.f:55.f);
                    float x=z*a;
                    float bearing=768.f+a*focal;
                    int slot=1;
                    while(slot<20 && heights[slot].x<bearing)++slot;
                    auto lo=heights[slot-1],hi=heights[slot];
                    float f=ClampF((bearing-lo.x)/(hi.x-lo.x),0,1);
                    float ridge=layer==2?LerpF(lo.y,hi.y,f):LerpF(lo.z,hi.z,f);
                    if(!layer)ridge=412+26*SmoothstepF(0,555,bearing)+3.6f*std::sin(.022f*bearing);
                    float n=FbmCPU(x*.17f,z*.11f,5)-.49f;
                    float fine=FbmCPU(x*.76f,z*.47f,4)-.46f;
                    float h=(432.f-ridge+9*n+6*fine)/focal;
                    float y=-.35f+(2.55f+depth*h)*std::pow(u,.93f);
                    y+=u*(1-u)*(1.85f*n+1.25f*fine);
                    vertex({x,y,z},{0,1,0},Mountain,layer*.5f);
                    if(i&&j){
                        uint32_t a0=base+(j-1)*(nx+1)+i-1,b0=a0+nx+1;
                        ids.insert(ids.end(),{a0,b0,b0+1,a0,b0+1,a0+1});
                    }
                }
            }
        }
        // Village and bell tower. Warm points are separate facets on the
        // buildings, so their reflections follow the actual window locations.
        for(int i=0;i<156;i++){
            float x=rand01()*980-280,z=57+rand01()*11;
            float y=469-(z-57)*(2.2f+1.6f*Noise2DCPU(x*.021f,z*.03f)),w=5+rand01()*13,h=4+rand01()*6;
            block(x,y-h,x+w,y+8,z,1,-1,z+.61f,Wood);
            Vec3 l=at(x-1,y-h,z-.075f),r=at(x+w+1,y-h,z-.075f),peak=at(x+w*.5f,y-h-4,z-.075f);
            Vec3 depth={0,0,.8f};
            quad(l,peak,r,r,Masonry);
            quad(l,peak,peak+depth,l+depth,Roof);quad(peak,r,r+depth,peak+depth,Roof);
            if(i%4==0)panel(x-2,y-2,x-.6f,y-.4f,z-.21f,Lamp);
            if(rand01()>.27f) panel(x+1,y-h+1,x+2.7f,y-h+3,z-.125f,Glass);
            if(w>9)panel(x+w-4,y-h+1,x+w-2,y-h+3,z-.12f,Glass);
        }
        block(186,417,198,458,63,3,-2,64,Masonry);
        block(169,438,213,456,63.4f,3,-2,64.5f,Masonry);
        for(int i=0;i<6;i++)panel(171+i*7.f,440,173+i*7.f,447,62.9f,Glass);
        panel(190,423,195,432,62.94f,Glass);
        tube(at(193,417,63),at(193,407,63),.395f,.012f,Roof,6);
        for(int i=0;i<4600;i++){
            float z=65+16*rand01(),x=(rand01()-.5f)*2.85f*z;
            float y=(z-55)*.071f+.30f*Noise2DCPU(x*.7f,z);
            float h=.24f+rand01()*(.37f+.81f*Noise2DCPU(x*.17f,z*.08f));
            for(int j=0;j<3;j++){
                float level=j*.24f;
                tube({x,y+h*level-.25f,z},{x,y+h*(.59f+level),z},h*(.34f-.079f*j),.003f,DistantPine,5);
            }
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
        // Tufts with roots sampled from the same height field as the mesh.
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
    void shore(){
        mountains();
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
        // Broad crowns fill the gap beyond the firefly meadow.
        for(int i=0;i<16;i++){
            Vec3 foot={11.8f+rand01()*14,0,22+10*rand01()};
            foot.y=terrain(foot.x,foot.z);
            Vec3 crown=foot+Vec3{rand01()-.5f,3.8f+rand01()*2.2f,rand01()-.5f};
            tube(foot,crown,.19f,.081f,Bark,8);
            for(int j=0;j<7;j++){
                float a=j*2.39f;
                Vec3 limb=crown+Vec3{1.37f*std::sin(a),rand01()*1.7f,1.37f*std::cos(a)};
                oak(crown-Vec3{0,.74f,0},limb,.08f,2);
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
