#pragma once
// Uses the shared FrameCB, lake spectrum and motion-vector convention.
// Surface numbers match twilight::Surface. Emit scene-linear BT.2020 nits.
static const char* kTwilightHlsl = R"HLSL(
struct DuskVertex {
    float4 pos : SV_Position;
    float3 rest : TEXCOORD0;
    float3 world : TEXCOORD1;
    float3 normal : TEXCOORD2;
    float2 surface : TEXCOORD3;
#ifdef BENCH_MOTION
    float3 previous : TEXCOORD4;
#endif
};

float3 DuskPosition(float3 p,float2 surface,float t) {
    int m=int(surface.x+.5);
    if(m==6){
        float roll=.017*sin(1.47*t),pitch=.011*sin(1.11*t);
        p.y+=.017*sin(1.74*t)+roll*(p.z-14.85)+pitch*(p.x+1.14);
        p.x+=.028*sin(.57*t);
        p.z+=.034*sin(.91*t);
    } else if(m==7){
        p+=float3(1.86*sin(t*.097),.77*sin(t*.21),1.1*sin(t*.11));
    } else if(m==8 || m==9){
        float wind=sin(p.x*.72+p.z*1.35-t*1.7)+.4*sin(3.21*t+p.x*2.7);
        p.x+=(m==9?.009:.013)*wind*surface.y;
    } else if(m==10){
        float2 q=p.xz;
        p.y=(.013*sin(dot(q,float2(2.53,1.21))-2.12*t)
            +.009*sin(dot(q,float2(-1.3,3.8))+1.64*t)
            +.006*sin(dot(q,float2(5.41,-2.61))-2.68*t))*(1-smoothstep(12,30,p.z));
    }
    return p;
}
DuskVertex VSTwilight(TerrainVSIn v){
    DuskVertex o;
    o.rest=v.pos;
    o.surface=v.meta;
    o.normal=v.norm;
    o.world=DuskPosition(v.pos,v.meta,g_CamPos.w);
    o.pos=mul(float4(o.world,1),g_ViewProj);
#ifdef BENCH_MOTION
    o.previous=DuskPosition(v.pos,v.meta,g_TemporalParams.x);
#endif
    return o;
}
float2 DuskProject(float3 p){
    return float2(768,432)+float2(p.x,2.2-p.y)*(1080/max(p.z,.1));
}
float3 DuskSample(float2 px,float lod){
    return g_TexGrassAlbedo.SampleLevel(g_LinearClamp,px/float2(1536,864),lod).rgb;
}
float3 DuskLinear(float3 c){
    // Decode the baked sRGB illumination, expanding the shoulder of lights.
    float3 v=lerp(c/12.92,pow(max((c+.055)/1.055,0),2.4),step(.04045,c));
    float l=max(v.x,max(v.y,v.z));
    float3 rgb=float3(dot(v,float3(.627404,.329283,.043313)),
                      dot(v,float3(.069097,.919540,.011362)),
                      dot(v,float3(.016391,.088013,.895596)));
    return rgb*(178+620*pow(l,6));
}
float3 DuskPlate(float2 px,float lod){
    // Keep the entire vertical composition on wide displays. Continue the
    // left sky and far shore and the right woodland with local material.
    float2 p=px;
    if(p.x<0){
        p.x=148*(1-exp(p.x/164));
        p.y-=min(14,-px.x*.11)*(1-smoothstep(320,475,p.y));
    }
    if(p.x>1536){
        float u=p.x-1536;
        p.x=1535-min(1,u/96)*(54+37*sin(.013*u+sin(.019*p.y)));
        p.y+=min(1,u/135)*14*sin(u*.025);
    }
    if(p.y<0)p.y=min(31,-p.y*.24);
    if(p.y>864)p.y=863-min(79,(p.y-864)*.31);
    return DuskSample(p,lod);
}
// Volumetric smoke. Integrate along the live eye ray through cross-sections
// that expand and drift as the plume rises from the chimney opening.
float3 DuskSmoke(float3 ray,float3 bg,float t){
    float optical=0;
    [unroll] for(int j=0;j<9;j++){
        float z=17.25+.39*j;
        float3 p=g_CamPos.xyz+ray*((z-g_CamPos.z)/max(ray.z,.1));
        float h=max(p.y-6.01,0);
        float2 axis=float2(7.14+.068*h+.063*h*h+.085*h*sin(h*2.1-.94*t),18.86+.06*h);
        float radius=.14+.26*h;
        float2 q=(p.xz-axis)/radius;
        float2 a=float2(p.x*.84+p.z*.49,p.y-.54*t);
        float n=Noise2D(a*3.1)+.46*Noise2D(a*6.75+t*.12)+.23*Noise2D(a*14.12);
        optical+=exp2(-2.2*dot(q,q))*max(n-.34,0)*smoothstep(0,.15,h)*(1-smoothstep(1.55,4.35,h));
    }
    return lerp(bg,float3(.043,.056,.084),1-exp(-1.38*optical));
}

float3 DuskShade(DuskVertex i,float2 px,float lod){
    int m=int(i.surface.x+.5);
    float t=g_CamPos.w;
    float3 c=DuskPlate(px,lod);
    // Keep blue sky between the moving branches at the edges of leaf clusters.
    if(m==8 && px.y<310 && c.b>c.r*1.35 && c.b>c.g*1.12 && c.b>.24) discard;
    // Reveal a clean strip of sky behind the moving envelope and burner.
    if(m==1 && abs(px.x-396)<61 && px.y>87 && px.y<232){
        float h=px.y;
        float r=h<142 ? 52*sqrt(saturate(1-((h-142)/49)*((h-142)/49))) :
                (h<197 ? 52-38*pow(saturate((h-142)/55),1.52) : 14);
        float a=1-smoothstep(r+1,r+5,abs(px.x-396));
        float3 sky=lerp(DuskSample(float2(334,h),lod),DuskSample(float2(458,h),lod),saturate((px.x-334)/124));
        c=lerp(c,sky,a*smoothstep(88,94,h)*(1-smoothstep(225,231,h)));
    }
    [branch] if(m==1 && px.x>1090 && px.x<1366 && px.y<223){
        float h=max(213-px.y,0);
        float center=1177+.23*h+.00062*h*h;
        float a=(1-smoothstep(15+.25*h,30+.38*h,abs(px.x-center)))*smoothstep(0,12,h);
        float3 sky=DuskSample(float2(545+px.x*.023,clamp(px.y,2,215)),2.1);
        c=lerp(c,sky,a*.92);
        c=DuskSmoke(normalize(i.world-g_CamPos.xyz),c,t);
    }
    if(m==7 && px.y>189 && px.y<214)
        c*=1+.06*sin(t*9.7)+.037*sin(t*17);
    // Do not duplicate the bright baked points behind the moving insects.
    if(px.x>1333 && px.x<1478 && px.y>384 && px.y<482 && c.g>1.17*c.b && c.g>1.06*c.r)
        c=lerp(c,DuskSample(px,4.2),smoothstep(.26,.64,c.g));
    float3 lit=DuskLinear(saturate(c));
    float3 p=i.rest;
    if(m==2 || m==3 || m==5 || m==6 || m==9){
        float2 st=float2(p.x+.71*p.z,p.y+.13*p.z);
        float n=Noise2D(st*(m==3?float2(35,292):float2(102,136)))-.5;
        float3 V=normalize(g_CamPos.xyz-i.world);
        float rim=1-saturate(abs(dot(i.normal,V)));
        lit*=1+.18*n+.045*rim*rim;
    }
    if(m==4){
        float flicker=.035*sin(t*4.2+p.x)+.022*sin(t*8.6+p.z);
        lit*=1+flicker;
        lit+=float3(.64,.9,1.5)*pow(1-saturate(abs(dot(i.normal,normalize(g_CamPos.xyz-i.world)))),3);
    }
    if(m==9) lit*=.88+.20*i.surface.y;
    if(m==1 && px.x>130 && px.x<380 && px.y>293 && px.y<410){
        float2 sun=(px-float2(282,388))/float2(34,7);
        lit+=float3(490,206,51)*exp2(-dot(sun,sun));
    }
    return lit;
}
)HLSL";
static const char* kTwilightWaterHlsl = R"HLSL(
// Reflected lights are fixed world positions. The lobe widens vertically
// with grazing angle. Filter narrow highlights over the pixel footprint.
float DuskLight(float3 p,float3 R,float3 lamp,float spread){
    float3 d=lamp-p;
    float inv=rsqrt(max(.01,d.x*d.x+d.z*d.z));
    float2 q=float2(R.x*d.z-R.z*d.x,d.y)*inv;
    q.y-=R.y;
    q/=float2(spread,.095);
    return exp2(-dot(q,q))*saturate(d.z*2);
}
float3 DuskWater(float3 p,float2 footprint){
    float3 V=normalize(g_CamPos.xyz-p);
    float t=g_CamPos.w;
    float dist=length(p-g_CamPos.xyz);
    float3 N=LakeNormal(p.xz,t,dist,V,.74*g_ScreenParams.w);
    // Resolve capillary ripples independently along and across the view.
    float2 q=p.xz*float2(2.9,7.4);

    float2 r=LakeRippleSlope(q-float2(t*.96,t*.54));
    N=normalize(N+float3(r.x*.004,0,r.y*.009)/(1+dot(footprint,footprint)));
    float3 R=reflect(-V,N);
    R.y=max(.008,R.y);
    R=normalize(R);
    float fresnel=.025+.975*pow(1-saturate(dot(V,N)),5);
    float2 sky=float2(768,432)+float2(R.x,-R.y)*(1080/max(.32,R.z));
    // Intersect a reflected ray with the distant hills, then the closer
    // waterfront. Do not feed the photographed water back into the lake.
    float3 hit=p+R*(max(0,22-p.z)/max(.18,R.z));
    float2 local=DuskProject(hit);
    float shore=(1-smoothstep(20,23,p.z))*smoothstep(786,882,local.x);
    float2 addr=lerp(sky,local,shore);
    addr.y=clamp(addr.y,0,470+30*shore);
    float3 source=DuskLinear(DuskPlate(addr,2.4+.68*dist/48));
    float3 deep=float3(1.1,2.55,4.5);
    float3 c=lerp(deep,min(source,160),.21+.53*fresnel);
    // Mix in the low-frequency tint below the viewer (shallow bed and
    // ambient shoreline occlusion), without projecting still ripples.
    float2 px=DuskProject(p);
    c=lerp(c,DuskLinear(DuskPlate(px,4.4)),.36);
    float sun=(R.x*.912+R.z*.410);
    float streak=exp2(-sun*sun*850)*exp2(-46*(R.y-.074)*(R.y-.074));
    float pier=DuskLight(p,R,float3(-5.34,1.10,15.6),.021)
              +DuskLight(p,R,float3(-2.17,1.07,15.6),.021)
              +DuskLight(p,R,float3(-.805,2.17,16.1),.018);
    float cabin=DuskLight(p,R,float3(3.43,2.84,19),.031)
               +DuskLight(p,R,float3(5.78,2.81,21.8),.044)
               +DuskLight(p,R,float3(6.91,2.69,21.8),.034);
    c+=float3(1,.50,.18)*((pier*244+cabin*155)*(.32+.68*fresnel));
    c+=float3(1,.57,.34)*streak*(95+89*fresnel);
    // Under the jetty and the dinghy.
    float2 dock=abs(p.xz-float2(-2.77,17.05))-float2(2.94,1.16);
    float2 boat=(p.xz-float2(-1.14,14.85))/float2(1.12,.81);
    c*=1-.76*exp2(-2.3*length(max(dock,0)));
    c*=1-.84*exp2(-1.4*dot(boat,boat));
    return c;
}
BENCH_SKYWATER_TYPE PSTwilight(DuskVertex i) BENCH_SKYWATER_SEMANTIC {
    float2 uv=DuskProject(i.rest);
    float2 span=fwidth(uv);
    float lod=clamp(log2(max(.01,max(span.x,span.y)))-.3,0,4);
    float3 nits;
    float2 q=i.world.xz*float2(2.9,7.4);
    float2 footprint=max(abs(ddx(q)),abs(ddy(q)));
    [branch] if(i.surface.x>9.5) nits=DuskWater(i.world,footprint);
    else nits=DuskShade(i,uv,lod);
#ifdef BENCH_MOTION
    SkyWaterMRT o;
    o.color=float4(nits,1);
    o.motion=BenchMotion(i.world,i.previous);
    o.depth=i.pos.z;
    return o;
#else
    return float4(nits,1);
#endif
}
)HLSL";
