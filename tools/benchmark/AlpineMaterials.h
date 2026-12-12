#pragma once
static const char *g_AlpineMaterials = R"HLSL(
// Material ids follow alpine::Material. Solid UVs are in metres. Spruce fans span a single shoot.
SceneMRT AlpineSurface(float3 wp, float3 N, float2 uv, float2 meta, float4 pixelPos)
{
    float3 V=normalize(g_CamPos.xyz-wp);
    int id=int(-meta.x+0.5);
    bool structure=id!=8 && id!=9;
    float blocked=saturate((-meta.x-float(id))*2.5);
    float3 geomN=N;
    // Keep the timber courses continuous across wall sections around openings.
    if(id==1 && abs(N.y)<.5) uv=float2(abs(N.z)>.5 ? wp.x : wp.z,wp.y-2.66);
    float2 woodUV=uv*float2(0.23,1.34);
    float2 barkUV=id==9 ? float2(wp.x+wp.z,wp.y*.75) : woodUV.yx;
    float grain=g_TexBarkAlbedo.Sample(g_AnisoWrap,barkUV).r;
    float3 stone=g_TexRockAlbedo.Sample(g_AnisoWrap,uv*.84).rgb;
    float3 c=float3(.30,.122,.048);
    float gloss=.61;
    float3 emission=0.0.xxx;
    float age=Noise2D(wp.xz*1.1+wp.y*.29);
    float course=floor(uv.y*5.2);
    float joint=abs(frac(uv.y*5.2+.5)-.5);
    float seam=lerp(.54,1.0,smoothstep(.00,.065,joint));
    float frost=smoothstep(.4,.8,age);
    if(id==1 || id==2 || id==7 || id==9 || id==10)
    {
        if(id==2 || id==9) c=float3(.104,.048,.022);
        if(id==7) c=float3(.29,.194,.115);
        if(id==10) c=float3(.045,.15,.115);
        c*=.64+2.6*grain;
        if(id==1 || id==10) c*=seam*(.78+.36*Hash21(float2(course,4)));
        c=lerp(c,c.ggg*float3(1.11,1.04,.98),frost*.34);
        if(id==7) {
            float wet=1-smoothstep(.02,.38,wp.y+grain*.38);
            c*=1.0-.54*wet; gloss=lerp(.56,.23,wet);
        }
    }
    else if(id==3 || id==4)
    {
        float2 tile=uv*(id==3 ? float2(3.2,4.7) : float2(1.8,3.8));
        tile.x+=floor(tile.y)*.5;
        float2 gaps=abs(frac(tile+.5)-.5);
        float mortar=smoothstep(.012,.065,min(gaps.x,gaps.y));
        float tone=.75+.45*Hash21(floor(tile));
        c=id==3 ? float3(.074,.086,.093)*(.71+stone.r) : stone*float3(.93,.88,.79);
        c*=lerp(.47,tone,mortar);
        gloss=id==3 ? .37 : .76;
    }
    else if(id==5)
    {
        float warm=g_SunDir.w>1.5 ? 420.0 : (g_SunDir.w<.5 ? 165.0 : 38.0);
        emission=float3(1,.52,.21)*warm*(.78+.22*saturate(N.y+1));
        c=0.0.xxx;
    }
    else if(id==11)
    {
        float folds=sin(uv.x*68+sin(wp.y*6)*.52);
        c=float3(.71,.55,.36)*(.72+.24*folds);
        gloss=.9;
    }
    else if(id==8)
    {
        c=lerp(float3(.016,.058,.039),float3(.095,.189,.071),saturate(meta.y-.33));
        // Keep a dark inner layer behind each spray so the silhouette
        // and solid shadow geometry agree at every mip.
        float4 shoot=g_TexConiferAlb.Sample(g_AnisoWrap,uv);
        float4 needle=g_TexConiferNrm.Sample(g_AnisoWrap,uv);
        c=lerp(c*.71,shoot.rgb*1.22+c*.18,shoot.a);
        N=PerturbNormalCotangent(N,wp,uv,needle.xyz*2-1,.54*shoot.a);
        gloss=lerp(.75,.42,needle.a*shoot.a);
    }
    else { c=float3(.065,.067,.061); gloss=.32; }
    c*=meta.y;
    float sh=SampleShadowCSM(wp,geomN,pixelPos.xy,structure ? .56 : .85);
    float sun=g_ExtraParams.x>1.5 ? 1.0 : sh;
    float ndl=saturate(dot(N,g_SunDir.xyz));
    float spec=EvalGGXSpecular(N,V,g_SunDir.xyz,gloss,id==6 ? .36 : .04);
    float3 direct=(c*ndl*1.62+spec*.65)*sun*g_SunColorNits.rgb;
    float3 diffuse=lerp(g_HorizonNits.rgb*.067,g_ZenithNits.rgb*.16,saturate(N.y*.5+.5));
    // Warm room bounce is local to the inside of the shell.
    float3 room=wp-float3(-11,2.15,21);
    if(abs(room.x)<3.86 && abs(room.z)<2.70 && room.y>.5 && room.y<5.8) {
        float3 toLamp=room.y>3.5 ? float3(-.28,4.22,-1.66)-room :
            float3((room.x>0 ? 2.44 : -2.44)-.32,1.99,-1.34)-room;
        float3 toHall=float3(-.66,2.02,.55)-room;
        float bounce=1/(.45+dot(toLamp,toLamp))+.76/(.45+dot(toHall,toHall));
        diffuse+=float3(1,.48,.18)*bounce*(g_SunDir.w>1.5 ? 298 : (g_SunDir.w<.5 ? 120 : 17));
    }
    // RT already resolves part of the occlusion. Retain tight contacts.
    float skyVisibility=1-blocked*(g_ExtraParams.x>1.5 ? .52 : .87);
    float3 fill=EvalShadowFill(N,sh,ndl,1)*(structure ? .65 : 1.0);
    float3 ambient=c*(diffuse+fill)*skyVisibility+EvalNightLights(wp,N,c);
    SceneMRT o;
    o.direct=float4(max(direct,0.0.xxx),1);
    o.ambient=float4(max(ambient,0.0.xxx),1);
#ifdef BENCH_MOTION
    o.motion=BenchMotion(wp,wp); o.depth=pixelPos.z;
#endif
    if(g_ExtraParams.x>1.5) {
        SetRtSurface(o,geomN,sh,false);
        if(structure) o.ambient.a=-1.0-o.ambient.a;
    }
    // Reserve +2048 (the packed normal range ends at +2047) for lamp
    // radiance, which must not be multiplied by solar visibility or AO.
    if(id==5) o.direct=float4(emission,2048.0);
    return o;
}

float AlpineTrail(float2 p, float relief)
{
    float t=saturate((p.y+23)/39);
    float pathX=lerp(-4.7,-11.0,t)+sin(12.56637*t)*1.32;
    float d=min(max(abs(p.x-pathX),p.y-16),max(abs(p.y-16),max(-11-p.x,p.x-4)));
    float worn=1-smoothstep(.38,.93,d+relief*.36);
    float yard=max(abs(p.x+11)-4.5,abs(p.y-21)-3.9);
    return max(worn,1-smoothstep(0,1.17,yard+relief*.54));
}
)HLSL";
