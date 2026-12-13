#pragma once
static const char *g_AlpineMaterials = R"HLSL(
// Sawn timber. Distort the growth rings around a knot in each length of
// timber and filter the fine fibres to the pixel's projected footprint.
float3 Timber(float3 wp, inout float3 N, int id, out float rough)
{
    bool siding=id==1;
    float along=abs(N.z)>abs(N.x) ? wp.x : wp.z;
    float2 st=siding ? float2(along,wp.y-5.66) : float2(wp.y,along);
    float pitch=siding ? .19 : .17;
    float board=floor(st.y/pitch);
    float seed=Hash21(float2(board,siding ? 7 : 13));
    float v=frac(st.y/pitch)-.5;
    float width=fwidth(st.y)/pitch;
    float u=st.x+seed*8;
    float lengthId=floor(u*.55);
    float2 knot=float2(frac(u*.55)-.5,v-.46*(Hash21(float2(lengthId,board))-.5));
    knot*=float2(6.8,1.8);
    float r=length(knot);
    float bend=Noise2D(float2(u*1.35,seed*71))-.5;
    float flow=v+.17*bend+.37*knot.y*exp(-r*r*2.7);
    float phase=flow*40+2.6*Noise2D(float2(u*2.7,flow*3))+seed*17;
    float rings=sin(phase)*(1-smoothstep(1.0,4.0,fwidth(phase)));
    float fibres=Noise2D(float2(u*4.2,flow*31))-.5;
    fibres*=1-smoothstep(.03,.16,width);
    float eye=1-smoothstep(.09,.27,r);
    float edge=1-smoothstep(.34,.50,abs(v));
    float3 c=siding ? float3(.34,.157,.068) : float3(.145,.065,.028);
    c=lerp(c,c.ggg*float3(1.21,1.08,.94),.34*Noise2D(st*float2(.7,1.8)));
    c*=(.73+.46*seed+.21*bend+.105*rings+.33*fibres)*(1-.66*eye);
    if(siding) c*=lerp(.54,1.0,edge);
    float3 grainAxis=siding ? float3(0,1,0) :
        (abs(N.z)>abs(N.x) ? float3(1,0,0) : float3(0,0,1));
    float relief=.095*rings+.28*fibres+.18*eye*knot.y;
    N=normalize(N+(grainAxis-N*dot(grainAxis,N))*relief);
    rough=.59+.10*bend-.055*rings;
    return c;
}

// Material ids follow alpine::Material. Solid UVs are in metres. Spruce fans span a single shoot.
SceneMRT AlpineSurface(float3 wp, float3 N, float2 uv, float2 meta, float4 pixelPos)
{
    float3 V=normalize(g_CamPos.xyz-wp);
    int id=int(-meta.x+0.5);
    bool structure=id!=8 && id!=9;
    float blocked=saturate((-meta.x-float(id))*2.5);
    float3 geomN=N;
    float2 barkUV=id==9 ? float2(wp.x+wp.z,wp.y*.75) : uv.yx*float2(1.34,.23);
    float3 c;
    float gloss=.61;
    bool litLamp=id==5 && LampNits(g_SunDir.w)>0;
    if(id==1 || id==10) {
        c=Timber(wp,N,id,gloss);
    }
    else if(id==2 || id==7 || id==9)
    {
        float grain=g_TexBarkAlbedo.Sample(g_AnisoWrap,barkUV).r;
        c=id==7 ? float3(.29,.194,.115) : float3(.104,.048,.022);
        c*=.64+2.6*grain;
        if(id==7) {
            float wet=1-smoothstep(.02,.38,wp.y+grain*.38);
            c*=1.0-.54*wet; gloss=lerp(.56,.23,wet);
        }
    }
    else if(id==13)
    {
        // Three twisted hemp strands. Fade to the average fibre colour
        // when the pitch is smaller than the projected pixel footprint.
        float phase=18.849556*(uv.y-uv.x/.22);
        float resolved=1-smoothstep(1.0,3.14,fwidth(phase));
        c=float3(.43,.32,.195)*(1+.22*resolved*cos(phase));
        gloss=.84;
    }
    else if(id==12)
    {
        float2 p=uv*.38;
        float3 rock=g_TexRockAlbedo.Sample(g_AnisoWrap,p).rgb;
        float3 relief=g_TexRockNormal.Sample(g_AnisoWrap,p).xyz*2-1;
        float warm=Noise2D(wp.xz*1.8);
        c=lerp(float3(.16,.15,.13),float3(.26,.205,.149),warm)*(.63+1.34*rock);
        N=normalize(N+float3(relief.x,0,relief.y)*.17);
        gloss=.68-.16*rock.r;
    }
    else if(id==3 || id==4)
    {
        float3 stone=g_TexRockAlbedo.Sample(g_AnisoWrap,uv*.84).rgb;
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
        c=float3(.43,.32,.20);
        gloss=.88;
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
    if(LampNits(g_SunDir.w)>0 && abs(room.x)<3.86 && abs(room.z)<2.70 && room.y>.5 && room.y<5.8) {
        float3 toLamp=room.y>3.5 ? float3(-.74,4.46,-.85)-room :
            float3((room.x>0 ? 2.8 : -2.8)-.32,1.95,-1.14)-room;
        float3 toHall=float3(1.34,2.76,.85)-room;
        float bounce=1/(.45+dot(toLamp,toLamp))+.76/(.45+dot(toHall,toHall));
        diffuse+=float3(1,.48,.18)*bounce*(g_SunDir.w>1.5 ? 298 : 120);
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
    if(litLamp) o.direct=float4(float3(1,.52,.21)*LampNits(g_SunDir.w),2048.0);
    return o;
}

float AlpineTrail(float2 p, float relief)
{
    float t=saturate((p.y+23)/39);
    float pathX=lerp(-4.7,-11.0,t)+sin(12.56637*t)*1.32;
    float d=min(max(abs(p.x-pathX),p.y-16),max(abs(p.y-16),max(-11-p.x,p.x-4)));
    if(d>1.65 && (abs(p.x+11)>6 || abs(p.y-21)>5.5)) return 0;
    float verge=.19*(Noise2D(p*.91)-.5)+.28*(Noise2D(p*.32)-.5);
    float worn=1-smoothstep(.22,.91,d+relief*.46+verge);
    float yard=max(abs(p.x+11)-4.5,abs(p.y-21)-3.9);
    float porch=(1-smoothstep(0,1.17,yard+relief*.54))*(1-smoothstep(17.2,20.0,p.y));
    return max(worn,porch);
}
)HLSL";
