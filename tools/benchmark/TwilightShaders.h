#pragma once
// Uses the shared FrameCB, lake spectrum and motion-vector convention.
// Surface numbers match twilight::Surface. Emit scene-linear BT.2020 nits.
static const char* kTwilightHlsl = R"HLSL(
struct DuskVertex {
    float4 pos : SV_Position;
    float3 world : TEXCOORD1;
    float3 normal : TEXCOORD2;
    float2 surface : TEXCOORD3;
    float2 uv : TEXCOORD5;
    float clipPlane : SV_ClipDistance0;
#ifdef BENCH_MOTION
    float3 previous : TEXCOORD4;
#endif
};

// One short burn per irregularly spaced time slot. Keep the first
// ignition near the reset pose and the same phase in the reflection.
float DuskBurn(float t){
    float cycle=floor(t/6.7);
    float start=.52+2.56*Hash21(float2(cycle,cycle*1.17));
    float age=t-cycle*6.7-start;
    float duration=1.12+.94*Hash21(float2(cycle+31,8.52));
    float pulse=smoothstep(0,.18,age)*(1-smoothstep(duration-.36,duration,age));
    return pulse*(.91+.056*sin(37*t)+.034*sin(59.3*t));
}
float3 DuskPosition(float3 p,float2 surface,float t) {
    int m=int(surface.x+.5);
    if(m==6){
        float roll=.017*sin(1.47*t),pitch=.011*sin(1.11*t);
        p.y+=.017*sin(1.74*t)+roll*(p.z-14.85)+pitch*(p.x+1.14);
        p.x+=.028*sin(.57*t);
        p.z+=.034*sin(.91*t);
    } else if(m==7 || (m==19 && p.z>100) || m==20){
        if(m==20){
            float burn=DuskBurn(t);
            float3 base=float3(-42.02222,27.73,122);
            p=base+(p-base)*float3(.16+.84*burn,.11+1.53*burn,.16+.84*burn);
        }
        p+=float3(1.86*sin(t*.097),.77*sin(t*.21),1.1*sin(t*.11));
    } else if(m==8 || m==9 || m==15 || m==17){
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
    o.surface=v.meta;
    o.uv=v.uv;
    o.normal=v.norm;
    o.world=DuskPosition(v.pos,v.meta,g_CamPos.w);
    o.pos=mul(float4(o.world,1),g_ViewProj);
    o.clipPlane=g_CamPos.y<0 && v.meta.x<10.5 ? o.world.y : 1;
#ifdef BENCH_MOTION
    o.previous=DuskPosition(v.pos,v.meta,g_TemporalParams.x);
#endif
    return o;
}
float3 DuskSky(float3 ray,float t){
    float2 q=ray.xy/max(.01,ray.z);
    float h=max(q.y,0);
    float2 toSun=q-float2(-.45,.052);
    float sunset=exp2(-dot(toSun*float2(3.2,12),toSun*float2(3.2,12)));
    float3 c=lerp(float3(38,39,48),float3(8,12,22),smoothstep(.02,.42,h));
    c+=float3(84,19,3)*sunset;
    c+=float3(263,81,12)*exp2(-dot(toSun,toSun)*1620);
    float2 moon=(q-float2(-.519,.343))/.016;
    float d=length(moon);
    float3 normal=float3(moon,sqrt(saturate(1-d*d)));
    float phase=smoothstep(-.21,.23,dot(normal,float3(.91,.18,.4)));
    float crater=.6+.61*Fbm4(moon*3.1)+.14*Noise2D(moon*23);
    c+=float3(16,21,32)*exp2(-.23*d*d);
    c=lerp(c,float3(213,236,300)*crater*(.11+.89*phase),1-smoothstep(.94,1.04,d));
    float2 g=q*63;
    float rnd=Hash21(floor(g));
    float2 star=frac(g)-.18-.64*float2(Hash21(floor(g)+27),Hash21(floor(g)-39));
    c+=float3(53,66,100)*step(.935,rnd)*exp2(-dot(star,star)*1250)*smoothstep(.16,.33,h);
    // Evaluate staggered layers of drifting cloud noise. Warm light catches
    // the lower rims. Modulate density at a second wind speed.
    float2 p=float2(q.x*10.2,h*54)-float2(.021*t,.012*t);
    p.y+=.32*Noise2D(p*.82);
    float field=.71*Fbm4(p)+.23*Fbm4(p*4.35)+.06*Noise2D(p*23);
    float cloud=smoothstep(.384,.575,field)*(1-smoothstep(.18,.37,h));
    float warm=exp2(-dot(toSun*float2(2.5,9),toSun*float2(2.5,9)));
    float rim=(1-smoothstep(.408,.552,field))*(.2+.8*warm);
    float3 clouds=lerp(float3(31,22,25),float3(5,8,15),smoothstep(.03,.24,h));
    clouds+=float3(110,31,9)*rim+float3(17,8,4)*warm;
    c=lerp(c,clouds,cloud);
    c+=float3(4400,2100,630)*(1-smoothstep(.005,.0064,length(toSun)));
    return c;
}

float3 DuskSmoke(float3 ray,float3 bg,float t,float range){
    float optical=0;
    [unroll] for(int j=0;j<10;j++){
        float z=17.25+.35*j;
        float dist=(z-g_CamPos.z)/max(ray.z,.1);
        float3 p=g_CamPos.xyz+ray*dist;
        float h=max(p.y-5.77,0);
        float2 axis=float2(7.14+.068*h+.063*h*h+.085*h*sin(h*2.1-.94*t),18.86+.06*h);
        float radius=.16+.25*h;
        float2 q=(p.xz-axis)/radius;
        float2 a=float2(p.x*.84+p.z*.49,p.y-.54*t);
        float n=Noise2D(a*3.1)+.46*Noise2D(a*6.75+t*.12)+.23*Noise2D(a*14.12);
        optical+=exp2(-2.2*dot(q,q))*max(n-.34,0)*smoothstep(0,.15,h)*
            (1-smoothstep(1.55,4.35,h))*saturate((range-dist)*3);
    }
    return lerp(bg,float3(1.2,1.65,2.7),1-exp(-1.38*optical));
}

float DuskShadow(float3 p,float3 n){
    float3 projected=mul(float4(p+n*.013+g_SunDir.xyz*.018,1),g_LightViewProjNear).xyz;
    float2 uv=projected.xy*float2(.5,-.5)+.5;
    float visible=0;
    [unroll] for(int k=0;k<6;k++)
        visible+=g_TexShadowNear.SampleCmpLevelZero(g_ShadowCmp,uv+POISSON12[k]*(2.2/4096),projected.z);
    return lerp(visible/6,1,smoothstep(.93,.99,max(abs(projected.x),abs(projected.y))));
}
float DuskLamp(float3 p,float3 n,float3 source,float power){
    float3 d=source-p;
    float r=dot(d,d);
    return power*(.09+.91*saturate(dot(n,d)*rsqrt(.0001+r)))/(.14+r+r*r*.23);
}
float3 DuskFog(float3 c,float3 p,float dist){
    float fog=1-exp(-max(0,dist-30)*.0085);
    float mist=(.48+.45*Noise2D(p.xz*.077+g_CamPos.w*.012))*exp2(-.5*abs(p.y-2.8));
    return lerp(c,float3(10,14,22)+float3(24,28,34)*mist,fog);
}

float3 DuskSurface(DuskVertex i,float3 V,float dist,float3 faceN,float lod){
    float3 p=i.world;
    float3 n=normalize(i.normal+float3(0,1e-6,0));
    int m=int(i.surface.x+.5);
    if(m==1 || m==9 || m==8 || m==15 || m==17)n=faceN;
    if(dot(n,V)<0)n=-n;
    float t=g_CamPos.w;
    float k=i.surface.y;
    float3 albedo=float3(.12,.068,.036);
    float rough=.64;
    float3 emit=0;
    float2 st=abs(n.y)>.68 ? p.xz : float2(abs(n.z)>abs(n.x)?p.x:p.z,p.y);
    [branch] if(m==1){
        float rock=Fbm4(p.xz*.28+p.y*.41);
        float ridges=Noise2D(float2(p.x+p.z,p.y*4));
        float haze=exp2(-abs(p.y-3.1)*.86)*Fbm4(float2(p.x*.144,p.z*.7+t*.036));
        float3 ridgeColor=lerp(float3(3.1,4.4,6.6),float3(14,18,30),k);
        ridgeColor*=.69+.45*rock+.17*ridges+.23*saturate(dot(n,float3(-.72,.35,-.3)));
        return ridgeColor+float3(15,17,22)*haze;
    }else if(m==2){
        float3 turf=g_TexGrassAlbedo.SampleLevel(g_AnisoWrap,p.xz*.44,lod).rgb;
        albedo=lerp(float3(.049,.074,.016),float3(.13,.175,.038),Noise2D(p.xz*1.72))*(.44+2.7*turf.g);
        albedo*=.47+.53*smoothstep(.02,.38,p.y);
        float3 normalTex=g_TexGrassNormal.SampleLevel(g_AnisoWrap,p.xz*.44,lod).xyz*2-1;
        n=normalize(n+float3(normalTex.x,0,normalTex.y)*.27);
    }else if(m==3 || m==6 || m==19 || m==21 || m==22){
        float2 board=m==21?p.zx:st;
        float id=floor(board.y*5.2);
        float seed=Hash21(float2(id,3));
        float w=frac(board.y*5.2);
        float2 knot=(frac(board*float2(.63,5.2)+float2(seed,0))-.5)*float2(10,1.6);
        float swirl=exp(-dot(knot,knot));
        float v=w+.11*Noise2D(float2(board.x*2.6,id))+.27*knot.y*swirl;
        float rings=sin(v*43+4.2*Noise2D(float2(board.x*2.7,v*4)));
        float pores=Noise2D(float2(board.x*7,v*34))-.5;
        float edge=smoothstep(0,.093,min(w,1-w));
        albedo=m==6?float3(.47,.35,.22):m==21?float3(.34,.22,.115):float3(.287,.13,.051);
        if(m==22)albedo=float3(.111,.045,.02);
        albedo*=(.73+.45*seed+.090*rings+.28*pores-.34*swirl)*(.49+.51*edge);
        float3 axis=abs(n.y)>.68?float3(1,0,0):float3(0,1,0);
        n=normalize(n+axis*(.08*rings+.24*pores+.24*(1-edge)*sign(w-.5)));
        rough=m==6?.38:.62;
    }else if(m==4){
        // Refract the view into a warm recessed room. Local light pools,
        // fabric folds and shelving vary with the direction through the pane.
        float2 room=p.xy-V.xy*(.51/max(.18,abs(V.z)));
        float glow=Noise2D(room*float2(2.4,1.9));
        float folds=.69+.31*Noise2D(room*float2(28,1.1));
        float shelf=smoothstep(.025,.079,abs(frac(room.y*2.9)-.5));
        float glass=pow(1-saturate(dot(n,V)),5);
        emit=float3(1,.38,.087)*(21+510*glow*glow*folds*(.22+.78*shelf))*(1-.66*glass);
        if(p.z>50)emit=float3(1,.49,.21)*(235+321*glow);
        albedo=float3(.026,.039,.061);rough=.15;
    }else if(m==5 || m==12 || m==13){
        float2 uv=st*.58;
        float3 rock=g_TexRockAlbedo.SampleLevel(g_AnisoWrap,uv,lod).rgb;
        float3 detail=g_TexRockNormal.SampleLevel(g_AnisoWrap,uv,lod).xyz*2-1;
        n=normalize(n+float3(detail.x,detail.y,detail.x*.34)*.33);
        albedo=rock*float3(.76,.71,.67);
        if(m==5){
            float wet=1-smoothstep(.03,.31,p.y);
            float grain=Noise2D(p.xz*82+p.y*35);
            float split=Fbm4(float2(p.x+p.z,p.y*1.72)*3.9);
            albedo=lerp(float3(.051,.055,.06),float3(.26,.26,.23),saturate((split-.29)*2.1));
            albedo*=(.57+.82*grain)*(1-.47*wet);
            n=normalize(lerp(n,faceN*sign(dot(faceN,V)),.31));
            albedo=lerp(albedo,float3(.057,.092,.02),smoothstep(.48,.8,Noise2D(p.xz*3))*saturate(n.y));
            rough=.69-.46*wet;
        }else{
            float2 tile=m==12?float2(p.z*.31+p.x*2.8,p.y*5.8):st*float2(2.67,5.68);
            tile.x+=floor(tile.y)*.5;
            float2 edge=min(frac(tile),1-frac(tile));
            float mortar=smoothstep(.02,.09,min(edge.x,edge.y));
            albedo=m==12?float3(.053,.065,.09)*(.59+rock.r):rock*float3(.96,.82,.67);
            albedo*=lerp(.29,.76+.47*Hash21(floor(tile)),mortar);
            rough=m==12?.39:.67;
        }
    }else if(m==7){
        float stripe=1-smoothstep(.031,.041,abs(i.uv.y-.36));
        float angle=atan2(n.z,n.x);
        float seam=abs(frac(angle*2.546479+.5)-.5);
        albedo=lerp(float3(.015,.083,.32),float3(.59,.66,.73),stripe)*(.52+.48*smoothstep(0,.052,seam));
        float burn=DuskBurn(t);
        float skirt=pow(saturate(i.uv.y),11);
        emit=float3(1,.27,.042)*(2.5*skirt+burn*(231*skirt+17*pow(saturate(i.uv.y),4)));
        emit*=.60+.40*smoothstep(0,.06,seam);
    }else if(m==8 || m==9 || m==17 || m==23){
        float pick=Noise2D(p.xz*2.9);
        albedo=m==9?lerp(float3(.067,.132,.022),float3(.22,.269,.051),pick):
                     lerp(float3(.014,.047,.021),float3(.081,.128,.029),pick);
        if(m==17){
            float shoots=Noise2D(float2(p.x+p.z,p.y)*38);
            albedo*=.33+.65*shoots;
        }
        albedo*=k;
        rough=.51;
    }else if(m==14){
        float2 bark=float2(p.x+p.z,p.y*.56);
        float r=g_TexBarkAlbedo.SampleLevel(g_AnisoWrap,bark,lod).r;
        albedo=float3(.125,.065,.027)*(.31+3.1*r);
        float3 grain=g_TexBarkNormal.SampleLevel(g_AnisoWrap,bark,lod).xyz*2-1;
        n=normalize(n+float3(grain.x,grain.y,.1)*.52);
    }else if(m==15){
        albedo=k<.3?float3(.55,.17,.29):k<.57?float3(.34,.18,.47):float3(.79,.76,.7);
    }else if(m==16 || m==20){
        if(m==20) return float3(1,.43,.075)*(18+8500*DuskBurn(t));
        return float3(1,.452,.122)*1650*(.96+.04*sin(8.3*t+p.x));
    }else if(m==0)albedo=float3(.66,.026,.008);
    else if(m==18){albedo=float3(.31,.17,.047);rough=.24;}

    float sh=DuskShadow(p,n);
    float3 L=g_SunDir.xyz;
    float diffuse=saturate(dot(n,L));
    bool leaf=(m==8 || m==9 || m==15 || m==17);
    if(leaf)diffuse+=.54*saturate(-dot(n,L));
    float3 ambient=lerp(float3(9,8,8),float3(27,33,45),saturate(n.y*.52+.48));
    if(m==7)ambient*=2.6;
    if(m==23)ambient*=.57;
    if(m==3 || m==2 || m==8 || m==9 || m==14 || m==17)
        albedo=lerp(albedo,dot(albedo,float3(.26,.68,.06)).xxx,.24);
    float3 sun=float3(110,69,34)*sh;
    float3 c=albedo*(ambient+sun*diffuse)+sun*EvalGGXSpecular(n,V,L,rough,.04)*.55;
    [branch] if(p.z<42){
        float lit=DuskLamp(p,n,float3(3.56,2.89,19.5),166)
                 +DuskLamp(p,n,float3(6.51,2.66,20.23),205)
                 +DuskLamp(p,n,float3(10.98,2.62,23.6),103)
                 +DuskLamp(p,n,float3(-5.34,1.1,15.55),51)
                 +DuskLamp(p,n,float3(-2.17,1.08,15.55),53)
                 +DuskLamp(p,n,float3(-.805,2.17,16.05),77);
        c+=albedo*float3(1,.54,.24)*lit;
        if(p.x>8 && p.z>13)c+=albedo*float3(13,26,2)*exp(-.55*dot(p.xz-float2(10.2,16.7),p.xz-float2(10.2,16.7)));
    }
    if(m==19 && p.z>100)c+=albedo*float3(42,14,2)*DuskBurn(t);
    if(m==7 || m==19 || m==20) return c+emit;
    return DuskFog(c,p,dist)+emit;
}
)HLSL";
static const char* kTwilightWaterHlsl = R"HLSL(
float3 DuskWater(float3 p,float3 V,float dist,float2 footprint){
    float t=g_CamPos.w;
    float3 N=LakeNormal(p.xz,t,dist,V,.74*g_ScreenParams.w);
    N.xz*=float2(.38,.57);
    float2 q=p.xz*float2(2.9,7.4);
    float2 r=LakeRippleSlope(q-float2(t*.96,t*.54));
    N=normalize(N+float3(r.x*.004,0,r.y*.009)/(1+dot(footprint,footprint)));
    float3 R=LakeReflection(-V,N);
    // Look up the mirrored camera along the reflected ray. At grazing
    // incidence, attenuate the offset if it would pass the frame boundary.
    float4 clipPos=mul(float4(R.x,-R.y,R.z,0),g_ViewProj);
    float2 uv=clipPos.xy/max(.01,clipPos.w)*float2(.5,-.5)+.5;
    float4 basePos=mul(float4(p,1),g_ViewProj);
    float2 centerUV=basePos.xy/max(.01,basePos.w)*float2(.5,-.5)+.5;
    float2 offset=uv-centerUV;
    float2 limit=lerp(centerUV,1-centerUV,step(0,offset));
    float2 bound=limit/max(abs(offset),.0001);
    uv=centerUV+offset*saturate(min(bound.x,bound.y)*.96);
    float2 blur=float2(.85,1.26)*g_ScreenParams.zw;
    float3 reflection=g_TexWaterRtRefl.SampleLevel(g_LinearClamp,uv,0).rgb*.42;
    reflection+=g_TexWaterRtRefl.SampleLevel(g_LinearClamp,uv+blur,0).rgb*.145;
    reflection+=g_TexWaterRtRefl.SampleLevel(g_LinearClamp,uv-blur,0).rgb*.145;
    reflection+=g_TexWaterRtRefl.SampleLevel(g_LinearClamp,uv+float2(blur.x,-blur.y),0).rgb*.145;
    reflection+=g_TexWaterRtRefl.SampleLevel(g_LinearClamp,uv+float2(blur.x,-blur.y),0).rgb*.145;
    float fresnel=.025+.975*pow(1-saturate(dot(V,N)),5);
    float3 bed=g_TexRockAlbedo.SampleLevel(g_AnisoWrap,p.xz*.78+N.xz*.17,1).rgb;
    float3 deep=float3(.94,2.52,4.14)+bed*float3(15,13,9)*(1-smoothstep(5,9,p.z));
    float3 c=lerp(deep,reflection,.21+.55*fresnel);
    c+=float3(1.7,2.1,2.7)*smoothstep(10,28,p.z);
    float3 L=normalize(float3(-.45,.052,1));
    float2 sun=float2(R.x*L.z-R.z*L.x,R.y-L.y)*float2(49,10.3);
    // A broad scattered reflection and a narrow highlight, with smooth
    // horizon attenuation. The mirrored pass already occludes the disk.
    float visibility=.62+.38*saturate(dot(reflection,float3(.02,.04,.01)));
    float glint=exp2(-dot(sun,sun));
    c+=float3(142,66,23)*glint*visibility*(.51+.49*saturate(.55+N.z*19));
    float2 dock=abs(p.xz-float2(-2.77,17.05))-float2(2.94,1.16);
    float2 boat=(p.xz-float2(-1.14,14.85))/float2(1.12,.81);
    c*=1-.76*exp2(-2.3*length(max(dock,0)));
    c*=1-.84*exp2(-1.4*dot(boat,boat));
    return c;
}
BENCH_SKYWATER_TYPE PSTwilight(DuskVertex i) BENCH_SKYWATER_SEMANTIC {
    float3 delta=i.world-g_CamPos.xyz;
    float dist=length(delta);
    float3 ray=delta/max(.01,dist);
    float3 dx=ddx(i.world),dy=ddy(i.world);
    float2 fp=max(abs(dx.xz),abs(dy.xz))*float2(2.9,7.4);
    float3 faceN=normalize(cross(dx,dy)+float3(0,1e-10,0));
    float lod=clamp(log2(max(.001,490*max(length(dx),length(dy)))),0,7);
    int m=int(i.surface.x+.5);
    float3 nits;
    [branch] if(m==10) nits=DuskWater(i.world,-ray,dist,fp);
    else {
        [branch] if(m==11) nits=DuskSky(ray,g_CamPos.w);
        else nits=DuskSurface(i,-ray,dist,faceN,lod);
        float3 atChimney=g_CamPos.xyz+ray*((18.86-g_CamPos.z)/max(.1,ray.z));
        [branch] if(dist>17 && atChimney.x>5.1 && atChimney.x<10.5 && atChimney.y>5.65)
            nits=DuskSmoke(ray,nits,g_CamPos.w,dist);
    }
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
