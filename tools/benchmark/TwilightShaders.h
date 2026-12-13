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
    } else if(m==8 || m==9 || m==15 || m==17 || m==27 || m==28){
        float wind=sin(p.x*.72+p.z*1.35-t*1.7)+.4*sin(3.21*t+p.x*2.7);
        p.x+=(m==9?.009:m==28?.018:.013)*wind*surface.y;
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
// Smooth world-space canopy shelter supplements the directional shadow
// map with reduced sky visibility under the oak and grove by the lodge.
float DuskMeadowShelter(float3 p){
    float2 q=(p.xz-float2(7.7,10.7))/float2(3.0,4.2);
    float nearOak=exp(-dot(q,q));
    float rightGrove=smoothstep(7.5,11.3,p.x)*smoothstep(10,16,p.z)*(1-smoothstep(28,36,p.z));
    float lodge=smoothstep(6.6,9.3,p.x)*smoothstep(17,21,p.z)*(1-smoothstep(28,32,p.z));
    return saturate(max(.77*nearOak,max(.88*rightGrove,.67*lodge)));
}
float3 DuskFog(float3 c,float3 p,float dist){
    float fog=1-exp(-max(0,dist-29)*.0063);
    return lerp(c,float3(10,12,19),fog);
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
    // The lightest blue scatter belongs to the most distant ridge.
    // Share an aerial-perspective curve across ground, forest and village.
    [branch] if(m==1 || (m>=23 && m<=26)){
        float haze=1-exp(-max(0,p.z-48)*.0084);
        float3 scatter=float3(11.9,14.4,22.9);
        float3 base=0;
        if(m==23){
            float top=saturate(n.y);
            float sunward=saturate(-n.x*.81+.42*top);
            float patch=Noise2D(p.xz*.78);
            float needles=Noise2D(float2(p.x+p.z,p.y)*19);
            base=lerp(float3(1.37,2.1,2.63),float3(3.9,5.1,4.7),patch)*k*
                 (.54+.38*needles+.47*sunward);
            base+=float3(2.6,1.9,1.17)*sunward*top*patch;
            // Keep neighbouring stands distinct even through the blue haze.
            if(p.z>81){
                float canopy=Noise2D(p.xz*.19);
                base*=.69+.66*canopy;
                haze*=.85+.11*canopy;
            }
        }else if(m==24){
            float wall=.49+.47*saturate(-n.z)+.17*Noise2D(p.xz*17+p.y*8);
            float foundation=smoothstep(-.015,.17,i.uv.x);
            float eaves=smoothstep(0,.152,i.uv.y-i.uv.x);
            float beam=1-smoothstep(.04,.12,abs(frac(i.uv.x*3.1)-.5));
            float warmth=smoothstep(.15,.83,Noise2D(float2(p.x+p.z,p.y)*4.7));
            float ao=i.uv.y>0 ? (.18+.82*foundation)*(.42+.58*eaves) : 1;
            base=float3(6.7,6.22,5.1)*k*wall*ao*(1-.38*beam);
            base+=float3(10,4.1,1.1)*max(0,k-1.27)+float3(3.9,1.16,.19)*warmth*ao;
        }else if(m==25){
            base=lerp(float3(1.08,1.51,2.41),float3(4.37,2.8,2.58),k)*
                 (.67+.62*saturate(-n.x)+.31*Noise2D(p.xz*15));
        }else if(m==26){
            float3 bulb=lerp(float3(1,.36,.10),float3(1,.61,.27),saturate(k-.65));
            return bulb*(208*k+105*k*k)*exp(-.027*(p.z-55));
        }else{
            float2 loc=p.xz*float2(.71,.52)+p.y*float2(.18,-.21);
            float crags=Fbm4(loc*1.12);
            float face=saturate(dot(n,normalize(float3(-.84,.46,-.23))));
            float gullies=abs(Fbm4(loc*float2(1.27,.53)+1.4*crags)-.49);
            float trees=Noise2D(p.xz*3.18);
            float treeLine=saturate(i.uv.x+.22*(crags-.48));
            float3 spruce=lerp(float3(1.41,2.23,2.89),float3(4.07,5.13,5.12),trees);
            float3 shale=lerp(float3(2.2,2.96,4.83),float3(11.9,13.6,17.4),
                 saturate(.86*face+.5*crags-.18));
            float ledge=smoothstep(.57,.84,face*.43+crags*.57+gullies*.42);
            shale+=float3(36,38,43)*ledge*smoothstep(11,17,p.y);
            base=lerp(spruce,shale,treeLine)*(.54+.61*crags+.33*face);
            base+=float3(3.2,3.83,6.7)*k*(.35+.65*face)*(.19+.81*treeLine);
            base*=1-.76*i.uv.y;
            haze*=1-.24*treeLine;
        }
        return lerp(base,scatter,haze);
    }else if(m==27){
        // Keep the shadows under the oak green even in the blue dusk.
        float3 leafN=normalize(.72*n+.45*faceN*sign(dot(faceN,V)));
        float sky=saturate(leafN.y*.65+.44);
        float edge=saturate(dot(leafN,float3(-.86,.46,.21)));
        float shade=DuskShadow(p,leafN);
        float green=Noise2D(p.xz*1.24+p.y*.63);
        float3 fol=lerp(float3(.041,.079,.031),float3(.136,.172,.042),green);
        float3 canopyLight=fol*(float3(17,23,26)+float3(19,24,29)*sky);
        canopyLight+=fol*float3(109,68,31)*edge*(.26+.74*shade);
        float rim=pow(saturate(1-abs(dot(leafN,V))),3);
        return (canopyLight+float3(12,7,3)*rim*edge)*k+float3(.64,.81,1.12);
    }else if(m==28){
        // Root occlusion and transmitted light at the tips are interpolated
        // down each blade. Only the free end moves in the wind.
        float tips=saturate(k);
        float patch=Noise2D(p.xz*1.53);
        float3 green=lerp(float3(.079,.122,.034),float3(.202,.243,.069),patch)*i.uv.x;
        float shelter=DuskMeadowShelter(p);
        float3 sky=float3(32,38,53)*(.78+.22*abs(n.y))*lerp(1,.34,shelter);
        float3 L=g_SunDir.xyz;
        float shadow=DuskShadow(p,n)*lerp(1,.32,shelter);
        float back=abs(dot(n,L));
        float3 light=sky+float3(69,47,19)*shadow*(.27+.73*back);
        // Thin blades transmit light from the porch on both sides. Tilt
        // the diffuse normal upward to soften the transitions between tufts.
        if(p.z>12 && p.z<25){
            float3 lawnN=normalize(float3(n.x*.30,.92,n.z*.30));
            float porch=DuskLamp(p,lawnN,float3(3.62,1.55,17.25),107)
                       +DuskLamp(p,lawnN,float3(6.17,2.8,18.3),132)
                       +DuskLamp(p,lawnN,float3(10.98,2.62,23.6),102);
            light+=float3(1,.67,.36)*porch*lerp(1,.52,shelter);
            float2 d=p.xz-float2(10.2,16.7);
            light+=float3(15,20,2)*exp(-.38*dot(d,d))*lerp(1,.42,shelter);
        }
        float3 edge=float3(8.7,5.25,2.3)*tips*tips*back*(.32+.68*shadow)*lerp(1,.40,shelter);
        return DuskFog(green*light*(.43+.97*tips)+edge,p,dist);
    }else if(m==2){
        float3 turf=g_TexGrassAlbedo.SampleLevel(g_AnisoWrap,p.xz*.44,lod).rgb;
        albedo=lerp(float3(.049,.074,.016),float3(.13,.175,.038),Noise2D(p.xz*1.72))*(.44+2.7*turf.g);
        float thatch=Noise2D(p.xz*float2(91,64));
        albedo*=(.26+.36*smoothstep(.02,.38,p.y))*(.57+.81*thatch);
        float3 normalTex=g_TexGrassNormal.SampleLevel(g_AnisoWrap,p.xz*.44,lod).xyz*2-1;
        n=normalize(n+float3(normalTex.x,0,normalTex.y)*.27);
    }else if(m==3 || m==6 || m==19 || m==21 || m==22){
        float2 board=m==21 && abs(n.y)>.62?p.zx:st;
        if(m==3 && p.y>3.64 && p.z>21 && p.z<22.5)board=board.yx;
        float id=floor(board.y*5.2);
        float seed=Hash21(float2(id,3));
        float w=frac(board.y*5.2);
        float2 knot=(frac(board*float2(.63,5.2)+float2(seed,0))-.5)*float2(10,1.6);
        float swirl=exp(-dot(knot,knot));
        float v=w+.11*Noise2D(float2(board.x*2.6,id))+.27*knot.y*swirl;
        float rings=sin(v*43+4.2*Noise2D(float2(board.x*2.7,v*4)));
        float pores=Noise2D(float2(board.x*7,v*34))-.5;
        float edge=smoothstep(0,.093,min(w,1-w));
        albedo=m==6?float3(.47,.35,.22):m==21?float3(.34,.22,.115):float3(.21,.125,.070);
        if(m==22)albedo=float3(.111,.045,.02);
        albedo*=(.73+.45*seed+.090*rings+.28*pores-.34*swirl)*(.49+.51*edge);
        float3 axis=abs(n.y)>.68?float3(1,0,0):float3(0,1,0);
        n=normalize(n+axis*(.08*rings+.24*pores+.24*(1-edge)*sign(w-.5)));
        rough=m==6?.38:.62;
    }else if(m==4){
        // Refract the view into a warm recessed room. Local light pools,
        // fabric folds and shelving vary with the direction through the pane.
        float3 wallT=normalize(float3(-n.z,0,n.x)+float3(1e-5,0,0));
        float2 room=float2(dot(p,wallT),p.y)-float2(dot(V,wallT),V.y)*(.51/max(.18,abs(dot(V,n))));
        float glow=Noise2D(room*float2(2.4,1.9));
        float2 shelving=room*float2(3,3.8);
        float2 region=frac(shelving);
        float bookSpines=Noise2D(float2(room.x*37,floor(shelving.y)*17));
        float interior=lerp(.22,1.,smoothstep(.27,.58,region.y+.44*bookSpines));
        float muntin=smoothstep(.018,.056,min(region.x,1-region.x));
        float folds=.69+.31*Noise2D(room*float2(28,1.1));
        float shelf=smoothstep(.025,.079,abs(frac(room.y*2.9)-.5));
        float glass=pow(1-saturate(dot(n,V)),5);
        emit=float3(1,.416,.123)*(12+345*glow*glow*folds*(.057+.94*shelf))*(1-.66*glass);
        emit*=lerp(.24,1.31,interior)*(.46+.54*muntin);
        float2 lampUV=(frac(room*float2(.92,.9))-.5)*float2(14,21);
        emit+=float3(310,165,73)*exp2(-dot(lampUV,lampUV));
        if(p.z>50)emit=float3(1,.49,.21)*(46+235*glow*glow);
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
            albedo*=(.57+.82*grain)*(1-.47*wet)*(1-.43*i.uv.x);
            n=normalize(lerp(n,faceN*sign(dot(faceN,V)),.59));
            albedo=lerp(albedo,float3(.057,.092,.02),smoothstep(.48,.8,Noise2D(p.xz*3))*saturate(n.y));
            rough=.69-.46*wet;
        }else{
            float2 tile=m==12?float2(p.z*.31+p.x*2.8,p.y*5.8):st*float2(2.67,5.68);
            tile+=float2(.095,.046)*(Noise2D(tile*4.8)-.5);
            if(m==13)tile.x+=.39*Hash21(floor(tile.y).xx);
            tile.x+=floor(tile.y)*.5;
            float2 edge=min(frac(tile),1-frac(tile));
            float mortar=smoothstep(.017,.113,min(edge.x,edge.y));
            n=normalize(n+float3(sign(.5-frac(tile.x)),sign(.5-frac(tile.y)),0)*.35*(1-mortar));
            albedo=m==12?float3(.053,.065,.09)*(.59+rock.r):rock*float3(.96,.82,.67);
            albedo*=lerp(.29,.76+.47*Hash21(floor(tile)),mortar);
            rough=m==12?.39:.67;
        }
    }else if(m==7){
        float stripe=1-smoothstep(.031,.041,abs(i.uv.y-.36));
        float angle=atan2(n.z,n.x);
        float seam=abs(frac(angle*2.546479+.5)-.5);
        albedo=lerp(float3(.076,.127,.256),float3(.39,.44,.51),stripe)*(.52+.48*smoothstep(0,.052,seam));
        float burn=DuskBurn(t);
        float skirt=pow(saturate(i.uv.y),24);
        emit=float3(1,.27,.042)*(1.6*skirt+burn*(34*skirt+2*pow(saturate(i.uv.y),10)));
        emit*=.60+.40*smoothstep(0,.06,seam);
    }else if(m==8 || m==9 || m==17){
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
        float2 bark=float2(p.x-.68*p.z,p.y*.41);
        bark.x+=.048*Noise2D(bark*4)+.011*Noise2D(bark*15);
        float r=g_TexBarkAlbedo.SampleLevel(g_AnisoWrap,bark,lod).r;
        albedo=float3(.125,.065,.027)*(.31+3.1*r);
        float3 grain=g_TexBarkNormal.SampleLevel(g_AnisoWrap,bark,lod).xyz*2-1;
        float2 wood=bark*float2(28,8);
        float fissure=.61*Noise2D(wood)+.39*Noise2D(wood*3.49);
        float groove=smoothstep(.22,.62,fissure);
        float slope=Noise2D(wood+float2(.37,0))-Noise2D(wood-float2(.37,0));
        albedo*=float3(.97,1.17,1.49)*(.22+1.53*groove);
        float3 tangent=float3(-n.z,0,n.x);
        n=normalize(n+float3(grain.x,grain.y,.1)*.69+tangent*slope*1.72);
    }else if(m==15){
        albedo=k<.3?float3(.55,.17,.29):k<.57?float3(.34,.18,.47):float3(.79,.76,.7);
    }else if(m==16 || m==20){
        if(m==20) return float3(1,.43,.075)*(18+8500*DuskBurn(t));
        return float3(1,.49,.17)*(p.z>50?580:1520)*(.96+.04*sin(8.3*t+p.x));
    }else if(m==0)albedo=float3(.66,.026,.008);
    else if(m==18){albedo=float3(.31,.17,.047);rough=.24;}

    bool lawn=m==2 || m==9 || m==15;
    float shelter=lawn?DuskMeadowShelter(p):0;
    float sh=DuskShadow(p,n)*lerp(1,.32,shelter);
    float3 L=g_SunDir.xyz;
    float diffuse=saturate(dot(n,L));
    bool leaf=(m==8 || m==9 || m==15 || m==17);
    if(leaf)diffuse+=.54*saturate(-dot(n,L));
    float3 ambient=lerp(float3(9,8,8),float3(27,33,45),saturate(n.y*.52+.48))*lerp(1,.34,shelter);
    if(m==7){
        float edge=pow(1-saturate(dot(V,n)),3);
        ambient*=1.72+.28*Noise2D(i.uv*float2(40,18));
        emit+=float3(32,16,6)*edge*saturate(-n.x);
    }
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
        lit+=DuskLamp(p,n,float3(4.05,2.14,17.33),114)
            +DuskLamp(p,n,float3(6.17,2.8,18.3),92)
            +DuskLamp(p,n,float3(4.4,2.27,19.01),112)
            +DuskLamp(p,n,float3(3.62,1.55,17.25),76);
        c+=albedo*float3(1,.62,.34)*lit*lerp(1,.52,shelter);
        // Low grazing orange rim and blue skylight on the nearer bank.
        float rim=pow(1-saturate(dot(n,V)),3);
        float graze=saturate(dot(n,normalize(float3(-.76,.29,.45))));
        if(m==5 || m==14 || m==8 || m==9 || m==15)
            c+=float3(1,.67,.34)*(.14+.86*sh)*graze*(3.9+46*rim)*(.26+.74*Noise2D(st*83))*lerp(1,.40,shelter);
        if(m==6)c+=float3(9,8,7)*smoothstep(.06,.29,p.y)*(.24+.76*saturate(-n.z));
        if(m==8 || m==9 || m==15){
            float translucency=saturate(dot(-n,L))*(.26+.74*sh)*lerp(1,.40,shelter);
            float fleck=Noise2D(p.xy*9+p.z*2);
            c+=float3(1,.61,.16)*translucency*smoothstep(.4,.8,fleck)*(m==8?64:32);
        }
        if(m==5){
            float facet=saturate(dot(n,normalize(float3(-.69,.55,.13))));
            float fleck=Noise2D(float2(p.x+p.z,p.y)*66);
            c+=albedo*(13+27*graze+float3(145,90,54)*pow(facet,4)*(.16+1.46*fleck));
        }
        if(m==14)c+=albedo*float3(58,47,38)*pow(saturate(-n.x),2);
        if(m==12)c+=albedo*float3(41,49,62)*saturate(n.y+.24);
        if(m==4 || m==3 || m==13 || m==12 || m==21){
            float abrasion=Fbm4(st*5.7);
            float warmEdge=saturate(dot(n,normalize(float3(-.75,.48,-.41))));
            c*=.64+.77*abrasion;
            c+=albedo*float3(1,.76,.53)*pow(warmEdge,3)*(8+41*abrasion);
        }
        if(lawn && p.x>8 && p.z>13)c+=albedo*float3(17,22,2)*exp(-.43*dot(p.xz-float2(10.2,16.7),p.xz-float2(10.2,16.7)))*lerp(1,.42,shelter);
    }
    if(m==19 && p.z>100)c+=albedo*float3(42,14,2)*DuskBurn(t);
    if(m==7 || m==19 || m==20) return c+emit;
    return DuskFog(c,p,dist)+emit;
}
)HLSL";
static const char* kTwilightWaterHlsl = R"HLSL(
// A rough lobe for sub-pixel light sources. The planar target supplies
// the actual mirror image. Use the same tilted facets for its warm tails.
float DuskLobe(float3 ray,float3 source,float width,float spread){
    float3 virtualLight=source*float3(1,-1,1)-g_CamPos.xyz;
    float inv=rsqrt(max(.01,dot(virtualLight.xz,virtualLight.xz)));
    float2 delta=float2(ray.x*virtualLight.z-ray.z*virtualLight.x,-virtualLight.y)*inv;
    delta.y-=ray.y;
    delta/=float2(width,spread);
    return exp2(-dot(delta,delta));
}
float3 DuskWater(float3 p,float3 V,float dist,float2 footprint){
    float t=g_CamPos.w;
    float3 N=LakeNormal(p.xz,t,dist,V,.74*g_ScreenParams.w);
    N.xz*=float2(.21,.41);
    float2 swell=LakeRippleSlope(p.xz*float2(.54,1.92)-float2(.29,.58)*t);
    N.xz+=swell*float2(.0018,.0032)/(1+.28*dot(footprint,footprint));
    float2 q=p.xz*float2(1.63,5.25);
    float2 r=LakeRippleSlope(q-float2(t*.96,t*.54));
    N=normalize(N+float3(r.x*.0046,0,r.y*.0091)/(1+dot(footprint,footprint)));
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
    float2 blur=float2(1.74,2.1)*g_ScreenParams.zw;
    float3 reflection=g_TexWaterRtRefl.SampleLevel(g_LinearClamp,uv,0).rgb*.42;
    reflection+=g_TexWaterRtRefl.SampleLevel(g_LinearClamp,uv+blur,0).rgb*.145;
    reflection+=g_TexWaterRtRefl.SampleLevel(g_LinearClamp,uv-blur,0).rgb*.145;
    reflection+=g_TexWaterRtRefl.SampleLevel(g_LinearClamp,uv+float2(blur.x,-blur.y),0).rgb*.145;
    reflection+=g_TexWaterRtRefl.SampleLevel(g_LinearClamp,uv+float2(blur.x,-blur.y),0).rgb*.145;
    float fresnel=.025+.975*pow(1-saturate(dot(V,N)),5);
    float3 bed=g_TexRockAlbedo.SampleLevel(g_AnisoWrap,p.xz*.78+N.xz*.17,1).rgb;
    float3 deep=float3(.94,2.52,4.14)+bed*float3(15,13,9)*(1-smoothstep(5,9,p.z));
    // Short ripples interrupt the long vertical reflections, even near
    // the camera where a single large wave spans many pixels.
    float2 capillary=p.xz*float2(3.2,16.3)-t*float2(.85,.51);
    float ridge=Noise2D(capillary+6*N.xz);
    float micro=Noise2D(capillary*2.7+float2(0,t*.73));
    float breakup=smoothstep(.23,.73,.68*ridge+.32*micro);
    float3 c=lerp(deep,min(reflection,368),(.22+.39*fresnel)*(.62+.64*breakup));
    c+=float3(1.8,2.1,2.9)*(.74+.26*saturate(N.z*27+.5));
    c+=float3(1.7,2.1,2.7)*smoothstep(10,28,p.z);
    float3 L=normalize(float3(duskWest,1));
    float azimuth=R.x*L.z-R.z*L.x;
    float2 sun=float2(azimuth*48,(R.y-L.y)*5.35);
    float specTilt=N.z+.28*N.x+.061*(ridge-.5)+.028*(micro-.5);
    float flash=smoothstep(.002,.021,specTilt);
    float glint=exp2(-dot(sun,sun));
    c+=float3(117,65,31)*glint*(.10+1.87*flash);
    float pier=DuskLobe(R,float3(-5.34,1.10,15.6),.013,.09)
              +DuskLobe(R,float3(-2.17,1.07,15.6),.013,.09)
              +DuskLobe(R,float3(-.805,2.17,16.1),.012,.10);
    float cabin=DuskLobe(R,float3(3.54,2.89,19.5),.016,.115)
               +DuskLobe(R,float3(5.78,2.81,21.8),.025,.11)
               +DuskLobe(R,float3(6.91,2.69,21.8),.033,.11);
    c+=float3(1,.49,.18)*(.018+1.92*flash*flash)*
        (pier*137*(1-smoothstep(14,16,p.z))+cabin*86*(1-smoothstep(15,19,p.z)));
    float2 dock=abs(p.xz-float2(-2.77,17.05))-float2(2.94,1.16);
    float2 boat=(p.xz-float2(-1.14,14.85))/float2(1.12,.81);
    c*=1-.64*exp2(-2.3*length(max(dock,0)));
    c*=1-.84*exp2(-1.4*dot(boat,boat));
    return c;
}
BENCH_SKYWATER_TYPE PSTwilight(DuskVertex i) BENCH_SKYWATER_SEMANTIC {
    float3 delta=i.world-g_CamPos.xyz;
    float dist=length(delta);
    float3 ray=delta/max(.01,dist);
    float3 dx=ddx(i.world),dy=ddy(i.world);
    float2 fp=max(abs(dx.xz),abs(dy.xz))*float2(1.63,5.25);
    float3 faceN=normalize(cross(dx,dy)+float3(0,1e-10,0));
    float lod=clamp(log2(max(.001,490*max(length(dx),length(dy)))),0,7);
    int m=int(i.surface.x+.5);
    float3 nits;
    [branch] if(m==10) nits=DuskWater(i.world,-ray,dist,fp);
    else {
        [branch] if(m==11) nits=DuskSky(ray,g_CamPos.w);
        else nits=DuskSurface(i,-ray,dist,faceN,lod);
        [branch] if(i.world.z>72 && ray.y<.14)
            nits=ValleyAir(nits,i.world,ray,g_CamPos.w);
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
