#pragma once
// Linear BT.2020 nits. The setting sun is below the notch in the west
// ridge. Its afterglow, rather than a second luminous disc, lights the sky.
static const char* kTwilightAirHlsl = R"HLSL(
static const float2 duskWest=float2(-.450,.033);

float DuskNoise3(float3 p){
    float2 q=p.xy+float2(31,53)*floor(p.z);
    float z=frac(p.z);
    return lerp(Noise2D(q),Noise2D(q+float2(31,53)),z*z*(3-2*z));
}

float3 DuskSky(float3 ray,float t){
    float2 q=ray.xy/max(.01,ray.z);
    float h=max(q.y,0);
    float2 delta=q-duskWest;
    float2 halo=delta*float2(4.5,15.5);
    float warm=exp2(-dot(halo,halo));
    float3 c=lerp(float3(31,30,39),float3(18,21,34),smoothstep(.025,.25,h));
    c=lerp(c,float3(8,10,19),smoothstep(.17,.43,h));
    c+=float3(77,23,5)*warm;
    float2 band=delta*float2(10.2,32);
    c+=float3(161,40,6)*exp2(-dot(band,band));
    // Crescent relief and earthshine. The lunar limb stays independent
    // of the sun scattering term and uses the same ray in the lake.
    float2 moon=(q-float2(-.519,.343))/.016;
    float d=length(moon);
    c+=float3(9,12,17)*exp2(-.59*d*d);
    [branch] if(d<1.07){
        float3 n=float3(moon,sqrt(saturate(1-d*d)));
        float phase=smoothstep(-.30,.49,dot(n,float3(.91,.18,.36)));
        float maria=Fbm4(n.xy*3.1+n.z*1.27);
        float relief=.29+.58*smoothstep(.31,.65,maria)+.30*Noise2D(moon*19);
        float3 stone=float3(11,14,24)+float3(121,135,182)*relief*(.09+.91*phase);
        c=lerp(c,stone,1-smoothstep(.952,1.02,d));
    }
    float2 g=q*63;
    float rnd=Hash21(floor(g));
    float2 star=frac(g)-.18-.64*float2(Hash21(floor(g)+27),Hash21(floor(g)-39));
    c+=float3(32,43,60)*step(.932,rnd)*exp2(-dot(star,star)*1540)*smoothstep(.17,.34,h);

    // Low stratus in perspective. A distorted density field is sampled a
    // second time on the sunward side to expose silver and copper fringes.
    [branch] if(h<.359){
        float2 p=float2(q.x*10.4,8.8*log2(.085+h))-float2(.017*t,.011*t);
        p+=float2(.35,-.58)*Noise2D(p*.72);
        p+=float2(.14,.19)*Noise2D(p*1.91);
        float n=.66*Fbm4(p)+.25*Fbm4(p*4.77)+.09*Noise2D(p*32);
        float lit=.7*Fbm4(p+float2(-.024,-.183))+.30*Noise2D(p*5+float2(0,-.8));
        float a=smoothstep(.392,.567,n)*(1-smoothstep(.185,.355,h));
        a*=.68+.32*smoothstep(.055,.122,h);
        float edge=saturate((n-lit)*4.2+.22);
        float3 cloud=lerp(float3(17,14,23),float3(7,9,16),smoothstep(.05,.225,h));
        cloud*=1.24-.60*smoothstep(.43,.64,n);
        cloud+=float3(1,.38,.16)*(.18+warm)*(.64+edge*edge*87);
        cloud+=float3(17,7,3)*warm;
        c=lerp(c,cloud,a);
    }
    float2 core=delta*float2(29,93);
    float strata=Fbm4(float2(27*q.x-.025*t,369*h));
    c*=1+warm*1.14*(strata-.51);
    return c+float3(968,400,73)*exp2(-dot(core,core));
}

// The terrain is at 55..81, 82..111, 112..150 and 152..211 m. Integrate two
// shallow irregular volumes in the saddles, stopping at the first piece
// of solid terrain. Steps are fixed in world Z to avoid swimming at edges.
float3 ValleyAir(float3 color,float3 world,float3 ray,float t){
    float zEnd=min(world.z,174.0);
    if(zEnd<72 || ray.y>.14 || ray.y<-.028) return color;
    float trans=1;
    float3 scatter=0;
    float3 slope=ray/max(.1,ray.z);
    [loop] for(int j=0;j<20;j++){
        bool farBank=j>=11;
        float z0=farBank?130+(j-11)*4.8:72+j*4.1;
        if(z0>=zEnd)break;
        float dz=min(zEnd-z0,farBank?4.8:4.1);
        float3 p=g_CamPos.xyz+slope*(z0+.5*dz-g_CamPos.z);
        float2 wind=p.xz-float2(.125,.043)*t;
        float lift=Noise2D(wind*.044);
        float top=farBank?5.94:2.66;
        float patch=Noise2D(wind*float2(.103,.023)+1.4);
        float distanceFromLake=1-smoothstep(-52,-19,p.x);
        top+=1.17*(patch-.5)+.57*distanceFromLake;
        top+=1.63*smoothstep(19,70,-p.x)+2.6*(lift-.5);
        // Correlated valley gaps break up the layer across all depth samples.
        float breaks=Noise2D(float2(wind.x*.096,.008*wind.y+3));
        top+=.53*(Noise2D(wind*float2(.33,.145))-.5);
        float layer=(p.y-top)/(farBank?.81:.61);
        [branch] if(abs(layer)<2.8){
            float3 q=float3(wind.x*.275,layer*.63,wind.y*.086);
            float roll=DuskNoise3(q);
            float detail=DuskNoise3(q*2.85+float3(7,.083*t,4));
            float wisp=DuskNoise3(q*6.37+float3(0,.15*t,6));
            float n=.32*roll+.23*detail+.14*lift+.17*patch+.14*wisp;
            float v=layer+2.61*(.49-n);
            float density=exp2(-1.74*v*v)*smoothstep(.38,.66,n)*(.15+.99*patch);
            density*=.24+1.32*smoothstep(.22,.74,breaks);
            float tau=density*dz*(farBank?.055:.084)/max(ray.z,.45);
            float lost=1-exp(-tau);
            float3 air=lerp(float3(12,16,23),float3(26,30,42),saturate(.58+.33*layer+.33*(detail-.5)));
            scatter+=trans*lost*air;
            trans*=1-lost;
        }
    }
    return color*trans+scatter;
}

// Inhomogeneous smoke linked to the chimney mouth. Advection follows
// the centre line before wind shears the column into soft billows.
float3 DuskSmoke(float3 ray,float3 bg,float t,float range){
    float tau=0,light=0;
    [loop] for(int j=0;j<16;j++){
        float z=16.95+.235*j;
        float dist=(z-g_CamPos.z)/max(ray.z,.1);
        if(dist>range)break;
        float3 p=g_CamPos.xyz+ray*dist;
        float h=max(p.y-5.77,0);
        float2 axis=float2(7.14+.068*h+.063*h*h+.085*h*sin(h*2.1-.94*t),18.86+.06*h);
        float radius=.17+.26*h;
        float2 q=(p.xz-axis)/radius;
        float3 a=float3(p.x-.18*t,p.y-.65*t,p.z);
        float n=.63*DuskNoise3(a*2.93)+.28*DuskNoise3(a*7.5)+.09*DuskNoise3(a*18);
        float density=smoothstep(.14,.66,n-.17*dot(q,q))*smoothstep(0,.15,h)*
            (1-smoothstep(1.55,4.35,h))*saturate((range-dist)*4);
        tau+=density*.69;
        light+=density*(.65+.54*n);
    }
    return lerp(bg,float3(2.4,2.96,4.4)*(.55+.55*exp(-light)),1-exp(-tau));
}
)HLSL";
