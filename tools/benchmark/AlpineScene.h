#pragma once

// Distances in metres, lake level Y=0. The terrain, trail, vegetation masks
// and buildings all use the same local coordinates. No per-frame mesh work.
namespace alpine {
constexpr float lodgeX = -11.0f, lodgeZ = 21.0f, apron = 2.15f;
inline float pathX(float z) {
    float t = ClampF((z+23.0f)/39.0f,0,1);
    return LerpF(-4.7f,lodgeX,t)+std::sin(12.56637f*t)*1.32f;
}
inline float pathDistance(float x, float z) {
    float trail = std::max(std::fabs(x-pathX(z)),z-16.0f);
    float fork = std::max(std::fabs(z-16.0f),std::max(lodgeX-x,x-4.0f));
    return std::min(trail,fork);
}
inline float shapeTerrain(float x, float z, float h, float macro, float mid) {
    // Tall broken buttresses on the two flanks. Keep the low meadow
    // and sight line toward the central saddle and solar disk open.
    if (z>45 && h>12) {
        float flank=SmoothstepF(20,65,std::fabs(x+3))*SmoothstepF(45,115,z)*SmoothstepF(12,30,h);
        float warped=x+0.29f*z+macro*14+mid*3;
        float spine=1-std::fabs(2*Noise2DCPU(warped*0.055f,z*0.019f+7)-1);
        float chute=std::fabs(Noise2DCPU(warped*0.19f+4,z*0.041f)-0.50f);
        h+=flank*(11.0f*spine*spine*spine-4.1f*SmoothstepF(0.13f,0.008f,chute)+
            0.83f*std::sin(h*1.35f+x*0.32f+mid*6));
    }
    // A distant glacial cirque behind the grassy saddle. The central notch
    // remains below the sun and leaves the balloons against open sky.
    if(z>151 && std::fabs(x)<76) {
        float ridgeZ=200+12*std::sin(.083f*x+mid);
        float envelope=SmoothstepF(0,1,1-std::fabs(z-ridgeZ)/48);
        float buttress=1-std::fabs(Noise2DCPU(.095f*x+macro,.038f*z)*2-1);
        float summit=19+16*std::fabs(std::sin(.069f*x+1.8f*mid))+14*buttress*buttress;
        float rise=summit*envelope*(1-SmoothstepF(43,76,std::fabs(x)));
        h=std::max(h,rise);
    }
    if (x < -32 || x > 19 || z < -23 || z > 39) return h;
    float yard=std::max(std::fabs(x-lodgeX)-5.9f,std::fabs(z-lodgeZ)-5.2f);
    h=LerpF(h,apron,1-SmoothstepF(0,7,yard));
    // Grade a walkable approach down through the meadow to the water.
    float d=std::fabs(x-pathX(z));
    float t=SmoothstepF(-21,14,z);
    float grade=LerpF(2.55f+mid*1.15f,apron,t)+0.16f*std::sin(t*6.28318f);
    h=LerpF(h,grade,(1-SmoothstepF(1.35f,5.6f,d))*SmoothstepF(-23,-17,z)*(1-SmoothstepF(16,19,z)));
    float cut=(1-SmoothstepF(1.5f,6.0f,std::fabs(z-16)))*SmoothstepF(-8,-5,x)*(1-SmoothstepF(12,18,x));
    float bank=LerpF(apron,0.62f,SmoothstepF(-6,3,x))-2.8f*SmoothstepF(3,8,x);
    return LerpF(h,bank,cut);
}
inline bool clearGround(float x, float z, float radius) {
    return (std::fabs(x-lodgeX)<5.4f+radius && std::fabs(z-lodgeZ)<5.2f+radius)
        || (x>2-radius && x<14+radius && std::fabs(z-16)<1.25f+radius)
        || (z<18+radius && pathDistance(x,z)<0.68f+radius);
}
} // namespace alpine
