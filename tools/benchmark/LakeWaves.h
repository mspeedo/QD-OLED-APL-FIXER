// One surface for the embedded SM5 water shader and the DXC reflection pass.
// Keep commas inside parentheses for the single-argument stringizer.
#ifdef __cplusplus
#define LAKE_HLSL(code) static constexpr char kLakeHlsl[] = #code;
#else
#define LAKE_HLSL(code) code
#endif
LAKE_HLSL(
// Project the pixel onto the lake. At grazing angles a pixel may cover
// metres along the view yet resolve centimetres across it.
float4 LakeWaveFilter(float4 kx,float4 kz,float3 V,float range,float invHeight)
{
    float2 along=V.xz*rsqrt(max(dot(V.xz,V.xz),1e-8));
    float2 across=float2(-along.y,along.x);
    float width=1.0926*range*invHeight; // 2*tan(vertical FOV/2)
    float4 axial=(kx*along.x+kz*along.y)*(width/max(.01,V.y));
    float4 lateral=(kx*across.x+kz*across.y)*width;
    return exp2(-.075*(axial*axial+lateral*lateral));
}
// Analytic slope of a smooth noise height field. Each triangular cell
// contributes three overlapping, randomly oriented wavelets. The gradients
// and their derivatives fade to zero at the support boundaries.
float2 LakeRippleSlope(float2 p)
{
    float2 cell=floor(p+.3660254*(p.x+p.y));
    float2 a=p-cell+.21132487*(cell.x+cell.y);
    float2 corner=a.x>a.y ? float2(1,0) : float2(0,1);
    float2 b=a-corner+.21132487;
    float2 c=a-.57735027;
    float3 x=float3(a.x,b.x,c.x);
    float3 z=float3(a.y,b.y,c.y);

    // Hash signed lattice coordinates identically in FXC and DXC.
    uint3 ix=asuint(int3(cell.x+float3(0,corner.x,1)));
    uint3 iz=asuint(int3(cell.y+float3(0,corner.y,1)));
    uint3 bits=ix*0x8da6b343u+iz*0xd8163841u+0xcb1ab31fu;
    bits^=bits>>16;
    bits*=0x7feb352du;
    bits^=bits>>15;
    float3 gx=float3(bits&65535u)-32767.5;
    float3 gz=float3(bits>>16)-32767.5;
    float3 invLen=rsqrt(max(gx*gx+gz*gz,1.0));
    gx*=invLen;
    gz*=invLen;
    float3 w=max(0.0,.5-x*x-z*z);
    float3 w3=w*w*w;
    float3 w4=w3*w;
    float3 dw=-8*w3*(gx*x+gz*z);
    return 70*float2(dot(w4,gx)+dot(dw,x),dot(w4,gz)+dot(dw,z));
}

float3 LakeSurface(float2 p,float t,float range,float3 V,float invHeight,
                   out float2 roughness)
{
    // Independent, overlapping gradient-noise bands replace the periodic
    // crossed sine waves and the fixed-distance coarse-wave transition.
    // The projected pixel footprint alone determines which scales survive.
    float2 swell=sin(float2(dot(p,float2(.28,.11)),dot(p,float2(-.07,.42)))-t*float2(1.71,2.04));
    float wind=.74+.26*sin(dot(p,float2(.20,-.35))-t*.69+swell.x);
    p+=swell*.13;
    float2 u0=float2(dot(p,float2(.22,.07)),dot(p,float2(-.04,.29)));
    float2 u1=float2(dot(p,float2(.56,-.15)),dot(p,float2(.09,.38)));
    float4 lowFilter=LakeWaveFilter(float4(1.32,-.24,3.36,.54),float4(.42,1.74,-.90,2.28),V,range,invHeight);
    float2 lowResolved=lowFilter.xz*lowFilter.yw;
    float2 g0=LakeRippleSlope(u0-t*float2(.21,.12));
    float2 g1=LakeRippleSlope(u1-t*float2(.51,-.17)+31.7);
    // Transform the noise gradients back to world-space slopes.
    float2 tilt=wind*(lowResolved.x*.100*float2(.22*g0.x-.04*g0.y,.07*g0.x+.29*g0.y)
                     +lowResolved.y*.050*float2(.56*g1.x+.09*g1.y,-.15*g1.x+.38*g1.y));

    // Stretch the short ripples along the crests and advect them with
    // the swell. Filter both axes of each band at the projected footprint.
    float2 q=p-.68*tilt;
    float4 band=LakeWaveFilter(float4(9.6,-.9,22.0,2.6),float4(1.8,4.8,-6.5,8.8),V,range,invHeight);
    float2 resolved=band.xz*band.yw;
    float2 u=float2(dot(q,float2(1.60,.30)),dot(q,float2(-.15,.80)));
    float2 v=float2(dot(q,float2(3.67,-1.08)),dot(q,float2(.43,1.47)));
    float2 r=LakeRippleSlope(u-t*float2(1.48,.21));
    float2 s=LakeRippleSlope(v-t*float2(2.42,-.39)+17.5);
    tilt+=wind*resolved.x*.0105*float2(1.60*r.x-.15*r.y,.30*r.x+.80*r.y);
    tilt+=wind*resolved.y*.0035*float2(3.67*s.x+.43*s.y,-1.08*s.x+1.47*s.y);

    // Transfer the filtered-out slope energy into anisotropic roughness
    // instead of losing it as the footprint grows. The near-field base
    // roughness and the two fine ripple bands remain unchanged.
    float2 lost=1-resolved*resolved;
    float2 lowLost=1-lowResolved*lowResolved;
    float2 variance=float2(dot(lost,float2(.0020,.0012)),dot(lost,float2(.0006,.0003)))
                   +float2(dot(lowLost,float2(.0009,.0013)),dot(lowLost,float2(.0013,.0007)));
    roughness=sqrt(float2(.030,.0075)+wind*wind*variance);
    return normalize(float3(-tilt.x,1.0,-tilt.y));
}
float3 LakeNormal(float2 p,float t,float range,float3 V,float invHeight)
{
    float2 roughness;
    return LakeSurface(p,t,range,V,invHeight,roughness);
}
float3 LakeReflection(float3 incident, float3 normal)
{
    float3 r = reflect(incident, normal);
    // Do not fold below-horizon directions back onto the sky: the fold
    // creates mirrored bands and sharp changes in distant reflections.
    r.y = max(r.y, 0.006);
    return normalize(r);
}
)
#undef LAKE_HLSL
