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
    float2 along=normalize(V.xz);
    float2 across=float2(-along.y,along.x);
    float width=1.0926*range*invHeight; // 2*tan(vertical FOV/2)
    float4 axial=(kx*along.x+kz*along.y)*(width/max(.01,V.y));
    float4 lateral=(kx*across.x+kz*across.y)*width;
    return exp2(-.075*(axial*axial+lateral*lateral));
}
float3 LakeSurface(float2 p,float t,float range,float3 V,float invHeight,
                   out float4 wave,out float4 resolved)
{
    float4 frequency = float4(1.37, 2.58, 5.3, 10.1);
    float4 along = float4(0.82, -0.53, 0.96, 0.30);
    float4 across = float4(0.572, 0.848, -0.28, 0.954);
    // Long wind lanes alternately roughen and smooth the lake. Advect
    // short waves with the long swell to break up parallel sine bands.
    float2 swell=sin(float2(dot(p,float2(.28,.11)),dot(p,float2(-.07,.42)))-t*float2(1.71,2.04));
    float wind=.74+.26*sin(dot(p,float2(.20,-.35))-t*.69+swell.x);
    p+=swell*.13;
    float4 phase = (p.x * along + p.y * across) * frequency;
    float4 slope = cos(phase - t * float4(3.666, 5.031, 7.211, 9.954));
    slope *= float4(0.044, 0.027, 0.016, 0.009);
    slope*=wind*LakeWaveFilter(along*frequency,across*frequency,V,range,invHeight);
    float2 tilt=float2(dot(slope,along),dot(slope,across))+swell*.014;
    // Small ripples break up the silhouettes in both the raster sky and
    // DXR reflection. Use the same phase field as the direct glints.
    float4 kx=float4(12.7,-8.2,24.5,35.1);
    float4 kz=float4(.8,5.1,-3.15,1.4);
    resolved=LakeWaveFilter(kx,kz,V,range,invHeight);
    wave=resolved*cos(p.x*kx+p.y*kz-t*float4(11.16,9.73,15.57,18.56));
    float4 ripples=wave*wind;
    tilt-=float2(dot(ripples,float4(.014,-.009,.007,.004)),dot(ripples,float4(.001,.006,-.001,.0002)));
    return normalize(float3(-tilt.x,1.0,-tilt.y));
}
float3 LakeNormal(float2 p,float t,float range,float3 V,float invHeight)
{
    float4 wave;
    float4 resolved;
    return LakeSurface(p,t,range,V,invHeight,wave,resolved);
}
float3 LakeReflection(float3 incident, float3 normal)
{
    float3 r = reflect(incident, normal);
    r.y = max(abs(r.y), 0.006);
    return normalize(r);
}
)
#undef LAKE_HLSL
