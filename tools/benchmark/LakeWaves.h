// One surface for the embedded SM5 water shader and the DXC reflection pass.
// Keep commas inside parentheses for the single-argument stringizer.
#ifdef __cplusplus
#define LAKE_HLSL(code) static constexpr char kLakeHlsl[] = #code;
#else
#define LAKE_HLSL(code) code
#endif
LAKE_HLSL(
float3 LakeNormal(float2 p, float t, float range)
{
    float4 frequency = float4(1.37, 2.58, 5.3, 10.1);
    float4 along = float4(0.82, -0.53, 0.96, 0.30);
    float4 across = float4(0.572, 0.848, -0.28, 0.954);
    float4 phase = (p.x * along + p.y * across) * frequency;
    float4 slope = cos(phase - t * float4(3.666, 5.031, 7.211, 9.954));
    slope *= float4(0.044, 0.027, 0.016, 0.009);
    slope.zw *= 1.0 - smoothstep(float2(45, 22), float2(120, 75), range.xx);
    return normalize(float3(-dot(slope, along), 1.0, -dot(slope, across)));
}
float3 LakeReflection(float3 incident, float3 normal)
{
    float3 r = reflect(incident, normal);
    r.y = max(abs(r.y), 0.006);
    return normalize(r);
}
)
#undef LAKE_HLSL
