// ============================================================================
// DXR 1.1 Inline Raytracing (RayQuery, HLSL SM 6.5) + Async Compute Denoiser
// Deterministic per-pixel/per-frame RNG for repeatable A/B benchmarking.
// ============================================================================

#include "LakeWaves.h"
#include "AlpinePanes.h"
#include "AlpineLighting.h"

cbuffer RtCB : register(b0)
{
    row_major float4x4 g_InvViewProj;
    row_major float4x4 g_PrevViewProjJit;
    float4 g_CamPos;         // xyz = camPos, w = animTime
    float4 g_SunDir;         // xyz = sunDir, w = lightingMode (0=sunset, 1=daylight, 2=night)
    float4 g_SunColorNits;   // rgb = sun nits, w = waterY (0.0)
    float4 g_ZenithNits;     // rgb = zenith sky nits, w = zn
    float4 g_HorizonNits;    // rgb = horizon sky nits, w = zf
    float4 g_RtDims;         // xy = width, height; zw = 1/w, 1/h
    uint4  g_RtParams;       // x = rtMode (2=high, 3=pathtraced), y = frameIndex, z = resetHistory, w = unused
};

RaytracingAccelerationStructure g_SceneTlas : register(t0);
Texture2D<float>                g_DepthCopy : register(t1);
Texture2D<float4>               g_HistoryIn : register(t2);
Texture2D<float>                g_PrevDepth : register(t3);
Texture2D<float4>               g_RawInput  : register(t4);

Texture2D<float4>               g_Direct    : register(t5);
Texture2D<float4>               g_Ambient   : register(t6);
StructuredBuffer<uint3>         g_Normals   : register(t7);

RWTexture2D<float4>             g_RtLightOut  : register(u0);
RWTexture2D<float4>             g_RtWaterOut  : register(u1);

static const float RT_PI = 3.14159265;

uint WangHash(uint s)
{
    s = (s ^ 61u) ^ (s >> 16u);
    s *= 9u;
    s = s ^ (s >> 4u);
    s *= 0x27d4eb2du;
    s = s ^ (s >> 15u);
    return s;
}

float Rand01(inout uint state)
{
    state = WangHash(state);
    return float(state & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

float LinearizeDepthRT(float d)
{
    float zn = g_ZenithNits.w;
    float zf = g_HorizonNits.w;
    return (zn * zf) / max(zf - d * (zf - zn), 1e-4);
}

float3 ReconstructWorldPosRT(float2 uv, float d)
{
    float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    float4 wp4 = mul(float4(ndc, d, 1.0), g_InvViewProj);
    return wp4.xyz / max(wp4.w, 1e-5);
}

// Decode SetRtSurface. The sign of w distinguishes deforming vegetation.
float4 Surface(int2 px, out float mapVisibility)
{
    float a = g_Direct.Load(int3(px, 0)).a;
    mapVisibility = 1.0;
    if(a==2048.0) return float4(0,1,0,3); // already shaded lamps and balloons
    float b = g_Ambient.Load(int3(px, 0)).a;
    uint2 packed = uint2(a < 0.0 ? -1.0 - a : a, b < 0.0 ? -1.0 - b : b);
    // SetRtSurface stores three visibility bits above each normal byte.
    mapVisibility = float((packed.x >> 8) | ((packed.y >> 8) << 3)) / 63.0;
    float2 oct = float2(packed & 255u) * (2.0 / 255.0) - 1.0;
    float3 n = float3(oct, 1.0 - abs(oct.x) - abs(oct.y));
    float fold = saturate(-n.z);
    n.xy += float2(n.x < 0.0 ? fold : -fold, n.y < 0.0 ? fold : -fold);
    // +1 terrain, +2 structures, -1 animated foliage, -2 swaying grass.
    return float4(normalize(n), (a < 0.0 ? -1.0 : 1.0) * (b < 0.0 ? 2.0 : 1.0));
}

// Keep the full distant response and the night preset. The smooth fade
// spans the transition from the foreground meadow to the lake.
float ForegroundShade(float z, float sunVisibility)
{
    return g_SunDir.w > 1.5 ? 0.0 :
        (1.0 - smoothstep(12.0, 40.0, z)) * (1.0 - saturate(sunVisibility));
}

float3 UnpackNormal(uint p)
{
    return float3(uint3(p, p >> 10, p >> 20) & 1023u) * (2.0 / 1023.0) - 1.0;
}

// Interpolate in object space and apply inverse transpose, including the
// nonuniform tree height scale. Orient two-sided geometry toward the ray.
float3 HitNormal(inout uint section, uint primitive, float2 b, float3x4 worldToObject, float3 dir)
{
    uint3 v = g_Normals[g_Normals[section].x + primitive];
    // Index sections 0..5 describe the original scene meshes. Values
    // 7..19 identify static alpine materials packed by buildSceneAS.
    uint material=(v.x>>30) | ((v.y>>30)<<2);
    if(section==0u && material!=0u) section=6u+material;
    float3 n = UnpackNormal(v.x) * (1.0 - b.x - b.y) + UnpackNormal(v.y) * b.x + UnpackNormal(v.z) * b.y;
    n = mul(n, (float3x3)worldToObject);
    n = dot(n,n) > 1e-12 ? normalize(n) : -dir;
    return dot(n, dir) > 0.0 ? -n : n;
}

// Cranley-Patterson rotations of a 2D additive sequence. Independent of
// leaf traversal and secondary ray counts, including after a bridge reset.
float2 RaySample(uint seed, uint frame, uint i, uint count)
{
    float2 shift = float2(seed & 65535u, seed >> 16) * (1.0 / 65536.0);
    float2 uv = frac(shift + float(frame & 4095u) * float2(0.754877666, 0.569840296));
    return float2((float(i) + uv.x) / float(count), frac(uv.y + float(i) * 0.618033989));
}

void BuildONB(float3 N, out float3 T, out float3 B)
{
    float3 up = (abs(N.y) < 0.99) ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    T = normalize(cross(up, N));
    B = cross(N, T);
}

float3 SampleCosineHemisphere(float3 N, float u1, float u2)
{
    float r = sqrt(saturate(u1));
    float phi = 2.0 * RT_PI * u2;
    float x = r * cos(phi);
    float y = r * sin(phi);
    float z = sqrt(max(0.0, 1.0 - u1));
    float3 T, B;
    BuildONB(N, T, B);
    return normalize(T * x + B * y + N * z);
}

float3 SampleConeDirection(float3 axis, float maxAngleRad, float u1, float u2)
{
    float cosMax = cos(maxAngleRad);
    float cosTheta = lerp(cosMax, 1.0, u1);
    float sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
    float phi = 2.0 * RT_PI * u2;
    float3 T, B;
    BuildONB(axis, T, B);
    return normalize(T * (cos(phi) * sinTheta) + B * (sin(phi) * sinTheta) + axis * cosTheta);
}

bool LeafCutoutHit(float2 b, uint primIdx)
{
    // Exact leaf quad UV from AppendSingle3DLeaf:
    // Even tri (0,2,1): u = b.y, v = 1 - b.x
    // Odd  tri (1,2,3): u = 1 - b.x, v = 1 - b.x - b.y
    bool odd = (primIdx & 1u) != 0u;
    float2 luv = odd ? float2(1.0 - b.x, 1.0 - b.x - b.y) : float2(b.y, 1.0 - b.x);
    float lx = abs(luv.x - 0.5) * 2.0;
    float ly = luv.y;
    float widthAtY = sin(saturate(ly) * RT_PI) * (0.74 - 0.16 * ly);
    return (lx < widthAtY) && (ly > 0.08) && (ly < 0.92);
}

bool TraceShadowRay(float3 origin, float3 dir, float tMin, float tMax, inout uint rng, bool dappledFoliage)
{
    RayDesc ray;
    ray.Origin    = origin;
    ray.Direction = dir;
    ray.TMin      = tMin;
    ray.TMax      = tMax;

    // All scene BLASes contain triangles only. Keep non-opaque foliage
    // callbacks while excluding procedural hit handling from ray state.
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
    q.TraceRayInline(g_SceneTlas, RAY_FLAG_NONE, 0xFF, ray);
    while (q.Proceed())
    {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
        {
            if (LeafCutoutHit(q.CandidateTriangleBarycentrics(), q.CandidatePrimitiveIndex()))
            {
                // Subtle backlit leaf translucency keeps dappled tree shadows natural instead of heavy black slabs
                if (!dappledFoliage || Rand01(rng) < 0.68)
                    q.CommitNonOpaqueTriangleHit();
            }
        }
    }
    return q.CommittedStatus() != COMMITTED_TRIANGLE_HIT;
}

float3 EstimateHitAlbedo(uint section, float3 hitPos, float3 N)
{
    if (section>6u) {
        uint mat=section-6u;
        if(mat==1u) return float3(.30,.15,.074);
        if(mat==3u || mat==6u) return float3(.068,.076,.085);
        if(mat==4u) return float3(.25,.23,.20);
        if(mat==5u) return float3(.56,.36,.19);
        if(mat==11u) return float3(.66,.49,.32);
        if(mat==7u) return float3(.27,.18,.11);
        if(mat==8u) return float3(.041,.107,.052);
        if(mat==10u) return float3(.145,.065,.028);
        if(mat==12u) return float3(.20,.17,.13);
        if(mat==13u) return float3(.43,.32,.195);
        return float3(.104,.048,.022);
    }
    if (section >= 2u)
        return (section & 1u) != 0u ? float3(0.16, 0.30, 0.09) : float3(0.14, 0.10, 0.07);

    // Keep snow off vertical cliffs and distinguish grassy shelves from scree.
    float slope = saturate(N.y);
    float snow = AlpineSnowCover(hitPos)*smoothstep(19.0, 29.0, hitPos.y) * smoothstep(0.46, 0.76, slope);
    float rock = section == 1u ? 1.0 : 1.0 - smoothstep(0.58, 0.83, slope - smoothstep(14.0, 28.0, hitPos.y) * 0.18);
    float3 base = lerp(float3(0.16, 0.29, 0.10), float3(0.26, 0.27, 0.28), rock);
    return lerp(base, float3(0.84, 0.88, 0.94), snow);
}

float3 EvaluateSceneAmbientIrradiance(float3 N)
{
    float up = saturate(N.y * 0.5 + 0.5);
    return lerp(g_HorizonNits.rgb * 0.042, g_ZenithNits.rgb * 0.135, up);
}

float3 ShadeReflectionHit(uint instanceId, float3 hitPos, float3 N, float3 rayDir, float hitT, inout uint rng)
{
    float3 alb = EstimateHitAlbedo(instanceId, hitPos, N);
    float ndl = saturate(dot(N, g_SunDir.xyz));
    float sunVis = 1.0;
    if (ndl > 0.01)
    {
        sunVis = TraceShadowRay(hitPos + N * 0.08, g_SunDir.xyz, 0.05, 260.0, rng, true) ? 1.0 : 0.0;
    }

    // Use the same sunlight scale as the primary terrain pass.
    float3 direct = alb * g_SunColorNits.rgb * (ndl * sunVis * 1.65);
    float3 skyAmb = alb * EvaluateSceneAmbientIrradiance(N);
    float3 shadowFill = alb * g_HorizonNits.rgb * (0.045 * (1.0 - ndl * sunVis));
    float3 hitCol = direct + skyAmb + shadowFill;
    if(instanceId==11u && LampNits(g_SunDir.w)>0)
        hitCol=float3(1,.52,.21)*LampNits(g_SunDir.w);

    // Subtle aerial perspective toward horizon sky for distant ridges so reflections match sky luminance cleanly
    float aerial = 1.0 - exp(-hitT * 0.0042);
    float3 horizonTint = lerp(g_HorizonNits.rgb * 0.55, g_ZenithNits.rgb * 0.65, saturate(rayDir.y * 2.0));
    return lerp(hitCol, horizonTint, aerial * 0.45);
}

// Dimensionless colored bounce irradiance (modulated by receiving surface albedo/ambient in PSComposite).
// Zero on shadowed surfaces -> preserves true OLED black floor and HDR contrast.
float3 ShadeBounceFactor(uint instanceId, float3 hitPos, float3 N, bool doShadowRay, inout uint rng)
{
    float3 alb = EstimateHitAlbedo(instanceId, hitPos, N);
    float ndl = saturate(dot(N, g_SunDir.xyz));
    float sunVis = 1.0;
    if (doShadowRay && ndl > 0.01)
    {
        sunVis = TraceShadowRay(hitPos + N * 0.08, g_SunDir.xyz, 0.05, 260.0, rng, true) ? 1.0 : 0.0;
    }
    else if (!doShadowRay)
    {
        sunVis = 0.60;
    }

    float isNight = (g_SunDir.w > 1.5) ? 0.15 : 1.0;
    return alb * (ndl * sunVis * 1.55 * isNight + 0.06 * isNight);
}

// ----------------------------------------------------------------------------
// Kernel 1: Hardware DXR 1.1 Soft Sun Shadows + RTAO + Sky-Dome & 1-2 Bounce GI
// ----------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void CS_RtTraceScene(uint3 tid : SV_DispatchThreadID)
{
    uint w = uint(g_RtDims.x);
    uint h = uint(g_RtDims.y);
    if (tid.x >= w || tid.y >= h)
        return;

    int2 px = int2(tid.xy);
    float d0 = g_DepthCopy.Load(int3(px, 0));
    // The filter substitutes sky samples from depth before accessing raw light.
    if (d0 >= 0.99995) return;

    float2 uv = (float2(px) + 0.5) * g_RtDims.zw;
    float3 wp0 = ReconstructWorldPosRT(uv, d0);
    float  z0  = LinearizeDepthRT(d0);
    float mapVisibility;
    float4 surface = Surface(px, mapVisibility);
    if(surface.w==3.0) {
        g_RtLightOut[px]=1.0.xxxx;
        return;
    }
    bool animated = surface.w < 0.0;
    float3 N = surface.xyz;

    uint rtMode = g_RtParams.x;
    uint frameIdx = g_RtParams.y;
    uint rng = WangHash((tid.x * 1973u) ^ (tid.y * 9277u) ^ (frameIdx * 26699u) ^ 0x9E3779B9u);

    uint pixelSeed = WangHash(tid.x + tid.y * w);
    float bias = clamp(0.014 + z0 * 0.0012, 0.014, 0.22);
    // Geometric normals on planar structures permit millimetre offsets.
    // The terrain bias otherwise skips window mullions and dock lips.
    bool structure = surface.w > 1.5;
    if (structure) bias = clamp(0.003 + z0 * 0.00010, 0.003, 0.024);
    float tMin = structure ? 0.004 : 0.04;
    float3 origin = wp0 + N * bias;

    // 1. Hardware RT Soft Sun Shadows (solid wood/rock/terrain + dappled alpha-tested 3D leaves)
    uint sunRayCount = (rtMode == 3u) ? 4u : 2u;
    float sunVisSum = 0.0;
    // Animated receivers already have per-blade / per-leaf CSM visibility.
    // Avoid tracing a stale rest-pose shadow over them.
    [branch] if (!animated)
    {
        [loop]
        for (uint s = 0u; s < sunRayCount; ++s)
        {
            float2 u = RaySample(pixelSeed, frameIdx, s, sunRayCount);
            float3 sDir = SampleConeDirection(g_SunDir.xyz, 0.018, u.x, u.y);
            sunVisSum += TraceShadowRay(origin + sDir * (bias * 0.5), sDir, tMin, 300.0, rng, true) ? 1.0 : 0.0;
        }
        sunVisSum /= float(sunRayCount);
    }
    // Animated direct lighting already includes the map shadow. Its spare
    // visibility channel guides blade occlusion only, never a second sun term.
    else sunVisSum = mapVisibility;

    // 2. Hardware RTAO + Directional Sky-Dome Emission + 1-2 Bounce Colored Diffuse GI
    uint giRayCount = sunRayCount;
    bool doSecondBounce = (rtMode == 3u);

    // Ambient already carries the sky tint. Normalize each channel to a
    // representative sky so a bright horizon cannot overwhelm a dark zenith.
    float3 skyNorm = rcp(max(lerp(g_HorizonNits.rgb, g_ZenithNits.rgb, 0.60), 1.0.xxx));
    float sunLumNorm = 1.0 / max(dot(g_SunColorNits.rgb, float3(0.2126, 0.7152, 0.0722)), 1.0);
    float3 sunTintNorm = g_SunColorNits.rgb * sunLumNorm;
    float isNightSky = (g_SunDir.w > 1.5) ? 0.18 : 1.0;

    float3 giSum = 0.0.xxx;
    float  aoSum = 0.0;
    // Geometry several metres away already blocks the sky rays. In shade,
    // shift part of the additional AO toward the raster GTAO radius while
    // retaining the same contact response for hits within 15 cm.
    float localWeight = 0.58 * ForegroundShade(z0, min(mapVisibility, sunVisSum));
    float localRadius = clamp(0.85 + z0 * 0.032, 0.85, 2.8);

    [loop]
    for (uint g = 0u; g < giRayCount; ++g)
    {
        float2 u = RaySample(WangHash(pixelSeed), frameIdx, g, giRayCount);
        float3 giDir = SampleCosineHemisphere(N, u.x, u.y);

        RayDesc ray;
        ray.Origin    = origin;
        ray.Direction = giDir;
        ray.TMin      = tMin;
        ray.TMax      = 90.0;

        RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
        q.TraceRayInline(g_SceneTlas, RAY_FLAG_NONE, 0xFF, ray);
        while (q.Proceed())
        {
            if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
            {
                if (LeafCutoutHit(q.CandidateTriangleBarycentrics(), q.CandidatePrimitiveIndex()))
                    q.CommitNonOpaqueTriangleHit();
            }
        }

        if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
        {
            float hitT = q.CommittedRayT();
            float broad = smoothstep(0.15, 6.5, hitT);
            float local = smoothstep(0.15, localRadius, hitT);
            aoSum += lerp(broad, local, localWeight);
            if (hitT >= 32.0) continue; // zero attenuation, still blocks the sky
            uint instId = q.CommittedInstanceID() + q.CommittedGeometryIndex();
            float3 hitN = HitNormal(instId, q.CommittedPrimitiveIndex(), q.CommittedTriangleBarycentrics(),
                                    q.CommittedWorldToObject3x4(), giDir);
            float3 hitPos = origin + giDir * hitT;
            float distAtten = saturate(1.0 - hitT * (1.0 / 32.0));
            float3 bounce = ShadeBounceFactor(instId, hitPos, hitN, true, rng) * distAtten;

            if (doSecondBounce)
            {
                float b2u = Rand01(rng);
                float3 b2Dir = SampleCosineHemisphere(hitN, b2u, Rand01(rng));
                RayDesc ray2;
                ray2.Origin    = hitPos + hitN * 0.08;
                ray2.Direction = b2Dir;
                ray2.TMin      = 0.06;
                ray2.TMax      = 45.0;
                RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q2;
                q2.TraceRayInline(g_SceneTlas, RAY_FLAG_NONE, 0xFF, ray2);
                while (q2.Proceed())
                {
                    if (q2.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
                    {
                        if (LeafCutoutHit(q2.CandidateTriangleBarycentrics(), q2.CandidatePrimitiveIndex()))
                            q2.CommitNonOpaqueTriangleHit();
                    }
                }
                if (q2.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
                {
                    float3 hitPos2 = ray2.Origin + b2Dir * q2.CommittedRayT();
                    uint id2 = q2.CommittedInstanceID() + q2.CommittedGeometryIndex();
                    float3 n2 = HitNormal(id2, q2.CommittedPrimitiveIndex(), q2.CommittedTriangleBarycentrics(),
                                          q2.CommittedWorldToObject3x4(), b2Dir);
                    bounce += EstimateHitAlbedo(instId, hitPos, hitN) * ShadeBounceFactor(id2, hitPos2, n2, false, rng) * (0.40 * distAtten);
                }
            }

            giSum += bounce;
        }
        else
        {
            // Sky-dome emission: open sky & solar scattering illuminate exposed meadow/terrain/canopies
            // while occluded crevices (which hit geometry) receive zero -> no black-level lift.
            float skyUp = saturate(giDir.y);
            float sunScatter = pow(saturate(dot(giDir, g_SunDir.xyz)), 5.0);
            float3 skyColNorm = lerp(g_HorizonNits.rgb, g_ZenithNits.rgb, pow(skyUp, 0.55)) * skyNorm;
            giSum += (skyColNorm * 0.24 + sunTintNorm * (sunScatter * 0.34)) * isNightSky;
            aoSum += 1.0;
        }
    }

    float invGi = 1.0 / float(giRayCount);
    float3 giBounce = giSum * invGi;
    float  rtAo     = saturate(aoSum * invGi);

    // Filter the complete indirect multiplier so AO gets temporal accumulation
    // too. No mutable normal/AO UAV and no separate AO read in the composite.
    float ao = g_SunDir.w > 1.5 ? pow(rtAo, 1.45) : lerp(0.08, 1.0, pow(rtAo, 1.20));
    // The material pass already includes hemispherical skylight. Reserve
    // part of that budget for the directional sky and diffuse bounce.
    float skyWeight = g_SunDir.w > 1.5 ? 0.97 : 0.80;
    float3 indirect = ao * skyWeight + max(giBounce, 0.0.xxx) * 0.75;
    g_RtLightOut[px] = float4(indirect, saturate(sunVisSum));
}

// ----------------------------------------------------------------------------
// Kernel 2: one specular reflection target for the lake and chalet panes.
// A conservative sphere rejects rays away from the lodge before testing
// the same eight pane rectangles that produce the transparent triangles.
// ----------------------------------------------------------------------------
bool IntersectGlazing(float3 eye,float3 dir,out float distanceToPane,out float3 normal)
{
    float3 origin=eye-float3(lodgeX,apron, lodgeZ);
    float3 offset=float3(0,3,0)-origin;
    float along=dot(offset,dir);
    distanceToPane=260.0;
    normal=0.0.xxx;
    [branch] if(along < -6 || dot(offset,offset)-along*along>36) return false;
    [unroll] for(int k=0;k<8;++k)
    {
        AlpinePane pane=glazing[k];
        float3 n=float3(pane.nx,0,pane.nz);
        float3 d=origin-float3(pane.x,pane.y,pane.z);
        float t=dot(d,n)/max(-dot(dir,n),.0001);
        float3 p=d+t*dir;
        if(dot(dir,n)<-.0001 && t>.1 && t<distanceToPane &&
           abs(p.y)<=.5*pane.height && abs(p.x*n.z-p.z*n.x)<=.5*pane.width)
        {
            distanceToPane=t;
            normal=n;
        }
    }
    return distanceToPane<260.0;
}

[numthreads(8, 8, 1)]
void CS_RtWaterRefl(uint3 tid : SV_DispatchThreadID)
{
    uint w = uint(g_RtDims.x);
    uint h = uint(g_RtDims.y);
    if (tid.x >= w || tid.y >= h)
        return;

    int2 px = int2(tid.xy);
    float2 uv = (float2(px) + 0.5) * g_RtDims.zw;

    float3 camPos = g_CamPos.xyz;
    float3 farWp  = ReconstructWorldPosRT(uv, 0.999);
    float3 rayDir = normalize(farWp - camPos);

    float3 paneNormal;
    float paneT;
    bool glass=IntersectGlazing(camPos,rayDir,paneT,paneNormal);
    float waterT=(g_SunColorNits.w-camPos.y)/min(rayDir.y,-1e-4);
    bool lake=rayDir.y < -1e-4 && waterT>.1 && waterT<=260.0;
    glass=glass && (!lake || paneT<waterT);
    float t=glass ? paneT : waterT;
    float3 wp=camPos+rayDir*t;
    if(!glass && (!lake || wp.x < -90.0 || wp.x > 90.0 || wp.z < -42.0 || wp.z > 198.0))
    {
        g_RtWaterOut[px]=0.0.xxxx;
        return;
    }
    float d0=g_DepthCopy.Load(int3(px,0));
    if(d0<.99995 && length(ReconstructWorldPosRT(uv,d0)-camPos)+(glass ? .006 : .15)<t)
    {
        g_RtWaterOut[px]=0.0.xxxx;
        return;
    }
    float3 baseRefl;
    float cone=.009;
    [branch] if(glass) baseRefl=reflect(rayDir,paneNormal);
    else {
        float2 roughness;
        float3 n=LakeSurface(wp.xz,g_CamPos.w,t,-rayDir,g_RtDims.w,roughness);
        baseRefl=LakeReflection(rayDir,n);
        // Spread the same two samples slightly as unresolved slope
        // variance increases. Stay above the plane without clamping
        // individual rays onto a common horizon direction.
        float unresolved=max(dot(roughness,roughness)-.0375,0.0);
        cone=min(.009+.30*sqrt(unresolved),.70*baseRefl.y);
    }

    uint reflRays = glass ? 1u : 2u;
    uint rng = WangHash((tid.x * 48611u) ^ (tid.y * 9721u) ^ (g_RtParams.y * 7919u) ^ 0x517CC1B7u);

    float3 reflAccum = 0.0.xxx;
    float  hitWeight = 0.0;

    [loop]
    for (uint r = 0u; r < reflRays; ++r)
    {
        float2 u = RaySample(WangHash(tid.x + tid.y * w + 1729u), g_RtParams.y, r, reflRays);
        float3 rDir = reflRays > 1u ? SampleConeDirection(baseRefl, cone, u.x, u.y) : baseRefl;

        RayDesc ray;
        ray.Origin    = wp + (glass ? paneNormal*.003 : float3(0.0, 0.015, 0.0));
        ray.Direction = rDir;
        ray.TMin      = glass ? .004 : .035;
        ray.TMax      = 260.0;

        RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
        q.TraceRayInline(g_SceneTlas, RAY_FLAG_NONE, 0xFF, ray);
        while (q.Proceed())
        {
            if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
            {
                if (LeafCutoutHit(q.CandidateTriangleBarycentrics(), q.CandidatePrimitiveIndex()))
                    q.CommitNonOpaqueTriangleHit();
            }
        }

        if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
        {
            float hitT = q.CommittedRayT();
            float3 hitPos = ray.Origin + rDir * hitT;
            uint section = q.CommittedInstanceID() + q.CommittedGeometryIndex();
            float3 hitN = HitNormal(section, q.CommittedPrimitiveIndex(), q.CommittedTriangleBarycentrics(),
                                    q.CommittedWorldToObject3x4(), rDir);
            float3 hitRad = ShadeReflectionHit(section, hitPos, hitN, rDir, hitT, rng);
            // Invalid reflected radiance must not contribute coverage:
            // otherwise the raster pass replaces valid sky with black.
            if(all(isfinite(hitRad))) {
                float distFade = 1.0 - smoothstep(175.0, 260.0, hitT);
                reflAccum += clamp(hitRad,0.0.xxx,10000.0.xxx) * distFade;
                hitWeight += distFade;
            }
        }
    }

    float cov = saturate(hitWeight / float(reflRays));
    float3 finalRefl = (hitWeight > 1e-4) ? (reflAccum / hitWeight) : 0.0.xxx;
    // Lake coverage occupies [-2,-1] or [0,1]. Keep pane hits separate.
    if(glass) {
        g_RtWaterOut[px]=float4(max(finalRefl,0.0.xxx),2.0+cov);
        return;
    }
    // Water is drawn after the opaque resolve. Trace its own solar ray
    // once per visible pixel and pack the result alongside reflection coverage.
    bool sunVisible = TraceShadowRay(wp + float3(0,0.008,0), g_SunDir.xyz, 0.008, 300.0, rng, false);
    g_RtWaterOut[px] = float4(max(finalRefl, 0.0.xxx), sunVisible ? cov : -1.0 - cov);
}

// ----------------------------------------------------------------------------
// Kernel 3: tiled joint bilateral filter + depth-validated temporal resolve.
// A 16x16 output tile needs 484 input pixels including the three-pixel
// border. Four 8x8 tiles needed 784. Keep the original reprojection depth.
static const int RT_TILE=16;
static const int RT_BORDER=3;
static const int RT_STRIDE=RT_TILE+2*RT_BORDER;
static const int RT_PIXELS=RT_STRIDE*RT_STRIDE;
groupshared float4 tileSurface[RT_PIXELS];
groupshared float4 tileLight[RT_PIXELS];
groupshared float tileDepth[RT_PIXELS];
groupshared float tileRawDepth[RT_PIXELS];

// Wind-deformed grass is absent from the static TLAS. Estimate the short
// range horizon from this frame's blade depths already in shared memory.
// Each direction counts its nearest raised horizon once. Limit the depth
// span to a clump so silhouettes never darken unrelated distant surfaces.
float GrassSkyVisibility(int center, float z)
{
    static const int steps[8]={1,-1,RT_STRIDE,-RT_STRIDE,RT_STRIDE-1,1-RT_STRIDE,RT_STRIDE+1,-1-RT_STRIDE};
    float pixelWidth=z*g_RtDims.w*1.093; // 2*tan(vertical FOV/2)
    float blocked=0;
    [unroll] for(int j=0;j<8;++j)
    {
        float horizon=0;
        [unroll] for(int r=1;r<=3;r+=2)
        {
            int k=center+steps[j]*r;
            float dz=z-tileDepth[k];
            float width=pixelWidth*float(r)*(j<4 ? 1.0 : 1.414);
            float slope=saturate((dz-.006-width*.45)/max(.012,width*1.8));
            float proximity=1-smoothstep(.10,.44,dz);
            if(tileSurface[k].w < -1.5) horizon=max(horizon,slope*proximity);
        }
        blocked+=horizon;
    }
    return 1.0-(.76/8.0)*blocked*(1.0-smoothstep(35.0,95.0,z));
}

[numthreads(RT_TILE, RT_TILE, 1)]
void CS_RtDenoise(uint3 tid : SV_DispatchThreadID, uint3 lid : SV_GroupThreadID, uint lane : SV_GroupIndex)
{
    int2 size = int2(g_RtDims.xy);
    int2 px = int2(tid.xy);
    int2 tileOrigin = px - int2(lid.xy) - RT_BORDER;
    for (int k = int(lane); k < RT_PIXELS; k += RT_TILE*RT_TILE)
    {
        int2 p = clamp(tileOrigin + int2(k % RT_STRIDE, k / RT_STRIDE), int2(0,0), size - 1);
        float d = g_DepthCopy.Load(int3(p,0));
        tileRawDepth[k] = d;
        [branch] if(d >= 0.99995) {
            tileDepth[k]=0.0;
            tileSurface[k]=0.0.xxxx;
            tileLight[k]=float4(0,0,0,1);
            continue;
        }
        tileDepth[k] = LinearizeDepthRT(d);
        float unusedVisibility;
        tileSurface[k] = Surface(p, unusedVisibility);
        tileLight[k] = g_RawInput.Load(int3(p,0));
    }
    GroupMemoryBarrierWithGroupSync();
    if (any(px >= size)) return;
    int center = (int(lid.y) + RT_BORDER) * RT_STRIDE + int(lid.x) + RT_BORDER;
    float z = tileDepth[center];
    if (z == 0.0)
    {
        g_RtLightOut[px] = float4(0,0,0,1);
        return;
    }

    float4 surf = tileSurface[center];
    float4 mean = 0.0.xxxx;
    float4 second = 0.0.xxxx;
    float weight = 0.0;
    float minClass=surf.w;
    float invDepthWidth = rcp(max(0.018 * z, 0.035));
    static const int offsets[5] = {-3, -1, 0, 1, 3};
    static const float kernel[5] = {0.24, 0.80, 1.0, 0.80, 0.24};
    [unroll]
    for (int j = 0; j < 5; ++j)
    {
        [unroll]
        for (int i = 0; i < 5; ++i)
        {
            int k = center + offsets[j] * RT_STRIDE + offsets[i];
            float4 s = tileSurface[k];
            // The bilateral footprint includes every grass horizon tap.
            minClass=min(minClass,s.w);
            float facing = saturate(dot(surf.xyz, s.xyz));
            // Broadleaf and grass normals fluctuate across adjacent blades.
            // Relax only within the animated class, never across silhouettes.
            if (surf.w < 0.0) facing = lerp(0.74, 1.0, facing);
            float f2 = facing * facing;
            float w = kernel[j] * kernel[i] * f2 * f2 * f2;
            w *= exp2(-abs(tileDepth[k] - z) * invDepthWidth);
            w *= (s.w == surf.w && tileDepth[k] > 0.0) ? 1.0 : 0.0;
            float4 sampleLight = tileLight[k];
            mean += sampleLight * w;
            second += sampleLight * sampleLight * w;
            weight += w;
        }
    }
    mean /= weight; // center always contributes
    // Keep fine blade contact out of the wide bilateral kernel. Apply it
    // before temporal accumulation to avoid feeding it back every frame.
    [branch] if(minClass < -1.5 && z<95.0 && (surf.w < -1.5 || surf.w == 1.0))
    {
        // The material already shades blade roots. Ease the extra horizon
        // occlusion in shade, retaining the blade pattern and sunlit contrast.
        float visibility=lerp(GrassSkyVisibility(center,z),1.0,0.32*ForegroundShade(z,mean.a));
        mean.rgb*=visibility;
        second.rgb*=visibility*visibility;
    }
    float4 result = mean;
    if (g_RtParams.z == 0u)
    {
        float2 uv = (float2(px) + 0.5) * g_RtDims.zw;
        float3 wp = ReconstructWorldPosRT(uv, tileRawDepth[center]);
        float4 clipPos = mul(float4(wp, 1.0), g_PrevViewProjJit);
        float2 prevUv = clipPos.xy / max(clipPos.w, 1e-5) * float2(0.5, -0.5) + 0.5;
        if (clipPos.w > 0.0 && all(prevUv >= 0.0) && all(prevUv < 1.0))
        {
            // Validate each bilinear tap separately. Blending raw depth first
            // creates fictitious surfaces at disocclusions and thin edges.
            float2 samplePos = prevUv * g_RtDims.xy - 0.5;
            int2 base = int2(floor(samplePos));
            float2 f = frac(samplePos);
            float4 history = 0.0.xxxx;
            float valid = 0.0;
            [unroll]
            for (int t = 0; t < 4; ++t)
            {
                int2 delta = int2(t & 1, t >> 1);
                int2 p = clamp(base + delta, int2(0,0), size - 1);
                float d = g_PrevDepth.Load(int3(p,0));
                float2 b = lerp(1.0 - f, f, float2(delta));
                float err = abs(LinearizeDepthRT(d) - clipPos.w);
                float w = d < 0.99995 ? b.x * b.y * saturate(1.0 - err / max(0.02 * clipPos.w, 0.045)) : 0.0;
                history += g_HistoryIn.Load(int3(p,0)) * w;
                valid += w;
            }
            float4 sigma = sqrt(max(second / weight - mean * mean, 0.0.xxxx));
            float4 radius = max(sigma * 1.4, 0.035.xxxx);
            history = clamp(history / max(valid, 1e-5), mean - radius, mean + radius);
            float retention = surf.w < 0.0 ? 0.62 : 0.86;
            result = lerp(mean, history, valid * retention);
        }
    }
    g_RtLightOut[px] = float4(max(result.rgb, 0.0.xxx), saturate(result.a));
}
