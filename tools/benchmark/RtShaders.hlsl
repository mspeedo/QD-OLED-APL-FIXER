// ============================================================================
// DXR 1.1 Inline Raytracing (RayQuery, HLSL SM 6.5) + Async Compute Denoiser
// Deterministic per-pixel/per-frame RNG for repeatable A/B benchmarking.
// ============================================================================

cbuffer RtCB : register(b0)
{
    row_major float4x4 g_InvViewProj;
    row_major float4x4 g_PrevViewProjNoJit;
    float4 g_CamPos;         // xyz = camPos, w = animTime
    float4 g_SunDir;         // xyz = sunDir, w = lightingMode (0=sunset, 1=daylight, 2=night)
    float4 g_SunColorNits;   // rgb = sun nits, w = waterY (0.0)
    float4 g_ZenithNits;     // rgb = zenith sky nits, w = zn
    float4 g_HorizonNits;    // rgb = horizon sky nits, w = zf
    float4 g_RtDims;         // xy = width, height; zw = 1/w, 1/h
    uint4  g_RtParams;       // x = rtMode (1=medium, 2=high, 3=pathtraced), y = frameIndex, z = resetHistory, w = reservoirCount
};

RaytracingAccelerationStructure g_SceneTlas : register(t0);
Texture2D<float>                g_DepthCopy : register(t1);
Texture2D<float4>               g_HistoryIn : register(t2);
Texture2D<float>                g_PrevDepth : register(t3);
Texture2D<float4>               g_RawInput  : register(t4);

RWTexture2D<float4>             g_RtLightOut  : register(u0);
RWTexture2D<float4>             g_RtWaterOut  : register(u1);
RWTexture2D<float4>             g_RtMetaOut   : register(u2);
RWStructuredBuffer<float4>      g_RtReservoir : register(u3);

SamplerState                    g_LinearClamp : register(s0);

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

float3 ReconstructNormalRT(int2 px, float2 uv, float d0, float3 wp0)
{
    int2 maxPx = int2(int(g_RtDims.x) - 1, int(g_RtDims.y) - 1);
    float dL = g_DepthCopy.Load(int3(clamp(px + int2(-1, 0), int2(0, 0), maxPx), 0));
    float dR = g_DepthCopy.Load(int3(clamp(px + int2( 1, 0), int2(0, 0), maxPx), 0));
    float dU = g_DepthCopy.Load(int3(clamp(px + int2( 0,-1), int2(0, 0), maxPx), 0));
    float dD = g_DepthCopy.Load(int3(clamp(px + int2( 0, 1), int2(0, 0), maxPx), 0));

    float2 stepUv = g_RtDims.zw;
    float3 dpdx = (abs(dR - d0) < abs(d0 - dL))
        ? (ReconstructWorldPosRT(uv + float2(stepUv.x, 0.0), dR) - wp0)
        : (wp0 - ReconstructWorldPosRT(uv - float2(stepUv.x, 0.0), dL));
    float3 dpdy = (abs(dD - d0) < abs(d0 - dU))
        ? (ReconstructWorldPosRT(uv + float2(0.0, stepUv.y), dD) - wp0)
        : (wp0 - ReconstructWorldPosRT(uv - float2(0.0, stepUv.y), dU));

    float3 N = cross(dpdy, dpdx);
    float lenSq = dot(N, N);
    N = (lenSq > 1e-12) ? (N * rsqrt(lenSq)) : float3(0.0, 1.0, 0.0);
    if (dot(N, g_CamPos.xyz - wp0) < 0.0)
        N = -N;
    return N;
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

    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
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

float3 EstimateHitAlbedo(uint instanceId, float3 hitPos)
{
    if (instanceId == 2u)
    {
        // Broadleaf tree canopy / bark
        float canopy = saturate((hitPos.y - 1.2) * 0.25);
        return lerp(float3(0.14, 0.10, 0.07), float3(0.16, 0.30, 0.09), canopy);
    }
    if (instanceId == 1u)
    {
        // Granite boulder
        float snowCap = smoothstep(20.0, 28.0, hitPos.y);
        return lerp(float3(0.26, 0.27, 0.28), float3(0.82, 0.86, 0.92), snowCap * 0.75);
    }
    // Terrain: meadow grass -> alpine rock -> mountain snow
    float snow = smoothstep(18.0, 28.0, hitPos.y);
    float rock = smoothstep(5.5, 16.0, hitPos.y);
    float3 meadow = float3(0.16, 0.29, 0.10);
    float3 granite = float3(0.28, 0.29, 0.30);
    float3 snowCol = float3(0.84, 0.88, 0.94);
    return lerp(lerp(meadow, granite, rock), snowCol, snow);
}

float3 EvaluateSceneAmbientIrradiance(float3 N)
{
    float up = saturate(N.y * 0.5 + 0.5);
    return lerp(g_HorizonNits.rgb * 0.042, g_ZenithNits.rgb * 0.135, up);
}

float3 ShadeWaterHitRadiance(uint instanceId, float3 hitPos, float3 rayDir, float hitT, bool doShadowRay, inout uint rng)
{
    float3 alb = EstimateHitAlbedo(instanceId, hitPos);
    float3 approxN = normalize(float3(-rayDir.x * 0.35, 0.90, -rayDir.z * 0.35));
    float ndl = saturate(dot(approxN, g_SunDir.xyz));
    float sunVis = 1.0;
    if (doShadowRay && ndl > 0.01)
    {
        sunVis = TraceShadowRay(hitPos + approxN * 0.08, g_SunDir.xyz, 0.05, 260.0, rng, true) ? 1.0 : 0.0;
    }
    else if (!doShadowRay)
    {
        sunVis = 0.72;
    }

    // Match PSTerrainMain / PSBoulderMain HDR sunlight + bright sky fill so reflected peaks & trees stay luminous
    float3 direct = alb * g_SunColorNits.rgb * (ndl * sunVis * 1.65);
    float3 skyAmb = alb * EvaluateSceneAmbientIrradiance(approxN) * 1.60;
    float3 shadowFill = alb * g_HorizonNits.rgb * (0.045 * (1.0 - ndl * sunVis));
    float3 hitCol = direct + skyAmb + shadowFill;

    // Subtle aerial perspective toward horizon sky for distant ridges so reflections match sky luminance cleanly
    float aerial = 1.0 - exp(-hitT * 0.0042);
    float3 horizonTint = lerp(g_HorizonNits.rgb * 0.55, g_ZenithNits.rgb * 0.65, saturate(rayDir.y * 2.0));
    return lerp(hitCol, horizonTint, aerial * 0.45);
}

// Dimensionless colored bounce irradiance (modulated by receiving surface albedo/ambient in PSComposite).
// Zero on shadowed surfaces -> preserves true OLED black floor and HDR contrast.
float3 ShadeBounceFactor(uint instanceId, float3 hitPos, float3 rayDir, bool doShadowRay, inout uint rng)
{
    float3 alb = EstimateHitAlbedo(instanceId, hitPos);
    float3 approxN = normalize(float3(-rayDir.x * 0.45, 0.85, -rayDir.z * 0.45));
    float ndl = saturate(dot(approxN, g_SunDir.xyz));
    float sunVis = 1.0;
    if (doShadowRay && ndl > 0.01)
    {
        sunVis = TraceShadowRay(hitPos + approxN * 0.08, g_SunDir.xyz, 0.05, 260.0, rng, true) ? 1.0 : 0.0;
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
    if (d0 >= 0.99995)
    {
        g_RtLightOut[px] = float4(0.0, 0.0, 0.0, 1.0);
        g_RtMetaOut[px]  = float4(0.5, 1.0, 0.5, 1.0);
        return;
    }

    float2 uv = (float2(px) + 0.5) * g_RtDims.zw;
    float3 wp0 = ReconstructWorldPosRT(uv, d0);
    float  z0  = LinearizeDepthRT(d0);
    float3 N   = ReconstructNormalRT(px, uv, d0, wp0);

    uint rtMode = g_RtParams.x;
    uint frameIdx = g_RtParams.y;
    uint rng = WangHash((tid.x * 1973u) ^ (tid.y * 9277u) ^ (frameIdx * 26699u) ^ 0x9E3779B9u);

    float bias = clamp(0.025 + z0 * 0.0022, 0.025, 0.45);
    float3 origin = wp0 + N * bias;

    // 1. Hardware RT Soft Sun Shadows (solid wood/rock/terrain + dappled alpha-tested 3D leaves)
    uint sunRayCount = (rtMode >= 3u) ? 4u : ((rtMode == 2u) ? 2u : 1u);
    float sunVisSum = 0.0;
    float ndlSun = dot(N, g_SunDir.xyz);
    if (ndlSun > -0.18)
    {
        [loop]
        for (uint s = 0u; s < sunRayCount; ++s)
        {
            float u1 = (float(s) + Rand01(rng)) / float(sunRayCount);
            float u2 = Rand01(rng);
            float3 sDir = SampleConeDirection(g_SunDir.xyz, 0.018, u1, u2);
            sunVisSum += TraceShadowRay(origin + sDir * (bias * 0.5), sDir, 0.04, 300.0, rng, true) ? 1.0 : 0.0;
        }
        sunVisSum /= float(sunRayCount);
    }
    else
    {
        sunVisSum = 0.0;
    }

    // 2. Hardware RTAO + Directional Sky-Dome Emission + 1-2 Bounce Colored Diffuse GI
    uint giRayCount = (rtMode >= 3u) ? 4u : ((rtMode == 2u) ? 2u : 1u);
    bool doSecondaryShadow = (rtMode >= 2u);
    bool doSecondBounce = (rtMode >= 3u);

    float skyLumNorm = 1.0 / max(dot(g_ZenithNits.rgb, float3(0.2126, 0.7152, 0.0722)), 1.0);
    float sunLumNorm = 1.0 / max(dot(g_SunColorNits.rgb, float3(0.2126, 0.7152, 0.0722)), 1.0);
    float3 sunTintNorm = g_SunColorNits.rgb * sunLumNorm;
    float isNightSky = (g_SunDir.w > 1.5) ? 0.18 : 1.0;

    float3 giSum = 0.0.xxx;
    float  aoSum = 0.0;

    [loop]
    for (uint g = 0u; g < giRayCount; ++g)
    {
        float u1 = (float(g) + Rand01(rng)) / float(giRayCount);
        float u2 = Rand01(rng);
        float3 giDir = SampleCosineHemisphere(N, u1, u2);

        RayDesc ray;
        ray.Origin    = origin;
        ray.Direction = giDir;
        ray.TMin      = 0.04;
        ray.TMax      = 90.0;

        RayQuery<RAY_FLAG_NONE> q;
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
            uint instId = q.CommittedInstanceID();
            float3 hitPos = origin + giDir * hitT;
            float distAtten = saturate(1.0 - hitT * (1.0 / 32.0));
            float3 bounce = ShadeBounceFactor(instId, hitPos, giDir, doSecondaryShadow, rng) * distAtten;

            if (doSecondBounce && hitT < 35.0)
            {
                float3 hitN = normalize(float3(-giDir.x * 0.4, 0.88, -giDir.z * 0.4));
                float3 b2Dir = SampleCosineHemisphere(hitN, Rand01(rng), Rand01(rng));
                RayDesc ray2;
                ray2.Origin    = hitPos + hitN * 0.08;
                ray2.Direction = b2Dir;
                ray2.TMin      = 0.06;
                ray2.TMax      = 45.0;
                RayQuery<RAY_FLAG_NONE> q2;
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
                    bounce += EstimateHitAlbedo(instId, hitPos) * ShadeBounceFactor(q2.CommittedInstanceID(), hitPos2, b2Dir, false, rng) * (0.40 * distAtten);
                }
            }

            giSum += bounce;
            aoSum += smoothstep(0.15, 6.5, hitT);
        }
        else
        {
            // Sky-dome emission: open sky & solar scattering illuminate exposed meadow/terrain/canopies
            // while occluded crevices (which hit geometry) receive zero -> no black-level lift.
            float skyUp = saturate(giDir.y);
            float sunScatter = pow(saturate(dot(giDir, g_SunDir.xyz)), 5.0);
            float3 skyColNorm = lerp(g_HorizonNits.rgb, g_ZenithNits.rgb, pow(skyUp, 0.55)) * skyLumNorm;
            giSum += (skyColNorm * 0.24 + sunTintNorm * (sunScatter * 0.34)) * isNightSky;
            aoSum += 1.0;
        }
    }

    float invGi = 1.0 / float(giRayCount);
    float3 giBounce = giSum * invGi;
    float  rtAo     = saturate(aoSum * invGi);

    g_RtLightOut[px] = float4(max(giBounce, 0.0.xxx), saturate(sunVisSum));
    g_RtMetaOut[px]  = float4(N * 0.5 + 0.5, rtAo);
}

// ----------------------------------------------------------------------------
// Kernel 2: Hardware DXR 1.1 Alpine Lake Specular Reflections
// ----------------------------------------------------------------------------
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

    // Intersect horizontal lake plane y = waterY (0.0)
    float waterY = g_SunColorNits.w;
    if (rayDir.y >= -1e-4)
    {
        g_RtWaterOut[px] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    float tWater = (waterY - camPos.y) / rayDir.y;
    if (tWater <= 0.1 || tWater > 260.0)
    {
        g_RtWaterOut[px] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    float3 wp = camPos + rayDir * tWater;
    if (wp.x < -90.0 || wp.x > 90.0 || wp.z < -42.0 || wp.z > 198.0)
    {
        g_RtWaterOut[px] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    // Skip lake pixels occluded by foreground terrain/boulders/trees
    float d0 = g_DepthCopy.Load(int3(px, 0));
    if (d0 < 0.99995)
    {
        float3 sceneWp = ReconstructWorldPosRT(uv, d0);
        if (length(sceneWp - camPos) + 0.15 < tWater)
        {
            g_RtWaterOut[px] = float4(0.0, 0.0, 0.0, 0.0);
            return;
        }
    }

    // Multi-frequency deterministic water ripples matching PSWaterMain macro wave scale
    float t = g_CamPos.w;
    float rx = sin(wp.x * 1.45 + t * 1.35) * cos(wp.z * 1.15 - t * 0.95) * 0.075
             + sin(wp.x * 3.10 - t * 2.10) * cos(wp.z * 2.60 + t * 1.70) * 0.030;
    float rz = cos(wp.x * 1.10 - t * 1.05) * sin(wp.z * 1.55 + t * 1.25) * 0.075
             + cos(wp.x * 2.75 + t * 1.85) * sin(wp.z * 3.30 - t * 2.25) * 0.030;
    float3 wn = normalize(float3(rx, 1.0, rz));
    float3 baseRefl = reflect(rayDir, wn);
    baseRefl.y = abs(baseRefl.y) + 0.008;
    baseRefl = normalize(baseRefl);

    uint rtMode = g_RtParams.x;
    uint reflRays = (rtMode >= 2u) ? 2u : 1u;
    uint rng = WangHash((tid.x * 48611u) ^ (tid.y * 9721u) ^ (g_RtParams.y * 7919u) ^ 0x517CC1B7u);

    float3 reflAccum = 0.0.xxx;
    float  hitWeight = 0.0;

    [loop]
    for (uint r = 0u; r < reflRays; ++r)
    {
        float3 rDir = (reflRays > 1u)
            ? SampleConeDirection(baseRefl, 0.028, (float(r) + Rand01(rng)) / float(reflRays), Rand01(rng))
            : baseRefl;
        rDir.y = max(rDir.y, 0.006);

        RayDesc ray;
        ray.Origin    = wp + float3(0.0, 0.14, 0.0);
        ray.Direction = rDir;
        ray.TMin      = 0.25;
        ray.TMax      = 260.0;

        RayQuery<RAY_FLAG_NONE> q;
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
            float3 hitRad = ShadeWaterHitRadiance(q.CommittedInstanceID(), hitPos, rDir, hitT, rtMode >= 2u, rng);
            float distFade = smoothstep(250.0, 35.0, hitT);
            reflAccum += hitRad * distFade;
            hitWeight += distFade;
        }
    }

    // Preserve consistent sky/cloud sheen on rippled facets while clearly reflecting mountains, snow & trees
    float cov = saturate((hitWeight / float(reflRays)) * 0.78);
    float3 finalRefl = (hitWeight > 1e-4) ? (reflAccum / hitWeight) : 0.0.xxx;
    g_RtWaterOut[px] = float4(max(finalRefl, 0.0.xxx), cov);
}

// ----------------------------------------------------------------------------
// Kernel 3: Async Compute Temporal + Edge-Stopping 5x5 A-Trous RT Denoiser
//           + Deterministic ReSTIR Reservoir Working-Set Streaming
// ----------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void CS_RtDenoise(uint3 tid : SV_DispatchThreadID)
{
    uint w = uint(g_RtDims.x);
    uint h = uint(g_RtDims.y);
    if (tid.x >= w || tid.y >= h)
        return;

    int2 px = int2(tid.xy);
    float d0 = g_DepthCopy.Load(int3(px, 0));
    if (d0 >= 0.99995)
    {
        g_RtLightOut[px] = float4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    int2 maxPx = int2(int(w) - 1, int(h) - 1);
    float  z0    = LinearizeDepthRT(d0);
    float4 meta0 = g_RtMetaOut[px];
    float3 n0    = normalize(meta0.rgb * 2.0 - 1.0);

    // 5x5 depth + normal aware A-Trous spatial filter (stride 2)
    static const float kW[3] = { 1.0, 0.65, 0.25 };
    float4 accLight = 0.0.xxxx;
    float  accAo    = 0.0;
    float  wSum     = 0.0;
    float4 nMin     = 1e9.xxxx;
    float4 nMax     = -1e9.xxxx;

    [unroll]
    for (int dy = -2; dy <= 2; ++dy)
    {
        [unroll]
        for (int dx = -2; dx <= 2; ++dx)
        {
            int2 spx = clamp(px + int2(dx, dy) * 2, int2(0, 0), maxPx);
            float ds = g_DepthCopy.Load(int3(spx, 0));
            if (ds >= 0.99995)
                continue;
            float zs = LinearizeDepthRT(ds);
            float wd = exp(-abs(zs - z0) / max(0.03 * z0, 0.04));
            float4 ms = g_RtMetaOut[spx];
            float3 ns = normalize(ms.rgb * 2.0 - 1.0);
            float wn = pow(saturate(dot(n0, ns)), 6.0);
            float wk = kW[abs(dx)] * kW[abs(dy)] * wd * wn;
            float4 ls = g_RawInput.Load(int3(spx, 0));
            accLight += ls * wk;
            accAo    += ms.a * wk;
            wSum     += wk;

            if (abs(dx) <= 1 && abs(dy) <= 1)
            {
                nMin = min(nMin, ls);
                nMax = max(nMax, ls);
            }
        }
    }

    float4 spatialLight = (wSum > 1e-4) ? (accLight / wSum) : g_RawInput.Load(int3(px, 0));
    float  spatialAo    = (wSum > 1e-4) ? (accAo / wSum) : meta0.a;

    // Camera-reprojected temporal accumulation with disocclusion + neighborhood clamping
    float4 finalLight = spatialLight;
    if (g_RtParams.z == 0u)
    {
        float2 uv = (float2(px) + 0.5) * g_RtDims.zw;
        float3 wp0 = ReconstructWorldPosRT(uv, d0);
        float4 prevClip = mul(float4(wp0, 1.0), g_PrevViewProjNoJit);
        if (prevClip.w > 0.001)
        {
            float2 prevNdc = prevClip.xy / prevClip.w;
            float2 prevUv  = float2(prevNdc.x * 0.5 + 0.5, 0.5 - prevNdc.y * 0.5);
            if (prevUv.x > 0.001 && prevUv.x < 0.999 && prevUv.y > 0.001 && prevUv.y < 0.999)
            {
                float prevD = g_PrevDepth.SampleLevel(g_LinearClamp, prevUv, 0);
                if (prevD < 0.99995)
                {
                    float prevZ = LinearizeDepthRT(prevD);
                    float expectedZ = prevClip.w;
                    if (abs(prevZ - expectedZ) < max(0.05 * expectedZ, 0.12))
                    {
                        float4 hist = g_HistoryIn.SampleLevel(g_LinearClamp, prevUv, 0);
                        float4 pad = max((nMax - nMin) * 0.35, 0.04.xxxx);
                        hist = clamp(hist, nMin - pad, nMax + pad);
                        finalLight = lerp(hist, spatialLight, 0.22);
                    }
                }
            }
        }
    }

    g_RtLightOut[px] = max(finalLight, 0.0.xxxx);
    g_RtMetaOut[px]  = float4(meta0.rgb, saturate(spatialAo));

    // Deterministic ReSTIR-style reservoir read-modify-write (exercises VRAM & L2 in high/pathtraced)
    uint resCount = g_RtParams.w;
    if (resCount > 0u && g_RtParams.x >= 2u && ((tid.x & 1u) == 0u) && ((tid.y & 1u) == 0u))
    {
        uint idx = ((tid.y >> 1u) * ((w + 1u) >> 1u) + (tid.x >> 1u) + g_RtParams.y * 131071u) % resCount;
        float4 prevRes = g_RtReservoir[idx];
        g_RtReservoir[idx] = lerp(prevRes, finalLight, 0.25);
    }
}

// ----------------------------------------------------------------------------
// Kernel 4: Deterministic Async Compute Post-Denoise Reservoir & Probe Overlap
//           (high/pathtraced only: overlaps Bloom/Present/ReShade like AAA engines)
// ----------------------------------------------------------------------------
[numthreads(64, 1, 1)]
void CS_RtAsyncOverlap(uint3 tid : SV_DispatchThreadID)
{
    uint resCount = g_RtParams.w;
    uint rtMode = g_RtParams.x;
    if (resCount == 0u || rtMode < 2u)
        return;

    uint frameIdx = g_RtParams.y;
    uint stride = (rtMode >= 3u) ? 4u : 2u;
    uint baseIdx = (tid.x * 16u + frameIdx * 262139u) % resCount;

    float4 acc = 0.0.xxxx;
    [loop]
    for (uint k = 0u; k < stride; ++k)
    {
        uint rIdx = (baseIdx + k * 4099u) % resCount;
        acc += g_RtReservoir[rIdx];
    }

    // Deterministic world-space GI probe ray (keeps RT cores + BVH cache live across Present)
    uint rng = WangHash(tid.x * 747796405u + frameIdx * 2891336453u + 1u);
    float3 probeOrigin = g_CamPos.xyz + float3(
        (Rand01(rng) - 0.5) * 40.0,
        Rand01(rng) * 14.0 + 1.0,
        (Rand01(rng) - 0.5) * 40.0);
    float3 probeDir = SampleCosineHemisphere(float3(0.0, 1.0, 0.0), Rand01(rng), Rand01(rng));

    RayDesc ray;
    ray.Origin    = probeOrigin;
    ray.Direction = probeDir;
    ray.TMin      = 0.05;
    ray.TMax      = 120.0;
    RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
    q.TraceRayInline(g_SceneTlas, RAY_FLAG_NONE, 0xFF, ray);
    q.Proceed();

    float hitFlag = (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? q.CommittedRayT() * 0.01 : 1.0;
    uint outIdx = (baseIdx + 1021u) % resCount;
    g_RtReservoir[outIdx] = lerp(acc / float(stride), float4(probeDir * 0.5 + 0.5, hitFlag), 0.15);
}
