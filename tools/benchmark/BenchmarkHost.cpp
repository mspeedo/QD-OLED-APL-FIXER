// Real-time Procedural 3D HDR Alpine Valley Swapchain Host for ReShade Shader Testing & Benchmarking.
// Renders a raymarched 3D HDR terrain, mountain lake with animated specular glints, volumetric clouds,
// soft terrain shadows, and atmospheric scattering in pure D3D11 HLSL (zero external assets).
//
// - Double-click (no --bench): Interactive windowed mode (120 FPS cap) so ReShade menu (Home)
//   and hotkeys stay fully responsive:
//     Home  = ReShade overlay | F11 = Borderless Fullscreen | Space = Pause/Resume pan
//     C     = Cycle Camera (Pan / APL-Sweep / Static)       | 1/2/3 = Sunset / Daylight / Night
//     T     = Toggle simulated TAA blur (for sharpening A/B)| Q     = Quality (High / Med / Low)
// - --bench mode (used by run_bench.bat): Sets SHADER_BENCH_AUTO=1, runs deterministic frames at
//   target resolution, and exits automatically once ShaderBench.addon64 writes bench_done.flag.
//
// Builds with: cl /O2 /EHsc /W3 /std:c++17 BenchmarkHost.cpp d3d11.lib dxgi.lib d3dcompiler.lib user32.lib winmm.lib

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <timeapi.h>
#include <d3d11.h>
#include <dxgi1_5.h>
#include <d3dcompiler.h>
#include <wrl/client.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <string>

using Microsoft::WRL::ComPtr;

struct HostConfig
{
    std::string mode = "pq";         // pq | scrgb | sdr
    std::string camera = "pan";      // pan | apl-sweep | static
    std::string lighting = "sunset"; // sunset | daylight | night
    std::string quality = "high";    // low | medium | high
    int width = 0;                   // 0 = auto (interactive: ~80% desktop; bench: 3440)
    int height = 0;                  // 0 = auto (interactive: ~80% desktop; bench: 1440)
    std::string doneFile = "bench_done.flag";
    int timeoutSec = 0;              // 0 = no timeout (interactive); bench defaults to 300
    int fpsLimit = 120;              // default 120 FPS (0 = uncapped)
    bool benchMode = false;
    bool taaBlur = false;
    bool flushL2 = false;
};

struct alignas(16) SceneCB
{
    int modeId;       // 0 = sdr, 1 = scrgb, 2 = pq
    int cameraMode;   // 0 = pan, 1 = apl-sweep, 2 = static
    int lightingMode; // 0 = sunset, 1 = daylight, 2 = night
    int qualityMode;  // 0 = low, 1 = medium, 2 = high
    float timeSec;
    float width;
    float height;
    float taaBlur;    // 0.0 = crisp, 1.0 = simulated linear-HDR TAA softness
};

struct WindowState
{
    bool benchMode = false;
    bool isFullscreen = false;
    WINDOWPLACEMENT savedPlacement = { sizeof(WINDOWPLACEMENT) };
    UINT pendingWidth = 0;
    UINT pendingHeight = 0;
    bool needsResize = false;

    // Interactive live controls
    bool paused = false;
    int cameraMode = 0;
    int lightingMode = 0;
    int qualityMode = 2;
    bool taaBlur = false;
    bool titleDirty = false;
};

static const char *g_SceneShaderHLSL = R"HLSL(
cbuffer SceneCB : register(b0)
{
    int   g_ModeId;
    int   g_CameraMode;
    int   g_LightingMode;
    int   g_QualityMode;
    float g_TimeSec;
    float g_Width;
    float g_Height;
    float g_TaaBlur;
};

struct VSOut
{
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

VSOut VSMain(uint id : SV_VertexID)
{
    VSOut o;
    o.uv = float2((id == 1) ? 2.0 : 0.0, (id == 2) ? 2.0 : 0.0);
    o.pos = float4(o.uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    return o;
}

// Fast polynomial 2D/3D hashes & value noise (zero sin() inside inner raymarch loops).
float Hash21(float2 p)
{
    float3 p3 = frac(float3(p.x, p.y, p.x) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return frac((p3.x + p3.y) * p3.z);
}

float Noise2D(float2 p)
{
    float2 i = floor(p);
    float2 f = frac(p);
    float2 u = f * f * (3.0 - 2.0 * f);
    float a = Hash21(i);
    float b = Hash21(i + float2(1.0, 0.0));
    float c = Hash21(i + float2(0.0, 1.0));
    float d = Hash21(i + float2(1.0, 1.0));
    return lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y);
}

static const float2x2 OCT_ROT = float2x2(0.80, -0.60, 0.60, 0.80);

float Fbm4(float2 p)
{
    float s = 0.0;
    float a = 0.50;
    [unroll]
    for (int k = 0; k < 4; ++k)
    {
        s += a * Noise2D(p);
        p = mul(OCT_ROT, p) * 2.03 + float2(17.1, 31.7);
        a *= 0.50;
    }
    return s;
}

float FbmDetail(float2 p)
{
    float s = 0.0;
    float a = 0.50;
    [unroll]
    for (int k = 0; k < 5; ++k)
    {
        s += a * Noise2D(p);
        p = mul(OCT_ROT, p) * 2.07 + float2(11.3, 23.9);
        a *= 0.48;
    }
    return s;
}

// Alpine valley terrain: carved central lake basin surrounded by ridged peaks & rocky foothills.
float TerrainLow(float2 xz)
{
    // Carve an S-curving alpine valley / lake channel along z
    float valleyCenter = sin(xz.y * 0.055) * 8.5 + cos(xz.y * 0.021) * 5.0;
    float distValley = abs(xz.x - valleyCenter);
    float basin = smoothstep(4.5, 28.0, distValley);

    float n1 = Fbm4(xz * 0.038);
    // Ridged mountain spines
    float r0 = 1.0 - abs(Noise2D(xz * 0.026 + float2(4.2, 1.7)) * 2.0 - 1.0);
    float r1 = 1.0 - abs(Noise2D(xz * 0.062 + float2(9.1, 6.3)) * 2.0 - 1.0);
    float ridge = r0 * r0 * 14.0 + r1 * r1 * 4.5;

    float h = -1.6 + basin * (ridge + n1 * 9.5) + (1.0 - basin) * (n1 * 2.2 - 0.6);
    // Distant mountain wall ring for dramatic horizon silhouette
    float distOrigin = length(xz - float2(0.0, 22.0));
    h += smoothstep(42.0, 115.0, distOrigin) * (10.0 + r0 * 14.0);
    return h;
}

float TerrainHigh(float2 xz)
{
    float h = TerrainLow(xz);
    float micro = FbmDetail(xz * 0.42) - 0.5;
    float cliffStrata = sin(h * 3.8 + Noise2D(xz * 0.85) * 1.4) * 0.14;
    // Fine rocky/foliage surface relief (gives rich real-game detail for sharpening shaders)
    float reliefMask = smoothstep(-0.3, 1.2, h);
    return h + reliefMask * (micro * 0.65 + cliffStrata);
}

float3 TerrainNormal(float2 xz, float t)
{
    float e = max(0.03, 0.0018 * t);
    float hL = TerrainHigh(xz - float2(e, 0.0));
    float hR = TerrainHigh(xz + float2(e, 0.0));
    float hD = TerrainHigh(xz - float2(0.0, e));
    float hU = TerrainHigh(xz + float2(0.0, e));
    return normalize(float3(hL - hR, 2.0 * e, hD - hU));
}

float SoftTerrainShadow(float3 ro, float3 rd, int steps)
{
    float res = 1.0;
    float t = 0.25;
    for (int i = 0; i < steps; ++i)
    {
        float3 p = ro + rd * t;
        float h = p.y - TerrainLow(p.xz);
        res = min(res, saturate(6.5 * h / max(t, 0.1)));
        if (res < 0.015) break;
        t += clamp(h * 0.45, 0.25, 3.8);
        if (t > 65.0) break;
    }
    return smoothstep(0.0, 1.0, res);
}

float WaterHeight(float2 xz, float timeSec)
{
    float w = 0.0;
    w += (Noise2D(xz * 1.65 + float2(timeSec * 0.55,  timeSec * 0.28)) - 0.5) * 0.036;
    w += (Noise2D(xz * 3.90 + float2(-timeSec * 0.72, timeSec * 0.44)) - 0.5) * 0.018;
    w += (Noise2D(xz * 8.80 + float2(timeSec * 1.10, -timeSec * 0.85)) - 0.5) * 0.008;
    return w;
}

float3 WaterNormal(float2 xz, float timeSec, float t)
{
    float e = max(0.025, 0.0014 * t);
    float hC = WaterHeight(xz, timeSec);
    float hX = WaterHeight(xz + float2(e, 0.0), timeSec);
    float hZ = WaterHeight(xz + float2(0.0, e), timeSec);
    return normalize(float3(hC - hX, e, hC - hZ));
}

// Physically inspired HDR sky & volumetric clouds in LINEAR NITS.
float3 EvalSkyNits(float3 rd, float3 sunDir, float3 sunColorNits, float3 zenithNits, float3 horizonNits, float timeSec, int cloudSteps)
{
    float elev = saturate(rd.y);
    float3 sky = lerp(horizonNits, zenithNits, pow(elev, 0.52));

    float sunCos = dot(rd, sunDir);
    // Warm Mie horizon glow around sun
    float mie = pow(saturate(sunCos), 10.0) * 0.45 + pow(saturate(sunCos), 96.0) * 1.8;
    sky += sunColorNits * mie * (0.28 + 0.72 * exp(-elev * 3.5));

    // Crisp HDR solar / lunar disc
    float discSize = (g_LightingMode == 2) ? 0.99935 : 0.99915;
    float disc = smoothstep(discSize, discSize + 0.00045, sunCos);
    float discScale = (g_LightingMode == 2) ? 2.4 : 4.2;
    sky += sunColorNits * disc * discScale;

    // Night starfield (sharp 1-px HDR points -> tests firefly/star safety!)
    if (g_LightingMode == 2 && rd.y > 0.04)
    {
        float2 sp = rd.xz / (rd.y + 0.18) * 140.0;
        float2 cell = floor(sp);
        float2 f = frac(sp) - 0.5;
        float rnd = Hash21(cell);
        if (rnd > 0.986)
        {
            float d = length(f);
            float star = smoothstep(0.24, 0.02, d) * smoothstep(0.986, 0.999, rnd);
            float3 starCol = lerp(float3(0.75, 0.85, 1.0), float3(1.0, 0.90, 0.72), frac(rnd * 73.1));
            sky += starCol * star * 520.0 * smoothstep(0.04, 0.25, rd.y);
        }
    }

    // Layered volumetric clouds (y = 18..29) with forward-scattered silver-lining HDR rims
    if (rd.y > 0.025 && cloudSteps > 0)
    {
        float t0 = 18.0 / max(rd.y, 0.025);
        float t1 = 29.0 / max(rd.y, 0.025);
        t1 = min(t1, t0 + 55.0);
        float dt = (t1 - t0) / float(cloudSteps);

        float trans = 1.0;
        float3 cloudLight = 0.0.xxx;
        float hg = 0.35 + 1.85 * pow(saturate(sunCos), 7.0);
        float cloudBaseCov = (g_LightingMode == 1) ? 0.48 : 0.44;

        for (int i = 0; i < cloudSteps; ++i)
        {
            float tc = t0 + (float(i) + 0.5) * dt;
            float3 cp = rd * tc;
            float2 wind = float2(timeSec * 0.45, timeSec * 0.18);
            float hFrac = saturate((cp.y - 18.0) / 11.0);
            float verticalMask = smoothstep(0.0, 0.28, hFrac) * smoothstep(1.0, 0.55, hFrac);

            float dNoise = Fbm4(cp.xz * 0.028 + wind + float2(hFrac * 1.4, -hFrac * 0.9));
            float dens = saturate((dNoise - cloudBaseCov) * 3.1) * verticalMask;

            if (dens > 0.005)
            {
                // Single directional offset sample toward sun for self-shadowed cloud volume & bright silver rims
                float3 spSun = cp + sunDir * 3.6;
                float dSun = Fbm4(spSun.xz * 0.028 + wind + float2(hFrac * 1.4, -hFrac * 0.9));
                float sunOcc = saturate((dSun - cloudBaseCov) * 3.1);
                float powder = exp(-sunOcc * 2.6);

                float3 litCol = zenithNits * 0.55 + sunColorNits * (0.35 + 1.45 * powder * hg);
                float stepAlpha = 1.0 - exp(-dens * dt * 0.11);
                cloudLight += trans * litCol * stepAlpha;
                trans *= (1.0 - stepAlpha);
                if (trans < 0.04) break;
            }
        }

        // Fade clouds cleanly into horizon mist
        float horizonFade = smoothstep(0.025, 0.16, rd.y);
        sky = lerp(sky, sky * trans + cloudLight, horizonFade);
    }

    return max(sky, 0.0.xxx);
}

// Compute camera position & orientation for deterministic looping modes.
void GetCamera(float timeSec, out float3 ro, out float3 lookAt)
{
    const float TAU = 6.2831853;
    if (g_CameraMode == 2) // Static scenic framing (~16% APL)
    {
        ro     = float3(-2.5, 5.2, -16.0);
        lookAt = float3(2.5, 3.6, 18.0);
    }
    else if (g_CameraMode == 1) // APL-Sweep: 12s loop dark shadowed canyon -> valley -> bright sunlit sky/snow
    {
        float phase = frac(timeSec / 12.0) * TAU;
        float yaw   = sin(phase) * 1.15;
        float pitch = -0.18 + 0.34 * (0.5 - 0.5 * cos(phase)); // dark ravine -> sunlit peaks & clouds
        ro = float3(-2.0 + sin(phase * 0.5) * 3.0, 4.8, -14.0);
        float3 dir = float3(sin(yaw) * cos(pitch), sin(pitch), cos(yaw) * cos(pitch));
        lookAt = ro + dir * 24.0;
    }
    else // Continuous smooth horizontal + gentle vertical camera pan (exercises Motion Boost!)
    {
        // Smooth constant-speed sinusoidal back-and-forth pan across 110 deg valley vista (8s cycle)
        float phase = timeSec * (TAU / 8.0);
        float yaw   = sin(phase) * 0.92;
        float pitch = -0.04 + 0.08 * sin(phase * 2.0 + 0.6);
        ro = float3(-1.5, 5.4, -15.5);
        float3 dir = float3(sin(yaw) * cos(pitch), sin(pitch), cos(yaw) * cos(pitch));
        lookAt = ro + dir * 24.0;
    }
}

// Pass 1: Render 3D HDR Alpine Valley in direct LINEAR NITS into R16G16B16A16_FLOAT.
float4 PSScene(VSOut i) : SV_Target
{
    float2 res = max(float2(g_Width, g_Height), float2(64.0, 64.0));
    float aspect = res.x / res.y;
    float2 ndc = float2(i.uv.x * 2.0 - 1.0, 1.0 - i.uv.y * 2.0);
    float2 p = float2(ndc.x * aspect, ndc.y);

    float3 ro, lookAt;
    GetCamera(g_TimeSec, ro, lookAt);

    float3 cw = normalize(lookAt - ro);
    float3 cu = normalize(cross(float3(0.0, 1.0, 0.0), cw));
    float3 cv = cross(cw, cu);
    float3 rd = normalize(p.x * cu + p.y * cv + 1.55 * cw);

    // Lighting presets in physical linear nits
    float3 sunDir;
    float3 sunColorNits;
    float3 zenithNits;
    float3 horizonNits;
    float3 fogNits;

    if (g_LightingMode == 1) // Daylight (~30% APL, bright alpine sun & snow up to 2400 nits)
    {
        sunDir       = normalize(float3(0.42, 0.44, 0.79));
        sunColorNits = float3(950.0, 880.0, 760.0);
        zenithNits   = float3(95.0, 185.0, 380.0);
        horizonNits  = float3(290.0, 340.0, 410.0);
        fogNits      = float3(220.0, 265.0, 330.0);
    }
    else if (g_LightingMode == 2) // Moonlit Night (~3-5% APL, OLED black peaks + 1200 nit campfires & stars)
    {
        sunDir       = normalize(float3(-0.35, 0.36, 0.86));
        sunColorNits = float3(110.0, 145.0, 210.0);
        zenithNits   = float3(0.6, 1.4, 3.8);
        horizonNits  = float3(4.5, 7.5, 14.0);
        fogNits      = float3(3.2, 5.2, 9.5);
    }
    else // Golden Hour Sunset (default ~15-18% APL, vivid colors + 1500-2200 nit sun/glints + OLED dark cliffs)
    {
        sunDir       = normalize(float3(0.28, 0.17, 0.94));
        sunColorNits = float3(920.0, 480.0, 175.0);
        zenithNits   = float3(22.0, 52.0, 135.0);
        horizonNits  = float3(340.0, 165.0, 68.0);
        fogNits      = float3(185.0, 108.0, 62.0);
    }

    int maxTerrainSteps = (g_QualityMode == 0) ? 44 : ((g_QualityMode == 1) ? 64 : 84);
    int shadowSteps     = (g_QualityMode == 0) ? 8  : ((g_QualityMode == 1) ? 12 : 16);
    int cloudSteps      = (g_QualityMode == 0) ? 6  : ((g_QualityMode == 1) ? 10 : 14);

    // Raymarch terrain
    float t = 0.2;
    float tMax = 130.0;
    bool hitTerrain = false;
    float prevH = 0.0;
    float prevT = 0.2;

    for (int s = 0; s < maxTerrainSteps; ++s)
    {
        float3 pos = ro + rd * t;
        float h = pos.y - TerrainLow(pos.xz);
        if (h < 0.015 * t)
        {
            // One secant refinement step for crisp mountain silhouettes
            float fracHit = prevH / max(prevH - h, 1e-4);
            t = lerp(prevT, t, saturate(fracHit));
            hitTerrain = true;
            break;
        }
        prevH = h;
        prevT = t;
        t += max(0.05, min(h * 0.42, 0.025 * t + 0.12));
        if (t > tMax) break;
    }

    // Check water plane (y = 0.0)
    float tWater = (rd.y < -0.001) ? (-ro.y / rd.y) : 1e6;
    bool hitWater = (tWater > 0.2) && (tWater < tMax) && (!hitTerrain || tWater < t);

    float3 colorNits = 0.0.xxx;

    if (hitWater)
    {
        float3 wp = ro + rd * tWater;
        float3 wn = WaterNormal(wp.xz, g_TimeSec, tWater);
        float3 reflDir = reflect(rd, wn);
        reflDir.y = abs(reflDir.y);

        float fresnel = 0.03 + 0.97 * pow(1.0 - saturate(dot(-rd, wn)), 4.5);
        float3 reflSky = EvalSkyNits(reflDir, sunDir, sunColorNits, zenithNits, horizonNits, g_TimeSec, max(cloudSteps / 2, 4));

        // Crisp high-nit solar sparkle glints on water wavelets (up to ~2200 nits)
        float3 hVec = normalize(sunDir - rd);
        float spec = pow(saturate(dot(wn, hVec)), 280.0);
        float3 glint = sunColorNits * spec * ((g_LightingMode == 2) ? 3.0 : 5.5);

        // Shallow shoreline teal tint vs deep alpine lake
        float depth = max(0.0, -TerrainLow(wp.xz));
        float3 waterBody = lerp(float3(14.0, 58.0, 62.0), float3(2.5, 11.0, 22.0), saturate(depth * 0.55));
        if (g_LightingMode == 2) waterBody *= 0.12;
        else if (g_LightingMode == 1) waterBody *= 1.35;

        // Shoreline foam line
        float foam = smoothstep(0.18, 0.02, depth) * smoothstep(0.35, 0.72, Noise2D(wp.xz * 4.5 + g_TimeSec * 0.3));
        float3 foamNits = (sunColorNits * 0.35 + horizonNits * 0.55) * foam;

        colorNits = lerp(waterBody, reflSky, fresnel) + glint + foamNits;

        // Distance aerial perspective
        float fogAmt = 1.0 - exp(-tWater * 0.0115);
        colorNits = lerp(colorNits, fogNits, fogAmt);
    }
    else if (hitTerrain)
    {
        float3 hp = ro + rd * t;
        float3 n  = TerrainNormal(hp.xz, t);
        float slope = saturate(n.y);
        float microNoise = FbmDetail(hp.xz * 1.15);
        float foliageTex = Noise2D(hp.xz * 6.5) * 0.55 + Noise2D(hp.xz * 14.5) * 0.45;

        // Physically grounded surface albedos (rich greens, granite cliffs, autumn shrubs, bright alpine snow)
        float3 rockCol   = lerp(float3(0.08, 0.075, 0.07), float3(0.22, 0.20, 0.18), microNoise);
        float3 pineCol   = lerp(float3(0.028, 0.085, 0.032), float3(0.095, 0.22, 0.055), foliageTex);
        float3 autumnCol = lerp(float3(0.34, 0.11, 0.025), float3(0.45, 0.24, 0.035), foliageTex);
        float3 snowCol   = float3(0.84, 0.88, 0.94);

        // Blend vivid autumn/wildflower patches on sunny mid-slopes (exercises Preserve Color & Saturation)
        float autumnMask = smoothstep(0.52, 0.72, Noise2D(hp.xz * 0.14 + float2(2.1, 8.4))) * smoothstep(0.62, 0.85, slope);
        float3 vegCol = lerp(pineCol, autumnCol, autumnMask * 0.75);

        // Pine forest & meadow below timberline, granite on steep cliffs, crisp snow above y = 5.5
        float grassMask = smoothstep(0.55, 0.80, slope) * smoothstep(7.2, 2.2, hp.y + (microNoise - 0.5) * 2.4);
        float snowMask  = smoothstep(4.2, 7.6, hp.y + (microNoise - 0.5) * 2.2) * smoothstep(0.48, 0.76, slope);

        float3 albedo = lerp(rockCol, vegCol, grassMask);
        albedo = lerp(albedo, snowCol, snowMask);

        // Micro-crevice ambient occlusion for deep OLED-black cracks & crisp texture relief
        float ao = saturate(0.28 + 0.72 * microNoise) * saturate(0.45 + 0.55 * slope);
        float sh = SoftTerrainShadow(hp + n * 0.08, sunDir, shadowSteps);
        float ndl = saturate(dot(n, sunDir));

        // Direct sun + sky hemisphere + warm bounce light
        float3 direct   = sunColorNits * (ndl * sh * 1.35);
        float3 skyAmb   = lerp(horizonNits * 0.14, zenithNits * 0.26, saturate(n.y * 0.5 + 0.5)) * ao;
        float3 bounce   = horizonNits * (0.06 * saturate(-n.y * 0.5 + 0.5) * ao);

        // Crisp snow & wet-rock specular glint (pushes sunlit snow ridges into 900-1800 nit HDR range!)
        float3 hVec = normalize(sunDir - rd);
        float specPow = lerp(24.0, 96.0, snowMask);
        float specStr = lerp(0.06, 0.55, snowMask);
        float3 specNits = sunColorNits * (pow(saturate(dot(n, hVec)), specPow) * specStr * sh);

        colorNits = albedo * (direct + skyAmb + bounce) + specNits;

        // Night mode: warm glowing lakeside campfires / cabin lanterns (high-nit HDR local highlights!)
        if (g_LightingMode == 2)
        {
            static const float3 LIGHTS[4] = {
                float3(-4.2, 0.6,  4.0),
                float3( 5.8, 0.9, 10.5),
                float3(-6.5, 1.4, 18.0),
                float3( 3.2, 0.7, 25.0)
            };
            float flicker = 0.88 + 0.12 * sin(g_TimeSec * 9.0 + hp.x * 2.0);
            [unroll]
            for (int li = 0; li < 4; ++li)
            {
                float3 toL = LIGHTS[li] - hp;
                float d2 = dot(toL, toL);
                float atten = 1.0 / (1.0 + d2 * 0.18);
                float lNdl = saturate(dot(n, toL * rsqrt(max(d2, 1e-4))));
                colorNits += albedo * float3(1150.0, 420.0, 95.0) * (atten * lNdl * flicker);
                // Direct glowing ember core
                if (d2 < 0.35)
                    colorNits += float3(1800.0, 820.0, 210.0) * smoothstep(0.35, 0.04, d2) * flicker;
            }
        }

        // Exponential distance aerial perspective
        float fogAmt = 1.0 - exp(-t * 0.0115);
        float sunScatter = pow(saturate(dot(rd, sunDir)), 8.0);
        float3 fogCol = fogNits + sunColorNits * (0.28 * sunScatter);
        colorNits = lerp(colorNits, fogCol, fogAmt);
    }
    else
    {
        colorNits = EvalSkyNits(rd, sunDir, sunColorNits, zenithNits, horizonNits, g_TimeSec, cloudSteps);
    }

    return float4(max(colorNits, 0.0.xxx), 1.0);
}
)HLSL";

static const char *g_PresentShaderHLSL = R"HLSL(
Texture2D<float4> g_SceneTex : register(t0);
SamplerState      g_LinearClamp : register(s0);

cbuffer SceneCB : register(b0)
{
    int   g_ModeId;
    int   g_CameraMode;
    int   g_LightingMode;
    int   g_QualityMode;
    float g_TimeSec;
    float g_Width;
    float g_Height;
    float g_TaaBlur;
};

struct VSOut
{
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

VSOut VSMain(uint id : SV_VertexID)
{
    VSOut o;
    o.uv = float2((id == 1) ? 2.0 : 0.0, (id == 2) ? 2.0 : 0.0);
    o.pos = float4(o.uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    return o;
}

float3 LinearToPQ(float3 lin)
{
    const float m1 = 0.1593017578125;
    const float m2 = 78.84375;
    const float c1 = 0.8359375;
    const float c2 = 18.8515625;
    const float c3 = 18.6875;
    float3 ym = pow(saturate(lin), m1);
    return pow((c1 + c2 * ym) / (1.0 + c3 * ym), m2);
}

float3 ACESFilm(float3 x)
{
    const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
    return saturate((x * (a * x + b)) / (x * (c * x + d) + e));
}

float3 LinearToSRGB(float3 c)
{
    c = saturate(c);
    return lerp(c * 12.92, 1.055 * pow(max(c, 1e-6), 1.0 / 2.4) - 0.055, step(0.0031308, c));
}

float4 PSPresent(VSOut i) : SV_Target
{
    float3 nits = g_SceneTex.SampleLevel(g_LinearClamp, i.uv, 0).rgb;

    // Optional simulated linear-HDR TAA softness (5-tap sub-pixel bilinear blur) for live sharpening A/B testing
    if (g_TaaBlur > 0.5)
    {
        float2 px = float2(1.0 / max(g_Width, 1.0), 1.0 / max(g_Height, 1.0)) * 0.72;
        float3 s1 = g_SceneTex.SampleLevel(g_LinearClamp, i.uv + float2(-px.x, -px.y), 0).rgb;
        float3 s2 = g_SceneTex.SampleLevel(g_LinearClamp, i.uv + float2( px.x, -px.y), 0).rgb;
        float3 s3 = g_SceneTex.SampleLevel(g_LinearClamp, i.uv + float2(-px.x,  px.y), 0).rgb;
        float3 s4 = g_SceneTex.SampleLevel(g_LinearClamp, i.uv + float2( px.x,  px.y), 0).rgb;
        nits = nits * 0.36 + (s1 + s2 + s3 + s4) * 0.16;
    }

    if (g_ModeId == 2) // HDR10 PQ (10,000 nit full scale)
    {
        return float4(LinearToPQ(nits / 10000.0), 1.0);
    }
    else if (g_ModeId == 1) // scRGB linear (1.0 = 80 nits)
    {
        return float4(nits / 80.0, 1.0);
    }
    else // SDR sRGB (ACES filmic tonemap from linear nits)
    {
        return float4(LinearToSRGB(ACESFilm(nits / 220.0)), 1.0);
    }
}
)HLSL";

// Optional deterministic 64 MB L2 cache flush compute shader (--flush-l2) for cold-VRAM shader benchmarking.
static const char *g_FlushL2ShaderHLSL = R"HLSL(
RWStructuredBuffer<uint> g_Scratch : register(u0);

[numthreads(256, 1, 1)]
void CSFlushL2(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x * 16u;
    if (idx < 16777216u)
        g_Scratch[idx] = g_Scratch[idx] + 1u;
}
)HLSL";

static const wchar_t *CameraLabel(int m)
{
    return (m == 1) ? L"APL-Sweep" : ((m == 2) ? L"Static" : L"Pan");
}

static const wchar_t *LightingLabel(int m)
{
    return (m == 1) ? L"Daylight" : ((m == 2) ? L"Night" : L"Sunset");
}

static const wchar_t *QualityLabel(int m)
{
    return (m == 0) ? L"Low" : ((m == 1) ? L"Med" : L"High");
}

static void UpdateInteractiveTitle(HWND hwnd, const WindowState &st)
{
    if (st.benchMode) return;
    wchar_t buf[256];
    std::swprintf(
        buf, 256,
        L"QD-OLED HDR Landscape Host [%s%s | %s | Q:%s | TAA:%s] - Home:ReShade F11:FS Space:Pause C:Cam 1-3:Light T:TAA Q:Qual",
        CameraLabel(st.cameraMode),
        st.paused ? L"(Paused)" : L"",
        LightingLabel(st.lightingMode),
        QualityLabel(st.qualityMode),
        st.taaBlur ? L"ON" : L"OFF");
    SetWindowTextW(hwnd, buf);
}

static void ToggleBorderlessFullscreen(HWND hwnd, WindowState &st)
{
    DWORD style = static_cast<DWORD>(GetWindowLongW(hwnd, GWL_STYLE));
    if (!st.isFullscreen)
    {
        MONITORINFO mi = { sizeof(mi) };
        if (GetWindowPlacement(hwnd, &st.savedPlacement) &&
            GetMonitorInfoW(MonitorFromWindow(hwnd, MONITOR_DEFAULTTOPRIMARY), &mi))
        {
            SetWindowLongW(hwnd, GWL_STYLE, style & ~WS_OVERLAPPEDWINDOW);
            SetWindowPos(hwnd, HWND_TOP,
                         mi.rcMonitor.left, mi.rcMonitor.top,
                         mi.rcMonitor.right - mi.rcMonitor.left,
                         mi.rcMonitor.bottom - mi.rcMonitor.top,
                         SWP_NOOWNERZORDER | SWP_FRAMECHANGED);
            st.isFullscreen = true;
        }
    }
    else
    {
        SetWindowLongW(hwnd, GWL_STYLE, style | WS_OVERLAPPEDWINDOW);
        SetWindowPlacement(hwnd, &st.savedPlacement);
        SetWindowPos(hwnd, nullptr, 0, 0, 0, 0,
                     SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOOWNERZORDER | SWP_FRAMECHANGED);
        st.isFullscreen = false;
    }
}

static LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam)
{
    WindowState *st = reinterpret_cast<WindowState *>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));

    switch (msg)
    {
    case WM_DESTROY:
        PostQuitMessage(0);
        return 0;
    case WM_SIZE:
        if (st && wParam != SIZE_MINIMIZED)
        {
            UINT w = LOWORD(lParam);
            UINT h = HIWORD(lParam);
            if (w >= 64 && h >= 64)
            {
                st->pendingWidth = w;
                st->pendingHeight = h;
                st->needsResize = true;
            }
        }
        return 0;
    case WM_KEYDOWN:
        if (st && st->benchMode && wParam == VK_ESCAPE)
        {
            PostQuitMessage(0);
            return 0;
        }
        if (st && !st->benchMode)
        {
            if (wParam == VK_F11)
            {
                ToggleBorderlessFullscreen(hwnd, *st);
                return 0;
            }
            if (wParam == VK_SPACE)
            {
                st->paused = !st->paused;
                st->titleDirty = true;
                return 0;
            }
            if (wParam == 'C')
            {
                st->cameraMode = (st->cameraMode + 1) % 3;
                st->titleDirty = true;
                return 0;
            }
            if (wParam == '1') { st->lightingMode = 0; st->titleDirty = true; return 0; }
            if (wParam == '2') { st->lightingMode = 1; st->titleDirty = true; return 0; }
            if (wParam == '3') { st->lightingMode = 2; st->titleDirty = true; return 0; }
            if (wParam == 'T')
            {
                st->taaBlur = !st->taaBlur;
                st->titleDirty = true;
                return 0;
            }
            if (wParam == 'Q')
            {
                st->qualityMode = (st->qualityMode + 1) % 3;
                st->titleDirty = true;
                return 0;
            }
        }
        break;
    default:
        break;
    }
    return DefWindowProcW(hwnd, msg, wParam, lParam);
}

static int ParseCameraMode(const std::string &s)
{
    if (s == "apl-sweep" || s == "sweep") return 1;
    if (s == "static" || s == "still")    return 2;
    return 0; // pan
}

static int ParseLightingMode(const std::string &s)
{
    if (s == "daylight" || s == "day") return 1;
    if (s == "night" || s == "dark")   return 2;
    return 0; // sunset
}

static int ParseQualityMode(const std::string &s)
{
    if (s == "low") return 0;
    if (s == "medium" || s == "med") return 1;
    return 2; // high
}

static HostConfig ParseArgs(int argc, char **argv)
{
    HostConfig cfg;
    for (int i = 1; i < argc; ++i)
    {
        if (std::strcmp(argv[i], "--bench") == 0)
            cfg.benchMode = true;
        else if (std::strcmp(argv[i], "--mode") == 0 && i + 1 < argc)
            cfg.mode = argv[++i];
        else if (std::strcmp(argv[i], "--camera") == 0 && i + 1 < argc)
            cfg.camera = argv[++i];
        else if (std::strcmp(argv[i], "--lighting") == 0 && i + 1 < argc)
            cfg.lighting = argv[++i];
        else if (std::strcmp(argv[i], "--quality") == 0 && i + 1 < argc)
            cfg.quality = argv[++i];
        else if (std::strcmp(argv[i], "--taa-blur") == 0)
            cfg.taaBlur = true;
        else if (std::strcmp(argv[i], "--flush-l2") == 0)
            cfg.flushL2 = true;
        else if (std::strcmp(argv[i], "--width") == 0 && i + 1 < argc)
            cfg.width = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--height") == 0 && i + 1 < argc)
            cfg.height = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--done-file") == 0 && i + 1 < argc)
            cfg.doneFile = argv[++i];
        else if (std::strcmp(argv[i], "--timeout") == 0 && i + 1 < argc)
            cfg.timeoutSec = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--fps") == 0 && i + 1 < argc)
            cfg.fpsLimit = std::max(0, std::atoi(argv[++i]));
    }

    if (cfg.benchMode)
    {
        if (cfg.width <= 0) cfg.width = 3440;
        if (cfg.height <= 0) cfg.height = 1440;
        if (cfg.timeoutSec <= 0) cfg.timeoutSec = 300;
    }
    else
    {
        int screenW = GetSystemMetrics(SM_CXSCREEN);
        int screenH = GetSystemMetrics(SM_CYSCREEN);
        if (cfg.width <= 0) cfg.width = std::min(1920, std::max(800, (screenW * 4) / 5));
        if (cfg.height <= 0) cfg.height = std::min(1080, std::max(600, (screenH * 4) / 5));
    }

    if (cfg.width < 320) cfg.width = 320;
    if (cfg.height < 240) cfg.height = 240;
    return cfg;
}

static bool FileExists(const std::string &path)
{
    DWORD attr = GetFileAttributesA(path.c_str());
    return (attr != INVALID_FILE_ATTRIBUTES) && ((attr & FILE_ATTRIBUTE_DIRECTORY) == 0);
}

static bool CompileShader(const char *src, const char *name, const char *entry, const char *target, ComPtr<ID3DBlob> &outBlob)
{
    ComPtr<ID3DBlob> errBlob;
    HRESULT hr = D3DCompile(src, std::strlen(src), name, nullptr, nullptr, entry, target, D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &outBlob, &errBlob);
    if (FAILED(hr))
    {
        std::fprintf(stderr, "[BenchmarkHost] ERROR: D3DCompile(%s:%s) failed (0x%08lX):\n%s\n",
                     name, entry, hr, errBlob ? static_cast<const char *>(errBlob->GetBufferPointer()) : "(no error text)");
        return false;
    }
    return true;
}

int main(int argc, char **argv)
{
    HostConfig cfg = ParseArgs(argc, argv);

    // Signal ShaderBench.addon64 ONLY in explicit --bench mode so interactive double-click
    // lets the user open and configure ReShade freely without auto-reloading.
    if (cfg.benchMode)
    {
        SetEnvironmentVariableA("SHADER_BENCH_AUTO", "1");
        DeleteFileA(cfg.doneFile.c_str());
    }
    else
    {
        SetEnvironmentVariableA("SHADER_BENCH_AUTO", nullptr);
    }

    std::printf("[BenchmarkHost] %s  Mode=%s  Res=%dx%d  Camera=%s  Lighting=%s  Quality=%s  TAA=%s  FlushL2=%s\n",
                cfg.benchMode ? "BENCHMARK" : "INTERACTIVE",
                cfg.mode.c_str(), cfg.width, cfg.height,
                cfg.camera.c_str(), cfg.lighting.c_str(), cfg.quality.c_str(),
                cfg.taaBlur ? "ON" : "OFF", cfg.flushL2 ? "ON" : "OFF");
    std::fflush(stdout);

    HINSTANCE hInst = GetModuleHandleW(nullptr);
    WNDCLASSEXW wc = {};
    wc.cbSize = sizeof(wc);
    wc.style = CS_OWNDC;
    wc.lpfnWndProc = WndProc;
    wc.hInstance = hInst;
    wc.hCursor = LoadCursorA(nullptr, IDC_ARROW);
    wc.lpszClassName = L"QDOLEDShaderBenchHost";
    RegisterClassExW(&wc);

    DWORD winStyle = cfg.benchMode ? (WS_POPUP | WS_VISIBLE) : (WS_OVERLAPPEDWINDOW | WS_VISIBLE);
    RECT rect = { 0, 0, cfg.width, cfg.height };
    AdjustWindowRect(&rect, winStyle, FALSE);
    int winW = rect.right - rect.left;
    int winH = rect.bottom - rect.top;
    int posX = cfg.benchMode ? 0 : std::max(0, (GetSystemMetrics(SM_CXSCREEN) - winW) / 2);
    int posY = cfg.benchMode ? 0 : std::max(0, (GetSystemMetrics(SM_CYSCREEN) - winH) / 2);

    std::wstring title = cfg.benchMode
        ? L"QD-OLED HDR Landscape Benchmark [Running - ESC to abort]"
        : L"QD-OLED HDR Landscape Host";

    HWND hwnd = CreateWindowExW(
        0,
        wc.lpszClassName,
        title.c_str(),
        winStyle,
        posX, posY, winW, winH,
        nullptr, nullptr, hInst, nullptr);

    if (!hwnd)
    {
        std::fprintf(stderr, "[BenchmarkHost] ERROR: CreateWindowExW failed.\n");
        return 1;
    }

    WindowState winState;
    winState.benchMode    = cfg.benchMode;
    winState.cameraMode   = ParseCameraMode(cfg.camera);
    winState.lightingMode = ParseLightingMode(cfg.lighting);
    winState.qualityMode  = ParseQualityMode(cfg.quality);
    winState.taaBlur      = cfg.taaBlur;
    SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(&winState));
    UpdateInteractiveTitle(hwnd, winState);
    ShowWindow(hwnd, SW_SHOW);
    SetForegroundWindow(hwnd);
    SetFocus(hwnd);

    // Create DXGI factory first so ReShade's dxgi.dll hook is initialized before D3D11CreateDevice.
    ComPtr<IDXGIFactory2> factory2;
    HRESULT hr = CreateDXGIFactory1(IID_PPV_ARGS(&factory2));
    if (FAILED(hr))
    {
        std::fprintf(stderr, "[BenchmarkHost] ERROR: CreateDXGIFactory1 failed (0x%08lX).\n", hr);
        return 3;
    }

    D3D_FEATURE_LEVEL featureLevel = D3D_FEATURE_LEVEL_11_0;
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    hr = D3D11CreateDevice(
        nullptr,
        D3D_DRIVER_TYPE_HARDWARE,
        nullptr,
        0,
        &featureLevel,
        1,
        D3D11_SDK_VERSION,
        &device,
        nullptr,
        &context);
    if (FAILED(hr))
    {
        std::fprintf(stderr, "[BenchmarkHost] ERROR: D3D11CreateDevice failed (0x%08lX).\n", hr);
        return 2;
    }

    BOOL allowTearing = FALSE;
    ComPtr<IDXGIFactory5> factory5;
    if (SUCCEEDED(factory2.As(&factory5)))
    {
        factory5->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &allowTearing, sizeof(allowTearing));
    }

    DXGI_FORMAT bbFormat = DXGI_FORMAT_R10G10B10A2_UNORM;
    DXGI_COLOR_SPACE_TYPE colorSpace = DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
    int modeId = 2;

    if (cfg.mode == "scrgb")
    {
        bbFormat = DXGI_FORMAT_R16G16B16A16_FLOAT;
        colorSpace = DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709;
        modeId = 1;
    }
    else if (cfg.mode == "sdr")
    {
        bbFormat = DXGI_FORMAT_R8G8B8A8_UNORM;
        colorSpace = DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709;
        modeId = 0;
    }

    UINT scFlags = (cfg.benchMode && allowTearing) ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0;

    DXGI_SWAP_CHAIN_DESC1 scDesc = {};
    scDesc.Width = static_cast<UINT>(cfg.width);
    scDesc.Height = static_cast<UINT>(cfg.height);
    scDesc.Format = bbFormat;
    scDesc.SampleDesc.Count = 1;
    scDesc.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    scDesc.BufferCount = 2;
    scDesc.Scaling = DXGI_SCALING_STRETCH;
    scDesc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    scDesc.AlphaMode = DXGI_ALPHA_MODE_IGNORE;
    scDesc.Flags = scFlags;

    ComPtr<IDXGISwapChain1> swapChain1;
    hr = factory2->CreateSwapChainForHwnd(device.Get(), hwnd, &scDesc, nullptr, nullptr, &swapChain1);
    if (FAILED(hr))
    {
        std::fprintf(stderr, "[BenchmarkHost] ERROR: CreateSwapChainForHwnd failed (0x%08lX).\n", hr);
        return 4;
    }

    // Disable DXGI Alt+Enter exclusive fullscreen hijack so F11 borderless works cleanly.
    factory2->MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);

    ComPtr<IDXGISwapChain3> swapChain3;
    if (SUCCEEDED(swapChain1.As(&swapChain3)))
    {
        HRESULT csHr = swapChain3->SetColorSpace1(colorSpace);
        if (FAILED(csHr))
            std::printf("[BenchmarkHost] WARN: SetColorSpace1 returned 0x%08lX (is Windows HDR enabled?).\n", csHr);
        else
            std::printf("[BenchmarkHost] Swapchain color space configured cleanly.\n");
    }

    ComPtr<ID3D11RenderTargetView> bbRtv;
    ComPtr<ID3D11Texture2D> sceneTex;
    ComPtr<ID3D11RenderTargetView> sceneRtv;
    ComPtr<ID3D11ShaderResourceView> sceneSrv;

    UINT curWidth = static_cast<UINT>(cfg.width);
    UINT curHeight = static_cast<UINT>(cfg.height);

    auto createTargets = [&](UINT w, UINT h) -> bool {
        bbRtv.Reset();
        sceneSrv.Reset();
        sceneRtv.Reset();
        sceneTex.Reset();

        ComPtr<ID3D11Texture2D> bb;
        if (FAILED(swapChain1->GetBuffer(0, IID_PPV_ARGS(&bb))))
            return false;
        if (FAILED(device->CreateRenderTargetView(bb.Get(), nullptr, &bbRtv)))
            return false;

        D3D11_TEXTURE2D_DESC td = {};
        td.Width = w;
        td.Height = h;
        td.MipLevels = 1;
        td.ArraySize = 1;
        td.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        td.SampleDesc.Count = 1;
        td.Usage = D3D11_USAGE_DEFAULT;
        td.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
        if (FAILED(device->CreateTexture2D(&td, nullptr, &sceneTex)))
            return false;
        if (FAILED(device->CreateRenderTargetView(sceneTex.Get(), nullptr, &sceneRtv)))
            return false;
        if (FAILED(device->CreateShaderResourceView(sceneTex.Get(), nullptr, &sceneSrv)))
            return false;

        curWidth = w;
        curHeight = h;
        return true;
    };
    if (!createTargets(curWidth, curHeight))
        return 6;

    ComPtr<ID3DBlob> vsBlob, psSceneBlob, psPresentBlob;
    if (!CompileShader(g_SceneShaderHLSL,   "Scene.hlsl",   "VSMain",    "vs_5_0", vsBlob))        return 7;
    if (!CompileShader(g_SceneShaderHLSL,   "Scene.hlsl",   "PSScene",   "ps_5_0", psSceneBlob))   return 8;
    if (!CompileShader(g_PresentShaderHLSL, "Present.hlsl", "PSPresent", "ps_5_0", psPresentBlob)) return 9;

    ComPtr<ID3D11VertexShader> vs;
    ComPtr<ID3D11PixelShader> psScene, psPresent;
    device->CreateVertexShader(vsBlob->GetBufferPointer(), vsBlob->GetBufferSize(), nullptr, &vs);
    device->CreatePixelShader(psSceneBlob->GetBufferPointer(), psSceneBlob->GetBufferSize(), nullptr, &psScene);
    device->CreatePixelShader(psPresentBlob->GetBufferPointer(), psPresentBlob->GetBufferSize(), nullptr, &psPresent);

    // Optional 64 MB L2 flush compute pass (--flush-l2)
    ComPtr<ID3D11ComputeShader> csFlushL2;
    ComPtr<ID3D11Buffer> flushBuf;
    ComPtr<ID3D11UnorderedAccessView> flushUav;
    if (cfg.flushL2)
    {
        ComPtr<ID3DBlob> csBlob;
        if (!CompileShader(g_FlushL2ShaderHLSL, "FlushL2.hlsl", "CSFlushL2", "cs_5_0", csBlob))
            return 12;
        device->CreateComputeShader(csBlob->GetBufferPointer(), csBlob->GetBufferSize(), nullptr, &csFlushL2);

        D3D11_BUFFER_DESC bd = {};
        bd.ByteWidth = 64u * 1024u * 1024u;
        bd.Usage = D3D11_USAGE_DEFAULT;
        bd.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
        bd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
        bd.StructureByteStride = sizeof(uint32_t);
        if (SUCCEEDED(device->CreateBuffer(&bd, nullptr, &flushBuf)))
        {
            D3D11_UNORDERED_ACCESS_VIEW_DESC uavd = {};
            uavd.Format = DXGI_FORMAT_UNKNOWN;
            uavd.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
            uavd.Buffer.NumElements = 16u * 1024u * 1024u;
            device->CreateUnorderedAccessView(flushBuf.Get(), &uavd, &flushUav);
        }
    }

    D3D11_BUFFER_DESC cbDesc = {};
    cbDesc.ByteWidth = sizeof(SceneCB);
    cbDesc.Usage = D3D11_USAGE_DYNAMIC;
    cbDesc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    cbDesc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    ComPtr<ID3D11Buffer> cb;
    device->CreateBuffer(&cbDesc, nullptr, &cb);

    D3D11_SAMPLER_DESC sampDesc = {};
    sampDesc.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
    sampDesc.AddressU = D3D11_TEXTURE_ADDRESS_CLAMP;
    sampDesc.AddressV = D3D11_TEXTURE_ADDRESS_CLAMP;
    sampDesc.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
    sampDesc.MaxLOD = D3D11_FLOAT32_MAX;
    ComPtr<ID3D11SamplerState> linearClamp;
    device->CreateSamplerState(&sampDesc, &linearClamp);

    D3D11_RASTERIZER_DESC rsDesc = {};
    rsDesc.FillMode = D3D11_FILL_SOLID;
    rsDesc.CullMode = D3D11_CULL_NONE;
    rsDesc.DepthClipEnable = TRUE;
    ComPtr<ID3D11RasterizerState> rs;
    device->CreateRasterizerState(&rsDesc, &rs);

    D3D11_VIEWPORT vp = {};
    vp.Width = static_cast<float>(curWidth);
    vp.Height = static_cast<float>(curHeight);
    vp.MaxDepth = 1.0f;

    ULONGLONG startTick = GetTickCount64();
    uint64_t frameCount = 0;
    MSG msg = {};
    bool running = true;
    int exitCode = 0;

    LARGE_INTEGER qpcFreq = {};
    LARGE_INTEGER nextFrameTime = {};
    LARGE_INTEGER prevFrameTime = {};
    QueryPerformanceFrequency(&qpcFreq);
    QueryPerformanceCounter(&nextFrameTime);
    prevFrameTime = nextFrameTime;

    const double ticksPerFrame = (cfg.fpsLimit > 0)
        ? (static_cast<double>(qpcFreq.QuadPart) / static_cast<double>(cfg.fpsLimit))
        : 0.0;
    const double benchDt = 1.0 / static_cast<double>(cfg.fpsLimit > 0 ? cfg.fpsLimit : 120);
    double animTimeSec = 0.0;

    if (cfg.fpsLimit > 0)
        timeBeginPeriod(1);

    while (running)
    {
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE))
        {
            if (msg.message == WM_QUIT)
            {
                running = false;
                exitCode = cfg.benchMode ? 10 : 0;
                break;
            }
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        if (!running) break;

        if (!cfg.benchMode && winState.titleDirty)
        {
            winState.titleDirty = false;
            UpdateInteractiveTitle(hwnd, winState);
        }

        if (!cfg.benchMode && winState.needsResize)
        {
            winState.needsResize = false;
            context->OMSetRenderTargets(0, nullptr, nullptr);
            ID3D11ShaderResourceView *nullSrvs[1] = { nullptr };
            context->PSSetShaderResources(0, 1, nullSrvs);
            bbRtv.Reset();
            if (SUCCEEDED(swapChain1->ResizeBuffers(0, winState.pendingWidth, winState.pendingHeight, DXGI_FORMAT_UNKNOWN, scFlags)))
            {
                if (swapChain3)
                    swapChain3->SetColorSpace1(colorSpace);
                if (createTargets(winState.pendingWidth, winState.pendingHeight))
                {
                    vp.Width = static_cast<float>(curWidth);
                    vp.Height = static_cast<float>(curHeight);
                }
            }
        }

        if (cfg.benchMode && FileExists(cfg.doneFile))
        {
            std::printf("[BenchmarkHost] Completion flag detected after %llu frames. Exiting cleanly.\n",
                        (unsigned long long)frameCount);
            exitCode = 0;
            break;
        }

        if (cfg.timeoutSec > 0 && (GetTickCount64() - startTick) > static_cast<ULONGLONG>(cfg.timeoutSec) * 1000ULL)
        {
            std::fprintf(stderr, "[BenchmarkHost] ERROR: Timed out after %d seconds (is ReShade dxgi.dll + ShaderBench.addon64 loaded?).\n",
                         cfg.timeoutSec);
            exitCode = 11;
            break;
        }

        LARGE_INTEGER curQpc = {};
        QueryPerformanceCounter(&curQpc);
        double realDt = std::min(0.1, std::max(0.0, static_cast<double>(curQpc.QuadPart - prevFrameTime.QuadPart) / static_cast<double>(qpcFreq.QuadPart)));
        prevFrameTime = curQpc;

        if (cfg.benchMode)
            animTimeSec = static_cast<double>(frameCount) * benchDt;
        else if (!winState.paused)
            animTimeSec += realDt;

        D3D11_MAPPED_SUBRESOURCE mapped = {};
        if (SUCCEEDED(context->Map(cb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped)))
        {
            SceneCB *data = static_cast<SceneCB *>(mapped.pData);
            data->modeId       = modeId;
            data->cameraMode   = winState.cameraMode;
            data->lightingMode = winState.lightingMode;
            data->qualityMode  = winState.qualityMode;
            data->timeSec      = static_cast<float>(animTimeSec);
            data->width        = static_cast<float>(curWidth);
            data->height       = static_cast<float>(curHeight);
            data->taaBlur      = winState.taaBlur ? 1.0f : 0.0f;
            context->Unmap(cb.Get(), 0);
        }

        ID3D11Buffer *cbs[1] = { cb.Get() };
        ID3D11ShaderResourceView *nullSrvs[1] = { nullptr };
        context->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFF);
        context->OMSetDepthStencilState(nullptr, 0);
        context->RSSetState(rs.Get());
        context->RSSetViewports(1, &vp);
        context->IASetInputLayout(nullptr);
        context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        context->VSSetShader(vs.Get(), nullptr, 0);
        context->PSSetConstantBuffers(0, 1, cbs);

        // Pass 1: Render 3D HDR Alpine Valley into RGBA16F linear-nits target
        context->PSSetShaderResources(0, 1, nullSrvs);
        ID3D11RenderTargetView *sceneRtvs[1] = { sceneRtv.Get() };
        context->OMSetRenderTargets(1, sceneRtvs, nullptr);
        context->PSSetShader(psScene.Get(), nullptr, 0);
        context->Draw(3, 0);

        // Pass 2: Optional linear-HDR TAA softness + PQ/scRGB/sRGB encode to SwapChain BackBuffer
        ID3D11RenderTargetView *bbRtvs[1] = { bbRtv.Get() };
        context->OMSetRenderTargets(1, bbRtvs, nullptr);
        ID3D11ShaderResourceView *srvs[1] = { sceneSrv.Get() };
        ID3D11SamplerState *samps[1] = { linearClamp.Get() };
        context->PSSetShaderResources(0, 1, srvs);
        context->PSSetSamplers(0, 1, samps);
        context->PSSetShader(psPresent.Get(), nullptr, 0);
        context->Draw(3, 0);
        context->PSSetShaderResources(0, 1, nullSrvs);

        // Optional Pass 2.5: Evict L2 cache right before ReShade runs (--flush-l2)
        if (csFlushL2 && flushUav)
        {
            ID3D11UnorderedAccessView *uavs[1] = { flushUav.Get() };
            context->CSSetShader(csFlushL2.Get(), nullptr, 0);
            context->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
            context->Dispatch(4096, 1, 1); // 4096 * 256 * 16 uints = 64 MB stride-64B sweep
            ID3D11UnorderedAccessView *nullUavs[1] = { nullptr };
            context->CSSetUnorderedAccessViews(0, 1, nullUavs, nullptr);
            context->CSSetShader(nullptr, nullptr, 0);
        }

        UINT presentFlags = (cfg.benchMode && allowTearing) ? DXGI_PRESENT_ALLOW_TEARING : 0;
        swapChain1->Present(0, presentFlags);
        ++frameCount;

        if (cfg.fpsLimit > 0 && qpcFreq.QuadPart > 0)
        {
            nextFrameTime.QuadPart += static_cast<LONGLONG>(ticksPerFrame);
            LARGE_INTEGER now = {};
            QueryPerformanceCounter(&now);
            if (now.QuadPart >= nextFrameTime.QuadPart)
            {
                // Resync if a reload/stall took longer than one frame interval
                nextFrameTime.QuadPart = now.QuadPart;
            }
            else
            {
                double remainMs = static_cast<double>(nextFrameTime.QuadPart - now.QuadPart) * 1000.0 /
                                  static_cast<double>(qpcFreq.QuadPart);
                if (remainMs > 2.0)
                    Sleep(static_cast<DWORD>(remainMs - 1.5));
                do
                {
                    QueryPerformanceCounter(&now);
                } while (now.QuadPart < nextFrameTime.QuadPart);
            }
        }
    }

    if (cfg.fpsLimit > 0)
        timeEndPeriod(1);

    DestroyWindow(hwnd);
    return exitCode;
}
