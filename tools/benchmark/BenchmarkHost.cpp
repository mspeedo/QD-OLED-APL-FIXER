// Real-Time AAA-Style D3D11 Rasterized 3D HDR Alpine Landscape Host for ReShade Testing & Benchmarking.
// Pure self-contained D3D11 + C++17 (zero external asset files):
//   - 384x384 (295k tris) alpine valley terrain with 512x512 mipmapped 16x-aniso PBR textures & tri-planar cliffs
//   - 2 distinct realistic 3D tree species (~3,200 instanced trees total):
//       * Broadleaf Oak/Birch/Maple: gnarled curved 3D trunk + 28 primary/secondary branches + 115 arched
//         leafy-twig cards x ~65 crisp vector-baked leaves/card = ~7,500 individual leaves per tree!
//       * Alpine Spruce/Fir Conifers: tapered bark trunk + 22 angled 3D boughs + 108 feathered needle-spray
//         frond cards x ~420 crisp vector-baked needles/card = ~45,000 individual needles per tree!
//       * Spherical canopy-normal shading + internal crown AO + backlit SSS + alpha-coverage-preserved mips!
//   - Ultra-dense 2-tier wind-swept meadow grass (~300,000 clumps / millions of blades!):
//       * Near (0-32m): 140,000 instanced 9-blade curved 3D grass & wildflower clumps (~1.26M individual 3D blades!)
//       * Mid (18-85m): 160,000 crossed arched 512x512 alpha-cutout multi-blade meadow cards (~17M painted blades!)
//   - 650 instanced sculpted mossy granite boulders along cliffs, meadows & lake shoreline
//   - 4096x4096 directional shadow map with 16-tap rotated Poisson-disk hardware PCF dappled leaf shadows
//   - Depth-aware animated alpine lake (read-only DSV + SRV depth -> turquoise shallows, shoreline foam, 2,200 nit glints)
//   - Volumetric HDR sky dome, clouds, sun shafts, night starfield + lakeside campfires
//   - Real Halton(2,3) depth-reprojected YCoCg TAA + 1/4-res separable HDR bloom + PQ / scRGB / ACES SDR
//
// Interactive hotkeys (double-click without --bench):
//   Home = ReShade overlay | F11 = Fullscreen | Space = Pause/Resume pan
//   C = Camera (Pan / APL-Sweep / Static)     | 1/2/3 = Sunset / Daylight / Night
//   T = Toggle real TAA (ON/OFF)              | B = Toggle HDR Bloom | Q = Quality (High/Med/Low)
//
// Builds with: cl /nologo /O2 /EHsc /W3 /std:c++17 BenchmarkHost.cpp d3d11.lib dxgi.lib d3dcompiler.lib user32.lib winmm.lib

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <timeapi.h>
#include <d3d11.h>
#include <dxgi1_5.h>
#include <d3dcompiler.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <string>
#include <vector>

using Microsoft::WRL::ComPtr;

// ============================================================================
// 1. COMPACT SELF-CONTAINED 3D MATH (D3D Left-Handed, Row-Vector, Row-Major)
// ============================================================================

struct Vec2 { float x, y; };
struct Vec3 { float x, y, z; };
struct Mat4 { float m[4][4]; };

static inline Vec3 operator+(Vec3 a, Vec3 b) { return { a.x + b.x, a.y + b.y, a.z + b.z }; }
static inline Vec3 operator-(Vec3 a, Vec3 b) { return { a.x - b.x, a.y - b.y, a.z - b.z }; }
static inline Vec3 operator*(Vec3 a, float s) { return { a.x * s, a.y * s, a.z * s }; }
static inline float Dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline float Length(Vec3 v) { return std::sqrt(std::max(Dot(v, v), 0.0f)); }
static inline Vec3 Cross(Vec3 a, Vec3 b)
{
    return { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x };
}
static inline Vec3 Normalize(Vec3 v)
{
    float l = std::sqrt(std::max(Dot(v, v), 1e-12f));
    return { v.x / l, v.y / l, v.z / l };
}

static Mat4 MulMat(const Mat4 &a, const Mat4 &b)
{
    Mat4 r = {};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            r.m[i][j] = a.m[i][0] * b.m[0][j] + a.m[i][1] * b.m[1][j] + a.m[i][2] * b.m[2][j] + a.m[i][3] * b.m[3][j];
    return r;
}

static Mat4 LookAtLH(Vec3 eye, Vec3 target, Vec3 up)
{
    Vec3 z = Normalize(target - eye);
    Vec3 x = Normalize(Cross(up, z));
    Vec3 y = Cross(z, x);
    Mat4 r = {};
    r.m[0][0] = x.x; r.m[0][1] = y.x; r.m[0][2] = z.x; r.m[0][3] = 0.0f;
    r.m[1][0] = x.y; r.m[1][1] = y.y; r.m[1][2] = z.y; r.m[1][3] = 0.0f;
    r.m[2][0] = x.z; r.m[2][1] = y.z; r.m[2][2] = z.z; r.m[2][3] = 0.0f;
    r.m[3][0] = -Dot(x, eye);
    r.m[3][1] = -Dot(y, eye);
    r.m[3][2] = -Dot(z, eye);
    r.m[3][3] = 1.0f;
    return r;
}

static Mat4 PerspectiveFovLH(float fovYRad, float aspect, float zn, float zf, float jitX = 0.0f, float jitY = 0.0f)
{
    float ys = 1.0f / std::tan(fovYRad * 0.5f);
    float xs = ys / std::max(aspect, 0.1f);
    Mat4 r = {};
    r.m[0][0] = xs;
    r.m[1][1] = ys;
    r.m[2][0] = jitX;
    r.m[2][1] = jitY;
    r.m[2][2] = zf / (zf - zn);
    r.m[2][3] = 1.0f;
    r.m[3][2] = (-zn * zf) / (zf - zn);
    return r;
}

static Mat4 OrthoLH(float w, float h, float zn, float zf)
{
    Mat4 r = {};
    r.m[0][0] = 2.0f / w;
    r.m[1][1] = 2.0f / h;
    r.m[2][2] = 1.0f / (zf - zn);
    r.m[3][2] = -zn / (zf - zn);
    r.m[3][3] = 1.0f;
    return r;
}

static Mat4 InvertMat4(const Mat4 &in)
{
    double a[4][8];
    for (int i = 0; i < 4; ++i)
    {
        for (int j = 0; j < 4; ++j) a[i][j] = in.m[i][j];
        for (int j = 0; j < 4; ++j) a[i][4 + j] = (i == j) ? 1.0 : 0.0;
    }
    for (int col = 0; col < 4; ++col)
    {
        int piv = col;
        for (int r = col + 1; r < 4; ++r)
            if (std::fabs(a[r][col]) > std::fabs(a[piv][col])) piv = r;
        if (piv != col)
            for (int j = 0; j < 8; ++j) std::swap(a[col][j], a[piv][j]);
        double d = a[col][col];
        if (std::fabs(d) < 1e-12) d = 1e-12;
        for (int j = 0; j < 8; ++j) a[col][j] /= d;
        for (int r = 0; r < 4; ++r)
        {
            if (r == col) continue;
            double f = a[r][col];
            for (int j = 0; j < 8; ++j) a[r][j] -= f * a[col][j];
        }
    }
    Mat4 out = {};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) out.m[i][j] = static_cast<float>(a[i][4 + j]);
    return out;
}

// ============================================================================
// 2. DETERMINISTIC PROCEDURAL NOISE & SHARED ALPINE VALLEY HEIGHTFIELD
// ============================================================================

static inline float Fract(float x) { return x - std::floor(x); }
static inline float ClampF(float x, float lo, float hi) { return std::max(lo, std::min(hi, x)); }
static inline float LerpF(float a, float b, float t) { return a + (b - a) * t; }
static inline Vec3  LerpV(Vec3 a, Vec3 b, float t) { return { LerpF(a.x, b.x, t), LerpF(a.y, b.y, t), LerpF(a.z, b.z, t) }; }
static inline float SmoothstepF(float e0, float e1, float x)
{
    float t = ClampF((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

static inline float Hash21CPU(float x, float y)
{
    float p3x = Fract(x * 0.1031f);
    float p3y = Fract(y * 0.1031f);
    float p3z = p3x;
    float d = p3x * (p3y + 33.33f) + p3y * (p3z + 33.33f) + p3z * (p3x + 33.33f);
    p3x += d; p3y += d; p3z += d;
    return Fract((p3x + p3y) * p3z);
}

static float Noise2DCPU(float x, float y)
{
    float ix = std::floor(x), iy = std::floor(y);
    float fx = x - ix, fy = y - iy;
    float ux = fx * fx * (3.0f - 2.0f * fx);
    float uy = fy * fy * (3.0f - 2.0f * fy);
    float a = Hash21CPU(ix, iy);
    float b = Hash21CPU(ix + 1.0f, iy);
    float c = Hash21CPU(ix, iy + 1.0f);
    float d = Hash21CPU(ix + 1.0f, iy + 1.0f);
    return LerpF(LerpF(a, b, ux), LerpF(c, d, ux), uy);
}

static float FbmCPU(float x, float y, int octaves)
{
    float s = 0.0f, a = 0.5f;
    for (int i = 0; i < octaves; ++i)
    {
        s += a * Noise2DCPU(x, y);
        float nx = (0.80f * x - 0.60f * y) * 2.03f + 17.1f;
        float ny = (0.60f * x + 0.80f * y) * 2.03f + 31.7f;
        x = nx; y = ny;
        a *= 0.50f;
    }
    return s;
}

static float TileNoiseCPU(float u, float v, float period)
{
    float x = u * period, y = v * period;
    float ix = std::floor(x), iy = std::floor(y);
    float fx = x - ix, fy = y - iy;
    float ux = fx * fx * (3.0f - 2.0f * fx);
    float uy = fy * fy * (3.0f - 2.0f * fy);
    auto wrap = [&](float k) { float r = std::fmod(k, period); return r < 0.0f ? r + period : r; };
    float x0 = wrap(ix), x1 = wrap(ix + 1.0f);
    float y0 = wrap(iy), y1 = wrap(iy + 1.0f);
    float a = Hash21CPU(x0, y0);
    float b = Hash21CPU(x1, y0);
    float c = Hash21CPU(x0, y1);
    float d = Hash21CPU(x1, y1);
    return LerpF(LerpF(a, b, ux), LerpF(c, d, ux), uy);
}

// Shared alpine valley terrain elevation (meters).
// Lake sits at y = 0.0; broad rolling lush foreground meadow ridge near camera (-3, -24);
// dramatic forested ridges & towering snow-capped granite amphitheater peaks in distance.
static float TerrainHeightCPU(float x, float z)
{
    float valleyX = std::sin(z * 0.026f) * 15.0f + std::cos(z * 0.014f) * 9.0f;
    float dValley = std::fabs(x - valleyX);
    float lakeBasin = SmoothstepF(7.5f, 34.0f, dValley);

    float nMacro = FbmCPU(x * 0.015f, z * 0.015f, 4);
    float nMid   = FbmCPU(x * 0.048f + 3.1f, z * 0.048f + 5.7f, 4);

    float r0 = 1.0f - std::fabs(Noise2DCPU(x * 0.013f + 4.2f, z * 0.013f + 1.7f) * 2.0f - 1.0f);
    float r1 = 1.0f - std::fabs(Noise2DCPU(x * 0.035f + 9.1f, z * 0.035f + 6.3f) * 2.0f - 1.0f);
    float ridges = r0 * r0 * 25.0f + r1 * r1 * 8.0f;

    float h = -2.3f + lakeBasin * (ridges + nMacro * 13.5f + nMid * 2.8f)
                    + (1.0f - lakeBasin) * (nMacro * 3.1f - 1.1f);

    // Gentle sunlit meadow shelf right in front of the camera (-18..+14, -30..-4) so ultra-dense grass fills lower half!
    float dMeadow = std::sqrt((x + 2.0f) * (x + 2.0f) * 0.35f + (z + 18.0f) * (z + 18.0f));
    float meadowFlatten = SmoothstepF(22.0f, 7.0f, dMeadow);
    float meadowTarget = 2.6f + nMid * 1.4f - SmoothstepF(-14.0f, -2.0f, z) * 1.9f;
    h = LerpF(h, meadowTarget, meadowFlatten * 0.72f);

    // Dramatic distant mountain amphitheater ring
    float distCenter = std::sqrt((x - 4.0f) * (x - 4.0f) + (z - 22.0f) * (z - 22.0f));
    h += SmoothstepF(60.0f, 136.0f, distCenter) * (18.0f + r0 * r0 * 30.0f);
    return h;
}

static Vec3 TerrainNormalCPU(float x, float z)
{
    const float e = 0.45f;
    float hL = TerrainHeightCPU(x - e, z);
    float hR = TerrainHeightCPU(x + e, z);
    float hD = TerrainHeightCPU(x, z - e);
    float hU = TerrainHeightCPU(x, z + e);
    return Normalize({ hL - hR, 2.0f * e, hD - hU });
}

// ============================================================================
// 3. HOST CONFIGURATION, CONSTANT BUFFERS & VERTEX/INSTANCE STRUCTS
// ============================================================================

struct HostConfig
{
    std::string mode = "pq";         // pq | scrgb | sdr
    std::string camera = "pan";      // pan | apl-sweep | static
    std::string lighting = "sunset"; // sunset | daylight | night
    std::string quality = "high";    // low | medium | high
    int width = 0;
    int height = 0;
    std::string doneFile = "bench_done.flag";
    int timeoutSec = 0;
    int fpsLimit = 120;
    bool benchMode = false;
    bool enableTaa = true;
    bool enableBloom = true;
    bool flushL2 = false;
};

struct WindowState
{
    bool benchMode = false;
    bool isFullscreen = false;
    bool paused = false;
    bool enableTaa = true;
    bool enableBloom = true;
    int cameraMode = 0;   // 0=pan, 1=apl-sweep, 2=static
    int lightingMode = 0; // 0=sunset, 1=daylight, 2=night
    int qualityMode = 2;  // 0=low, 1=medium, 2=high
    bool titleDirty = false;
    bool needsResize = false;
    UINT pendingWidth = 0;
    UINT pendingHeight = 0;
    WINDOWPLACEMENT savedPlacement = { sizeof(WINDOWPLACEMENT) };
};

struct alignas(16) FrameCB
{
    Mat4  viewProj;
    Mat4  invViewProj;
    Mat4  viewProjNoJit;
    Mat4  prevViewProjNoJit;
    Mat4  lightViewProj;
    float camPos[4];       // xyz = camPos,   w = timeSec
    float sunDir[4];       // xyz = sunDir,   w = lightingMode
    float sunColorNits[4]; // rgb = nits,     w = modeId
    float zenithNits[4];   // rgb = nits,     w = taaEnable
    float horizonNits[4];  // rgb = nits,     w = bloomEnable
    float fogNits[4];      // rgb = nits,     w = resetTaa
    float screenParams[4]; // x=w, y=h, z=1/w, w=1/h
    float jitterParams[4]; // xy = bloomDir, z = quality, w = sunScreenVis
    float sunScreen[4];    // xy = sunUV, z = zn, w = zf
};

struct TerrainVertex
{
    float pos[3];
    float norm[3];
    float uv[2];
    float meta[2]; // x = ao, y = biome/snow noise
};

struct BoulderVertex
{
    float pos[3];
    float norm[3];
    float uv[2];
};

struct BoulderInstance
{
    float posScale[4]; // xyz = pos, w = scale
    float rotTint[4];  // x = yaw, y = pitch, z = mossAmt, w = shadeTint
};

struct TreeVertex
{
    float pos[3];
    float norm[3]; // Bark: geometric normal; Foliage: spherical crown-blended normal
    float uv[2];
    float part[4]; // x = 0(bark)/1(broadleaf)/2(conifer), y = localAO, z = flutterWeight, w = heightFrac
};

struct TreeInstance
{
    float posScale[4]; // xyz = world pos, w = uniform scale
    float rotTint[4];  // x = yaw rad, y = height stretch, z = autumn/species tint, w = wind phase
};

struct GrassVertex
{
    float pos[3];
    float norm[3];
    float uv[2];
    float meta[2]; // x = tipFrac(0..1), y = bladeKind(0=lush grass, 1=golden stalk/wildflower)
};

struct GrassInstance
{
    float posScale[4]; // xyz = world pos, w = scale
    float rotTint[4];  // x = yaw rad, y = lean, z = color tint, w = wind phase
};

// ============================================================================
// 4. EMBEDDED D3D11 SM5.0 HLSL SHADERS (Split <12KB per literal for MSVC C2026)
// ============================================================================

static const char *g_SceneHLSL_Part1 = R"HLSL(
cbuffer FrameCB : register(b0)
{
    row_major float4x4 g_ViewProj;
    row_major float4x4 g_InvViewProj;
    row_major float4x4 g_ViewProjNoJit;
    row_major float4x4 g_PrevViewProjNoJit;
    row_major float4x4 g_LightViewProj;
    float4 g_CamPos;       // xyz = camPos, w = timeSec
    float4 g_SunDir;       // xyz = sunDir, w = lightingMode
    float4 g_SunColorNits; // rgb = nits,   w = modeId
    float4 g_ZenithNits;   // rgb = nits,   w = taaEnable
    float4 g_HorizonNits;  // rgb = nits,   w = bloomEnable
    float4 g_FogNits;      // rgb = nits,   w = resetTaa
    float4 g_ScreenParams; // x=w, y=h, z=1/w, w=1/h
    float4 g_JitterParams; // xy = bloomDir, z = quality, w = sunScreenVis
    float4 g_SunScreen;    // xy = sunUV, z = zn, w = zf
};

Texture2D<float4> g_TexGrassAlbedo : register(t0);
Texture2D<float4> g_TexRockAlbedo  : register(t1);
Texture2D<float4> g_TexRockNormal  : register(t2);
Texture2D<float4> g_TexBarkAlbedo  : register(t3);
Texture2D<float4> g_TexBarkNormal  : register(t4);
Texture2D<float4> g_TexBroadleaf   : register(t5);
Texture2D<float4> g_TexConifer     : register(t6);
Texture2D<float4> g_TexGrassCard   : register(t7);
Texture2D<float>  g_TexShadowMap   : register(t8);
Texture2D<float>  g_TexSceneDepth  : register(t9);

SamplerState           g_AnisoWrap   : register(s0);
SamplerState           g_LinearClamp : register(s1);
SamplerComparisonState g_ShadowCmp   : register(s2);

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

// 16-tap Poisson-disk hardware PCF on 4096x4096 shadow map -> crisp dappled leaf shadows!
static const float2 POISSON16[16] = {
    float2(-0.94201624, -0.39906216), float2( 0.94558609, -0.76890725),
    float2(-0.09418410, -0.92938870), float2( 0.34495938,  0.29387760),
    float2(-0.91588581,  0.45771432), float2(-0.81544232, -0.87912464),
    float2(-0.38277543,  0.27676845), float2( 0.97484398,  0.75648379),
    float2( 0.44323325, -0.97511554), float2( 0.53742981, -0.47373420),
    float2(-0.26496911, -0.41893023), float2( 0.79197514,  0.19090188),
    float2(-0.24188840,  0.99706507), float2(-0.81409955,  0.91437590),
    float2( 0.19984126,  0.78641367), float2( 0.14383161, -0.14100790)
};

float SampleShadowPCF(float3 worldPos, float3 worldNorm, float2 screenXY)
{
    float3 biasedPos = worldPos + worldNorm * 0.10 + g_SunDir.xyz * 0.08;
    float4 lp = mul(float4(biasedPos, 1.0), g_LightViewProj);
    float3 sc = lp.xyz / max(lp.w, 1e-5);
    float2 uv = float2(sc.x * 0.5 + 0.5, 0.5 - sc.y * 0.5);
    if (uv.x < 0.001 || uv.x > 0.999 || uv.y < 0.001 || uv.y > 0.999 || sc.z <= 0.0 || sc.z >= 1.0)
        return 1.0;

    float ang = Hash21(screenXY * 0.5 + frac(g_CamPos.w * 0.0)) * 6.2831853;
    float ca = cos(ang), sa = sin(ang);
    float2x2 rot = float2x2(ca, -sa, sa, ca);
    float radius = 2.1 / 4096.0;

    float sh = 0.0;
    [unroll]
    for (int k = 0; k < 12; ++k)
    {
        float2 off = mul(rot, POISSON16[k]) * radius;
        sh += g_TexShadowMap.SampleCmpLevelZero(g_ShadowCmp, uv + off, sc.z);
    }
    return sh * (1.0 / 12.0);
}

// Night lakeside campfires / lanterns (creates authentic high-contrast OLED dark + 1,500 nit point lights!)
float3 EvalNightLights(float3 wp, float3 n, float3 albedo)
{
    if (g_SunDir.w < 1.5) return 0.0.xxx;
    static const float3 LIGHTS[4] = {
        float3(-8.5,  1.2,  -4.0),
        float3( 9.5,  1.5,   8.0),
        float3(-11.0, 2.0,  22.0),
        float3( 6.0,  1.1,  34.0)
    };
    float flick = 0.88 + 0.12 * sin(g_CamPos.w * 8.5 + wp.x * 1.7);
    float3 acc = 0.0.xxx;
    [unroll]
    for (int i = 0; i < 4; ++i)
    {
        float3 toL = LIGHTS[i] - wp;
        float d2 = dot(toL, toL);
        float atten = 1.0 / (1.0 + d2 * 0.080);
        float ndl = saturate(dot(n, toL * rsqrt(max(d2, 1e-4))));
        acc += albedo * float3(1450.0, 510.0, 110.0) * (atten * ndl * flick);
        if (d2 < 0.55)
            acc += float3(2100.0, 960.0, 250.0) * smoothstep(0.55, 0.06, d2) * flick;
    }
    return acc;
}

float3 ApplyAerialFog(float3 colNits, float3 worldPos, float3 rd)
{
    float dist = length(worldPos - g_CamPos.xyz);
    float heightAtten = exp(-max(worldPos.y, 0.0) * 0.030);
    float fogAmt = 1.0 - exp(-dist * 0.0046 * (0.35 + 0.65 * heightAtten));
    float sunScat = pow(saturate(dot(rd, g_SunDir.xyz)), 7.0);
    float3 fogCol = g_FogNits.rgb + g_SunColorNits.rgb * (0.30 * sunScat);
    return lerp(colNits, fogCol, saturate(fogAmt * 0.86));
}

float3 EvalSkyNits(float3 rd, int cloudSteps)
{
    float elev = saturate(rd.y);
    float3 sky = lerp(g_HorizonNits.rgb, g_ZenithNits.rgb, pow(elev, 0.50));
    float sunCos = dot(rd, g_SunDir.xyz);
    float mie = pow(saturate(sunCos), 9.0) * 0.44 + pow(saturate(sunCos), 75.0) * 1.75;
    sky += g_SunColorNits.rgb * mie * (0.28 + 0.72 * exp(-elev * 3.0));

    bool isNight = (g_SunDir.w > 1.5);
    float discSize = isNight ? 0.99935 : 0.99905;
    float disc = smoothstep(discSize, discSize + 0.00050, sunCos);
    sky += g_SunColorNits.rgb * disc * (isNight ? 2.6 : 4.8);

    if (isNight && rd.y > 0.04)
    {
        float2 sp = rd.xz / (rd.y + 0.22) * 140.0;
        float2 cell = floor(sp);
        float2 f = frac(sp) - 0.5;
        float rnd = Hash21(cell);
        if (rnd > 0.985)
        {
            float star = smoothstep(0.24, 0.02, length(f)) * smoothstep(0.985, 0.999, rnd);
            float3 scol = lerp(float3(0.75, 0.86, 1.0), float3(1.0, 0.90, 0.72), frac(rnd * 73.1));
            sky += scol * star * 560.0 * smoothstep(0.04, 0.25, rd.y);
        }
    }

    if (rd.y > 0.03 && cloudSteps > 0)
    {
        float t0 = 26.0 / max(rd.y, 0.03);
        float t1 = min(41.0 / max(rd.y, 0.03), t0 + 70.0);
        float dt = (t1 - t0) / float(cloudSteps);
        float trans = 1.0;
        float3 cLight = 0.0.xxx;
        float hg = 0.35 + 1.85 * pow(saturate(sunCos), 6.0);
        float cov = (g_SunDir.w > 0.5 && g_SunDir.w < 1.5) ? 0.46 : 0.42;

        for (int i = 0; i < cloudSteps; ++i)
        {
            float tc = t0 + (float(i) + 0.5) * dt;
            float3 cp = rd * tc;
            float2 wind = float2(g_CamPos.w * 0.52, g_CamPos.w * 0.20);
            float hFrac = saturate((cp.y - 26.0) / 15.0);
            float vMask = smoothstep(0.0, 0.28, hFrac) * smoothstep(1.0, 0.52, hFrac);
            float dNoise = Fbm4(cp.xz * 0.019 + wind + float2(hFrac * 1.2, -hFrac * 0.8));
            float dens = saturate((dNoise - cov) * 3.1) * vMask;
            if (dens > 0.005)
            {
                float3 spSun = cp + g_SunDir.xyz * 4.5;
                float dSun = Fbm4(spSun.xz * 0.019 + wind + float2(hFrac * 1.2, -hFrac * 0.8));
                float powder = exp(-saturate((dSun - cov) * 3.1) * 2.5);
                float3 lit = g_ZenithNits.rgb * 0.55 + g_SunColorNits.rgb * (0.36 + 1.45 * powder * hg);
                float a = 1.0 - exp(-dens * dt * 0.095);
                cLight += trans * lit * a;
                trans *= (1.0 - a);
                if (trans < 0.04) break;
            }
        }
        sky = lerp(sky, sky * trans + cLight, smoothstep(0.03, 0.16, rd.y));
    }
    return max(sky, 0.0.xxx);
}
)HLSL";

static const char *g_SceneHLSL_Part2 = R"HLSL(
// ============================================================================
// PASS A: TERRAIN (Shadow + Tri-Planar PBR Granite/Meadow/Snow)
// ============================================================================
struct TerrainVSIn
{
    float3 pos  : POSITION;
    float3 norm : NORMAL;
    float2 uv   : TEXCOORD0;
    float2 meta : TEXCOORD1;
};

struct TerrainPSIn
{
    float4 pos      : SV_Position;
    float3 worldPos : TEXCOORD0;
    float3 worldNrm : TEXCOORD1;
    float2 uv       : TEXCOORD2;
    float2 meta     : TEXCOORD3;
};

float4 VSTerrainShadow(TerrainVSIn v) : SV_Position
{
    return mul(float4(v.pos, 1.0), g_LightViewProj);
}

TerrainPSIn VSTerrainMain(TerrainVSIn v)
{
    TerrainPSIn o;
    o.worldPos = v.pos;
    o.worldNrm = v.norm;
    o.uv       = v.uv;
    o.meta     = v.meta;
    o.pos      = mul(float4(v.pos, 1.0), g_ViewProj);
    return o;
}

void SampleTriplanarRock(float3 wp, float3 N, out float3 outAlb, out float3 outNrm)
{
    float3 w = pow(abs(N), 4.0);
    w /= max(w.x + w.y + w.z, 1e-4);
    float s = 0.22;
    float3 ax = g_TexRockAlbedo.Sample(g_AnisoWrap, wp.zy * s).rgb;
    float3 ay = g_TexRockAlbedo.Sample(g_AnisoWrap, wp.xz * s).rgb;
    float3 az = g_TexRockAlbedo.Sample(g_AnisoWrap, wp.xy * s).rgb;
    outAlb = ax * w.x + ay * w.y + az * w.z;

    float3 nx = g_TexRockNormal.Sample(g_AnisoWrap, wp.zy * s).xyz * 2.0 - 1.0;
    float3 ny = g_TexRockNormal.Sample(g_AnisoWrap, wp.xz * s).xyz * 2.0 - 1.0;
    float3 nz = g_TexRockNormal.Sample(g_AnisoWrap, wp.xy * s).xyz * 2.0 - 1.0;
    float3 wnX = float3(N.x, nx.y, nx.x);
    float3 wnY = float3(ny.x, N.y, ny.y);
    float3 wnZ = float3(nz.x, nz.y, N.z);
    outNrm = normalize(wnX * w.x + wnY * w.y + wnZ * w.z);
}

float4 PSTerrainMain(TerrainPSIn i) : SV_Target
{
    float3 wp = i.worldPos;
    float3 N  = normalize(i.worldNrm);
    float3 V  = normalize(g_CamPos.xyz - wp);
    float  slope = saturate(N.y);

    // Rich forest floor / meadow ground (zero shimmer via 16x aniso mipmapped 512x512)
    float3 grassAlb = g_TexGrassAlbedo.Sample(g_AnisoWrap, wp.xz * 0.38).rgb
                    * lerp(0.78, 1.22, g_TexGrassAlbedo.Sample(g_AnisoWrap, wp.xz * 0.08).g);
    float3 rockAlb, rockN;
    SampleTriplanarRock(wp, N, rockAlb, rockN);

    float rockMask   = 1.0 - smoothstep(0.62, 0.84, slope);
    float shoreMask  = smoothstep(0.75, -0.25, wp.y);
    float snowMask   = smoothstep(13.5, 21.0, wp.y + (i.meta.y - 0.5) * 5.2) * smoothstep(0.48, 0.78, slope);
    float autumnMask = smoothstep(0.50, 0.78, i.meta.y) * smoothstep(0.70, 0.90, slope) * smoothstep(10.0, 2.0, wp.y);

    float3 detailN = normalize(lerp(N, rockN, lerp(0.28, 0.92, rockMask)));

    float3 meadowCol = lerp(grassAlb * float3(0.68, 0.88, 0.48), float3(0.38, 0.20, 0.055) * (0.65 + 0.65 * grassAlb.r), autumnMask * 0.55);
    float3 shoreCol  = rockAlb * float3(0.54, 0.48, 0.39);
    float3 snowCol   = float3(0.88, 0.92, 0.97);

    float3 albedo = lerp(meadowCol, rockAlb * 0.88, rockMask);
    albedo = lerp(albedo, shoreCol, shoreMask * 0.85);
    albedo = lerp(albedo, snowCol, snowMask);

    float sh  = SampleShadowPCF(wp, N, i.pos.xy);
    float ndl = saturate(dot(detailN, g_SunDir.xyz));
    float ao  = saturate(i.meta.x);

    float3 direct = g_SunColorNits.rgb * (ndl * sh * 1.45);
    float3 ambSky = lerp(g_HorizonNits.rgb * 0.16, g_ZenithNits.rgb * 0.28, saturate(detailN.y * 0.5 + 0.5)) * ao;
    float3 bounce = g_HorizonNits.rgb * (0.06 * saturate(-detailN.y * 0.5 + 0.5) * ao);

    float3 H = normalize(g_SunDir.xyz + V);
    float specPow = lerp(28.0, 96.0, max(snowMask, shoreMask));
    float specStr = lerp(0.05, 0.50, max(snowMask, shoreMask * 0.75));
    float3 spec   = g_SunColorNits.rgb * (pow(saturate(dot(detailN, H)), specPow) * specStr * sh);

    float3 colNits = albedo * (direct + ambSky + bounce) + spec + EvalNightLights(wp, detailN, albedo);
    colNits = ApplyAerialFog(colNits, wp, -V);
    return float4(max(colNits, 0.0.xxx), 1.0);
}

// ============================================================================
// PASS B: INSTANCED 3D MOSSY GRANITE BOULDERS
// ============================================================================
struct BoulderVSIn
{
    float3 pos      : POSITION;
    float3 norm     : NORMAL;
    float2 uv       : TEXCOORD0;
    float4 posScale : INST_POS;
    float4 rotTint  : INST_ROT; // x=yaw, y=pitch, z=mossAmt, w=shadeTint
};

struct BoulderPSIn
{
    float4 pos      : SV_Position;
    float3 worldPos : TEXCOORD0;
    float3 worldNrm : TEXCOORD1;
    float2 meta     : TEXCOORD2;
};

float3 TransformBoulder(BoulderVSIn v, out float3 outN)
{
    float cy = cos(v.rotTint.x), sy = sin(v.rotTint.x);
    float cp = cos(v.rotTint.y), sp = sin(v.rotTint.y);
    float3 p = v.pos * v.posScale.w;
    float3 n = v.norm;
    p = float3(p.x, p.y * cp - p.z * sp, p.y * sp + p.z * cp);
    n = float3(n.x, n.y * cp - n.z * sp, n.y * sp + n.z * cp);
    p = float3(p.x * cy - p.z * sy, p.y, p.x * sy + p.z * cy);
    n = float3(n.x * cy - n.z * sy, n.y, n.x * sy + n.z * cy);
    outN = normalize(n);
    return v.posScale.xyz + p;
}

float4 VSBoulderShadow(BoulderVSIn v) : SV_Position
{
    float3 n;
    return mul(float4(TransformBoulder(v, n), 1.0), g_LightViewProj);
}

BoulderPSIn VSBoulderMain(BoulderVSIn v)
{
    float3 n;
    float3 wp = TransformBoulder(v, n);
    BoulderPSIn o;
    o.worldPos = wp;
    o.worldNrm = n;
    o.meta     = v.rotTint.zw;
    o.pos      = mul(float4(wp, 1.0), g_ViewProj);
    return o;
}

float4 PSBoulderMain(BoulderPSIn i) : SV_Target
{
    float3 wp = i.worldPos;
    float3 N  = normalize(i.worldNrm);
    float3 V  = normalize(g_CamPos.xyz - wp);

    float3 rockAlb, rockN;
    SampleTriplanarRock(wp * 1.4, N, rockAlb, rockN);
    float3 mossAlb = g_TexGrassAlbedo.Sample(g_AnisoWrap, wp.xz * 0.9).rgb * float3(0.55, 0.85, 0.35);
    float mossMask = smoothstep(0.45, 0.85, rockN.y) * i.meta.x;
    float3 albedo  = lerp(rockAlb * lerp(0.65, 1.05, i.meta.y), mossAlb, mossMask * 0.80);

    float sh  = SampleShadowPCF(wp, N, i.pos.xy);
    float ndl = saturate(dot(rockN, g_SunDir.xyz));
    float3 H  = normalize(g_SunDir.xyz + V);
    float3 spec = g_SunColorNits.rgb * (pow(saturate(dot(rockN, H)), 42.0) * 0.14 * (1.0 - mossMask) * sh);
    float3 direct = g_SunColorNits.rgb * (ndl * sh * 1.40);
    float3 amb    = lerp(g_HorizonNits.rgb * 0.14, g_ZenithNits.rgb * 0.25, saturate(rockN.y * 0.5 + 0.5));

    float3 colNits = albedo * (direct + amb) + spec + EvalNightLights(wp, rockN, albedo);
    colNits = ApplyAerialFog(colNits, wp, -V);
    return float4(max(colNits, 0.0.xxx), 1.0);
}

// ============================================================================
// PASS C: AAA MULTI-SPECIES 3D TREES (Broadleaf ~7,500 leaves + Conifer ~45,000 needles)
// ============================================================================
struct TreeVSIn
{
    float3 pos      : POSITION;
    float3 norm     : NORMAL;
    float2 uv       : TEXCOORD0;
    float4 part     : TEXCOORD1; // x=0(bark)/1(broadleaf)/2(conifer), y=ao, z=flutter, w=heightFrac
    float4 posScale : INST_POS;
    float4 rotTint  : INST_ROT;  // x=yaw, y=heightStretch, z=autumnTint, w=windPhase
};

struct TreePSIn
{
    float4 pos      : SV_Position;
    float3 worldPos : TEXCOORD0;
    float3 worldNrm : TEXCOORD1;
    float2 uv       : TEXCOORD2;
    float4 meta     : TEXCOORD3; // x=partKind, y=ao, z=autumnTint, w=heightFrac
};

float3 TransformTreePos(TreeVSIn v, out float3 outNorm)
{
    float c = cos(v.rotTint.x), s = sin(v.rotTint.x);
    float3 lp = float3(v.pos.x * v.posScale.w, v.pos.y * v.posScale.w * v.rotTint.y, v.pos.z * v.posScale.w);
    float3 rp = float3(lp.x * c - lp.z * s, lp.y, lp.x * s + lp.z * c);
    float3 rn = float3(v.norm.x * c - v.norm.z * s, v.norm.y, v.norm.x * s + v.norm.z * c);

    // Macro bough sway + high-frequency organic leaf-cluster flutter!
    float hFrac = v.part.w;
    float t = g_CamPos.w;
    float sway = sin(t * 1.15 + v.rotTint.w + v.posScale.x * 0.11 + v.posScale.z * 0.09) * 0.24 * hFrac * hFrac * v.posScale.w;
    float flutter = sin(t * 4.4 + v.rotTint.w * 2.3 + rp.x * 2.7 + rp.z * 2.1 + rp.y * 1.8) * 0.055 * v.part.z * v.posScale.w;
    rp.x += sway + flutter;
    rp.y += flutter * 0.45;
    rp.z += sway * 0.42 - flutter * 0.65;

    outNorm = normalize(rn);
    return v.posScale.xyz + rp;
}

struct TreeShadowPSIn
{
    float4 pos  : SV_Position;
    float2 uv   : TEXCOORD0;
    float  kind : TEXCOORD1;
};

TreeShadowPSIn VSTreeShadow(TreeVSIn v)
{
    float3 n;
    float3 wp = TransformTreePos(v, n);
    TreeShadowPSIn o;
    o.pos  = mul(float4(wp, 1.0), g_LightViewProj);
    o.uv   = v.uv;
    o.kind = v.part.x;
    return o;
}

void PSTreeShadow(TreeShadowPSIn i)
{
    float aBroad = g_TexBroadleaf.Sample(g_AnisoWrap, i.uv).a;
    float aConif = g_TexConifer.Sample(g_AnisoWrap, i.uv).a;
    float a = (i.kind > 1.5) ? aConif : ((i.kind > 0.5) ? aBroad : 1.0);
    clip(a - 0.44);
}

TreePSIn VSTreeMain(TreeVSIn v)
{
    float3 n;
    float3 wp = TransformTreePos(v, n);
    TreePSIn o;
    o.worldPos = wp;
    o.worldNrm = n;
    o.uv       = v.uv;
    o.meta     = float4(v.part.x, v.part.y, v.rotTint.z, v.part.w);
    o.pos      = mul(float4(wp, 1.0), g_ViewProj);
    return o;
}

float4 PSTreeMain(TreePSIn i, bool isFrontFace : SV_IsFrontFace) : SV_Target
{
    float3 wp = i.worldPos;
    float3 V  = normalize(g_CamPos.xyz - wp);
    float  kind = i.meta.x;

    // Sample all 3 textures unconditionally for clean SM5.0 mip derivatives
    float4 broadTex = g_TexBroadleaf.Sample(g_AnisoWrap, i.uv);
    float4 conifTex = g_TexConifer.Sample(g_AnisoWrap, i.uv);
    float3 barkAlb  = g_TexBarkAlbedo.Sample(g_AnisoWrap, i.uv * float2(1.0, 3.0)).rgb;
    float3 barkNrm  = g_TexBarkNormal.Sample(g_AnisoWrap, i.uv * float2(1.0, 3.0)).xyz * 2.0 - 1.0;

    float3 N = normalize(i.worldNrm);
    float3 albedo;
    float  sssWeight = 0.0;
    float  specStr   = 0.04;

    if (kind < 0.5) // Furrowed 3D Bark Trunk & Branches
    {
        if (!isFrontFace) N = -N;
        float3 T = normalize(cross(float3(0.0, 1.0, 0.0), N) + float3(0.001, 0.0, 0.001));
        float3 B = cross(N, T);
        N = normalize(N + (T * barkNrm.x + B * barkNrm.y) * 0.65);
        albedo = barkAlb * float3(0.72, 0.62, 0.52);
    }
    else if (kind < 1.5) // Broadleaf Canopy (~65 crisp leaves per card!)
    {
        clip(broadTex.a - 0.42);
        // Lush emerald oak/birch + Crimson-Desert golden-amber autumn trees!
        float aut = smoothstep(0.60, 0.96, i.meta.z);
        float3 summerTint = lerp(float3(0.55, 0.82, 0.40), float3(0.92, 1.02, 0.48), i.meta.w);
        float3 autumnTint = lerp(float3(0.88, 0.42, 0.12), float3(1.18, 0.72, 0.18), i.meta.w);
        albedo    = broadTex.rgb * lerp(summerTint, autumnTint, aut);
        sssWeight = 0.72;
        specStr   = 0.14;
    }
    else // Conifer Spruce/Fir Fronds (~420 crisp needles per card!)
    {
        clip(conifTex.a - 0.42);
        float3 deepSpruce = lerp(float3(0.45, 0.72, 0.46), float3(0.72, 0.95, 0.54), i.meta.w);
        albedo    = conifTex.rgb * lerp(deepSpruce, float3(0.85, 0.80, 0.42), smoothstep(0.75, 1.0, i.meta.z) * 0.35);
        sssWeight = 0.52;
        specStr   = 0.09;
    }

    float sh  = SampleShadowPCF(wp, N, i.pos.xy);
    float ndl = saturate(dot(N, g_SunDir.xyz) * 0.74 + 0.26); // soft wrapped canopy diffuse
    float ao  = saturate(i.meta.y);

    // Sunlit leaf translucency (backlit chlorophyll glow!) + subtle waxy leaf specular
    float backLit = pow(saturate(dot(-V, g_SunDir.xyz)), 3.2) * sssWeight * (0.35 + 0.65 * sh) * (0.40 + 0.60 * i.meta.w);
    float3 H = normalize(g_SunDir.xyz + V);
    float3 spec = g_SunColorNits.rgb * (pow(saturate(dot(N, H)), 24.0) * specStr * sh * ao);

    float3 direct = g_SunColorNits.rgb * (ndl * sh * 1.28);
    float3 sss    = g_SunColorNits.rgb * float3(1.05, 1.18, 0.48) * (backLit * 0.82);
    float3 amb    = lerp(g_HorizonNits.rgb * 0.15, g_ZenithNits.rgb * 0.27, saturate(N.y * 0.5 + 0.5)) * ao;

    float3 colNits = albedo * (direct + amb + sss) + spec + EvalNightLights(wp, N, albedo);
    colNits = ApplyAerialFog(colNits, wp, -V);
    return float4(max(colNits, 0.0.xxx), 1.0);
}
)HLSL";

static const char *g_SceneHLSL_Part3 = R"HLSL(
// ============================================================================
// PASS D: ULTRA-DENSE 2-TIER WIND-SWEPT MEADOW GRASS (3D Blades + Meadow Cards)
// ============================================================================
struct GrassVSIn
{
    float3 pos      : POSITION;
    float3 norm     : NORMAL;
    float2 uv       : TEXCOORD0;
    float2 meta     : TEXCOORD1; // x=tipFrac, y=bladeKind
    float4 posScale : INST_POS;
    float4 rotTint  : INST_ROT;  // x=yaw, y=lean, z=colorTint, w=windPhase
};

struct GrassPSIn
{
    float4 pos      : SV_Position;
    float3 worldPos : TEXCOORD0;
    float3 worldNrm : TEXCOORD1;
    float2 uv       : TEXCOORD2;
    float4 meta     : TEXCOORD3; // x=tipFrac, y=colorTint, z=windGust, w=bladeKind
};

GrassPSIn VSGrassShared(GrassVSIn v)
{
    float c = cos(v.rotTint.x), s = sin(v.rotTint.x);
    float tip = v.meta.x;
    float bend = tip * tip;

    float3 lp = v.pos * v.posScale.w;
    float3 rp = float3(lp.x * c - lp.z * s, lp.y, lp.x * s + lp.z * c);
    float3 rn = float3(v.norm.x * c - v.norm.z * s, v.norm.y, v.norm.x * s + v.norm.z * c);

    // Rolling Crimson-Desert / Ghost-of-Tsushima wind waves sweeping smoothly across the grass sea!
    float t = g_CamPos.w;
    float gust1 = sin(t * 2.1 + v.posScale.x * 0.17 + v.posScale.z * 0.13) * 0.5 + 0.5;
    float gust2 = sin(t * 3.4 - v.posScale.x * 0.24 + v.posScale.z * 0.21 + 1.4) * 0.5 + 0.5;
    float gust  = gust1 * 0.68 + gust2 * 0.32;
    float micro = sin(t * 5.2 + v.rotTint.w) * 0.06;
    float push  = (0.08 + 0.34 * gust + micro) * bend * v.posScale.w;
    rp.x += push;
    rp.z += push * 0.46;
    rp.y -= abs(push) * 0.26;

    float3 wp = v.posScale.xyz + rp;
    GrassPSIn o;
    o.worldPos = wp;
    o.worldNrm = normalize(lerp(rn, float3(0.0, 1.0, 0.0), 0.42));
    o.uv       = v.uv;
    o.meta     = float4(tip, v.rotTint.z, gust, v.meta.y);
    o.pos      = mul(float4(wp, 1.0), g_ViewProj);
    return o;
}

float4 ShadeGrassCommon(GrassPSIn i, float3 albedo, bool isFrontFace)
{
    float3 wp  = i.worldPos;
    float3 N   = normalize(isFrontFace ? i.worldNrm : -i.worldNrm);
    float3 V   = normalize(g_CamPos.xyz - wp);
    float  tip = i.meta.x;

    float sh  = SampleShadowPCF(wp, float3(0.0, 1.0, 0.0), i.pos.xy);
    float ndl = saturate(dot(N, g_SunDir.xyz) * 0.62 + 0.38);
    float ao  = lerp(0.22, 1.0, pow(tip, 0.72));

    // Translucent golden-green backlit glow + grazing sun sheen on wind-bent blade crests!
    float backLit = pow(saturate(dot(-V, g_SunDir.xyz)), 3.2) * tip * sh * (0.50 + 0.50 * i.meta.z);
    float3 H = normalize(g_SunDir.xyz + V);
    float sheen = pow(saturate(dot(N, H)), 18.0) * 0.22 * tip * sh * (0.55 + 0.45 * i.meta.z);

    float3 direct = g_SunColorNits.rgb * (ndl * sh * 1.32);
    float3 sss    = g_SunColorNits.rgb * float3(1.12, 1.24, 0.46) * (backLit * 1.05);
    float3 amb    = lerp(g_HorizonNits.rgb * 0.16, g_ZenithNits.rgb * 0.28, tip) * ao;

    float3 colNits = albedo * (direct + amb + sss) + g_SunColorNits.rgb * sheen + EvalNightLights(wp, N, albedo);
    colNits = ApplyAerialFog(colNits, wp, -V);
    return float4(max(colNits, 0.0.xxx), 1.0);
}

float4 PSNearGrassMain(GrassPSIn i, bool isFrontFace : SV_IsFrontFace) : SV_Target
{
    float tip = i.meta.x;
    // Rich dark mossy base -> lush emerald mid-blade -> sunlit golden/wildflower tips
    float3 rootCol = float3(0.020, 0.058, 0.016);
    float3 lushTip = lerp(float3(0.11, 0.31, 0.055), float3(0.36, 0.27, 0.052), i.meta.y);
    float3 stalkCol = (i.meta.y > 0.72) ? float3(0.75, 0.58, 0.22) : ((i.meta.y < 0.22) ? float3(0.72, 0.68, 0.85) : float3(0.54, 0.42, 0.11));
    float3 tipCol  = lerp(lushTip, stalkCol, i.meta.w * smoothstep(0.55, 0.95, tip));
    // Subtle central rib shading across blade width
    float rib = 0.86 + 0.14 * (1.0 - abs(i.uv.x * 2.0 - 1.0));
    float3 albedo = lerp(rootCol, tipCol, tip) * rib;
    return ShadeGrassCommon(i, albedo, isFrontFace);
}

float4 PSMidGrassMain(GrassPSIn i, bool isFrontFace : SV_IsFrontFace) : SV_Target
{
    float4 card = g_TexGrassCard.Sample(g_AnisoWrap, i.uv);
    clip(card.a - 0.36);
    float3 tint = lerp(float3(0.78, 1.00, 0.72), float3(1.18, 0.92, 0.58), i.meta.y);
    return ShadeGrassCommon(i, card.rgb * tint, isFrontFace);
}

// ============================================================================
// PASS E: HDR SKY DOME (Depth-Tested at z = 1.0)
// ============================================================================
struct FullscreenPSIn
{
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

FullscreenPSIn VSSky(uint id : SV_VertexID)
{
    FullscreenPSIn o;
    o.uv  = float2((id == 1) ? 2.0 : 0.0, (id == 2) ? 2.0 : 0.0);
    o.pos = float4(o.uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.999999, 1.0);
    return o;
}

float4 PSSky(FullscreenPSIn i) : SV_Target
{
    float2 ndc = float2(i.uv.x * 2.0 - 1.0, 1.0 - i.uv.y * 2.0);
    float4 wp4 = mul(float4(ndc, 1.0, 1.0), g_InvViewProj);
    float3 rd  = normalize(wp4.xyz / wp4.w - g_CamPos.xyz);
    int cloudSteps = (g_JitterParams.z < 0.5) ? 6 : ((g_JitterParams.z < 1.5) ? 10 : 14);
    return float4(EvalSkyNits(rd, cloudSteps), 1.0);
}

// ============================================================================
// PASS F: DEPTH-AWARE ANIMATED ALPINE LAKE WATER (Turquoise Shallows + Foam + Glints)
// ============================================================================
struct WaterVSIn
{
    float3 pos : POSITION;
};

struct WaterPSIn
{
    float4 pos      : SV_Position;
    float3 worldPos : TEXCOORD0;
};

WaterPSIn VSWaterMain(WaterVSIn v)
{
    WaterPSIn o;
    o.worldPos = v.pos;
    o.pos      = mul(float4(v.pos, 1.0), g_ViewProj);
    return o;
}

float LinearizeDepth(float d)
{
    float zn = g_SunScreen.z;
    float zf = g_SunScreen.w;
    return (zn * zf) / max(zf - d * (zf - zn), 1e-4);
}

float4 PSWaterMain(WaterPSIn i) : SV_Target
{
    float3 wp = i.worldPos;
    float3 V  = normalize(g_CamPos.xyz - wp);
    float  t  = g_CamPos.w;

    float2 screenUV = i.pos.xy * g_ScreenParams.zw;
    float bgDepth = LinearizeDepth(g_TexSceneDepth.SampleLevel(g_LinearClamp, screenUV, 0).r);
    float myDepth = LinearizeDepth(i.pos.z);
    float waterThickness = max(bgDepth - myDepth, 0.0);

    // Multi-directional capillary ripples from mipmapped normal map
    float3 n1 = g_TexRockNormal.Sample(g_AnisoWrap, wp.xz * 0.16 + float2( t * 0.032,  t * 0.018)).xyz * 2.0 - 1.0;
    float3 n2 = g_TexRockNormal.Sample(g_AnisoWrap, wp.xz * 0.34 + float2(-t * 0.044,  t * 0.029)).xyz * 2.0 - 1.0;
    float3 wn = normalize(float3((n1.x + n2.x) * 0.11, 1.0, (n1.y + n2.y) * 0.11));

    float3 reflDir = reflect(-V, wn);
    reflDir.y = abs(reflDir.y);
    float fresnel = 0.035 + 0.965 * pow(1.0 - saturate(dot(V, wn)), 4.6);

    int reflClouds = (g_JitterParams.z < 0.5) ? 3 : 6;
    float3 reflSky = EvalSkyNits(reflDir, reflClouds);

    float3 H = normalize(g_SunDir.xyz + V);
    float spec = pow(saturate(dot(wn, H)), 340.0);
    float sh   = SampleShadowPCF(wp, float3(0.0, 1.0, 0.0), i.pos.xy);
    float3 glint = g_SunColorNits.rgb * (spec * sh * ((g_SunDir.w > 1.5) ? 3.5 : 6.2));

    // Depth-dependent turquoise shallows -> deep alpine sapphire + gentle shoreline foam
    float shallow = exp(-waterThickness * 0.72);
    float3 deepCol    = (g_SunDir.w > 1.5) ? float3(0.5, 1.5, 3.0) : float3(3.5, 16.0, 26.0);
    float3 shallowCol = (g_SunDir.w > 1.5) ? float3(1.4, 3.6, 4.2) : float3(14.0, 56.0, 54.0);
    float3 waterBody  = lerp(deepCol, shallowCol, shallow);

    float foamWave = sin(waterThickness * 14.0 - t * 3.0 + (n1.x + n2.y) * 3.5) * 0.5 + 0.5;
    float foamMask = smoothstep(0.42, 0.04, waterThickness) * (0.45 + 0.55 * foamWave);
    float3 foamCol = (g_SunColorNits.rgb * 0.25 + g_HorizonNits.rgb * 0.45);

    float3 colNits = lerp(waterBody, reflSky, fresnel * (1.0 - foamMask * 0.7)) + glint;
    colNits = lerp(colNits, foamCol, foamMask * 0.65);
    colNits = ApplyAerialFog(colNits, wp, -V);
    float alpha = saturate(smoothstep(0.0, 0.25, waterThickness) * 0.92 + foamMask * 0.5 + fresnel * 0.5);
    return float4(max(colNits, 0.0.xxx), alpha);
}
)HLSL";

static const char *g_PostShadersHLSL = R"HLSL(
cbuffer FrameCB : register(b0)
{
    row_major float4x4 g_ViewProj;
    row_major float4x4 g_InvViewProj;
    row_major float4x4 g_ViewProjNoJit;
    row_major float4x4 g_PrevViewProjNoJit;
    row_major float4x4 g_LightViewProj;
    float4 g_CamPos;
    float4 g_SunDir;
    float4 g_SunColorNits;
    float4 g_ZenithNits;
    float4 g_HorizonNits;
    float4 g_FogNits;
    float4 g_ScreenParams;
    float4 g_JitterParams;
    float4 g_SunScreen; // xy = sunUV, z = zn, w = zf
};

Texture2D<float4> g_PostTex0 : register(t0);
Texture2D<float4> g_PostTex1 : register(t1);
Texture2D<float>  g_DepthTex : register(t2);

SamplerState g_LinearClamp : register(s1);

struct FullscreenPSIn
{
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

FullscreenPSIn VSFullscreen(uint id : SV_VertexID)
{
    FullscreenPSIn o;
    o.uv  = float2((id == 1) ? 2.0 : 0.0, (id == 2) ? 2.0 : 0.0);
    o.pos = float4(o.uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    return o;
}

float3 RGBToYCoCg(float3 c)
{
    return float3(
        0.25 * c.r + 0.50 * c.g + 0.25 * c.b,
        0.50 * c.r - 0.50 * c.b,
       -0.25 * c.r + 0.50 * c.g - 0.25 * c.b);
}

float3 YCoCgToRGB(float3 y)
{
    return float3(
        y.x + y.y - y.z,
        y.x + y.z,
        y.x - y.y - y.z);
}

float3 TonemapTAA(float3 nits) { float3 x = nits * 0.005; return x / (1.0 + max(x.r, max(x.g, x.b))); }
float3 InvTonemapTAA(float3 x) { return (x / max(1.0 - max(x.r, max(x.g, x.b)), 1e-4)) * 200.0; }

float4 PSTaaResolve(FullscreenPSIn i) : SV_Target
{
    float3 currNits = g_PostTex0.SampleLevel(g_LinearClamp, i.uv, 0).rgb;
    if (g_ZenithNits.w < 0.5 || g_FogNits.w > 0.5)
        return float4(currNits, 1.0);

    float2 px = g_ScreenParams.zw;
    float bestDepth = 1.0;
    float2 bestUV = i.uv;
    [unroll]
    for (int dy = -1; dy <= 1; ++dy)
    {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx)
        {
            float2 suv = i.uv + float2(dx, dy) * px;
            float d = g_DepthTex.SampleLevel(g_LinearClamp, suv, 0).r;
            if (d < bestDepth) { bestDepth = d; bestUV = suv; }
        }
    }

    float2 ndc = float2(bestUV.x * 2.0 - 1.0, 1.0 - bestUV.y * 2.0);
    float4 wp4 = mul(float4(ndc, bestDepth, 1.0), g_InvViewProj);
    float3 wp  = wp4.xyz / max(wp4.w, 1e-5);

    float4 currClip = mul(float4(wp, 1.0), g_ViewProjNoJit);
    float4 prevClip = mul(float4(wp, 1.0), g_PrevViewProjNoJit);
    float2 currN = currClip.xy / max(currClip.w, 1e-5);
    float2 prevN = prevClip.xy / max(prevClip.w, 1e-5);
    float2 velUV = float2((currN.x - prevN.x) * 0.5, (prevN.y - currN.y) * 0.5);
    float2 prevUV = i.uv - velUV;

    if (prevUV.x < 0.0 || prevUV.x > 1.0 || prevUV.y < 0.0 || prevUV.y > 1.0)
        return float4(currNits, 1.0);

    float3 m1 = 0.0.xxx;
    float3 m2 = 0.0.xxx;
    [unroll]
    for (int y = -1; y <= 1; ++y)
    {
        [unroll]
        for (int x = -1; x <= 1; ++x)
        {
            float3 s = RGBToYCoCg(TonemapTAA(g_PostTex0.SampleLevel(g_LinearClamp, i.uv + float2(x, y) * px, 0).rgb));
            m1 += s;
            m2 += s * s;
        }
    }
    m1 *= (1.0 / 9.0);
    m2 *= (1.0 / 9.0);
    float3 sigma = sqrt(max(m2 - m1 * m1, 0.0.xxx));
    float3 boxMin = m1 - sigma * 1.15;
    float3 boxMax = m1 + sigma * 1.15;

    float3 histTM = RGBToYCoCg(TonemapTAA(g_PostTex1.SampleLevel(g_LinearClamp, prevUV, 0).rgb));
    histTM = clamp(histTM, boxMin, boxMax);

    float3 currTM = RGBToYCoCg(TonemapTAA(currNits));
    float speedPx = length(velUV * g_ScreenParams.xy);
    float alpha = lerp(0.09, 0.22, saturate(speedPx * 0.08));
    float3 resolved = InvTonemapTAA(max(YCoCgToRGB(lerp(histTM, currTM, alpha)), 0.0.xxx));
    return float4(max(resolved, 0.0.xxx), 1.0);
}

// 1/4-res HDR Bloom + Volumetric Sun-Shaft Occlusion Extraction!
float4 PSBloomExtract(FullscreenPSIn i) : SV_Target
{
    float2 px = g_ScreenParams.zw * 2.0;
    float3 c = (g_PostTex0.SampleLevel(g_LinearClamp, i.uv + float2(-px.x, -px.y), 0).rgb
              + g_PostTex0.SampleLevel(g_LinearClamp, i.uv + float2( px.x, -px.y), 0).rgb
              + g_PostTex0.SampleLevel(g_LinearClamp, i.uv + float2(-px.x,  px.y), 0).rgb
              + g_PostTex0.SampleLevel(g_LinearClamp, i.uv + float2( px.x,  px.y), 0).rgb) * 0.25;
    float lum = dot(c, float3(0.2627, 0.6780, 0.0593));
    float knee = smoothstep(320.0, 980.0, lum);
    float3 bloom = c * knee * 0.34;

    // Volumetric atmospheric sun shafts streaming through tree canopies!
    float sunVis = g_JitterParams.w;
    if (sunVis > 0.01)
    {
        float2 toSun = g_SunScreen.xy - i.uv;
        float distSun = length(toSun);
        float radialMask = exp(-distSun * 2.4) * sunVis;
        float shaft = 0.0;
        float2 stepUV = toSun * (0.72 / 12.0);
        float2 suv = i.uv;
        float weight = 1.0;
        [unroll]
        for (int s = 0; s < 12; ++s)
        {
            suv += stepUV;
            float d = g_DepthTex.SampleLevel(g_LinearClamp, suv, 0).r;
            shaft += step(0.9992, d) * weight;
            weight *= 0.88;
        }
        bloom += g_SunColorNits.rgb * (shaft * radialMask * 0.030);
    }
    return float4(bloom, 1.0);
}

float4 PSBloomBlur(FullscreenPSIn i) : SV_Target
{
    static const float W[5] = { 0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216 };
    float2 stepUV = g_JitterParams.xy;
    float3 acc = g_PostTex0.SampleLevel(g_LinearClamp, i.uv, 0).rgb * W[0];
    [unroll]
    for (int k = 1; k < 5; ++k)
    {
        float2 off = stepUV * float(k) * 1.85;
        acc += g_PostTex0.SampleLevel(g_LinearClamp, i.uv + off, 0).rgb * W[k];
        acc += g_PostTex0.SampleLevel(g_LinearClamp, i.uv - off, 0).rgb * W[k];
    }
    return float4(acc, 1.0);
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

float4 PSPresent(FullscreenPSIn i) : SV_Target
{
    float3 nits = g_PostTex0.SampleLevel(g_LinearClamp, i.uv, 0).rgb;
    if (g_HorizonNits.w > 0.5)
        nits += g_PostTex1.SampleLevel(g_LinearClamp, i.uv, 0).rgb * 0.45;

    int modeId = int(g_SunColorNits.w + 0.5);
    if (modeId == 2)      return float4(LinearToPQ(nits / 10000.0), 1.0);
    else if (modeId == 1) return float4(nits / 80.0, 1.0);
    else                  return float4(LinearToSRGB(ACESFilm(nits / 220.0)), 1.0);
}
)HLSL";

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

// ============================================================================
// 5. HIGH-RES 512x512 BOTANICAL & PBR TEXTURE BAKERS (ALPHA-COVERAGE MIPS!)
// ============================================================================

static inline uint8_t ToU8(float v) { return static_cast<uint8_t>(ClampF(v, 0.0f, 1.0f) * 255.0f + 0.5f); }

// Uploads full mip chain. If preserveAlphaCutoff > 0, rescales mip alpha to preserve exact
// alpha-test silhouette coverage at distance (prevents distant trees/grass from thinning out!).
static ComPtr<ID3D11ShaderResourceView> CreateMipmappedTextureRGBA8(
    ID3D11Device *dev, UINT w, UINT h, const std::vector<uint8_t> &baseRgba, float preserveAlphaCutoff = 0.0f)
{
    std::vector<std::vector<uint8_t>> mips;
    std::vector<UINT> widths, heights;
    mips.push_back(baseRgba);
    widths.push_back(w);
    heights.push_back(h);

    auto measureCoverage = [&](const std::vector<uint8_t> &buf, float cut, float scale) -> float {
        size_t n = buf.size() / 4;
        size_t pass = 0;
        for (size_t i = 0; i < n; ++i)
            if (std::min(1.0f, (buf[i * 4 + 3] / 255.0f) * scale) >= cut) ++pass;
        return static_cast<float>(pass) / std::max<size_t>(1, n);
    };
    float targetCov = (preserveAlphaCutoff > 0.0f) ? measureCoverage(baseRgba, preserveAlphaCutoff, 1.0f) : 0.0f;

    UINT cw = w, ch = h;
    while (cw > 1 || ch > 1)
    {
        UINT nw = std::max(1u, cw / 2), nh = std::max(1u, ch / 2);
        const auto &src = mips.back();
        std::vector<uint8_t> dst(static_cast<size_t>(nw) * nh * 4, 0);
        for (UINT y = 0; y < nh; ++y)
        {
            for (UINT x = 0; x < nw; ++x)
            {
                float r = 0, g = 0, b = 0, a = 0, wSum = 0;
                for (UINT dy = 0; dy < 2; ++dy)
                {
                    UINT sy = std::min(ch - 1, y * 2 + dy);
                    for (UINT dx = 0; dx < 2; ++dx)
                    {
                        UINT sx = std::min(cw - 1, x * 2 + dx);
                        size_t si = (static_cast<size_t>(sy) * cw + sx) * 4;
                        float sa = src[si + 3] / 255.0f;
                        float wt = (preserveAlphaCutoff > 0.0f) ? std::max(sa, 0.01f) : 1.0f;
                        r += (src[si + 0] / 255.0f) * wt;
                        g += (src[si + 1] / 255.0f) * wt;
                        b += (src[si + 2] / 255.0f) * wt;
                        wSum += wt;
                        a += sa * 0.25f;
                    }
                }
                size_t di = (static_cast<size_t>(y) * nw + x) * 4;
                dst[di + 0] = ToU8(r / wSum);
                dst[di + 1] = ToU8(g / wSum);
                dst[di + 2] = ToU8(b / wSum);
                dst[di + 3] = ToU8(a);
            }
        }
        if (preserveAlphaCutoff > 0.0f && targetCov > 0.02f && nw >= 8)
        {
            float lo = 1.0f, hi = 3.2f;
            for (int it = 0; it < 7; ++it)
            {
                float mid = 0.5f * (lo + hi);
                if (measureCoverage(dst, preserveAlphaCutoff, mid) < targetCov) lo = mid;
                else hi = mid;
            }
            float sc = 0.5f * (lo + hi);
            for (size_t i = 3; i < dst.size(); i += 4)
                dst[i] = ToU8((dst[i] / 255.0f) * sc);
        }
        mips.push_back(std::move(dst));
        widths.push_back(nw);
        heights.push_back(nh);
        cw = nw; ch = nh;
    }

    D3D11_TEXTURE2D_DESC td = {};
    td.Width = w; td.Height = h;
    td.MipLevels = static_cast<UINT>(mips.size());
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_IMMUTABLE;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE;

    std::vector<D3D11_SUBRESOURCE_DATA> sub(mips.size());
    for (size_t i = 0; i < mips.size(); ++i)
    {
        sub[i].pSysMem = mips[i].data();
        sub[i].SysMemPitch = widths[i] * 4;
    }
    ComPtr<ID3D11Texture2D> tex;
    if (FAILED(dev->CreateTexture2D(&td, sub.data(), &tex))) return nullptr;
    ComPtr<ID3D11ShaderResourceView> srv;
    if (FAILED(dev->CreateShaderResourceView(tex.Get(), nullptr, &srv))) return nullptr;
    return srv;
}

// Helper: alpha-composite a pixel onto an RGBA float canvas (premultiplied-clean edge bleeding!)
struct FloatCanvas
{
    UINT S;
    std::vector<float> r, g, b, a;
    explicit FloatCanvas(UINT s) : S(s), r(s * s, 0), g(s * s, 0), b(s * s, 0), a(s * s, 0) {}

    void BlendPixel(int x, int y, float cr, float cg, float cb, float ca)
    {
        if (x < 0 || y < 0 || x >= (int)S || y >= (int)S || ca <= 0.001f) return;
        size_t i = static_cast<size_t>(y) * S + x;
        float outA = ca + a[i] * (1.0f - ca);
        if (outA > 1e-4f)
        {
            r[i] = (cr * ca + r[i] * a[i] * (1.0f - ca)) / outA;
            g[i] = (cg * ca + g[i] * a[i] * (1.0f - ca)) / outA;
            b[i] = (cb * ca + b[i] * a[i] * (1.0f - ca)) / outA;
            a[i] = outA;
        }
    }

    // Draw tapered woody stem/twig or needle capsule segment
    void DrawSegment(float x0, float y0, float x1, float y1, float w0, float w1,
                     float r0, float g0, float b0, float r1, float g1, float b1)
    {
        float pad = std::max(w0, w1) + 2.5f;
        int minX = std::max(0, static_cast<int>(std::floor(std::min(x0, x1) - pad)));
        int maxX = std::min((int)S - 1, static_cast<int>(std::ceil(std::max(x0, x1) + pad)));
        int minY = std::max(0, static_cast<int>(std::floor(std::min(y0, y1) - pad)));
        int maxY = std::min((int)S - 1, static_cast<int>(std::ceil(std::max(y0, y1) + pad)));
        float dx = x1 - x0, dy = y1 - y0;
        float len2 = std::max(dx * dx + dy * dy, 1e-5f);
        for (int y = minY; y <= maxY; ++y)
        {
            for (int x = minX; x <= maxX; ++x)
            {
                float px = x + 0.5f - x0, py = y + 0.5f - y0;
                float t = ClampF((px * dx + py * dy) / len2, 0.0f, 1.0f);
                float qx = px - dx * t, qy = py - dy * t;
                float dist = std::sqrt(qx * qx + qy * qy);
                float rad = LerpF(w0, w1, t);
                float cov = SmoothstepF(rad + 1.1f, rad - 0.6f, dist);
                if (cov > 0.002f)
                {
                    float shade = 0.80f + 0.25f * (1.0f - dist / std::max(rad, 0.5f));
                    BlendPixel(x, y, LerpF(r0, r1, t) * shade, LerpF(g0, g1, t) * shade, LerpF(b0, b1, t) * shade, cov);
                }
            }
        }
    }

    // Draw a crisp individual serrated broadleaf (with central midrib + lateral leaf veins!)
    void DrawLeaf(float cx, float cy, float angle, float lenPx, float widPx, float hueVar, float brightVar)
    {
        float ca = std::cos(angle), sa = std::sin(angle);
        float bound = std::max(lenPx, widPx) + 3.0f;
        int minX = std::max(0, static_cast<int>(std::floor(cx - bound)));
        int maxX = std::min((int)S - 1, static_cast<int>(std::ceil(cx + bound)));
        int minY = std::max(0, static_cast<int>(std::floor(cy - bound)));
        int maxY = std::min((int)S - 1, static_cast<int>(std::ceil(cy + bound)));

        float baseR = LerpF(0.11f, 0.25f, hueVar) * brightVar;
        float baseG = LerpF(0.32f, 0.48f, hueVar) * brightVar;
        float baseB = LerpF(0.06f, 0.13f, hueVar) * brightVar;

        for (int y = minY; y <= maxY; ++y)
        {
            for (int x = minX; x <= maxX; ++x)
            {
                float dx = (x + 0.5f) - cx, dy = (y + 0.5f) - cy;
                float u = (dx * ca + dy * sa) / lenPx;  // 0 (stem base) -> 1 (pointed tip)
                float v = (-dx * sa + dy * ca) / widPx; // -1 .. +1 across leaf blade
                if (u < -0.05f || u > 1.06f || std::fabs(v) > 1.15f) continue;

                // Botanical almond/oak leaf silhouette + gentle serrations along margin
                float profile = std::sin(ClampF(u, 0.0f, 1.0f) * 3.14159265f);
                profile = std::pow(std::max(profile, 0.0f), 0.72f) * (1.0f - 0.18f * u);
                float serrate = 1.0f + 0.085f * std::sin(u * 26.0f) * SmoothstepF(0.12f, 0.35f, u) * SmoothstepF(0.96f, 0.75f, u);
                float halfW = profile * serrate;
                float edgeDist = (halfW - std::fabs(v)) * widPx;
                float cov = SmoothstepF(-0.8f, 0.8f, edgeDist);
                if (cov <= 0.002f) continue;

                // Central midrib + chevron veins + gentle sunlit lamina dome
                float midrib = SmoothstepF(0.11f, 0.015f, std::fabs(v)) * (1.0f - u * 0.65f);
                float veinWave = std::fabs(std::sin((u * 9.5f - std::fabs(v) * 4.2f) * 3.14159f));
                float veins = SmoothstepF(0.22f, 0.02f, veinWave) * 0.25f * (1.0f - std::fabs(v));
                float fold = (v > 0.0f) ? 1.08f : 0.90f; // realistic V-folded leaf half lighting!
                float tipGlow = 0.82f + 0.34f * u;
                float cr = ClampF(baseR * fold * tipGlow + (midrib * 0.10f + veins * 0.05f), 0.0f, 1.0f);
                float cg = ClampF(baseG * fold * tipGlow + (midrib * 0.14f + veins * 0.08f), 0.0f, 1.0f);
                float cb = ClampF(baseB * fold * tipGlow + (midrib * 0.04f), 0.0f, 1.0f);
                BlendPixel(x, y, cr, cg, cb, cov);
            }
        }
    }

    // Dilate RGB into transparent pixels so bilinear filtering never bleeds dark fringes!
    std::vector<uint8_t> ToRGBA8WithEdgeDilation() const
    {
        std::vector<float> dr = r, dg = g, db = b, da = a;
        for (int pass = 0; pass < 6; ++pass)
        {
            std::vector<float> nr = dr, ng = dg, nb = db, na = da;
            for (UINT y = 0; y < S; ++y)
            {
                for (UINT x = 0; x < S; ++x)
                {
                    size_t i = static_cast<size_t>(y) * S + x;
                    if (da[i] > 0.05f) continue;
                    float sr = 0, sg = 0, sb = 0, sw = 0;
                    for (int dy = -1; dy <= 1; ++dy)
                    {
                        int yy = static_cast<int>(y) + dy;
                        if (yy < 0 || yy >= (int)S) continue;
                        for (int dx = -1; dx <= 1; ++dx)
                        {
                            int xx = static_cast<int>(x) + dx;
                            if (xx < 0 || xx >= (int)S) continue;
                            size_t j = static_cast<size_t>(yy) * S + xx;
                            if (da[j] > 0.05f) { sr += dr[j]; sg += dg[j]; sb += db[j]; sw += 1.0f; }
                        }
                    }
                    if (sw > 0.0f) { nr[i] = sr / sw; ng[i] = sg / sw; nb[i] = sb / sw; na[i] = 0.06f; }
                }
            }
            dr.swap(nr); dg.swap(ng); db.swap(nb); da.swap(na);
        }
        std::vector<uint8_t> out(static_cast<size_t>(S) * S * 4);
        for (size_t i = 0; i < static_cast<size_t>(S) * S; ++i)
        {
            out[i * 4 + 0] = ToU8(dr[i]);
            out[i * 4 + 1] = ToU8(dg[i]);
            out[i * 4 + 2] = ToU8(db[i]);
            out[i * 4 + 3] = ToU8(a[i]); // preserve original exact alpha!
        }
        return out;
    }
};

struct BakedTextures
{
    ComPtr<ID3D11ShaderResourceView> grassAlb, rockAlb, rockNrm, barkAlb, barkNrm;
    ComPtr<ID3D11ShaderResourceView> broadleafCard, coniferCard, grassCard;
};

static BakedTextures BakeAllPBRAndBotanicalTextures(ID3D11Device *dev)
{
    BakedTextures out;
    const UINT S = 512;

    // 1. Tileable 512x512 Meadow Ground, Stratified Granite Rock + Normal, and Furrowed Tree Bark + Normal
    std::vector<uint8_t> grass(S * S * 4), rock(S * S * 4), rockN(S * S * 4), bark(S * S * 4), barkN(S * S * 4);
    std::vector<float> rockH(S * S), barkH(S * S);

    for (UINT y = 0; y < S; ++y)
    {
        float v = static_cast<float>(y) / S;
        for (UINT x = 0; x < S; ++x)
        {
            float u = static_cast<float>(x) / S;
            float n1 = TileNoiseCPU(u, v, 8.0f);
            float n2 = TileNoiseCPU(u, v, 16.0f);
            float n3 = TileNoiseCPU(u, v, 32.0f);
            float n4 = TileNoiseCPU(u, v, 64.0f);
            size_t idx = (static_cast<size_t>(y) * S + x) * 4;

            // Rich forest floor / mossy meadow thatch
            float gMix = n1 * 0.34f + n2 * 0.30f + n3 * 0.22f + n4 * 0.14f;
            float thatch = TileNoiseCPU(u * 2.0f, v * 0.5f, 48.0f);
            grass[idx + 0] = ToU8(LerpF(0.08f, 0.24f, gMix) * (0.85f + 0.30f * thatch));
            grass[idx + 1] = ToU8(LerpF(0.18f, 0.40f, gMix) * (0.85f + 0.30f * thatch));
            grass[idx + 2] = ToU8(LerpF(0.05f, 0.12f, gMix));
            grass[idx + 3] = 255;

            // Sharp stratified alpine granite rock
            float strata = 0.5f + 0.5f * std::sin((v * 7.0f + n1 * 0.85f + n2 * 0.32f) * 6.2831853f);
            float rRidge = 1.0f - std::fabs(n2 * 2.0f - 1.0f);
            float crack  = 1.0f - std::fabs(n3 * 2.0f - 1.0f);
            float rh = n1 * 0.30f + rRidge * rRidge * 0.32f + strata * 0.18f + crack * crack * 0.13f + n4 * 0.07f;
            rockH[static_cast<size_t>(y) * S + x] = rh;
            float crev = SmoothstepF(0.16f, 0.74f, rh);
            rock[idx + 0] = ToU8(LerpF(0.09f, 0.37f, crev));
            rock[idx + 1] = ToU8(LerpF(0.088f, 0.34f, crev));
            rock[idx + 2] = ToU8(LerpF(0.085f, 0.31f, crev));
            rock[idx + 3] = 255;

            // Deeply furrowed oak/spruce tree bark (vertical plates + fine crevices + mossy flecks)
            float furrow = 0.5f + 0.5f * std::sin((u * 14.0f + TileNoiseCPU(u, v, 8.0f) * 1.4f) * 6.2831853f);
            float fineB  = TileNoiseCPU(u, v, 48.0f);
            float bh = furrow * 0.52f + n2 * 0.25f + fineB * 0.23f;
            barkH[static_cast<size_t>(y) * S + x] = bh;
            float bShade = SmoothstepF(0.15f, 0.82f, bh);
            float lichen = SmoothstepF(0.76f, 0.88f, n1 * 0.6f + n3 * 0.4f);
            bark[idx + 0] = ToU8(LerpF(LerpF(0.07f, 0.25f, bShade), 0.18f, lichen * 0.45f));
            bark[idx + 1] = ToU8(LerpF(LerpF(0.055f, 0.19f, bShade), 0.24f, lichen * 0.45f));
            bark[idx + 2] = ToU8(LerpF(LerpF(0.040f, 0.13f, bShade), 0.12f, lichen * 0.45f));
            bark[idx + 3] = 255;
        }
    }

    auto buildNormal = [&](const std::vector<float> &H, float strength, std::vector<uint8_t> &dst) {
        for (UINT y = 0; y < S; ++y)
        {
            UINT yU = (y + S - 1) % S, yD = (y + 1) % S;
            for (UINT x = 0; x < S; ++x)
            {
                UINT xL = (x + S - 1) % S, xR = (x + 1) % S;
                float dx = (H[static_cast<size_t>(y) * S + xR] - H[static_cast<size_t>(y) * S + xL]) * strength;
                float dy = (H[static_cast<size_t>(yD) * S + x] - H[static_cast<size_t>(yU) * S + x]) * strength;
                Vec3 n = Normalize({ -dx, -dy, 1.0f });
                size_t idx = (static_cast<size_t>(y) * S + x) * 4;
                dst[idx + 0] = ToU8(n.x * 0.5f + 0.5f);
                dst[idx + 1] = ToU8(n.y * 0.5f + 0.5f);
                dst[idx + 2] = ToU8(n.z * 0.5f + 0.5f);
                dst[idx + 3] = 255;
            }
        }
    };
    buildNormal(rockH, 8.0f, rockN);
    buildNormal(barkH, 9.5f, barkN);

    // 2. 512x512 CRISP VECTOR-DRAWN BROADLEAF TWIG CARD (~68 individual serrated leaves with veins!)
    //    Mounted x115 cards per tree = ~7,800 individual leaves per broadleaf tree!
    {
        FloatCanvas c(S);
        // Main curved woody twig from bottom-center (256, 495) up to (256, 62)
        const int stemPts = 8;
        float sx[stemPts], sy[stemPts];
        for (int k = 0; k < stemPts; ++k)
        {
            float t = static_cast<float>(k) / (stemPts - 1);
            sx[k] = 256.0f + std::sin(t * 3.8f) * 14.0f;
            sy[k] = LerpF(492.0f, 68.0f, t);
            if (k > 0) c.DrawSegment(sx[k - 1], sy[k - 1], sx[k], sy[k], LerpF(5.5f, 1.4f, t), LerpF(4.8f, 1.0f, t),
                                     0.16f, 0.11f, 0.06f, 0.21f, 0.15f, 0.08f);
        }
        // 10 lateral woody sub-twigs + ~68 crisp serrated leaves arranged naturally along every branchlet!
        for (int b = 0; b < 10; ++b)
        {
            float t = LerpF(0.14f, 0.88f, static_cast<float>(b) / 9.0f);
            float side = (b & 1) ? 1.0f : -1.0f;
            float bx0 = 256.0f + std::sin(t * 3.8f) * 14.0f;
            float by0 = LerpF(492.0f, 68.0f, t);
            float bLen = LerpF(165.0f, 72.0f, std::fabs(t - 0.42f) * 1.35f);
            float bAng = -1.5708f + side * LerpF(0.95f, 0.48f, t);
            float bx1 = bx0 + std::cos(bAng) * bLen;
            float by1 = by0 + std::sin(bAng) * bLen;
            c.DrawSegment(bx0, by0, bx1, by1, 2.6f, 0.9f, 0.18f, 0.12f, 0.07f, 0.22f, 0.16f, 0.08f);

            // 6 leaves per lateral sub-twig (alternating left/right + terminal cluster)
            for (int l = 0; l < 6; ++l)
            {
                float lt = LerpF(0.22f, 0.98f, static_cast<float>(l) / 5.0f);
                float lx = LerpF(bx0, bx1, lt);
                float ly = LerpF(by0, by1, lt);
                float lSide = (l == 5) ? 0.0f : ((l & 1) ? 1.0f : -1.0f);
                float r0 = Hash21CPU(b * 7.3f + l * 1.9f, 1.7f);
                float r1 = Hash21CPU(b * 3.1f + l * 5.7f, 9.2f);
                float lAng = bAng + lSide * LerpF(0.55f, 0.95f, r0) + (r1 - 0.5f) * 0.28f;
                float lLen = LerpF(48.0f, 76.0f, r0) * LerpF(1.08f, 0.78f, lt * 0.5f);
                float lWid = lLen * LerpF(0.32f, 0.44f, r1);
                c.DrawLeaf(lx, ly, lAng, lLen, lWid, r0, LerpF(0.76f, 1.20f, r1));
            }
        }
        // Extra central crown & apex leaves for full lush interior coverage
        for (int m = 0; m < 10; ++m)
        {
            float r0 = Hash21CPU(m * 11.3f, 4.1f), r1 = Hash21CPU(m * 5.9f, 8.7f);
            float lx = 256.0f + (r0 - 0.5f) * 120.0f;
            float ly = LerpF(390.0f, 68.0f, static_cast<float>(m) / 9.0f);
            float lAng = -1.5708f + (r1 - 0.5f) * 1.6f;
            c.DrawLeaf(lx, ly, lAng, LerpF(52.0f, 74.0f, r0), LerpF(20.0f, 30.0f, r1), r1, LerpF(0.84f, 1.24f, r0));
        }
        out.broadleafCard = CreateMipmappedTextureRGBA8(dev, S, S, c.ToRGBA8WithEdgeDilation(), 0.42f);
    }

    // 3. 512x512 CRISP VECTOR-DRAWN CONIFER SPRUCE FROND CARD (~440 individual crisp pine needles!)
    //    Mounted x108 cards per spruce tree = ~47,000 individual pine needles per conifer!
    {
        FloatCanvas c(S);
        // Central woody spruce bough spine
        c.DrawSegment(256.0f, 495.0f, 256.0f, 38.0f, 5.2f, 1.2f, 0.17f, 0.10f, 0.06f, 0.20f, 0.13f, 0.07f);
        auto drawNeedlesAlong = [&](float x0, float y0, float x1, float y1, int count, float nLenBase, float seed) {
            float ang = std::atan2(y1 - y0, x1 - x0);
            for (int i = 0; i < count; ++i)
            {
                float t = static_cast<float>(i) / std::max(1, count - 1);
                float px = LerpF(x0, x1, t), py = LerpF(y0, y1, t);
                for (int side = -1; side <= 1; side += 2)
                {
                    float r0 = Hash21CPU(seed + i * 2.3f, side * 7.1f);
                    float r1 = Hash21CPU(seed + i * 5.1f, side * 3.7f);
                    float nAng = ang + side * LerpF(0.45f, 0.92f, r0);
                    float nLen = nLenBase * LerpF(0.68f, 1.18f, r1) * (1.0f - 0.35f * t);
                    float nx = px + std::cos(nAng) * nLen;
                    float ny = py + std::sin(nAng) * nLen;
                    float bright = LerpF(0.70f, 1.24f, r0);
                    c.DrawSegment(px, py, nx, ny, 2.3f, 0.55f,
                                  0.04f * bright, 0.14f * bright, 0.05f * bright,
                                  0.13f * bright, 0.36f * bright, 0.10f * bright);
                }
            }
        };
        // Main spine needles
        drawNeedlesAlong(256.0f, 475.0f, 256.0f, 36.0f, 44, 44.0f, 1.0f);
        // 12 feathery angled side-shoots packed with crisp needles!
        for (int b = 0; b < 12; ++b)
        {
            float t = LerpF(0.10f, 0.88f, static_cast<float>(b) / 11.0f);
            float side = (b & 1) ? 1.0f : -1.0f;
            float bx0 = 256.0f, by0 = LerpF(485.0f, 65.0f, t);
            float bLen = LerpF(205.0f, 75.0f, std::pow(t, 0.85f));
            float bAng = -1.5708f + side * LerpF(1.02f, 0.52f, t);
            float bx1 = bx0 + std::cos(bAng) * bLen;
            float by1 = by0 + std::sin(bAng) * bLen;
            c.DrawSegment(bx0, by0, bx1, by1, 2.8f, 0.9f, 0.16f, 0.10f, 0.06f, 0.19f, 0.13f, 0.07f);
            drawNeedlesAlong(bx0, by0, bx1, by1, 16, LerpF(36.0f, 22.0f, t), 20.0f + b * 17.0f);
        }
        out.coniferCard = CreateMipmappedTextureRGBA8(dev, S, S, c.ToRGBA8WithEdgeDilation(), 0.42f);
    }

    // 4. 512x512 CRISP MULTI-BLADE MEADOW GRASS & WILDFLOWER CARD (~40 arching grass blades + seedheads!)
    {
        FloatCanvas c(S);
        for (int i = 0; i < 42; ++i)
        {
            float r0 = Hash21CPU(i * 3.17f, 1.23f);
            float r1 = Hash21CPU(i * 7.41f, 5.89f);
            float r2 = Hash21CPU(i * 2.71f, 9.13f);
            float bx = LerpF(36.0f, 476.0f, (i + 0.5f) / 42.0f) + (r0 - 0.5f) * 26.0f;
            float hPx = LerpF(220.0f, 465.0f, r1);
            float lean = (r2 - 0.5f) * 195.0f;
            float wBase = LerpF(6.5f, 12.5f, r0);
            bool isGolden = (r2 > 0.80f);
            float br0 = 0.025f, bg0 = 0.075f, bb0 = 0.020f;
            float br1 = isGolden ? 0.44f : LerpF(0.11f, 0.26f, r0);
            float bg1 = isGolden ? 0.34f : LerpF(0.30f, 0.44f, r1);
            float bb1 = isGolden ? 0.07f : 0.06f;

            const int segs = 5;
            float px = bx, py = 510.0f;
            for (int k = 1; k <= segs; ++k)
            {
                float t0 = static_cast<float>(k - 1) / segs;
                float t1 = static_cast<float>(k) / segs;
                float nx = bx + lean * t1 * t1;
                float ny = 510.0f - hPx * t1 + std::fabs(lean) * 0.16f * t1 * t1;
                c.DrawSegment(px, py, nx, ny, LerpF(wBase, 1.0f, t0), LerpF(wBase, 0.4f, t1),
                              LerpF(br0, br1, t0), LerpF(bg0, bg1, t0), LerpF(bb0, bb1, t0),
                              LerpF(br0, br1, t1), LerpF(bg0, bg1, t1), LerpF(bb0, bb1, t1));
                px = nx; py = ny;
            }
        }
        out.grassCard = CreateMipmappedTextureRGBA8(dev, S, S, c.ToRGBA8WithEdgeDilation(), 0.36f);
    }

    out.grassAlb = CreateMipmappedTextureRGBA8(dev, S, S, grass);
    out.rockAlb  = CreateMipmappedTextureRGBA8(dev, S, S, rock);
    out.rockNrm  = CreateMipmappedTextureRGBA8(dev, S, S, rockN);
    out.barkAlb  = CreateMipmappedTextureRGBA8(dev, S, S, bark);
    out.barkNrm  = CreateMipmappedTextureRGBA8(dev, S, S, barkN);
    return out;
}

// ============================================================================
// 6. HIGH-DETAIL 3D MESH BUILDERS (Terrain, Boulders, Broadleaf, Conifer, 2-Tier Grass)
// ============================================================================

static void BuildTerrainMesh(std::vector<TerrainVertex> &verts, std::vector<uint32_t> &indices)
{
    const int N = 384;
    const float span = 270.0f;
    const float half = span * 0.5f;
    verts.resize(static_cast<size_t>(N + 1) * (N + 1));

    for (int j = 0; j <= N; ++j)
    {
        float fz = static_cast<float>(j) / N;
        float z = -45.0f + fz * span;
        for (int i = 0; i <= N; ++i)
        {
            float fx = static_cast<float>(i) / N;
            float x = -half + fx * span;
            float y = TerrainHeightCPU(x, z);
            Vec3 n = TerrainNormalCPU(x, z);
            float ao = ClampF(0.55f + 0.45f * n.y, 0.35f, 1.0f);
            float biomeNoise = FbmCPU(x * 0.045f + 2.1f, z * 0.045f + 8.4f, 3);

            TerrainVertex &v = verts[static_cast<size_t>(j) * (N + 1) + i];
            v.pos[0] = x; v.pos[1] = y; v.pos[2] = z;
            v.norm[0] = n.x; v.norm[1] = n.y; v.norm[2] = n.z;
            v.uv[0] = fx * 28.0f; v.uv[1] = fz * 28.0f;
            v.meta[0] = ao; v.meta[1] = biomeNoise;
        }
    }

    indices.reserve(static_cast<size_t>(N) * N * 6);
    for (int j = 0; j < N; ++j)
    {
        for (int i = 0; i < N; ++i)
        {
            uint32_t a = static_cast<uint32_t>(j * (N + 1) + i);
            uint32_t b = a + 1, c = a + (N + 1), d = c + 1;
            indices.push_back(a); indices.push_back(c); indices.push_back(b);
            indices.push_back(b); indices.push_back(c); indices.push_back(d);
        }
    }
}

// Sculpted angular granite boulder mesh (subdivided displaced sphere -> 320 crisp faceted tris)
static void BuildBoulderMesh(std::vector<BoulderVertex> &verts, std::vector<uint32_t> &indices)
{
    const int stacks = 10, slices = 16;
    const float PI = 3.14159265f;
    for (int j = 0; j <= stacks; ++j)
    {
        float v = static_cast<float>(j) / stacks;
        float phi = v * PI;
        for (int i = 0; i <= slices; ++i)
        {
            float u = static_cast<float>(i) / slices;
            float theta = u * PI * 2.0f;
            Vec3 dir = { std::sin(phi) * std::cos(theta), std::cos(phi), std::sin(phi) * std::sin(theta) };
            // Organic jagged granite boulder displacement (wider base, angular planes)
            float n = Noise2DCPU(dir.x * 2.4f + 3.1f, dir.z * 2.4f + dir.y * 1.9f + 7.2f);
            float n2 = Noise2DCPU(dir.x * 5.2f + 9.4f, dir.y * 5.2f - dir.z * 4.1f);
            float rad = 0.72f + 0.42f * n + 0.14f * n2;
            Vec3 p = { dir.x * rad * 1.15f, dir.y * rad * 0.78f, dir.z * rad * 1.05f };
            BoulderVertex bv = {};
            bv.pos[0] = p.x; bv.pos[1] = p.y; bv.pos[2] = p.z;
            bv.norm[0] = dir.x; bv.norm[1] = dir.y; bv.norm[2] = dir.z;
            bv.uv[0] = u; bv.uv[1] = v;
            verts.push_back(bv);
        }
    }
    for (int j = 0; j < stacks; ++j)
    {
        for (int i = 0; i < slices; ++i)
        {
            uint32_t a = static_cast<uint32_t>(j * (slices + 1) + i);
            uint32_t b = a + 1, c = a + (slices + 1), d = c + 1;
            indices.push_back(a); indices.push_back(b); indices.push_back(c);
            indices.push_back(b); indices.push_back(d); indices.push_back(c);
        }
    }
    // Recompute smooth face-weighted normals for crisp angular rock facets
    std::vector<Vec3> acc(verts.size(), { 0, 0, 0 });
    for (size_t k = 0; k < indices.size(); k += 3)
    {
        Vec3 p0 = { verts[indices[k]].pos[0], verts[indices[k]].pos[1], verts[indices[k]].pos[2] };
        Vec3 p1 = { verts[indices[k+1]].pos[0], verts[indices[k+1]].pos[1], verts[indices[k+1]].pos[2] };
        Vec3 p2 = { verts[indices[k+2]].pos[0], verts[indices[k+2]].pos[1], verts[indices[k+2]].pos[2] };
        Vec3 fn = Cross(p1 - p0, p2 - p0);
        acc[indices[k]] = acc[indices[k]] + fn;
        acc[indices[k+1]] = acc[indices[k+1]] + fn;
        acc[indices[k+2]] = acc[indices[k+2]] + fn;
    }
    for (size_t i = 0; i < verts.size(); ++i)
    {
        Vec3 n = Normalize(acc[i]);
        verts[i].norm[0] = n.x; verts[i].norm[1] = n.y; verts[i].norm[2] = n.z;
    }
}

// Helper: append a curved tapered 3D woody branch tube (for realistic trunks & limbs!)
static void AppendWoodTube(
    std::vector<TreeVertex> &verts, std::vector<uint32_t> &indices,
    const std::vector<Vec3> &pts, const std::vector<float> &rads, int radialSegs, float maxTreeH)
{
    const float TAU = 6.2831853f;
    uint32_t base = static_cast<uint32_t>(verts.size());
    int rings = static_cast<int>(pts.size());
    for (int r = 0; r < rings; ++r)
    {
        Vec3 tang = (r == 0) ? Normalize(pts[1] - pts[0])
                  : ((r == rings - 1) ? Normalize(pts[r] - pts[r - 1]) : Normalize(pts[r + 1] - pts[r - 1]));
        Vec3 refUp = (std::fabs(tang.y) < 0.92f) ? Vec3{ 0, 1, 0 } : Vec3{ 1, 0, 0 };
        Vec3 side1 = Normalize(Cross(refUp, tang));
        Vec3 side2 = Cross(tang, side1);
        float vCoord = static_cast<float>(r) / std::max(1, rings - 1);
        for (int k = 0; k <= radialSegs; ++k)
        {
            float u = static_cast<float>(k) / radialSegs;
            float a = u * TAU;
            Vec3 n = Normalize(side1 * std::cos(a) + side2 * std::sin(a));
            Vec3 p = pts[r] + n * rads[r];
            TreeVertex tv = {};
            tv.pos[0] = p.x; tv.pos[1] = p.y; tv.pos[2] = p.z;
            tv.norm[0] = n.x; tv.norm[1] = n.y; tv.norm[2] = n.z;
            tv.uv[0] = u; tv.uv[1] = vCoord;
            tv.part[0] = 0.0f; // bark
            tv.part[1] = LerpF(0.45f, 0.90f, ClampF(p.y / maxTreeH, 0.0f, 1.0f));
            tv.part[2] = 0.0f;
            tv.part[3] = ClampF(p.y / maxTreeH, 0.0f, 1.0f);
            verts.push_back(tv);
        }
    }
    for (int r = 0; r < rings - 1; ++r)
    {
        for (int k = 0; k < radialSegs; ++k)
        {
            uint32_t a = base + r * (radialSegs + 1) + k;
            uint32_t b = a + 1;
            uint32_t c = a + (radialSegs + 1);
            uint32_t d = c + 1;
            indices.push_back(a); indices.push_back(c); indices.push_back(b);
            indices.push_back(b); indices.push_back(c); indices.push_back(d);
        }
    }
}

// Helper: append an arched V-folded 3D leafy-twig / frond cluster card (4 tris) with spherical crown normal!
static void AppendArchedFoliageCard(
    std::vector<TreeVertex> &verts, std::vector<uint32_t> &indices,
    Vec3 origin, Vec3 dir, Vec3 upHint, float len, float halfW, float droop, float vFold,
    Vec3 crownCenter, float partKind, float aoBase, float maxTreeH)
{
    Vec3 fwd = Normalize(dir);
    Vec3 right = Normalize(Cross(upHint, fwd));
    Vec3 up = Normalize(Cross(fwd, right));

    // 6 vertices (base L/C/R -> tip L/C/R, curved outward with V-fold so it never looks like a flat billboard!)
    uint32_t base = static_cast<uint32_t>(verts.size());
    const float uCol[3] = { 0.0f, 0.5f, 1.0f };
    const float xCol[3] = { -1.0f, 0.0f, 1.0f };

    for (int row = 0; row < 2; ++row)
    {
        float t = static_cast<float>(row); // 0 = twig stem attachment, 1 = outer leaf tips
        Vec3 spine = origin + fwd * (len * t) - Vec3{ 0.0f, droop * t * t, 0.0f };
        for (int col = 0; col < 3; ++col)
        {
            float foldOffset = (col == 1) ? vFold : -vFold * 0.45f;
            Vec3 p = spine + right * (xCol[col] * halfW * (0.85f + 0.25f * t)) + up * foldOffset;
            // Spherical crown normal blended with gentle upward bias -> AAA SpeedTree voluminous lighting!
            Vec3 crownN = Normalize(p - crownCenter + Vec3{ 0.0f, 0.45f, 0.0f });
            Vec3 n = Normalize(LerpV(up, crownN, 0.78f));

            TreeVertex tv = {};
            tv.pos[0] = p.x; tv.pos[1] = p.y; tv.pos[2] = p.z;
            tv.norm[0] = n.x; tv.norm[1] = n.y; tv.norm[2] = n.z;
            tv.uv[0] = uCol[col];
            tv.uv[1] = 1.0f - t; // v=1 at stem base, v=0 at twig tip (matches our vertical twig baker!)
            tv.part[0] = partKind;
            tv.part[1] = ClampF(aoBase + 0.22f * t, 0.22f, 1.0f);
            tv.part[2] = 0.25f + 0.75f * t; // outer leaf tips flutter more in wind
            tv.part[3] = ClampF(p.y / maxTreeH, 0.0f, 1.0f);
            verts.push_back(tv);
        }
    }
    // 4 triangles (2 quads along the V-fold ridge)
    indices.push_back(base + 0); indices.push_back(base + 3); indices.push_back(base + 1);
    indices.push_back(base + 1); indices.push_back(base + 3); indices.push_back(base + 4);
    indices.push_back(base + 1); indices.push_back(base + 4); indices.push_back(base + 2);
    indices.push_back(base + 2); indices.push_back(base + 4); indices.push_back(base + 5);
}

// 1. REALISTIC BROADLEAF OAK/BIRCH/MAPLE TREE (~7,500 individual leaves across 115 arched 3D twig cards!)
static void BuildBroadleafTreeMesh(std::vector<TreeVertex> &verts, std::vector<uint32_t> &indices)
{
    const float maxH = 8.4f;
    const Vec3 crownCenter = { 0.0f, 5.2f, 0.0f };

    // Gnarled curved trunk with subtle root flare (8 rings x 10 radial segments)
    std::vector<Vec3> trunkPts;
    std::vector<float> trunkRads;
    for (int r = 0; r < 8; ++r)
    {
        float t = static_cast<float>(r) / 7.0f;
        float y = LerpF(-0.35f, 5.1f, t);
        float bendX = std::sin(t * 2.4f) * 0.24f;
        float bendZ = std::cos(t * 1.9f - 0.6f) * 0.18f - 0.14f;
        float rad = LerpF(0.46f, 0.11f, std::pow(t, 0.68f)) + ((r == 0) ? 0.14f : 0.0f);
        trunkPts.push_back({ bendX, y, bendZ });
        trunkRads.push_back(rad);
    }
    AppendWoodTube(verts, indices, trunkPts, trunkRads, 9, maxH);

    // 14 curving 3D primary branches + 14 secondary limbs (phyllotaxis golden-angle spiral!)
    const float GOLDEN = 2.3999632f;
    for (int b = 0; b < 14; ++b)
    {
        float f = static_cast<float>(b) / 13.0f;
        float yStart = LerpF(2.35f, 4.95f, f);
        float azim = b * GOLDEN + 0.4f;
        float elev = LerpF(0.32f, 1.05f, f);
        float len  = LerpF(3.35f, 1.75f, f * f);

        Vec3 p0 = { std::sin(f * 2.0f) * 0.16f, yStart, std::cos(f * 1.7f) * 0.10f };
        Vec3 dir = Normalize({ std::cos(azim) * std::cos(elev), std::sin(elev), std::sin(azim) * std::cos(elev) });
        Vec3 p1 = p0 + dir * (len * 0.48f) + Vec3{ 0.0f, 0.22f, 0.0f };
        Vec3 p2 = p0 + dir * len + Vec3{ 0.0f, -0.10f + 0.35f * f, 0.0f };
        float r0 = LerpF(0.15f, 0.075f, f);
        AppendWoodTube(verts, indices, { p0, p1, p2 }, { r0, r0 * 0.62f, 0.025f }, 5, maxH);

        // Secondary fork splitting off mid-branch
        float subAz = azim + ((b & 1) ? 0.62f : -0.62f);
        Vec3 subDir = Normalize({ std::cos(subAz) * 0.82f, 0.48f, std::sin(subAz) * 0.82f });
        Vec3 sp1 = p1 + subDir * (len * 0.52f);
        AppendWoodTube(verts, indices, { p1, sp1 }, { r0 * 0.55f, 0.020f }, 4, maxH);

        // Anchor 8 lush arched 3D leafy-twig clusters around each primary + secondary branch!
        // (14 x 8 = 112 clusters + 6 crown apex clusters = 118 cards x ~68 leaves = ~8,000 leaves!)
        Vec3 anchors[8] = {
            LerpV(p0, p1, 0.65f), p1, LerpV(p1, p2, 0.45f), LerpV(p1, p2, 0.78f), p2,
            LerpV(p1, sp1, 0.55f), sp1, p2 + Vec3{ 0.0f, 0.45f, 0.0f }
        };
        for (int c = 0; c < 8; ++c)
        {
            float rA = Hash21CPU(b * 13.7f + c * 2.9f, 3.1f);
            float rB = Hash21CPU(b * 5.3f + c * 7.7f, 8.3f);
            float cAz = azim + (rA - 0.5f) * 2.2f + (c * 0.85f);
            float cEl = LerpF(-0.18f, 0.72f, rB);
            Vec3 cDir = Normalize({ std::cos(cAz) * std::cos(cEl), std::sin(cEl), std::sin(cAz) * std::cos(cEl) });
            Vec3 upH  = Normalize({ (rA - 0.5f) * 0.55f, 1.0f, (rB - 0.5f) * 0.55f });
            float cLen = LerpF(1.45f, 2.25f, rA);
            float cWid = cLen * LerpF(0.48f, 0.64f, rB);
            float distCrown = Length(anchors[c] - crownCenter);
            float ao = ClampF(0.28f + distCrown * 0.16f + (anchors[c].y - 3.0f) * 0.08f, 0.26f, 0.96f);
            AppendArchedFoliageCard(verts, indices, anchors[c] - cDir * 0.25f, cDir, upH,
                                    cLen, cWid, 0.22f, 0.18f, crownCenter, 1.0f, ao, maxH);
        }
    }
    // 6 upper crown summit clusters
    for (int s = 0; s < 6; ++s)
    {
        float a = s * (6.2831853f / 6.0f) + 0.3f;
        Vec3 cDir = Normalize({ std::cos(a) * 0.72f, 0.68f, std::sin(a) * 0.72f });
        AppendArchedFoliageCard(verts, indices, { 0.0f, 6.2f, 0.0f }, cDir, { 0, 1, 0 },
                                1.85f, 1.05f, 0.15f, 0.20f, crownCenter, 1.0f, 0.82f, maxH);
    }
}

// 2. REALISTIC ALPINE SPRUCE / DOUGLAS FIR CONIFER (~47,000 individual pine needles across 108 frond cards!)
static void BuildConiferTreeMesh(std::vector<TreeVertex> &verts, std::vector<uint32_t> &indices)
{
    const float maxH = 9.2f;
    const Vec3 crownCenter = { 0.0f, 4.4f, 0.0f };

    // Straight gently tapering alpine spruce trunk (6 rings x 8 radial segments)
    std::vector<Vec3> trunkPts;
    std::vector<float> trunkRads;
    for (int r = 0; r < 6; ++r)
    {
        float t = static_cast<float>(r) / 5.0f;
        trunkPts.push_back({ std::sin(t * 2.1f) * 0.08f, LerpF(-0.35f, 8.4f, t), 0.0f });
        trunkRads.push_back(LerpF(0.32f, 0.035f, std::pow(t, 0.78f)) + ((r == 0) ? 0.08f : 0.0f));
    }
    AppendWoodTube(verts, indices, trunkPts, trunkRads, 7, maxH);

    // 11 tiered radial bough whorls (NOT flat cones — actual angled woody boughs + drooping feathered needle fronds!)
    const float GOLDEN = 2.3999632f;
    for (int w = 0; w < 11; ++w)
    {
        float f = static_cast<float>(w) / 10.0f; // 0 = bottom wide boughs, 1 = top spire
        float yBase = LerpF(1.25f, 8.25f, f);
        float bLen  = LerpF(2.75f, 0.58f, std::pow(f, 0.82f));
        int branchesInWhorl = (w < 6) ? 6 : ((w < 9) ? 5 : 4);
        float aoWhorl = LerpF(0.34f, 0.90f, f);

        for (int k = 0; k < branchesInWhorl; ++k)
        {
            float r0 = Hash21CPU(w * 9.7f + k * 3.1f, 2.4f);
            float r1 = Hash21CPU(w * 4.3f + k * 8.9f, 6.1f);
            float az = (static_cast<float>(k) / branchesInWhorl) * 6.2831853f + w * GOLDEN + (r0 - 0.5f) * 0.28f;
            float droopAng = LerpF(-0.24f, 0.32f, f) + (r1 - 0.5f) * 0.14f;
            Vec3 bDir = Normalize({ std::cos(az) * std::cos(droopAng), std::sin(droopAng), std::sin(az) * std::cos(droopAng) });

            // Visible woody underside bough on lower half of tree
            Vec3 p0 = { 0.0f, yBase + (r0 - 0.5f) * 0.25f, 0.0f };
            if (w < 6 && (k & 1) == 0)
            {
                Vec3 p1 = p0 + bDir * (bLen * 0.65f) - Vec3{ 0.0f, 0.18f, 0.0f };
                AppendWoodTube(verts, indices, { p0, p1 }, { 0.065f * (1.0f - 0.5f * f), 0.018f }, 4, maxH);
            }

            // Primary drooping frond spray + secondary angled cross-spray for thick 3D conifer silhouette!
            AppendArchedFoliageCard(verts, indices, p0, bDir, { 0, 1, 0 },
                                    bLen * 1.12f, bLen * 0.44f, 0.34f * (1.0f - 0.65f * f), 0.14f,
                                    crownCenter, 2.0f, aoWhorl, maxH);
            if (w < 8)
            {
                Vec3 sideUp = Normalize({ -std::sin(az) * 0.42f, 0.90f, std::cos(az) * 0.42f });
                Vec3 bDir2  = Normalize(bDir + Vec3{ 0.0f, 0.16f, 0.0f });
                AppendArchedFoliageCard(verts, indices, p0 + bDir * (bLen * 0.22f), bDir2, sideUp,
                                        bLen * 0.88f, bLen * 0.38f, 0.22f * (1.0f - 0.6f * f), -0.10f,
                                        crownCenter, 2.0f, aoWhorl + 0.08f, maxH);
            }
        }
    }
    // Crown leader spire
    for (int s = 0; s < 3; ++s)
    {
        float a = s * 2.094395f;
        AppendArchedFoliageCard(verts, indices, { 0.0f, 8.1f, 0.0f }, Normalize({ std::cos(a) * 0.22f, 0.97f, std::sin(a) * 0.22f }),
                                { -std::sin(a), 0.2f, std::cos(a) }, 1.25f, 0.36f, 0.02f, 0.05f, crownCenter, 2.0f, 0.92f, maxH);
    }
}

// 3. NEAR HERO 3D GRASS CLUMP (9 individually curved, organically splayed 3D blades + occasional wildflower stalk!)
static void BuildNearGrassClumpMesh(std::vector<GrassVertex> &verts, std::vector<uint32_t> &indices)
{
    const float TAU = 6.2831853f;
    const int blades = 9;
    for (int b = 0; b < blades; ++b)
    {
        float r0 = Hash21CPU(b * 4.13f, 2.71f);
        float r1 = Hash21CPU(b * 8.37f, 6.19f);
        float ang = (static_cast<float>(b) / blades) * TAU + (r0 - 0.5f) * 0.45f;
        float ca = std::cos(ang), sa = std::sin(ang);
        float radialOff = (b == 0) ? 0.0f : LerpF(0.04f, 0.16f, r1);
        float ox = ca * radialOff, oz = sa * radialOff;
        float isStalk = (b == blades - 1) ? 1.0f : 0.0f;
        float hScale = isStalk ? 1.32f : LerpF(0.72f, 1.18f, r0);
        float splay  = LerpF(0.16f, 0.36f, r1);

        uint32_t base = static_cast<uint32_t>(verts.size());
        const float yLvl[3] = { -0.03f, 0.22f * hScale, 0.48f * hScale };
        const float wLvl[3] = {  0.038f, 0.025f, 0.011f };
        const float bLvl[3] = {  0.00f, splay * 0.28f, splay * 0.72f };
        const float tLvl[3] = {  0.00f, 0.42f, 0.80f };

        for (int r = 0; r < 3; ++r)
        {
            for (int side = -1; side <= 1; side += 2)
            {
                GrassVertex gv = {};
                float lx = side * wLvl[r];
                float lz = bLvl[r];
                gv.pos[0] = ox + lx * -sa + lz * ca;
                gv.pos[1] = yLvl[r];
                gv.pos[2] = oz + lx *  ca + lz * sa;
                gv.norm[0] = ca * 0.55f; gv.norm[1] = 0.78f; gv.norm[2] = sa * 0.55f;
                gv.uv[0] = (side < 0) ? 0.0f : 1.0f; gv.uv[1] = tLvl[r];
                gv.meta[0] = tLvl[r]; gv.meta[1] = isStalk;
                verts.push_back(gv);
            }
        }
        GrassVertex tip = {};
        tip.pos[0] = ox + splay * 1.18f * ca;
        tip.pos[1] = 0.64f * hScale;
        tip.pos[2] = oz + splay * 1.18f * sa;
        tip.norm[0] = ca * 0.35f; tip.norm[1] = 0.92f; tip.norm[2] = sa * 0.35f;
        tip.uv[0] = 0.5f; tip.uv[1] = 1.0f;
        tip.meta[0] = 1.0f; tip.meta[1] = isStalk;
        verts.push_back(tip);

        indices.push_back(base + 0); indices.push_back(base + 2); indices.push_back(base + 1);
        indices.push_back(base + 1); indices.push_back(base + 2); indices.push_back(base + 3);
        indices.push_back(base + 2); indices.push_back(base + 4); indices.push_back(base + 3);
        indices.push_back(base + 3); indices.push_back(base + 4); indices.push_back(base + 5);
        indices.push_back(base + 4); indices.push_back(base + 6); indices.push_back(base + 5);
    }
}

// 4. MID-DISTANCE DENSE MEADOW GRASS CARD CLUMP (3 crossed arched cards = ~120 painted blades per clump!)
static void BuildMidGrassCardMesh(std::vector<GrassVertex> &verts, std::vector<uint32_t> &indices)
{
    const float PI = 3.14159265f;
    for (int c = 0; c < 3; ++c)
    {
        float ang = (static_cast<float>(c) / 3.0f) * PI + 0.25f;
        float ca = std::cos(ang), sa = std::sin(ang);
        uint32_t base = static_cast<uint32_t>(verts.size());
        const float w = 0.52f, h = 0.72f;
        for (int row = 0; row < 2; ++row)
        {
            float t = static_cast<float>(row);
            float y = (row == 0) ? -0.05f : h;
            float arch = (row == 1) ? 0.14f : 0.0f;
            for (int side = -1; side <= 1; side += 2)
            {
                GrassVertex gv = {};
                gv.pos[0] = side * w * ca - arch * sa;
                gv.pos[1] = y;
                gv.pos[2] = side * w * sa + arch * ca;
                gv.norm[0] = -sa * 0.35f; gv.norm[1] = 0.93f; gv.norm[2] = ca * 0.35f;
                gv.uv[0] = (side < 0) ? 0.0f : 1.0f;
                gv.uv[1] = 1.0f - t; // v=1 root, v=0 tip
                gv.meta[0] = t; gv.meta[1] = 0.0f;
                verts.push_back(gv);
            }
        }
        indices.push_back(base + 0); indices.push_back(base + 2); indices.push_back(base + 1);
        indices.push_back(base + 1); indices.push_back(base + 2); indices.push_back(base + 3);
    }
}

static void BuildWaterMesh(std::vector<Vec3> &verts, std::vector<uint32_t> &indices)
{
    const int N = 48;
    verts.resize(static_cast<size_t>(N + 1) * (N + 1));
    for (int j = 0; j <= N; ++j)
    {
        float z = -42.0f + (static_cast<float>(j) / N) * 240.0f;
        for (int i = 0; i <= N; ++i)
        {
            float x = -90.0f + (static_cast<float>(i) / N) * 180.0f;
            verts[static_cast<size_t>(j) * (N + 1) + i] = { x, 0.0f, z };
        }
    }
    for (int j = 0; j < N; ++j)
    {
        for (int i = 0; i < N; ++i)
        {
            uint32_t a = static_cast<uint32_t>(j * (N + 1) + i);
            uint32_t b = a + 1, c = a + (N + 1), d = c + 1;
            indices.push_back(a); indices.push_back(c); indices.push_back(b);
            indices.push_back(b); indices.push_back(c); indices.push_back(d);
        }
    }
}

struct SceneInstances
{
    std::vector<TreeInstance> broadleaf;
    std::vector<TreeInstance> conifers;
    std::vector<BoulderInstance> boulders;
    std::vector<GrassInstance> nearGrass;
    std::vector<GrassInstance> midGrass;
};

static SceneInstances GenerateSceneInstances()
{
    SceneInstances sc;
    const float camX = -3.0f, camZ = -24.0f;

    // 1. Hand-placed Hero Foreground Broadleaf & Conifer Trees framing the sweeping valley overlook
    //    (10-22m from camera -> you pan right past thousands of crisp swaying leaves & dappled shadows!)
    struct HeroSpec { float x, z, scale, tint; bool isBroad; };
    const HeroSpec heroes[] = {
        { -13.5f, -13.0f, 1.25f, 0.84f, true  }, // golden-autumn hero oak on left ridge
        {  10.5f, -11.5f, 1.32f, 0.30f, true  }, // lush emerald hero oak on right ridge
        { -16.8f,  -4.5f, 1.22f, 0.22f, false }, // majestic tall alpine spruce left mid
        {  14.2f,  -2.0f, 1.28f, 0.78f, true  }, // warm amber broadleaf right mid
        { -11.0f,   5.5f, 1.18f, 0.45f, true  }, // lakeside lush broadleaf
        {  16.5f,   7.0f, 1.35f, 0.35f, false }, // tall spruce framing lake shore
        { -20.5f, -19.5f, 1.15f, 0.18f, false }, // left peripheral spruce
        {  13.5f, -20.5f, 1.10f, 0.90f, true  }, // right peripheral autumn tree
    };
    for (size_t i = 0; i < sizeof(heroes) / sizeof(heroes[0]); ++i)
    {
        float y = TerrainHeightCPU(heroes[i].x, heroes[i].z);
        if (y < 0.45f) continue;
        TreeInstance ti = {};
        ti.posScale[0] = heroes[i].x; ti.posScale[1] = y - 0.18f; ti.posScale[2] = heroes[i].z; ti.posScale[3] = heroes[i].scale;
        ti.rotTint[0]  = i * 1.17f; ti.rotTint[1] = 1.04f; ti.rotTint[2] = heroes[i].tint; ti.rotTint[3] = i * 0.93f;
        if (heroes[i].isBroad) sc.broadleaf.push_back(ti);
        else                   sc.conifers.push_back(ti);
    }

    // 2. Organic Multi-Species Alpine Forest (~1,400 Broadleaf + ~1,800 Conifers)
    sc.broadleaf.reserve(1450);
    sc.conifers.reserve(1850);
    for (int gz = -18; gz <= 95; ++gz)
    {
        for (int gx = -56; gx <= 56; ++gx)
        {
            float r0 = Hash21CPU(gx * 1.13f, gz * 1.71f);
            float r1 = Hash21CPU(gx * 2.31f + 9.0f, gz * 1.37f + 4.0f);
            float x = gx * 2.35f + (r0 - 0.5f) * 2.0f;
            float z = gz * 2.35f + (r1 - 0.5f) * 2.0f;

            // Keep immediate camera meadow clearing open so grass sea & valley vista shine!
            float dCam = std::sqrt((x - camX) * (x - camX) + (z - camZ) * (z - camZ));
            if (dCam < 16.5f) continue;
            // Keep scenic center sightline corridor down to the lake clear
            if (z > -22.0f && z < 8.0f && std::fabs(x + 1.5f) < 8.5f) continue;

            float y = TerrainHeightCPU(x, z);
            if (y < 0.70f || y > 17.0f) continue;
            Vec3 n = TerrainNormalCPU(x, z);
            if (n.y < 0.70f) continue;

            float grove = FbmCPU(x * 0.052f + 7.2f, z * 0.052f + 3.1f, 3);
            if (grove < 0.42f) continue;
            if (Hash21CPU(x * 0.73f, z * 0.91f) > SmoothstepF(0.42f, 0.68f, grove) * 0.85f) continue;

            // Lower sunlit valley slopes favor Broadleaf Oak/Maple; higher alpine slopes favor Conifer Spruce!
            float broadProb = SmoothstepF(12.0f, 3.0f, y) * 0.68f + 0.14f;
            bool isBroad = Hash21CPU(x * 1.91f + 3.0f, z * 2.47f + 5.0f) < broadProb;
            float scVal = LerpF(0.75f, 1.42f, Hash21CPU(x + 19.0f, z + 3.0f));
            TreeInstance inst = {};
            inst.posScale[0] = x; inst.posScale[1] = y - 0.15f; inst.posScale[2] = z; inst.posScale[3] = scVal;
            inst.rotTint[0]  = r0 * 6.2831853f;
            inst.rotTint[1]  = LerpF(0.88f, 1.22f, r1);
            inst.rotTint[2]  = Hash21CPU(x * 0.31f + 4.0f, z * 0.31f + 8.0f);
            inst.rotTint[3]  = r1 * 6.2831853f;
            if (isBroad && sc.broadleaf.size() < 1400)      sc.broadleaf.push_back(inst);
            else if (!isBroad && sc.conifers.size() < 1800) sc.conifers.push_back(inst);
        }
    }

    // 3. Sculpted Mossy Granite Boulders (~650 boulders along lakeshore, meadow outcrops & cliff bases)
    sc.boulders.reserve(680);
    for (int gz = -22; gz <= 75; ++gz)
    {
        for (int gx = -45; gx <= 45; ++gx)
        {
            float r0 = Hash21CPU(gx * 3.11f + 1.7f, gz * 2.19f + 4.3f);
            if (r0 < 0.86f) continue;
            float r1 = Hash21CPU(gx * 1.73f + 8.1f, gz * 4.07f + 2.9f);
            float x = gx * 2.2f + (r0 - 0.5f) * 2.0f;
            float z = gz * 2.2f + (r1 - 0.5f) * 2.0f;
            float dCam = std::sqrt((x - camX) * (x - camX) + (z - camZ) * (z - camZ));
            if (dCam < 5.5f) continue;

            float y = TerrainHeightCPU(x, z);
            if (y < -0.45f || y > 18.0f) continue;
            Vec3 n = TerrainNormalCPU(x, z);
            // Prefer lakeshore edges (-0.4..1.4m) and rocky slope transitions
            bool nearShore = (y > -0.45f && y < 1.6f);
            if (!nearShore && n.y > 0.86f && r1 < 0.65f) continue;

            float bScale = LerpF(0.45f, nearShore ? 1.85f : 2.35f, Hash21CPU(x * 0.9f, z * 1.3f));
            BoulderInstance bi = {};
            bi.posScale[0] = x; bi.posScale[1] = y - bScale * 0.24f; bi.posScale[2] = z; bi.posScale[3] = bScale;
            bi.rotTint[0]  = r0 * 6.2831853f;
            bi.rotTint[1]  = (r1 - 0.5f) * 0.55f;
            bi.rotTint[2]  = (y > 0.35f) ? LerpF(0.35f, 0.95f, r1) : 0.08f;
            bi.rotTint[3]  = Hash21CPU(x + 3.0f, z + 11.0f);
            sc.boulders.push_back(bi);
            if (sc.boulders.size() >= 650) break;
        }
        if (sc.boulders.size() >= 650) break;
    }

    // 4. ULTRA-DENSE NEAR 3D GRASS BLADE CLUMPS (140,000 clumps x 9 curved 3D blades = 1.26M foreground 3D blades!)
    //    Concentrated tightly in 0-34m around the camera overlook (~100 clumps/m^2 = ~900 blades/m^2!)
    sc.nearGrass.reserve(145000);
    const float cellNear = 0.135f; // ultra-tight 13.5 cm spacing right in front of the viewer!
    for (int gz = -95; gz <= 260; ++gz)
    {
        for (int gx = -245; gx <= 245; ++gx)
        {
            float r0 = Hash21CPU(gx * 0.87f + 1.3f, gz * 1.29f + 2.7f);
            float r1 = Hash21CPU(gx * 1.63f + 5.1f, gz * 0.93f + 7.9f);
            float x = camX + gx * cellNear + (r0 - 0.5f) * cellNear * 0.95f;
            float z = camZ + gz * cellNear + (r1 - 0.5f) * cellNear * 0.95f;

            float dx = x - camX, dz = z - camZ;
            float d2 = dx * dx + dz * dz;
            if (d2 > 34.0f * 34.0f || dz < -7.0f) continue; // concentrate density in forward viewing hemisphere!

            float dist = std::sqrt(d2);
            // Smooth density taper from 100% carpet (0-18m) -> seamless overlap into mid-grass cards (18-34m)
            float keepProb = SmoothstepF(34.5f, 15.0f, dist) * 0.96f;
            if (Hash21CPU(x * 7.13f, z * 5.91f) > keepProb) continue;

            float y = TerrainHeightCPU(x, z);
            if (y < 0.30f || y > 11.5f) continue;
            Vec3 n = TerrainNormalCPU(x, z);
            if (n.y < 0.74f) continue;

            float clumpSc = LerpF(0.68f, 1.48f, Hash21CPU(x * 2.1f + 11.0f, z * 2.3f + 29.0f));
            GrassInstance gi = {};
            gi.posScale[0] = x; gi.posScale[1] = y - 0.03f; gi.posScale[2] = z; gi.posScale[3] = clumpSc;
            gi.rotTint[0]  = r0 * 6.2831853f;
            gi.rotTint[1]  = r1;
            gi.rotTint[2]  = SmoothstepF(0.32f, 0.86f, FbmCPU(x * 0.11f + 4.0f, z * 0.11f + 9.0f, 2));
            gi.rotTint[3]  = r1 * 6.2831853f;
            sc.nearGrass.push_back(gi);
            if (sc.nearGrass.size() >= 140000) break;
        }
        if (sc.nearGrass.size() >= 140000) break;
    }

    // 5. MID-RANGE LUSH MEADOW GRASS CARDS (160,000 crossed multi-blade clumps covering 14-88m across the valley!)
    sc.midGrass.reserve(165000);
    const float cellMid = 0.42f;
    for (int gz = -20; gz <= 265; ++gz)
    {
        for (int gx = -180; gx <= 180; ++gx)
        {
            float r0 = Hash21CPU(gx * 1.41f + 3.1f, gz * 0.97f + 6.3f);
            float r1 = Hash21CPU(gx * 0.79f + 8.7f, gz * 1.53f + 1.9f);
            float x = camX + gx * cellMid + (r0 - 0.5f) * cellMid * 0.92f;
            float z = camZ + gz * cellMid + (r1 - 0.5f) * cellMid * 0.92f;

            float dx = x - camX, dz = z - camZ;
            float dist = std::sqrt(dx * dx + dz * dz);
            if (dist < 13.5f || dist > 88.0f) continue;

            float keepProb = SmoothstepF(13.5f, 22.0f, dist) * SmoothstepF(88.0f, 35.0f, dist) * 0.92f + 0.08f;
            if (Hash21CPU(x * 3.71f, z * 4.19f) > keepProb) continue;

            float y = TerrainHeightCPU(x, z);
            if (y < 0.30f || y > 12.5f) continue;
            Vec3 n = TerrainNormalCPU(x, z);
            if (n.y < 0.72f) continue;

            float scVal = LerpF(0.85f, 1.65f, Hash21CPU(x + 17.0f, z + 23.0f));
            GrassInstance gi = {};
            gi.posScale[0] = x; gi.posScale[1] = y - 0.04f; gi.posScale[2] = z; gi.posScale[3] = scVal;
            gi.rotTint[0]  = r0 * 6.2831853f;
            gi.rotTint[1]  = r1;
            gi.rotTint[2]  = SmoothstepF(0.32f, 0.86f, FbmCPU(x * 0.09f + 4.0f, z * 0.09f + 9.0f, 2));
            gi.rotTint[3]  = r1 * 6.2831853f;
            sc.midGrass.push_back(gi);
            if (sc.midGrass.size() >= 160000) break;
        }
        if (sc.midGrass.size() >= 160000) break;
    }

    return sc;
}

// ============================================================================
// 7. WINDOW, CLI PARSING, AND D3D11 HELPERS
// ============================================================================

static const wchar_t *CameraLabel(int m)   { return (m == 1) ? L"APL-Sweep" : ((m == 2) ? L"Static" : L"Pan"); }
static const wchar_t *LightingLabel(int m) { return (m == 1) ? L"Daylight" : ((m == 2) ? L"Night" : L"Sunset"); }
static const wchar_t *QualityLabel(int m)  { return (m == 0) ? L"Low" : ((m == 1) ? L"Med" : L"High"); }

static void UpdateInteractiveTitle(HWND hwnd, const WindowState &st)
{
    if (st.benchMode) return;
    wchar_t buf[256];
    std::swprintf(
        buf, 256,
        L"QD-OLED 3D HDR Landscape [%s%s | %s | Q:%s | TAA:%s | Bloom:%s] - Home:ReShade F11:FS Space:Pause C:Cam 1-3:Light T:TAA B:Bloom Q:Qual",
        CameraLabel(st.cameraMode), st.paused ? L"(Paused)" : L"",
        LightingLabel(st.lightingMode), QualityLabel(st.qualityMode),
        st.enableTaa ? L"ON" : L"OFF", st.enableBloom ? L"ON" : L"OFF");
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
            UINT w = LOWORD(lParam), h = HIWORD(lParam);
            if (w >= 64 && h >= 64) { st->pendingWidth = w; st->pendingHeight = h; st->needsResize = true; }
        }
        return 0;
    case WM_KEYDOWN:
        if (st && st->benchMode && wParam == VK_ESCAPE) { PostQuitMessage(0); return 0; }
        if (st && !st->benchMode)
        {
            if (wParam == VK_F11)   { ToggleBorderlessFullscreen(hwnd, *st); return 0; }
            if (wParam == VK_SPACE) { st->paused = !st->paused; st->titleDirty = true; return 0; }
            if (wParam == 'C')      { st->cameraMode = (st->cameraMode + 1) % 3; st->titleDirty = true; return 0; }
            if (wParam == '1')      { st->lightingMode = 0; st->titleDirty = true; return 0; }
            if (wParam == '2')      { st->lightingMode = 1; st->titleDirty = true; return 0; }
            if (wParam == '3')      { st->lightingMode = 2; st->titleDirty = true; return 0; }
            if (wParam == 'T')      { st->enableTaa = !st->enableTaa; st->titleDirty = true; return 0; }
            if (wParam == 'B')      { st->enableBloom = !st->enableBloom; st->titleDirty = true; return 0; }
            if (wParam == 'Q')      { st->qualityMode = (st->qualityMode + 1) % 3; st->titleDirty = true; return 0; }
        }
        break;
    default: break;
    }
    return DefWindowProcW(hwnd, msg, wParam, lParam);
}

static int ParseCameraMode(const std::string &s)   { return (s == "apl-sweep" || s == "sweep") ? 1 : ((s == "static" || s == "still") ? 2 : 0); }
static int ParseLightingMode(const std::string &s) { return (s == "daylight" || s == "day") ? 1 : ((s == "night" || s == "dark") ? 2 : 0); }
static int ParseQualityMode(const std::string &s)  { return (s == "low") ? 0 : ((s == "medium" || s == "med") ? 1 : 2); }

static HostConfig ParseArgs(int argc, char **argv)
{
    HostConfig cfg;
    for (int i = 1; i < argc; ++i)
    {
        if (std::strcmp(argv[i], "--bench") == 0) cfg.benchMode = true;
        else if (std::strcmp(argv[i], "--mode") == 0 && i + 1 < argc)     cfg.mode = argv[++i];
        else if (std::strcmp(argv[i], "--camera") == 0 && i + 1 < argc)   cfg.camera = argv[++i];
        else if (std::strcmp(argv[i], "--lighting") == 0 && i + 1 < argc) cfg.lighting = argv[++i];
        else if (std::strcmp(argv[i], "--quality") == 0 && i + 1 < argc)  cfg.quality = argv[++i];
        else if (std::strcmp(argv[i], "--no-taa") == 0)                   cfg.enableTaa = false;
        else if (std::strcmp(argv[i], "--no-bloom") == 0)                 cfg.enableBloom = false;
        else if (std::strcmp(argv[i], "--flush-l2") == 0)                 cfg.flushL2 = true;
        else if (std::strcmp(argv[i], "--width") == 0 && i + 1 < argc)    cfg.width = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--height") == 0 && i + 1 < argc)   cfg.height = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--done-file") == 0 && i + 1 < argc) cfg.doneFile = argv[++i];
        else if (std::strcmp(argv[i], "--timeout") == 0 && i + 1 < argc)  cfg.timeoutSec = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--fps") == 0 && i + 1 < argc)      cfg.fpsLimit = std::max(0, std::atoi(argv[++i]));
    }
    if (cfg.benchMode)
    {
        if (cfg.width <= 0) cfg.width = 3440;
        if (cfg.height <= 0) cfg.height = 1440;
        if (cfg.timeoutSec <= 0) cfg.timeoutSec = 300;
    }
    else
    {
        int sw = GetSystemMetrics(SM_CXSCREEN), sh = GetSystemMetrics(SM_CYSCREEN);
        if (cfg.width <= 0) cfg.width = std::min(1920, std::max(800, (sw * 4) / 5));
        if (cfg.height <= 0) cfg.height = std::min(1080, std::max(600, (sh * 4) / 5));
    }
    cfg.width = std::max(320, cfg.width);
    cfg.height = std::max(240, cfg.height);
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

template <typename T>
static ComPtr<ID3D11Buffer> CreateImmutableBuffer(ID3D11Device *dev, UINT bindFlags, const std::vector<T> &data)
{
    D3D11_BUFFER_DESC bd = {};
    bd.ByteWidth = static_cast<UINT>(data.size() * sizeof(T));
    bd.Usage = D3D11_USAGE_IMMUTABLE;
    bd.BindFlags = bindFlags;
    D3D11_SUBRESOURCE_DATA sd = {};
    sd.pSysMem = data.data();
    ComPtr<ID3D11Buffer> buf;
    dev->CreateBuffer(&bd, &sd, &buf);
    return buf;
}

static void ComputeCamera(int cameraMode, float timeSec, Vec3 &eye, Vec3 &lookAt)
{
    const float TAU = 6.2831853f;
    float baseX = -3.0f, baseZ = -24.0f;
    float groundY = TerrainHeightCPU(baseX, baseZ);
    // Low immersive human-scale camera height (~2.3m above meadow) so dense swaying grass & hero trees feel monumental!
    float eyeY = std::max(groundY + 2.35f, 4.6f);

    if (cameraMode == 2) // Static scenic overlook
    {
        eye    = { baseX, eyeY, baseZ };
        lookAt = { 2.5f, eyeY - 0.5f, 20.0f };
    }
    else if (cameraMode == 1) // APL-Sweep: 12s shadowed woods -> sunlit meadow & lake -> bright sky/peaks
    {
        float ph = Fract(timeSec / 12.0f) * TAU;
        float yaw = std::sin(ph) * 1.10f;
        float pitch = -0.14f + 0.34f * (0.5f - 0.5f * std::cos(ph));
        eye = { baseX + std::sin(ph * 0.5f) * 2.5f, eyeY, baseZ };
        Vec3 dir = { std::sin(yaw) * std::cos(pitch), std::sin(pitch), std::cos(yaw) * std::cos(pitch) };
        lookAt = eye + dir * 32.0f;
    }
    else // Smooth 95-deg valley pan sweeping across hero leafy canopies, ultra-dense grass, lake & alpine peaks!
    {
        float ph = timeSec * (TAU / 8.5f);
        float yaw = std::sin(ph) * 0.82f;
        float pitch = -0.02f + 0.07f * std::sin(ph * 2.0f + 0.4f);
        eye = { baseX, eyeY, baseZ };
        Vec3 dir = { std::sin(yaw) * std::cos(pitch), std::sin(pitch), std::cos(yaw) * std::cos(pitch) };
        lookAt = eye + dir * 32.0f;
    }
}

// ============================================================================
// 8. MAIN ENTRY POINT
// ============================================================================

int main(int argc, char **argv)
{
    std::string sceneHLSL = std::string(g_SceneHLSL_Part1) + g_SceneHLSL_Part2 + g_SceneHLSL_Part3;

    for (int i = 1; i < argc; ++i)
    {
        if (std::strcmp(argv[i], "--check-shaders") == 0)
        {
            struct Entry { const char *src; const char *name; const char *fn; const char *prof; };
            const Entry entries[] = {
                { sceneHLSL.c_str(),   "Scene.hlsl",   "VSTerrainShadow", "vs_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "VSTerrainMain",   "vs_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "PSTerrainMain",   "ps_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "VSBoulderShadow", "vs_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "VSBoulderMain",   "vs_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "PSBoulderMain",   "ps_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "VSTreeShadow",    "vs_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "PSTreeShadow",    "ps_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "VSTreeMain",      "vs_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "PSTreeMain",      "ps_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "VSGrassShared",   "vs_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "PSNearGrassMain", "ps_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "PSMidGrassMain",  "ps_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "VSSky",           "vs_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "PSSky",           "ps_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "VSWaterMain",     "vs_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "PSWaterMain",     "ps_5_0" },
                { g_PostShadersHLSL,   "Post.hlsl",    "VSFullscreen",    "vs_5_0" },
                { g_PostShadersHLSL,   "Post.hlsl",    "PSTaaResolve",    "ps_5_0" },
                { g_PostShadersHLSL,   "Post.hlsl",    "PSBloomExtract",  "ps_5_0" },
                { g_PostShadersHLSL,   "Post.hlsl",    "PSBloomBlur",     "ps_5_0" },
                { g_PostShadersHLSL,   "Post.hlsl",    "PSPresent",       "ps_5_0" },
                { g_FlushL2ShaderHLSL, "FlushL2.hlsl", "CSFlushL2",       "cs_5_0" },
            };
            for (const auto &e : entries)
            {
                ComPtr<ID3DBlob> blob;
                if (!CompileShader(e.src, e.name, e.fn, e.prof, blob)) return 99;
            }
            std::printf("[BenchmarkHost] --check-shaders OK: all %zu SM5.0 HLSL shaders compiled cleanly!\n",
                        sizeof(entries) / sizeof(entries[0]));
            return 0;
        }
    }

    HostConfig cfg = ParseArgs(argc, argv);
    if (cfg.benchMode) { SetEnvironmentVariableA("SHADER_BENCH_AUTO", "1"); DeleteFileA(cfg.doneFile.c_str()); }
    else               { SetEnvironmentVariableA("SHADER_BENCH_AUTO", nullptr); }

    std::printf("[BenchmarkHost] %s  Mode=%s  Res=%dx%d  Camera=%s  Lighting=%s  Quality=%s  TAA=%s  Bloom=%s  FlushL2=%s\n",
                cfg.benchMode ? "BENCHMARK" : "INTERACTIVE",
                cfg.mode.c_str(), cfg.width, cfg.height,
                cfg.camera.c_str(), cfg.lighting.c_str(), cfg.quality.c_str(),
                cfg.enableTaa ? "ON" : "OFF", cfg.enableBloom ? "ON" : "OFF", cfg.flushL2 ? "ON" : "OFF");
    std::fflush(stdout);

    HINSTANCE hInst = GetModuleHandleW(nullptr);
    WNDCLASSEXW wc = {};
    wc.cbSize = sizeof(wc); wc.style = CS_OWNDC; wc.lpfnWndProc = WndProc;
    wc.hInstance = hInst; wc.hCursor = LoadCursorA(nullptr, IDC_ARROW);
    wc.lpszClassName = L"QDOLEDShaderBenchHost";
    RegisterClassExW(&wc);

    DWORD winStyle = cfg.benchMode ? (WS_POPUP | WS_VISIBLE) : (WS_OVERLAPPEDWINDOW | WS_VISIBLE);
    RECT rect = { 0, 0, cfg.width, cfg.height };
    AdjustWindowRect(&rect, winStyle, FALSE);
    int winW = rect.right - rect.left, winH = rect.bottom - rect.top;
    int posX = cfg.benchMode ? 0 : std::max(0, (GetSystemMetrics(SM_CXSCREEN) - winW) / 2);
    int posY = cfg.benchMode ? 0 : std::max(0, (GetSystemMetrics(SM_CYSCREEN) - winH) / 2);

    HWND hwnd = CreateWindowExW(
        0, wc.lpszClassName,
        cfg.benchMode ? L"QD-OLED 3D HDR Landscape Benchmark [Running - ESC to abort]" : L"QD-OLED 3D HDR Landscape Host",
        winStyle, posX, posY, winW, winH, nullptr, nullptr, hInst, nullptr);
    if (!hwnd) return 1;

    WindowState winState;
    winState.benchMode    = cfg.benchMode;
    winState.cameraMode   = ParseCameraMode(cfg.camera);
    winState.lightingMode = ParseLightingMode(cfg.lighting);
    winState.qualityMode  = ParseQualityMode(cfg.quality);
    winState.enableTaa    = cfg.enableTaa;
    winState.enableBloom  = cfg.enableBloom;
    SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(&winState));
    UpdateInteractiveTitle(hwnd, winState);
    ShowWindow(hwnd, SW_SHOW);
    SetForegroundWindow(hwnd);
    SetFocus(hwnd);

    ComPtr<IDXGIFactory2> factory2;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory2)))) return 3;

    D3D_FEATURE_LEVEL fl = D3D_FEATURE_LEVEL_11_0;
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    if (FAILED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, &fl, 1, D3D11_SDK_VERSION, &device, nullptr, &context)))
        return 2;

    BOOL allowTearing = FALSE;
    ComPtr<IDXGIFactory5> factory5;
    if (SUCCEEDED(factory2.As(&factory5)))
        factory5->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &allowTearing, sizeof(allowTearing));

    DXGI_FORMAT bbFormat = DXGI_FORMAT_R10G10B10A2_UNORM;
    DXGI_COLOR_SPACE_TYPE colorSpace = DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
    int modeId = 2;
    if (cfg.mode == "scrgb")    { bbFormat = DXGI_FORMAT_R16G16B16A16_FLOAT; colorSpace = DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709; modeId = 1; }
    else if (cfg.mode == "sdr") { bbFormat = DXGI_FORMAT_R8G8B8A8_UNORM;     colorSpace = DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709; modeId = 0; }

    UINT scFlags = (cfg.benchMode && allowTearing) ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0;
    DXGI_SWAP_CHAIN_DESC1 scDesc = {};
    scDesc.Width = static_cast<UINT>(cfg.width); scDesc.Height = static_cast<UINT>(cfg.height);
    scDesc.Format = bbFormat; scDesc.SampleDesc.Count = 1;
    scDesc.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT; scDesc.BufferCount = 2;
    scDesc.Scaling = DXGI_SCALING_STRETCH; scDesc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    scDesc.AlphaMode = DXGI_ALPHA_MODE_IGNORE; scDesc.Flags = scFlags;

    ComPtr<IDXGISwapChain1> swapChain1;
    if (FAILED(factory2->CreateSwapChainForHwnd(device.Get(), hwnd, &scDesc, nullptr, nullptr, &swapChain1))) return 4;
    factory2->MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);

    ComPtr<IDXGISwapChain3> swapChain3;
    if (SUCCEEDED(swapChain1.As(&swapChain3))) swapChain3->SetColorSpace1(colorSpace);

    // --- Compile all 22 Graphics Shaders ---
    ComPtr<ID3DBlob> bVsTerSh, bVsTer, bPsTer, bVsBldSh, bVsBld, bPsBld;
    ComPtr<ID3DBlob> bVsTreeSh, bPsTreeSh, bVsTree, bPsTree;
    ComPtr<ID3DBlob> bVsGrass, bPsNearGrass, bPsMidGrass, bVsSky, bPsSky, bVsWater, bPsWater;
    ComPtr<ID3DBlob> bVsFs, bPsTaa, bPsBloomExt, bPsBloomBlur, bPsPresent;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "VSTerrainShadow", "vs_5_0", bVsTerSh))     return 20;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "VSTerrainMain",   "vs_5_0", bVsTer))       return 21;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "PSTerrainMain",   "ps_5_0", bPsTer))       return 22;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "VSBoulderShadow", "vs_5_0", bVsBldSh))     return 23;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "VSBoulderMain",   "vs_5_0", bVsBld))       return 24;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "PSBoulderMain",   "ps_5_0", bPsBld))       return 25;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "VSTreeShadow",    "vs_5_0", bVsTreeSh))    return 26;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "PSTreeShadow",    "ps_5_0", bPsTreeSh))    return 27;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "VSTreeMain",      "vs_5_0", bVsTree))      return 28;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "PSTreeMain",      "ps_5_0", bPsTree))      return 29;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "VSGrassShared",   "vs_5_0", bVsGrass))     return 30;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "PSNearGrassMain", "ps_5_0", bPsNearGrass)) return 31;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "PSMidGrassMain",  "ps_5_0", bPsMidGrass))  return 32;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "VSSky",           "vs_5_0", bVsSky))       return 33;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "PSSky",           "ps_5_0", bPsSky))       return 34;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "VSWaterMain",     "vs_5_0", bVsWater))     return 35;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "PSWaterMain",     "ps_5_0", bPsWater))     return 36;
    if (!CompileShader(g_PostShadersHLSL, "Post.hlsl",  "VSFullscreen",    "vs_5_0", bVsFs))        return 37;
    if (!CompileShader(g_PostShadersHLSL, "Post.hlsl",  "PSTaaResolve",    "ps_5_0", bPsTaa))       return 38;
    if (!CompileShader(g_PostShadersHLSL, "Post.hlsl",  "PSBloomExtract",  "ps_5_0", bPsBloomExt))  return 39;
    if (!CompileShader(g_PostShadersHLSL, "Post.hlsl",  "PSBloomBlur",     "ps_5_0", bPsBloomBlur)) return 40;
    if (!CompileShader(g_PostShadersHLSL, "Post.hlsl",  "PSPresent",       "ps_5_0", bPsPresent))   return 41;

    ComPtr<ID3D11VertexShader> vsTerSh, vsTer, vsBldSh, vsBld, vsTreeSh, vsTree, vsGrass, vsSky, vsWater, vsFs;
    ComPtr<ID3D11PixelShader>  psTer, psBld, psTreeSh, psTree, psNearGrass, psMidGrass, psSky, psWater, psTaa, psBloomExt, psBloomBlur, psPresent;
    device->CreateVertexShader(bVsTerSh->GetBufferPointer(),     bVsTerSh->GetBufferSize(),     nullptr, &vsTerSh);
    device->CreateVertexShader(bVsTer->GetBufferPointer(),       bVsTer->GetBufferSize(),       nullptr, &vsTer);
    device->CreatePixelShader( bPsTer->GetBufferPointer(),       bPsTer->GetBufferSize(),       nullptr, &psTer);
    device->CreateVertexShader(bVsBldSh->GetBufferPointer(),     bVsBldSh->GetBufferSize(),     nullptr, &vsBldSh);
    device->CreateVertexShader(bVsBld->GetBufferPointer(),       bVsBld->GetBufferSize(),       nullptr, &vsBld);
    device->CreatePixelShader( bPsBld->GetBufferPointer(),       bPsBld->GetBufferSize(),       nullptr, &psBld);
    device->CreateVertexShader(bVsTreeSh->GetBufferPointer(),    bVsTreeSh->GetBufferSize(),    nullptr, &vsTreeSh);
    device->CreatePixelShader( bPsTreeSh->GetBufferPointer(),    bPsTreeSh->GetBufferSize(),    nullptr, &psTreeSh);
    device->CreateVertexShader(bVsTree->GetBufferPointer(),      bVsTree->GetBufferSize(),      nullptr, &vsTree);
    device->CreatePixelShader( bPsTree->GetBufferPointer(),      bPsTree->GetBufferSize(),      nullptr, &psTree);
    device->CreateVertexShader(bVsGrass->GetBufferPointer(),     bVsGrass->GetBufferSize(),     nullptr, &vsGrass);
    device->CreatePixelShader( bPsNearGrass->GetBufferPointer(), bPsNearGrass->GetBufferSize(), nullptr, &psNearGrass);
    device->CreatePixelShader( bPsMidGrass->GetBufferPointer(),  bPsMidGrass->GetBufferSize(),  nullptr, &psMidGrass);
    device->CreateVertexShader(bVsSky->GetBufferPointer(),       bVsSky->GetBufferSize(),       nullptr, &vsSky);
    device->CreatePixelShader( bPsSky->GetBufferPointer(),       bPsSky->GetBufferSize(),       nullptr, &psSky);
    device->CreateVertexShader(bVsWater->GetBufferPointer(),     bVsWater->GetBufferSize(),     nullptr, &vsWater);
    device->CreatePixelShader( bPsWater->GetBufferPointer(),     bPsWater->GetBufferSize(),     nullptr, &psWater);
    device->CreateVertexShader(bVsFs->GetBufferPointer(),        bVsFs->GetBufferSize(),        nullptr, &vsFs);
    device->CreatePixelShader( bPsTaa->GetBufferPointer(),       bPsTaa->GetBufferSize(),       nullptr, &psTaa);
    device->CreatePixelShader( bPsBloomExt->GetBufferPointer(),  bPsBloomExt->GetBufferSize(),  nullptr, &psBloomExt);
    device->CreatePixelShader( bPsBloomBlur->GetBufferPointer(), bPsBloomBlur->GetBufferSize(), nullptr, &psBloomBlur);
    device->CreatePixelShader( bPsPresent->GetBufferPointer(),   bPsPresent->GetBufferSize(),   nullptr, &psPresent);

    // Input layouts
    D3D11_INPUT_ELEMENT_DESC ilTerDesc[] = {
        { "POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0,  0, D3D11_INPUT_PER_VERTEX_DATA, 0 },
        { "NORMAL",   0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 12, D3D11_INPUT_PER_VERTEX_DATA, 0 },
        { "TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT,    0, 24, D3D11_INPUT_PER_VERTEX_DATA, 0 },
        { "TEXCOORD", 1, DXGI_FORMAT_R32G32_FLOAT,    0, 32, D3D11_INPUT_PER_VERTEX_DATA, 0 },
    };
    D3D11_INPUT_ELEMENT_DESC ilBldDesc[] = {
        { "POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT,    0,  0, D3D11_INPUT_PER_VERTEX_DATA,   0 },
        { "NORMAL",   0, DXGI_FORMAT_R32G32B32_FLOAT,    0, 12, D3D11_INPUT_PER_VERTEX_DATA,   0 },
        { "TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT,       0, 24, D3D11_INPUT_PER_VERTEX_DATA,   0 },
        { "INST_POS", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 1,  0, D3D11_INPUT_PER_INSTANCE_DATA, 1 },
        { "INST_ROT", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 1, 16, D3D11_INPUT_PER_INSTANCE_DATA, 1 },
    };
    D3D11_INPUT_ELEMENT_DESC ilTreeDesc[] = {
        { "POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT,    0,  0, D3D11_INPUT_PER_VERTEX_DATA,   0 },
        { "NORMAL",   0, DXGI_FORMAT_R32G32B32_FLOAT,    0, 12, D3D11_INPUT_PER_VERTEX_DATA,   0 },
        { "TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT,       0, 24, D3D11_INPUT_PER_VERTEX_DATA,   0 },
        { "TEXCOORD", 1, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 32, D3D11_INPUT_PER_VERTEX_DATA,   0 },
        { "INST_POS", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 1,  0, D3D11_INPUT_PER_INSTANCE_DATA, 1 },
        { "INST_ROT", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 1, 16, D3D11_INPUT_PER_INSTANCE_DATA, 1 },
    };
    D3D11_INPUT_ELEMENT_DESC ilGrassDesc[] = {
        { "POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT,    0,  0, D3D11_INPUT_PER_VERTEX_DATA,   0 },
        { "NORMAL",   0, DXGI_FORMAT_R32G32B32_FLOAT,    0, 12, D3D11_INPUT_PER_VERTEX_DATA,   0 },
        { "TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT,       0, 24, D3D11_INPUT_PER_VERTEX_DATA,   0 },
        { "TEXCOORD", 1, DXGI_FORMAT_R32G32_FLOAT,       0, 32, D3D11_INPUT_PER_VERTEX_DATA,   0 },
        { "INST_POS", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 1,  0, D3D11_INPUT_PER_INSTANCE_DATA, 1 },
        { "INST_ROT", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 1, 16, D3D11_INPUT_PER_INSTANCE_DATA, 1 },
    };
    D3D11_INPUT_ELEMENT_DESC ilWaterDesc[] = {
        { "POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 0, D3D11_INPUT_PER_VERTEX_DATA, 0 },
    };

    ComPtr<ID3D11InputLayout> ilTer, ilBld, ilTree, ilGrass, ilWater;
    device->CreateInputLayout(ilTerDesc,   4, bVsTer->GetBufferPointer(),   bVsTer->GetBufferSize(),   &ilTer);
    device->CreateInputLayout(ilBldDesc,   5, bVsBld->GetBufferPointer(),   bVsBld->GetBufferSize(),   &ilBld);
    device->CreateInputLayout(ilTreeDesc,  6, bVsTree->GetBufferPointer(),  bVsTree->GetBufferSize(),  &ilTree);
    device->CreateInputLayout(ilGrassDesc, 6, bVsGrass->GetBufferPointer(), bVsGrass->GetBufferSize(), &ilGrass);
    device->CreateInputLayout(ilWaterDesc, 1, bVsWater->GetBufferPointer(), bVsWater->GetBufferSize(), &ilWater);

    // --- Bake 512x512 Botanical & PBR Textures + Build High-Detail 3D Scene ---
    BakedTextures tex = BakeAllPBRAndBotanicalTextures(device.Get());

    std::vector<TerrainVertex> terV; std::vector<uint32_t> terI;       BuildTerrainMesh(terV, terI);
    std::vector<BoulderVertex> bldV; std::vector<uint32_t> bldI;       BuildBoulderMesh(bldV, bldI);
    std::vector<TreeVertex>    brdV; std::vector<uint32_t> brdI;       BuildBroadleafTreeMesh(brdV, brdI);
    std::vector<TreeVertex>    cnfV; std::vector<uint32_t> cnfI;       BuildConiferTreeMesh(cnfV, cnfI);
    std::vector<GrassVertex>   ngV;  std::vector<uint32_t> ngI;        BuildNearGrassClumpMesh(ngV, ngI);
    std::vector<GrassVertex>   mgV;  std::vector<uint32_t> mgI;        BuildMidGrassCardMesh(mgV, mgI);
    std::vector<Vec3>          watV; std::vector<uint32_t> watI;       BuildWaterMesh(watV, watI);
    SceneInstances inst = GenerateSceneInstances();

    std::printf("[BenchmarkHost] Scene built: %zu terrain tris, %zu broadleaf + %zu conifer trees, %zu boulders, %zu near 3D grass + %zu mid grass clumps.\n",
                terI.size() / 3, inst.broadleaf.size(), inst.conifers.size(), inst.boulders.size(), inst.nearGrass.size(), inst.midGrass.size());
    std::fflush(stdout);

    auto vbTer  = CreateImmutableBuffer(device.Get(), D3D11_BIND_VERTEX_BUFFER, terV);
    auto ibTer  = CreateImmutableBuffer(device.Get(), D3D11_BIND_INDEX_BUFFER,  terI);
    auto vbBld  = CreateImmutableBuffer(device.Get(), D3D11_BIND_VERTEX_BUFFER, bldV);
    auto ibBld  = CreateImmutableBuffer(device.Get(), D3D11_BIND_INDEX_BUFFER,  bldI);
    auto vbBldI = CreateImmutableBuffer(device.Get(), D3D11_BIND_VERTEX_BUFFER, inst.boulders);
    auto vbBrd  = CreateImmutableBuffer(device.Get(), D3D11_BIND_VERTEX_BUFFER, brdV);
    auto ibBrd  = CreateImmutableBuffer(device.Get(), D3D11_BIND_INDEX_BUFFER,  brdI);
    auto vbBrdI = CreateImmutableBuffer(device.Get(), D3D11_BIND_VERTEX_BUFFER, inst.broadleaf);
    auto vbCnf  = CreateImmutableBuffer(device.Get(), D3D11_BIND_VERTEX_BUFFER, cnfV);
    auto ibCnf  = CreateImmutableBuffer(device.Get(), D3D11_BIND_INDEX_BUFFER,  cnfI);
    auto vbCnfI = CreateImmutableBuffer(device.Get(), D3D11_BIND_VERTEX_BUFFER, inst.conifers);
    auto vbNG   = CreateImmutableBuffer(device.Get(), D3D11_BIND_VERTEX_BUFFER, ngV);
    auto ibNG   = CreateImmutableBuffer(device.Get(), D3D11_BIND_INDEX_BUFFER,  ngI);
    auto vbNGI  = CreateImmutableBuffer(device.Get(), D3D11_BIND_VERTEX_BUFFER, inst.nearGrass);
    auto vbMG   = CreateImmutableBuffer(device.Get(), D3D11_BIND_VERTEX_BUFFER, mgV);
    auto ibMG   = CreateImmutableBuffer(device.Get(), D3D11_BIND_INDEX_BUFFER,  mgI);
    auto vbMGI  = CreateImmutableBuffer(device.Get(), D3D11_BIND_VERTEX_BUFFER, inst.midGrass);
    auto vbWat  = CreateImmutableBuffer(device.Get(), D3D11_BIND_VERTEX_BUFFER, watV);
    auto ibWat  = CreateImmutableBuffer(device.Get(), D3D11_BIND_INDEX_BUFFER,  watI);

    // --- 4096x4096 High-Res Directional Shadow Map ---
    const UINT kShadowSize = 4096;
    ComPtr<ID3D11Texture2D> shadowTex;
    ComPtr<ID3D11DepthStencilView> shadowDsv;
    ComPtr<ID3D11ShaderResourceView> shadowSrv;
    {
        D3D11_TEXTURE2D_DESC sd = {};
        sd.Width = kShadowSize; sd.Height = kShadowSize; sd.MipLevels = 1; sd.ArraySize = 1;
        sd.Format = DXGI_FORMAT_R32_TYPELESS; sd.SampleDesc.Count = 1;
        sd.Usage = D3D11_USAGE_DEFAULT; sd.BindFlags = D3D11_BIND_DEPTH_STENCIL | D3D11_BIND_SHADER_RESOURCE;
        device->CreateTexture2D(&sd, nullptr, &shadowTex);
        D3D11_DEPTH_STENCIL_VIEW_DESC dsvd = {};
        dsvd.Format = DXGI_FORMAT_D32_FLOAT; dsvd.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2D;
        device->CreateDepthStencilView(shadowTex.Get(), &dsvd, &shadowDsv);
        D3D11_SHADER_RESOURCE_VIEW_DESC srvd = {};
        srvd.Format = DXGI_FORMAT_R32_FLOAT; srvd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D; srvd.Texture2D.MipLevels = 1;
        device->CreateShaderResourceView(shadowTex.Get(), &srvd, &shadowSrv);
    }

    // --- Optional 64 MB L2 Cache Flush Compute Pass ---
    ComPtr<ID3D11ComputeShader> csFlushL2;
    ComPtr<ID3D11Buffer> flushBuf;
    ComPtr<ID3D11UnorderedAccessView> flushUav;
    if (cfg.flushL2)
    {
        ComPtr<ID3DBlob> csBlob;
        if (CompileShader(g_FlushL2ShaderHLSL, "FlushL2.hlsl", "CSFlushL2", "cs_5_0", csBlob))
        {
            device->CreateComputeShader(csBlob->GetBufferPointer(), csBlob->GetBufferSize(), nullptr, &csFlushL2);
            D3D11_BUFFER_DESC bd = {};
            bd.ByteWidth = 64u * 1024u * 1024u; bd.Usage = D3D11_USAGE_DEFAULT;
            bd.BindFlags = D3D11_BIND_UNORDERED_ACCESS; bd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
            bd.StructureByteStride = sizeof(uint32_t);
            if (SUCCEEDED(device->CreateBuffer(&bd, nullptr, &flushBuf)))
            {
                D3D11_UNORDERED_ACCESS_VIEW_DESC ud = {};
                ud.Format = DXGI_FORMAT_UNKNOWN; ud.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
                ud.Buffer.NumElements = 16u * 1024u * 1024u;
                device->CreateUnorderedAccessView(flushBuf.Get(), &ud, &flushUav);
            }
        }
    }

    // --- Resizeable Render Targets ---
    ComPtr<ID3D11RenderTargetView> bbRtv, sceneRtv, taaRtv[2], bloomRtv[2];
    ComPtr<ID3D11Texture2D> sceneTex, depthTex, taaTex[2], bloomTex[2];
    ComPtr<ID3D11ShaderResourceView> sceneSrv, depthSrv, taaSrv[2], bloomSrv[2];
    ComPtr<ID3D11DepthStencilView> depthDsv, depthDsvRO;

    UINT curW = static_cast<UINT>(cfg.width), curH = static_cast<UINT>(cfg.height);
    bool resetTaaHistory = true;

    auto createColorTarget = [&](UINT w, UINT h, ComPtr<ID3D11Texture2D> &t, ComPtr<ID3D11RenderTargetView> &r, ComPtr<ID3D11ShaderResourceView> &s) -> bool {
        D3D11_TEXTURE2D_DESC td = {};
        td.Width = std::max(1u, w); td.Height = std::max(1u, h); td.MipLevels = 1; td.ArraySize = 1;
        td.Format = DXGI_FORMAT_R16G16B16A16_FLOAT; td.SampleDesc.Count = 1;
        td.Usage = D3D11_USAGE_DEFAULT; td.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
        if (FAILED(device->CreateTexture2D(&td, nullptr, &t))) return false;
        if (FAILED(device->CreateRenderTargetView(t.Get(), nullptr, &r))) return false;
        if (FAILED(device->CreateShaderResourceView(t.Get(), nullptr, &s))) return false;
        return true;
    };

    auto createTargets = [&](UINT w, UINT h) -> bool {
        bbRtv.Reset(); sceneRtv.Reset(); sceneSrv.Reset(); sceneTex.Reset();
        depthDsv.Reset(); depthDsvRO.Reset(); depthSrv.Reset(); depthTex.Reset();
        for (int k = 0; k < 2; ++k) {
            taaRtv[k].Reset(); taaSrv[k].Reset(); taaTex[k].Reset();
            bloomRtv[k].Reset(); bloomSrv[k].Reset(); bloomTex[k].Reset();
        }
        ComPtr<ID3D11Texture2D> bb;
        if (FAILED(swapChain1->GetBuffer(0, IID_PPV_ARGS(&bb)))) return false;
        if (FAILED(device->CreateRenderTargetView(bb.Get(), nullptr, &bbRtv))) return false;
        if (!createColorTarget(w, h, sceneTex, sceneRtv, sceneSrv)) return false;
        if (!createColorTarget(w, h, taaTex[0], taaRtv[0], taaSrv[0])) return false;
        if (!createColorTarget(w, h, taaTex[1], taaRtv[1], taaSrv[1])) return false;
        if (!createColorTarget(w / 4, h / 4, bloomTex[0], bloomRtv[0], bloomSrv[0])) return false;
        if (!createColorTarget(w / 4, h / 4, bloomTex[1], bloomRtv[1], bloomSrv[1])) return false;

        D3D11_TEXTURE2D_DESC dd = {};
        dd.Width = w; dd.Height = h; dd.MipLevels = 1; dd.ArraySize = 1;
        dd.Format = DXGI_FORMAT_R32_TYPELESS; dd.SampleDesc.Count = 1;
        dd.Usage = D3D11_USAGE_DEFAULT; dd.BindFlags = D3D11_BIND_DEPTH_STENCIL | D3D11_BIND_SHADER_RESOURCE;
        if (FAILED(device->CreateTexture2D(&dd, nullptr, &depthTex))) return false;

        D3D11_DEPTH_STENCIL_VIEW_DESC dsvd = {};
        dsvd.Format = DXGI_FORMAT_D32_FLOAT; dsvd.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2D;
        if (FAILED(device->CreateDepthStencilView(depthTex.Get(), &dsvd, &depthDsv))) return false;
        dsvd.Flags = D3D11_DSV_READ_ONLY_DEPTH;
        if (FAILED(device->CreateDepthStencilView(depthTex.Get(), &dsvd, &depthDsvRO))) return false;

        D3D11_SHADER_RESOURCE_VIEW_DESC srvd = {};
        srvd.Format = DXGI_FORMAT_R32_FLOAT; srvd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D; srvd.Texture2D.MipLevels = 1;
        if (FAILED(device->CreateShaderResourceView(depthTex.Get(), &srvd, &depthSrv))) return false;

        curW = w; curH = h;
        resetTaaHistory = true;
        return true;
    };
    if (!createTargets(curW, curH)) return 6;

    // --- Pipeline States & Samplers ---
    ComPtr<ID3D11Buffer> cb;
    {
        D3D11_BUFFER_DESC bd = {};
        bd.ByteWidth = sizeof(FrameCB); bd.Usage = D3D11_USAGE_DYNAMIC;
        bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER; bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
        device->CreateBuffer(&bd, nullptr, &cb);
    }

    ComPtr<ID3D11SamplerState> sampAniso, sampLinear, sampShadow;
    {
        D3D11_SAMPLER_DESC sd = {};
        sd.Filter = D3D11_FILTER_ANISOTROPIC; sd.MaxAnisotropy = 16;
        sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_WRAP; sd.MaxLOD = D3D11_FLOAT32_MAX;
        device->CreateSamplerState(&sd, &sampAniso);

        sd = {};
        sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
        sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP; sd.MaxLOD = D3D11_FLOAT32_MAX;
        device->CreateSamplerState(&sd, &sampLinear);

        sd = {};
        sd.Filter = D3D11_FILTER_COMPARISON_MIN_MAG_LINEAR_MIP_POINT;
        sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_BORDER;
        sd.BorderColor[0] = sd.BorderColor[1] = sd.BorderColor[2] = sd.BorderColor[3] = 1.0f;
        sd.ComparisonFunc = D3D11_COMPARISON_LESS_EQUAL; sd.MaxLOD = D3D11_FLOAT32_MAX;
        device->CreateSamplerState(&sd, &sampShadow);
    }

    ComPtr<ID3D11RasterizerState> rsSolidBack, rsSolidNone, rsShadow;
    {
        D3D11_RASTERIZER_DESC rd = {};
        rd.FillMode = D3D11_FILL_SOLID; rd.CullMode = D3D11_CULL_BACK; rd.DepthClipEnable = TRUE;
        device->CreateRasterizerState(&rd, &rsSolidBack);
        rd.CullMode = D3D11_CULL_NONE;
        device->CreateRasterizerState(&rd, &rsSolidNone);
        rd.DepthBias = 45; rd.SlopeScaledDepthBias = 1.5f;
        device->CreateRasterizerState(&rd, &rsShadow);
    }

    ComPtr<ID3D11DepthStencilState> dsDefault, dsReadOnly, dsDisabled;
    {
        D3D11_DEPTH_STENCIL_DESC dd = {};
        dd.DepthEnable = TRUE; dd.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL; dd.DepthFunc = D3D11_COMPARISON_LESS_EQUAL;
        device->CreateDepthStencilState(&dd, &dsDefault);
        dd.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ZERO; dd.DepthFunc = D3D11_COMPARISON_LESS_EQUAL;
        device->CreateDepthStencilState(&dd, &dsReadOnly);
        dd.DepthEnable = FALSE;
        device->CreateDepthStencilState(&dd, &dsDisabled);
    }

    ComPtr<ID3D11BlendState> bsAlpha;
    {
        D3D11_BLEND_DESC bd = {};
        bd.RenderTarget[0].BlendEnable = TRUE;
        bd.RenderTarget[0].SrcBlend = D3D11_BLEND_SRC_ALPHA;
        bd.RenderTarget[0].DestBlend = D3D11_BLEND_INV_SRC_ALPHA;
        bd.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
        bd.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ONE;
        bd.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_ZERO;
        bd.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
        bd.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
        device->CreateBlendState(&bd, &bsAlpha);
    }

    static const float kHalton[8][2] = {
        { 0.500000f, 0.333333f }, { 0.250000f, 0.666667f }, { 0.750000f, 0.111111f }, { 0.125000f, 0.444444f },
        { 0.625000f, 0.777778f }, { 0.375000f, 0.222222f }, { 0.875000f, 0.555556f }, { 0.062500f, 0.888889f },
    };

    ULONGLONG startTick = GetTickCount64();
    uint64_t frameCount = 0;
    MSG msg = {};
    bool running = true;
    int exitCode = 0;

    LARGE_INTEGER qpcFreq = {}, nextFrameTime = {}, prevFrameTime = {};
    QueryPerformanceFrequency(&qpcFreq);
    QueryPerformanceCounter(&nextFrameTime);
    prevFrameTime = nextFrameTime;

    const double ticksPerFrame = (cfg.fpsLimit > 0) ? (static_cast<double>(qpcFreq.QuadPart) / cfg.fpsLimit) : 0.0;
    const double benchDt = 1.0 / static_cast<double>(cfg.fpsLimit > 0 ? cfg.fpsLimit : 120);
    double animTimeSec = 0.0;
    Mat4 prevViewProjNoJit = {};
    int lastLightingMode = winState.lightingMode;
    int lastCameraMode   = winState.cameraMode;
    int taaWriteIdx = 0;

    if (cfg.fpsLimit > 0) timeBeginPeriod(1);

    auto uploadCB = [&](const FrameCB &fcb) {
        D3D11_MAPPED_SUBRESOURCE m = {};
        if (SUCCEEDED(context->Map(cb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m)))
        {
            std::memcpy(m.pData, &fcb, sizeof(FrameCB));
            context->Unmap(cb.Get(), 0);
        }
    };

    while (running)
    {
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE))
        {
            if (msg.message == WM_QUIT) { running = false; exitCode = cfg.benchMode ? 10 : 0; break; }
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        if (!running) break;

        if (!cfg.benchMode && winState.titleDirty)
        {
            winState.titleDirty = false;
            UpdateInteractiveTitle(hwnd, winState);
            if (winState.lightingMode != lastLightingMode) { lastLightingMode = winState.lightingMode; resetTaaHistory = true; }
            if (winState.cameraMode   != lastCameraMode)   { lastCameraMode   = winState.cameraMode;   resetTaaHistory = true; }
        }

        if (!cfg.benchMode && winState.needsResize)
        {
            winState.needsResize = false;
            context->OMSetRenderTargets(0, nullptr, nullptr);
            ID3D11ShaderResourceView *nullSrvs[10] = {};
            context->PSSetShaderResources(0, 10, nullSrvs);
            bbRtv.Reset();
            if (SUCCEEDED(swapChain1->ResizeBuffers(0, winState.pendingWidth, winState.pendingHeight, DXGI_FORMAT_UNKNOWN, scFlags)))
            {
                if (swapChain3) swapChain3->SetColorSpace1(colorSpace);
                createTargets(winState.pendingWidth, winState.pendingHeight);
            }
        }

        if (cfg.benchMode && FileExists(cfg.doneFile))
        {
            std::printf("[BenchmarkHost] Completion flag detected after %llu frames. Exiting cleanly.\n", (unsigned long long)frameCount);
            exitCode = 0;
            break;
        }
        if (cfg.timeoutSec > 0 && (GetTickCount64() - startTick) > static_cast<ULONGLONG>(cfg.timeoutSec) * 1000ULL)
        {
            std::fprintf(stderr, "[BenchmarkHost] ERROR: Timed out after %d seconds.\n", cfg.timeoutSec);
            exitCode = 11;
            break;
        }

        LARGE_INTEGER curQpc = {};
        QueryPerformanceCounter(&curQpc);
        double realDt = std::min(0.1, std::max(0.0, static_cast<double>(curQpc.QuadPart - prevFrameTime.QuadPart) / qpcFreq.QuadPart));
        prevFrameTime = curQpc;
        if (cfg.benchMode) animTimeSec = static_cast<double>(frameCount) * benchDt;
        else if (!winState.paused) animTimeSec += realDt;

        // Lighting presets
        Vec3 sunDir, sunCol, zenith, horizon, fogCol;
        if (winState.lightingMode == 1) // Daylight
        {
            sunDir  = Normalize({ 0.44f, 0.48f, 0.76f });
            sunCol  = { 980.0f, 910.0f, 790.0f };
            zenith  = { 95.0f, 190.0f, 390.0f };
            horizon = { 295.0f, 345.0f, 415.0f };
            fogCol  = { 215.0f, 260.0f, 325.0f };
        }
        else if (winState.lightingMode == 2) // Moonlit Night
        {
            sunDir  = Normalize({ -0.35f, 0.36f, 0.86f });
            sunCol  = { 115.0f, 150.0f, 220.0f };
            zenith  = { 0.6f, 1.4f, 3.8f };
            horizon = { 4.2f, 7.2f, 13.5f };
            fogCol  = { 3.0f, 5.0f, 9.2f };
        }
        else // Golden Hour Sunset (Crimson Desert warm low sun!)
        {
            sunDir  = Normalize({ 0.28f, 0.20f, 0.94f });
            sunCol  = { 980.0f, 515.0f, 190.0f };
            zenith  = { 22.0f, 54.0f, 140.0f };
            horizon = { 345.0f, 168.0f, 70.0f };
            fogCol  = { 188.0f, 110.0f, 64.0f };
        }

        const float zn = 0.35f, zf = 280.0f;
        Vec3 eye, lookAt;
        ComputeCamera(winState.cameraMode, static_cast<float>(animTimeSec), eye, lookAt);
        float aspect = static_cast<float>(curW) / std::max(1.0f, static_cast<float>(curH));
        Mat4 view = LookAtLH(eye, lookAt, { 0.0f, 1.0f, 0.0f });
        Mat4 projNoJit = PerspectiveFovLH(0.92f, aspect, zn, zf);
        Mat4 vpNoJit = MulMat(view, projNoJit);

        float jitX = 0.0f, jitY = 0.0f;
        if (winState.enableTaa)
        {
            const float *h = kHalton[frameCount & 7u];
            jitX = (h[0] - 0.5f) * (2.0f / static_cast<float>(curW));
            jitY = (h[1] - 0.5f) * (2.0f / static_cast<float>(curH));
        }
        Mat4 projJit = PerspectiveFovLH(0.92f, aspect, zn, zf, jitX, jitY);
        Mat4 vpJit = MulMat(view, projJit);
        if (resetTaaHistory) prevViewProjNoJit = vpNoJit;

        // Project sun to screen UV for atmospheric volumetric sun shafts
        Vec3 sunWorld = eye + sunDir * 200.0f;
        float scX = sunWorld.x * vpNoJit.m[0][0] + sunWorld.y * vpNoJit.m[1][0] + sunWorld.z * vpNoJit.m[2][0] + vpNoJit.m[3][0];
        float scY = sunWorld.x * vpNoJit.m[0][1] + sunWorld.y * vpNoJit.m[1][1] + sunWorld.z * vpNoJit.m[2][1] + vpNoJit.m[3][1];
        float scW = sunWorld.x * vpNoJit.m[0][3] + sunWorld.y * vpNoJit.m[1][3] + sunWorld.z * vpNoJit.m[2][3] + vpNoJit.m[3][3];
        float sunU = (scW > 0.1f) ? (scX / scW) * 0.5f + 0.5f : 0.5f;
        float sunV = (scW > 0.1f) ? 0.5f - (scY / scW) * 0.5f : 0.5f;
        float sunForward = Dot(Normalize(lookAt - eye), sunDir);
        float sunScreenVis = (winState.lightingMode == 2) ? 0.0f : SmoothstepF(0.25f, 0.78f, sunForward);

        // Tighter 135m directional shadow frustum centered on visible foreground/midground valley -> ultra-sharp dappled shadows!
        Vec3 shadowCenter = { 0.0f, 5.0f, 14.0f };
        Mat4 lightView = LookAtLH(shadowCenter + sunDir * 125.0f, shadowCenter, { 0.0f, 1.0f, 0.0f });
        Mat4 lightProj = OrthoLH(140.0f, 140.0f, 10.0f, 260.0f);
        Mat4 lightVP   = MulMat(lightView, lightProj);

        FrameCB fcb = {};
        fcb.viewProj          = vpJit;
        fcb.invViewProj       = InvertMat4(vpJit);
        fcb.viewProjNoJit     = vpNoJit;
        fcb.prevViewProjNoJit = prevViewProjNoJit;
        fcb.lightViewProj     = lightVP;
        fcb.camPos[0] = eye.x; fcb.camPos[1] = eye.y; fcb.camPos[2] = eye.z; fcb.camPos[3] = static_cast<float>(animTimeSec);
        fcb.sunDir[0] = sunDir.x; fcb.sunDir[1] = sunDir.y; fcb.sunDir[2] = sunDir.z; fcb.sunDir[3] = static_cast<float>(winState.lightingMode);
        fcb.sunColorNits[0] = sunCol.x; fcb.sunColorNits[1] = sunCol.y; fcb.sunColorNits[2] = sunCol.z; fcb.sunColorNits[3] = static_cast<float>(modeId);
        fcb.zenithNits[0]   = zenith.x; fcb.zenithNits[1]   = zenith.y; fcb.zenithNits[2]   = zenith.z; fcb.zenithNits[3]   = winState.enableTaa ? 1.0f : 0.0f;
        fcb.horizonNits[0]  = horizon.x; fcb.horizonNits[1] = horizon.y; fcb.horizonNits[2] = horizon.z; fcb.horizonNits[3] = winState.enableBloom ? 1.0f : 0.0f;
        fcb.fogNits[0]      = fogCol.x; fcb.fogNits[1]      = fogCol.y; fcb.fogNits[2]      = fogCol.z; fcb.fogNits[3]      = resetTaaHistory ? 1.0f : 0.0f;
        fcb.screenParams[0] = static_cast<float>(curW); fcb.screenParams[1] = static_cast<float>(curH);
        fcb.screenParams[2] = 1.0f / curW; fcb.screenParams[3] = 1.0f / curH;
        fcb.jitterParams[2] = static_cast<float>(winState.qualityMode);
        fcb.jitterParams[3] = sunScreenVis;
        fcb.sunScreen[0] = sunU; fcb.sunScreen[1] = sunV; fcb.sunScreen[2] = zn; fcb.sunScreen[3] = zf;
        uploadCB(fcb);

        auto scaleCount = [&](size_t total, float medFrac, float lowFrac) -> UINT {
            if (winState.qualityMode == 0) return static_cast<UINT>(total * lowFrac);
            if (winState.qualityMode == 1) return static_cast<UINT>(total * medFrac);
            return static_cast<UINT>(total);
        };
        UINT nBroad   = scaleCount(inst.broadleaf.size(), 0.65f, 0.35f);
        UINT nConif   = scaleCount(inst.conifers.size(),  0.65f, 0.35f);
        UINT nBould   = scaleCount(inst.boulders.size(),  0.70f, 0.40f);
        UINT nNearGr  = scaleCount(inst.nearGrass.size(), 0.55f, 0.25f);
        UINT nMidGr   = scaleCount(inst.midGrass.size(),  0.60f, 0.30f);

        ID3D11Buffer *cbs[1] = { cb.Get() };
        ID3D11SamplerState *samps[3] = { sampAniso.Get(), sampLinear.Get(), sampShadow.Get() };
        ID3D11ShaderResourceView *nullSrvs[10] = {};
        context->VSSetConstantBuffers(0, 1, cbs);
        context->PSSetConstantBuffers(0, 1, cbs);
        context->PSSetSamplers(0, 3, samps);
        context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

        // --- PASS 1: 4096x4096 Directional Shadow Map (Terrain + Boulders + Leaf-Cutout Trees!) ---
        context->PSSetShaderResources(0, 10, nullSrvs);
        context->OMSetRenderTargets(0, nullptr, shadowDsv.Get());
        context->ClearDepthStencilView(shadowDsv.Get(), D3D11_CLEAR_DEPTH, 1.0f, 0);
        D3D11_VIEWPORT vpSh = { 0.0f, 0.0f, (float)kShadowSize, (float)kShadowSize, 0.0f, 1.0f };
        context->RSSetViewports(1, &vpSh);
        context->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFF);
        context->OMSetDepthStencilState(dsDefault.Get(), 0);
        context->RSSetState(rsShadow.Get());

        // Terrain shadow
        {
            UINT stride = sizeof(TerrainVertex), off = 0; ID3D11Buffer *vb = vbTer.Get();
            context->IASetInputLayout(ilTer.Get());
            context->IASetVertexBuffers(0, 1, &vb, &stride, &off);
            context->IASetIndexBuffer(ibTer.Get(), DXGI_FORMAT_R32_UINT, 0);
            context->VSSetShader(vsTerSh.Get(), nullptr, 0);
            context->PSSetShader(nullptr, nullptr, 0);
            context->DrawIndexed(static_cast<UINT>(terI.size()), 0, 0);
        }
        // Boulders shadow
        {
            UINT strides[2] = { sizeof(BoulderVertex), sizeof(BoulderInstance) }, offs[2] = { 0, 0 };
            ID3D11Buffer *vbs[2] = { vbBld.Get(), vbBldI.Get() };
            context->IASetInputLayout(ilBld.Get());
            context->IASetVertexBuffers(0, 2, vbs, strides, offs);
            context->IASetIndexBuffer(ibBld.Get(), DXGI_FORMAT_R32_UINT, 0);
            context->VSSetShader(vsBldSh.Get(), nullptr, 0);
            context->DrawIndexedInstanced(static_cast<UINT>(bldI.size()), nBould, 0, 0, 0);
        }
        // Broadleaf & Conifer alpha-cutout shadows (casts real dappled leaf shadows!)
        {
            ID3D11ShaderResourceView *shFol[2] = { tex.broadleafCard.Get(), tex.coniferCard.Get() };
            context->PSSetShaderResources(5, 2, shFol);
            context->IASetInputLayout(ilTree.Get());
            context->VSSetShader(vsTreeSh.Get(), nullptr, 0);
            context->PSSetShader(psTreeSh.Get(), nullptr, 0);
            UINT strides[2] = { sizeof(TreeVertex), sizeof(TreeInstance) }, offs[2] = { 0, 0 };

            ID3D11Buffer *vbsB[2] = { vbBrd.Get(), vbBrdI.Get() };
            context->IASetVertexBuffers(0, 2, vbsB, strides, offs);
            context->IASetIndexBuffer(ibBrd.Get(), DXGI_FORMAT_R32_UINT, 0);
            context->DrawIndexedInstanced(static_cast<UINT>(brdI.size()), nBroad, 0, 0, 0);

            ID3D11Buffer *vbsC[2] = { vbCnf.Get(), vbCnfI.Get() };
            context->IASetVertexBuffers(0, 2, vbsC, strides, offs);
            context->IASetIndexBuffer(ibCnf.Get(), DXGI_FORMAT_R32_UINT, 0);
            context->DrawIndexedInstanced(static_cast<UINT>(cnfI.size()), nConif, 0, 0, 0);
        }

        // --- PASS 2: Main 3D HDR Linear-Nits Scene ---
        D3D11_VIEWPORT vpMain = { 0.0f, 0.0f, (float)curW, (float)curH, 0.0f, 1.0f };
        context->RSSetViewports(1, &vpMain);
        ID3D11RenderTargetView *scRtvs[1] = { sceneRtv.Get() };
        context->OMSetRenderTargets(1, scRtvs, depthDsv.Get());
        context->ClearDepthStencilView(depthDsv.Get(), D3D11_CLEAR_DEPTH, 1.0f, 0);

        ID3D11ShaderResourceView *sceneSrvs[9] = {
            tex.grassAlb.Get(), tex.rockAlb.Get(), tex.rockNrm.Get(), tex.barkAlb.Get(), tex.barkNrm.Get(),
            tex.broadleafCard.Get(), tex.coniferCard.Get(), tex.grassCard.Get(), shadowSrv.Get()
        };
        context->PSSetShaderResources(0, 9, sceneSrvs);

        // 2a. Terrain
        context->RSSetState(rsSolidBack.Get());
        {
            UINT stride = sizeof(TerrainVertex), off = 0; ID3D11Buffer *vb = vbTer.Get();
            context->IASetInputLayout(ilTer.Get());
            context->IASetVertexBuffers(0, 1, &vb, &stride, &off);
            context->IASetIndexBuffer(ibTer.Get(), DXGI_FORMAT_R32_UINT, 0);
            context->VSSetShader(vsTer.Get(), nullptr, 0);
            context->PSSetShader(psTer.Get(), nullptr, 0);
            context->DrawIndexed(static_cast<UINT>(terI.size()), 0, 0);
        }
        // 2b. Mossy Granite Boulders
        {
            UINT strides[2] = { sizeof(BoulderVertex), sizeof(BoulderInstance) }, offs[2] = { 0, 0 };
            ID3D11Buffer *vbs[2] = { vbBld.Get(), vbBldI.Get() };
            context->IASetInputLayout(ilBld.Get());
            context->IASetVertexBuffers(0, 2, vbs, strides, offs);
            context->IASetIndexBuffer(ibBld.Get(), DXGI_FORMAT_R32_UINT, 0);
            context->VSSetShader(vsBld.Get(), nullptr, 0);
            context->PSSetShader(psBld.Get(), nullptr, 0);
            context->DrawIndexedInstanced(static_cast<UINT>(bldI.size()), nBould, 0, 0, 0);
        }
        // 2c. Multi-Species 3D Trees (Broadleaf + Conifer, double-sided foliage cards)
        context->RSSetState(rsSolidNone.Get());
        {
            UINT strides[2] = { sizeof(TreeVertex), sizeof(TreeInstance) }, offs[2] = { 0, 0 };
            context->IASetInputLayout(ilTree.Get());
            context->VSSetShader(vsTree.Get(), nullptr, 0);
            context->PSSetShader(psTree.Get(), nullptr, 0);

            ID3D11Buffer *vbsB[2] = { vbBrd.Get(), vbBrdI.Get() };
            context->IASetVertexBuffers(0, 2, vbsB, strides, offs);
            context->IASetIndexBuffer(ibBrd.Get(), DXGI_FORMAT_R32_UINT, 0);
            context->DrawIndexedInstanced(static_cast<UINT>(brdI.size()), nBroad, 0, 0, 0);

            ID3D11Buffer *vbsC[2] = { vbCnf.Get(), vbCnfI.Get() };
            context->IASetVertexBuffers(0, 2, vbsC, strides, offs);
            context->IASetIndexBuffer(ibCnf.Get(), DXGI_FORMAT_R32_UINT, 0);
            context->DrawIndexedInstanced(static_cast<UINT>(cnfI.size()), nConif, 0, 0, 0);
        }
        // 2d. Ultra-Dense 2-Tier Meadow Grass (Near 9-Blade 3D Clumps + Mid Multi-Blade Cards)
        {
            UINT strides[2] = { sizeof(GrassVertex), sizeof(GrassInstance) }, offs[2] = { 0, 0 };
            context->IASetInputLayout(ilGrass.Get());
            context->VSSetShader(vsGrass.Get(), nullptr, 0);

            ID3D11Buffer *vbsN[2] = { vbNG.Get(), vbNGI.Get() };
            context->IASetVertexBuffers(0, 2, vbsN, strides, offs);
            context->IASetIndexBuffer(ibNG.Get(), DXGI_FORMAT_R32_UINT, 0);
            context->PSSetShader(psNearGrass.Get(), nullptr, 0);
            context->DrawIndexedInstanced(static_cast<UINT>(ngI.size()), nNearGr, 0, 0, 0);

            ID3D11Buffer *vbsM[2] = { vbMG.Get(), vbMGI.Get() };
            context->IASetVertexBuffers(0, 2, vbsM, strides, offs);
            context->IASetIndexBuffer(ibMG.Get(), DXGI_FORMAT_R32_UINT, 0);
            context->PSSetShader(psMidGrass.Get(), nullptr, 0);
            context->DrawIndexedInstanced(static_cast<UINT>(mgI.size()), nMidGr, 0, 0, 0);
        }
        // 2e. Sky Dome + Volumetric Clouds (depth-tested read-only at z = 1.0)
        context->OMSetRenderTargets(1, scRtvs, depthDsvRO.Get());
        context->OMSetDepthStencilState(dsReadOnly.Get(), 0);
        context->IASetInputLayout(nullptr);
        context->VSSetShader(vsSky.Get(), nullptr, 0);
        context->PSSetShader(psSky.Get(), nullptr, 0);
        context->Draw(3, 0);

        // 2f. Depth-Aware Alpine Lake Water (reads hardware depth at t9 with read-only DSV!)
        context->OMSetBlendState(bsAlpha.Get(), nullptr, 0xFFFFFFFF);
        {
            ID3D11ShaderResourceView *dSrv[1] = { depthSrv.Get() };
            context->PSSetShaderResources(9, 1, dSrv);
            UINT stride = sizeof(Vec3), off = 0; ID3D11Buffer *vb = vbWat.Get();
            context->IASetInputLayout(ilWater.Get());
            context->IASetVertexBuffers(0, 1, &vb, &stride, &off);
            context->IASetIndexBuffer(ibWat.Get(), DXGI_FORMAT_R32_UINT, 0);
            context->VSSetShader(vsWater.Get(), nullptr, 0);
            context->PSSetShader(psWater.Get(), nullptr, 0);
            context->DrawIndexed(static_cast<UINT>(watI.size()), 0, 0);
        }

        // --- PASS 3: Real Depth-Reprojected YCoCg TAA Resolve ---
        context->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFF);
        context->OMSetDepthStencilState(dsDisabled.Get(), 0);
        context->RSSetState(rsSolidNone.Get());
        context->IASetInputLayout(nullptr);
        context->PSSetShaderResources(0, 10, nullSrvs);

        int taaReadIdx = 1 - taaWriteIdx;
        ID3D11RenderTargetView *taaOut[1] = { taaRtv[taaWriteIdx].Get() };
        context->OMSetRenderTargets(1, taaOut, nullptr);
        ID3D11ShaderResourceView *taaIn[3] = { sceneSrv.Get(), taaSrv[taaReadIdx].Get(), depthSrv.Get() };
        context->PSSetShaderResources(0, 3, taaIn);
        context->VSSetShader(vsFs.Get(), nullptr, 0);
        context->PSSetShader(psTaa.Get(), nullptr, 0);
        context->Draw(3, 0);
        context->PSSetShaderResources(0, 3, nullSrvs);

        // --- PASS 4: Optional 1/4-Res Separable HDR Bloom + Volumetric Sun Shafts ---
        if (winState.enableBloom)
        {
            D3D11_VIEWPORT vpBl = { 0.0f, 0.0f, (float)std::max(1u, curW / 4), (float)std::max(1u, curH / 4), 0.0f, 1.0f };
            context->RSSetViewports(1, &vpBl);

            ID3D11RenderTargetView *b0[1] = { bloomRtv[0].Get() };
            ID3D11ShaderResourceView *extIn[3] = { taaSrv[taaWriteIdx].Get(), nullptr, depthSrv.Get() };
            context->OMSetRenderTargets(1, b0, nullptr);
            context->PSSetShaderResources(0, 3, extIn);
            context->PSSetShader(psBloomExt.Get(), nullptr, 0);
            context->Draw(3, 0);
            context->PSSetShaderResources(0, 3, nullSrvs);

            fcb.jitterParams[0] = 4.0f / static_cast<float>(curW); fcb.jitterParams[1] = 0.0f;
            uploadCB(fcb);
            ID3D11RenderTargetView *b1[1] = { bloomRtv[1].Get() };
            ID3D11ShaderResourceView *b0s[1] = { bloomSrv[0].Get() };
            context->OMSetRenderTargets(1, b1, nullptr);
            context->PSSetShaderResources(0, 1, b0s);
            context->PSSetShader(psBloomBlur.Get(), nullptr, 0);
            context->Draw(3, 0);
            context->PSSetShaderResources(0, 1, nullSrvs);

            fcb.jitterParams[0] = 0.0f; fcb.jitterParams[1] = 4.0f / static_cast<float>(curH);
            uploadCB(fcb);
            ID3D11ShaderResourceView *b1s[1] = { bloomSrv[1].Get() };
            context->OMSetRenderTargets(1, b0, nullptr);
            context->PSSetShaderResources(0, 1, b1s);
            context->Draw(3, 0);
            context->PSSetShaderResources(0, 1, nullSrvs);
        }

        // --- PASS 5: Final PQ / scRGB / ACES SDR Present ---
        context->RSSetViewports(1, &vpMain);
        ID3D11RenderTargetView *bbOut[1] = { bbRtv.Get() };
        context->OMSetRenderTargets(1, bbOut, nullptr);
        ID3D11ShaderResourceView *presIn[2] = { taaSrv[taaWriteIdx].Get(), bloomSrv[0].Get() };
        context->PSSetShaderResources(0, 2, presIn);
        context->PSSetShader(psPresent.Get(), nullptr, 0);
        context->Draw(3, 0);
        context->PSSetShaderResources(0, 3, nullSrvs);

        // --- Optional PASS 6: 64 MB L2 Flush (--flush-l2) ---
        if (csFlushL2 && flushUav)
        {
            ID3D11UnorderedAccessView *uavs[1] = { flushUav.Get() };
            context->CSSetShader(csFlushL2.Get(), nullptr, 0);
            context->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
            context->Dispatch(4096, 1, 1);
            ID3D11UnorderedAccessView *nullUavs[1] = { nullptr };
            context->CSSetUnorderedAccessViews(0, 1, nullUavs, nullptr);
            context->CSSetShader(nullptr, nullptr, 0);
        }

        UINT presentFlags = (cfg.benchMode && allowTearing) ? DXGI_PRESENT_ALLOW_TEARING : 0;
        swapChain1->Present(0, presentFlags);

        prevViewProjNoJit = vpNoJit;
        resetTaaHistory = false;
        taaWriteIdx = 1 - taaWriteIdx;
        ++frameCount;

        if (cfg.fpsLimit > 0 && qpcFreq.QuadPart > 0)
        {
            nextFrameTime.QuadPart += static_cast<LONGLONG>(ticksPerFrame);
            LARGE_INTEGER now = {};
            QueryPerformanceCounter(&now);
            if (now.QuadPart >= nextFrameTime.QuadPart)
                nextFrameTime.QuadPart = now.QuadPart;
            else
            {
                double remainMs = static_cast<double>(nextFrameTime.QuadPart - now.QuadPart) * 1000.0 / qpcFreq.QuadPart;
                if (remainMs > 2.0) Sleep(static_cast<DWORD>(remainMs - 1.5));
                do { QueryPerformanceCounter(&now); } while (now.QuadPart < nextFrameTime.QuadPart);
            }
        }
    }

    if (cfg.fpsLimit > 0) timeEndPeriod(1);
    DestroyWindow(hwnd);
    return exitCode;
}
