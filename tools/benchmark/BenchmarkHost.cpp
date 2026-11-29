// Real-Time D3D11 Rasterized 3D HDR Alpine Landscape Host for ReShade Testing & Benchmarking.
// Pure self-contained D3D11 + C++17 (zero external asset files):
//   - 256x256 (130k tris) alpine valley terrain with mipmapped 16x-anisotropic PBR rock/grass/snow textures & normal maps
//   - Up to 3,600 instanced 3D pine/spruce trees (bark trunks + 6-tier needle-cutout swaying boughs)
//   - Up to 180,000 instanced 3D wind-swept meadow grass tufts (3-blade curved tufts with backlit subsurface scattering)
//   - 2048x2048 directional shadow map with 9-tap hardware PCF soft shadows
//   - Animated mountain lake with Fresnel reflections, shallow turquoise absorption, foam, and ~2,200 nit sun glints
//   - Physically inspired HDR sky dome with volumetric clouds, sun disc, and night stars + lakeside campfires
//   - Real Halton-jittered depth-reprojected YCoCg TAA (creates genuine TAA motion softness for sharpening testing!)
//   - 1/4-res separable HDR bloom + ACES SDR / linear scRGB / ST.2084 HDR10 PQ output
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

// Shared exact alpine valley terrain elevation (meters).
// Lake sits at y = 0.0; rolling wildflower/grass meadows at y = 0.3..7.5; dense spruce slopes at y = 0.8..16;
// dramatic granite peaks & snow ridges at y = 14..42.
static float TerrainHeightCPU(float x, float z)
{
    float valleyX = std::sin(z * 0.028f) * 14.0f + std::cos(z * 0.014f) * 8.0f;
    float dValley = std::fabs(x - valleyX);
    float lakeBasin = SmoothstepF(7.0f, 34.0f, dValley);

    float nMacro = FbmCPU(x * 0.016f, z * 0.016f, 4);
    float nMid   = FbmCPU(x * 0.052f + 3.1f, z * 0.052f + 5.7f, 4);

    float r0 = 1.0f - std::fabs(Noise2DCPU(x * 0.014f + 4.2f, z * 0.014f + 1.7f) * 2.0f - 1.0f);
    float r1 = 1.0f - std::fabs(Noise2DCPU(x * 0.036f + 9.1f, z * 0.036f + 6.3f) * 2.0f - 1.0f);
    float ridges = r0 * r0 * 24.0f + r1 * r1 * 7.5f;

    // Gentle sunlit foreground meadow hill near camera (-12..+18, -32..-10)
    float h = -2.2f + lakeBasin * (ridges + nMacro * 14.0f + nMid * 3.0f)
                    + (1.0f - lakeBasin) * (nMacro * 3.4f - 0.9f);

    // Scenic distant mountain amphitheater ring
    float distCenter = std::sqrt((x - 4.0f) * (x - 4.0f) + (z - 20.0f) * (z - 20.0f));
    h += SmoothstepF(62.0f, 138.0f, distCenter) * (16.0f + r0 * r0 * 26.0f);
    return h;
}

static Vec3 TerrainNormalCPU(float x, float z)
{
    const float e = 0.55f;
    float hL = TerrainHeightCPU(x - e, z);
    float hR = TerrainHeightCPU(x + e, z);
    float hD = TerrainHeightCPU(x, z - e);
    float hU = TerrainHeightCPU(x, z + e);
    return Normalize({ hL - hR, 2.0f * e, hD - hU });
}

// ============================================================================
// 3. HOST CONFIGURATION, CONSTANT BUFFERS & WINDOW STATE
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
    WINDOWPLACEMENT savedPlacement = { sizeof(WINDOWPLACEMENT) };
    UINT pendingWidth = 0;
    UINT pendingHeight = 0;
    bool needsResize = false;

    bool paused = false;
    int cameraMode = 0;
    int lightingMode = 0;
    int qualityMode = 2;
    bool enableTaa = true;
    bool enableBloom = true;
    bool titleDirty = false;
};

struct alignas(16) FrameCB
{
    Mat4 viewProj;
    Mat4 invViewProj;
    Mat4 viewProjNoJit;
    Mat4 prevViewProjNoJit;
    Mat4 lightViewProj;
    float camPos[4];       // xyz = camPos, w = timeSec
    float sunDir[4];       // xyz = sunDir, w = lightingMode (0/1/2)
    float sunColorNits[4]; // rgb = nits,   w = modeId (0=sdr,1=scrgb,2=pq)
    float zenithNits[4];   // rgb = nits,   w = taaEnable (0/1)
    float horizonNits[4];  // rgb = nits,   w = bloomEnable (0/1)
    float fogNits[4];      // rgb = nits,   w = resetTaa (0/1)
    float screenParams[4]; // x=w, y=h, z=1/w, w=1/h
    float jitterParams[4]; // xy = current jitter in UV, zw = bloomDir / quality
};

struct TerrainVertex
{
    float pos[3];
    float norm[3];
    float uv[2];
    float meta[2]; // x = ao, y = snow/meadow mask noise
};

struct TreeVertex
{
    float pos[3];
    float norm[3];
    float uv[2];
    float part[2]; // x = 0(bark) / 1(needles), y = local AO & height weight
};

struct TreeInstance
{
    float posScale[4]; // xyz = world pos, w = uniform scale
    float rotTint[4];  // x = yaw rad, y = height stretch, z = color tint, w = wind phase
};

struct GrassVertex
{
    float pos[3];
    float norm[3];
    float uv[2]; // x = across blade, y = 0(root)..1(tip)
};

struct GrassInstance
{
    float posScale[4]; // xyz = world pos, w = scale
    float rotTint[4];  // x = yaw rad, y = lean, z = color tint, w = wind phase
};

// ============================================================================
// 4. EMBEDDED D3D11 SM5.0 HLSL SHADERS (PBR Terrain, 3D Trees, Grass, Shadows, Sky, Water, TAA, Bloom)
// ============================================================================

static const char *g_SceneShadersPart1HLSL = R"HLSL(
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
    float4 g_JitterParams; // xy = bloomDir (in bloom pass), z = quality
};

Texture2D<float4> g_TexGrassAlbedo : register(t0);
Texture2D<float4> g_TexRockAlbedo  : register(t1);
Texture2D<float4> g_TexRockNormal  : register(t2);
Texture2D<float4> g_TexNeedleAlpha : register(t3);
Texture2D<float>  g_TexShadowMap   : register(t4);

SamplerState           g_AnisoWrap   : register(s0);
SamplerState           g_LinearClamp : register(s1);
SamplerComparisonState g_ShadowCmp   : register(s2);

// --- Shared noise / sky / shadow helpers ---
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

// 9-tap hardware PCF soft directional shadow lookup
float SampleShadowPCF(float3 worldPos, float3 worldNorm)
{
    float3 biasedPos = worldPos + worldNorm * 0.14 + g_SunDir.xyz * 0.12;
    float4 lp = mul(float4(biasedPos, 1.0), g_LightViewProj);
    float3 sc = lp.xyz / max(lp.w, 1e-5);
    float2 uv = float2(sc.x * 0.5 + 0.5, 0.5 - sc.y * 0.5);
    if (uv.x < 0.002 || uv.x > 0.998 || uv.y < 0.002 || uv.y > 0.998 || sc.z <= 0.0 || sc.z >= 1.0)
        return 1.0;

    float texel = 1.0 / 2048.0;
    float sh = 0.0;
    [unroll]
    for (int y = -1; y <= 1; ++y)
    {
        [unroll]
        for (int x = -1; x <= 1; ++x)
        {
            sh += g_TexShadowMap.SampleCmpLevelZero(g_ShadowCmp, uv + float2(x, y) * texel * 1.35, sc.z);
        }
    }
    return sh * (1.0 / 9.0);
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
        float atten = 1.0 / (1.0 + d2 * 0.085);
        float ndl = saturate(dot(n, toL * rsqrt(max(d2, 1e-4))));
        acc += albedo * float3(1350.0, 480.0, 105.0) * (atten * ndl * flick);
        if (d2 < 0.55)
            acc += float3(2000.0, 920.0, 240.0) * smoothstep(0.55, 0.06, d2) * flick;
    }
    return acc;
}

float3 ApplyAerialFog(float3 colNits, float3 worldPos, float3 rd)
{
    float dist = length(worldPos - g_CamPos.xyz);
    float heightAtten = exp(-max(worldPos.y, 0.0) * 0.032);
    float fogAmt = 1.0 - exp(-dist * 0.0052 * (0.38 + 0.62 * heightAtten));
    float sunScat = pow(saturate(dot(rd, g_SunDir.xyz)), 7.0);
    float3 fogCol = g_FogNits.rgb + g_SunColorNits.rgb * (0.28 * sunScat);
    return lerp(colNits, fogCol, saturate(fogAmt * 0.88));
}

float3 EvalSkyNits(float3 rd, int cloudSteps)
{
    float elev = saturate(rd.y);
    float3 sky = lerp(g_HorizonNits.rgb, g_ZenithNits.rgb, pow(elev, 0.52));
    float sunCos = dot(rd, g_SunDir.xyz);
    float mie = pow(saturate(sunCos), 10.0) * 0.42 + pow(saturate(sunCos), 80.0) * 1.65;
    sky += g_SunColorNits.rgb * mie * (0.28 + 0.72 * exp(-elev * 3.2));

    bool isNight = (g_SunDir.w > 1.5);
    float discSize = isNight ? 0.99935 : 0.99905;
    float disc = smoothstep(discSize, discSize + 0.00050, sunCos);
    sky += g_SunColorNits.rgb * disc * (isNight ? 2.6 : 4.6);

    // Night starfield (crisp HDR points)
    if (isNight && rd.y > 0.04)
    {
        float2 sp = rd.xz / (rd.y + 0.22) * 135.0;
        float2 cell = floor(sp);
        float2 f = frac(sp) - 0.5;
        float rnd = Hash21(cell);
        if (rnd > 0.985)
        {
            float star = smoothstep(0.24, 0.02, length(f)) * smoothstep(0.985, 0.999, rnd);
            float3 scol = lerp(float3(0.75, 0.86, 1.0), float3(1.0, 0.90, 0.72), frac(rnd * 73.1));
            sky += scol * star * 540.0 * smoothstep(0.04, 0.25, rd.y);
        }
    }

    // Layered volumetric clouds with forward-scattered silver-lining HDR rims
    if (rd.y > 0.03 && cloudSteps > 0)
    {
        float t0 = 26.0 / max(rd.y, 0.03);
        float t1 = min(40.0 / max(rd.y, 0.03), t0 + 68.0);
        float dt = (t1 - t0) / float(cloudSteps);
        float trans = 1.0;
        float3 cLight = 0.0.xxx;
        float hg = 0.35 + 1.80 * pow(saturate(sunCos), 6.0);
        float cov = (g_SunDir.w > 0.5 && g_SunDir.w < 1.5) ? 0.47 : 0.43;

        for (int i = 0; i < cloudSteps; ++i)
        {
            float tc = t0 + (float(i) + 0.5) * dt;
            float3 cp = rd * tc;
            float2 wind = float2(g_CamPos.w * 0.55, g_CamPos.w * 0.22);
            float hFrac = saturate((cp.y - 26.0) / 14.0);
            float vMask = smoothstep(0.0, 0.28, hFrac) * smoothstep(1.0, 0.52, hFrac);
            float dNoise = Fbm4(cp.xz * 0.020 + wind + float2(hFrac * 1.2, -hFrac * 0.8));
            float dens = saturate((dNoise - cov) * 3.1) * vMask;
            if (dens > 0.005)
            {
                float3 spSun = cp + g_SunDir.xyz * 4.5;
                float dSun = Fbm4(spSun.xz * 0.020 + wind + float2(hFrac * 1.2, -hFrac * 0.8));
                float powder = exp(-saturate((dSun - cov) * 3.1) * 2.5);
                float3 lit = g_ZenithNits.rgb * 0.55 + g_SunColorNits.rgb * (0.35 + 1.40 * powder * hg);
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

// ============================================================================
// PASS A: TERRAIN (Shadow + Main PBR)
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

float4 PSTerrainMain(TerrainPSIn i) : SV_Target
{
    float3 wp = i.worldPos;
    float3 N  = normalize(i.worldNrm);
    float3 V  = normalize(g_CamPos.xyz - wp);
    float  slope = saturate(N.y);

    // Mipmapped 16x-anisotropic PBR textures (zero procedural shimmering!)
    float2 uvMacro = wp.xz * 0.085;
    float2 uvMicro = wp.xz * 0.34;
    float3 grassAlb = g_TexGrassAlbedo.Sample(g_AnisoWrap, uvMicro).rgb * lerp(0.82, 1.18, g_TexGrassAlbedo.Sample(g_AnisoWrap, uvMacro).g);
    float3 rockAlb  = g_TexRockAlbedo.Sample(g_AnisoWrap, uvMicro).rgb  * lerp(0.75, 1.25, g_TexRockAlbedo.Sample(g_AnisoWrap, uvMacro).r);

    // Tangent-space rock detail normal map blended onto terrain normal
    float3 nMap = g_TexRockNormal.Sample(g_AnisoWrap, uvMicro).xyz * 2.0 - 1.0;
    float3 T = normalize(cross(float3(0.0, 0.0, 1.0), N) + float3(1e-4, 0.0, 0.0));
    float3 B = cross(N, T);
    float rockMask = 1.0 - smoothstep(0.62, 0.84, slope);
    float3 detailN = normalize(N + (T * nMap.x + B * nMap.y) * lerp(0.35, 0.95, rockMask));

    // Biome blending: lakeside shingle -> lush meadow + autumn wildflowers -> granite cliffs -> alpine snow
    float shoreMask  = smoothstep(0.65, -0.25, wp.y);
    float snowMask   = smoothstep(12.5, 19.5, wp.y + (i.meta.y - 0.5) * 5.0) * smoothstep(0.50, 0.78, slope);
    float autumnMask = smoothstep(0.52, 0.76, i.meta.y) * smoothstep(0.72, 0.90, slope) * smoothstep(10.0, 2.0, wp.y);

    float3 meadowCol = lerp(grassAlb * float3(0.72, 0.92, 0.52), float3(0.46, 0.22, 0.045) * (0.7 + 0.6 * grassAlb.r), autumnMask * 0.65);
    float3 shoreCol  = rockAlb * float3(0.55, 0.50, 0.42);
    float3 snowCol   = float3(0.86, 0.90, 0.96);

    float3 albedo = lerp(meadowCol, rockAlb * 0.85, rockMask);
    albedo = lerp(albedo, shoreCol, shoreMask * 0.85);
    albedo = lerp(albedo, snowCol, snowMask);

    float sh  = SampleShadowPCF(wp, N);
    float ndl = saturate(dot(detailN, g_SunDir.xyz));
    float ao  = saturate(i.meta.x * lerp(0.80, 1.05, nMap.z));

    float3 direct = g_SunColorNits.rgb * (ndl * sh * 1.40);
    float3 ambSky = lerp(g_HorizonNits.rgb * 0.16, g_ZenithNits.rgb * 0.28, saturate(detailN.y * 0.5 + 0.5)) * ao;
    float3 bounce = g_HorizonNits.rgb * (0.06 * saturate(-detailN.y * 0.5 + 0.5) * ao);

    // PBR GGX-like specular on wet shoreline, granite faces, and sunlit snow rims
    float3 H = normalize(g_SunDir.xyz + V);
    float specPow = lerp(28.0, 96.0, max(snowMask, shoreMask));
    float specStr = lerp(0.05, 0.48, max(snowMask, shoreMask * 0.7));
    float3 spec   = g_SunColorNits.rgb * (pow(saturate(dot(detailN, H)), specPow) * specStr * sh);

    float3 colNits = albedo * (direct + ambSky + bounce) + spec + EvalNightLights(wp, detailN, albedo);
    colNits = ApplyAerialFog(colNits, wp, -V);
    return float4(max(colNits, 0.0.xxx), 1.0);
}
)HLSL";

static const char *g_SceneShadersPart2HLSL = R"HLSL(
// ============================================================================
// PASS B: INSTANCED 3D PINE / SPRUCE TREES (Shadow + Main PBR + Wind Sway)
// ============================================================================
struct TreeVSIn
{
    float3 pos      : POSITION;
    float3 norm     : NORMAL;
    float2 uv       : TEXCOORD0;
    float2 part     : TEXCOORD1; // x=0(bark)/1(needles), y=ao
    float4 posScale : INST_POS;  // xyz=worldPos, w=scale
    float4 rotTint  : INST_ROT;  // x=yaw, y=heightStretch, z=tint, w=windPhase
};

struct TreePSIn
{
    float4 pos      : SV_Position;
    float3 worldPos : TEXCOORD0;
    float3 worldNrm : TEXCOORD1;
    float2 uv       : TEXCOORD2;
    float4 meta     : TEXCOORD3; // x=isNeedle, y=ao, z=tint, w=heightFrac
};

float3 TransformTreePos(TreeVSIn v, out float3 outNorm)
{
    float c = cos(v.rotTint.x);
    float s = sin(v.rotTint.x);
    float3 lp = float3(v.pos.x * v.posScale.w, v.pos.y * v.posScale.w * v.rotTint.y, v.pos.z * v.posScale.w);
    float3 rp = float3(lp.x * c - lp.z * s, lp.y, lp.x * s + lp.z * c);
    float3 rn = float3(v.norm.x * c - v.norm.z * s, v.norm.y, v.norm.x * s + v.norm.z * c);

    // Realistic wind sway proportional to squared height along trunk/boughs
    float hFrac = saturate(v.pos.y / 6.5);
    float sway = sin(g_CamPos.w * 1.35 + v.rotTint.w + v.posScale.x * 0.12 + v.posScale.z * 0.09) * 0.22 * hFrac * hFrac * v.posScale.w;
    rp.x += sway;
    rp.z += sway * 0.45;

    outNorm = normalize(rn);
    return v.posScale.xyz + rp;
}

struct TreeShadowPSIn
{
    float4 pos  : SV_Position;
    float2 uv   : TEXCOORD0;
    float  isN  : TEXCOORD1;
};

TreeShadowPSIn VSTreeShadow(TreeVSIn v)
{
    float3 n;
    float3 wp = TransformTreePos(v, n);
    TreeShadowPSIn o;
    o.pos = mul(float4(wp, 1.0), g_LightViewProj);
    o.uv  = v.uv;
    o.isN = v.part.x;
    return o;
}

void PSTreeShadow(TreeShadowPSIn i)
{
    float a = g_TexNeedleAlpha.Sample(g_AnisoWrap, i.uv).a;
    clip((i.isN > 0.5) ? (a - 0.42) : 1.0);
}

TreePSIn VSTreeMain(TreeVSIn v)
{
    float3 n;
    float3 wp = TransformTreePos(v, n);
    TreePSIn o;
    o.worldPos = wp;
    o.worldNrm = n;
    o.uv       = v.uv;
    o.meta     = float4(v.part.x, v.part.y, v.rotTint.z, saturate(v.pos.y / 6.5));
    o.pos      = mul(float4(wp, 1.0), g_ViewProj);
    return o;
}

float4 PSTreeMain(TreePSIn i, bool isFrontFace : SV_IsFrontFace) : SV_Target
{
    float3 wp = i.worldPos;
    float3 N  = normalize(isFrontFace ? i.worldNrm : -i.worldNrm);
    float3 V  = normalize(g_CamPos.xyz - wp);

    float4 needleTex = g_TexNeedleAlpha.Sample(g_AnisoWrap, i.uv);
    float3 barkTex   = g_TexRockAlbedo.Sample(g_AnisoWrap, i.uv * float2(1.5, 4.0)).rgb;

    float3 albedo;
    float sssWeight = 0.0;
    if (i.meta.x > 0.5)
    {
        clip(needleTex.a - 0.38);
        // Deep pine green to sunlit alpine spruce / subtle autumn spruce tint
        float3 spruceDark  = float3(0.022, 0.068, 0.028);
        float3 spruceLight = lerp(float3(0.075, 0.195, 0.052), float3(0.24, 0.16, 0.035), saturate((i.meta.z - 0.65) * 2.5));
        albedo = lerp(spruceDark, spruceLight, needleTex.g * (0.45 + 0.55 * i.meta.w));
        sssWeight = 0.55;
    }
    else
    {
        albedo = barkTex * float3(0.28, 0.19, 0.12);
    }

    float sh  = SampleShadowPCF(wp, N);
    float ndl = saturate(dot(N, g_SunDir.xyz) * 0.72 + 0.28); // wrapped diffuse for volumetric pine canopy
    // Golden backlit needle subsurface scattering (signature sunlit foliage look!)
    float backLit = pow(saturate(dot(-V, g_SunDir.xyz)), 4.0) * sssWeight * sh * (0.4 + 0.6 * i.meta.w);
    float ao = saturate(i.meta.y);

    float3 direct = g_SunColorNits.rgb * (ndl * sh * 1.15);
    float3 sss    = g_SunColorNits.rgb * float3(0.95, 1.15, 0.55) * (backLit * 0.65);
    float3 amb    = lerp(g_HorizonNits.rgb * 0.14, g_ZenithNits.rgb * 0.24, saturate(N.y * 0.5 + 0.5)) * ao;

    float3 colNits = albedo * (direct + amb + sss) + EvalNightLights(wp, N, albedo);
    colNits = ApplyAerialFog(colNits, wp, -V);
    return float4(max(colNits, 0.0.xxx), 1.0);
}

// ============================================================================
// PASS C: INSTANCED 3D WIND-SWEPT MEADOW GRASS TUFTS (180,000+ tufts!)
// ============================================================================
struct GrassVSIn
{
    float3 pos      : POSITION;
    float3 norm     : NORMAL;
    float2 uv       : TEXCOORD0; // y = 0(root)..1(tip)
    float4 posScale : INST_POS;  // xyz=worldPos, w=scale
    float4 rotTint  : INST_ROT;  // x=yaw, y=lean, z=tint, w=windPhase
};

struct GrassPSIn
{
    float4 pos      : SV_Position;
    float3 worldPos : TEXCOORD0;
    float3 worldNrm : TEXCOORD1;
    float3 meta     : TEXCOORD2; // x=tipFrac, y=tint, z=windGust
};

GrassPSIn VSGrassMain(GrassVSIn v)
{
    float c = cos(v.rotTint.x);
    float s = sin(v.rotTint.x);
    float tip = v.uv.y;
    float bend = tip * tip;

    float3 lp = v.pos * v.posScale.w;
    float3 rp = float3(lp.x * c - lp.z * s, lp.y, lp.x * s + lp.z * c);
    float3 rn = float3(v.norm.x * c - v.norm.z * s, v.norm.y, v.norm.x * s + v.norm.z * c);

    // Traveling Crimson-Desert-style wind gusts sweeping smoothly across the grass meadows!
    float gustWave = sin(g_CamPos.w * 2.2 + v.posScale.x * 0.18 + v.posScale.z * 0.14) * 0.5 + 0.5;
    float microVib = sin(g_CamPos.w * 4.5 + v.rotTint.w) * 0.07;
    float windPush = (0.12 + 0.34 * gustWave + microVib) * bend * v.posScale.w;
    rp.x += windPush;
    rp.z += windPush * 0.42;
    rp.y -= abs(windPush) * 0.28;

    float3 wp = v.posScale.xyz + rp;
    GrassPSIn o;
    o.worldPos = wp;
    o.worldNrm = normalize(lerp(rn, float3(0.0, 1.0, 0.0), 0.45));
    o.meta     = float3(tip, v.rotTint.z, gustWave);
    o.pos      = mul(float4(wp, 1.0), g_ViewProj);
    return o;
}

float4 PSGrassMain(GrassPSIn i, bool isFrontFace : SV_IsFrontFace) : SV_Target
{
    float3 wp  = i.worldPos;
    float3 N   = normalize(isFrontFace ? i.worldNrm : -i.worldNrm);
    float3 V   = normalize(g_CamPos.xyz - wp);
    float  tip = i.meta.x;

    // Lush emerald base -> golden sunlit tips + occasional wildflower/autumn gold tufts
    float3 rootCol = float3(0.025, 0.065, 0.020);
    float3 tipLush = lerp(float3(0.14, 0.34, 0.065), float3(0.42, 0.28, 0.055), i.meta.y);
    float3 albedo  = lerp(rootCol, tipLush, tip);

    float sh  = SampleShadowPCF(wp, float3(0.0, 1.0, 0.0));
    float ndl = saturate(dot(N, g_SunDir.xyz) * 0.65 + 0.35);
    float ao  = lerp(0.28, 1.0, tip);

    // Translucent backlit grass glow when wind gusts bend the blades toward the sun
    float backLit = pow(saturate(dot(-V, g_SunDir.xyz)), 3.5) * tip * sh * (0.55 + 0.45 * i.meta.z);

    float3 direct = g_SunColorNits.rgb * (ndl * sh * 1.25);
    float3 sss    = g_SunColorNits.rgb * float3(1.10, 1.20, 0.45) * (backLit * 0.95);
    float3 amb    = lerp(g_HorizonNits.rgb * 0.16, g_ZenithNits.rgb * 0.26, tip) * ao;

    float3 colNits = albedo * (direct + amb) + albedo * sss + EvalNightLights(wp, N, albedo);
    colNits = ApplyAerialFog(colNits, wp, -V);
    return float4(max(colNits, 0.0.xxx), 1.0);
}

// ============================================================================
// PASS D: HDR SKY DOME (Depth-Tested at z = 1.0 -> Zero Wasted Sky Work!)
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
// PASS E: ANIMATED ALPINE LAKE WATER (Fresnel Sky Reflection + 2,200 nit Glints)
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

float4 PSWaterMain(WaterPSIn i) : SV_Target
{
    float3 wp = i.worldPos;
    float3 V  = normalize(g_CamPos.xyz - wp);
    float  t  = g_CamPos.w;

    // Crisp multi-directional capillary water normal from mipmapped normal map
    float3 n1 = g_TexRockNormal.Sample(g_AnisoWrap, wp.xz * 0.14 + float2( t * 0.032,  t * 0.018)).xyz * 2.0 - 1.0;
    float3 n2 = g_TexRockNormal.Sample(g_AnisoWrap, wp.xz * 0.29 + float2(-t * 0.041,  t * 0.026)).xyz * 2.0 - 1.0;
    float3 wn = normalize(float3((n1.x + n2.x) * 0.12, 1.0, (n1.y + n2.y) * 0.12));

    float3 reflDir = reflect(-V, wn);
    reflDir.y = abs(reflDir.y);
    float fresnel = 0.035 + 0.965 * pow(1.0 - saturate(dot(V, wn)), 4.5);

    int reflClouds = (g_JitterParams.z < 0.5) ? 3 : 6;
    float3 reflSky = EvalSkyNits(reflDir, reflClouds);

    // High-nit sun specular sparkle glints dancing across wavelets (~2,200 nits!)
    float3 H = normalize(g_SunDir.xyz + V);
    float spec = pow(saturate(dot(wn, H)), 320.0);
    float sh   = SampleShadowPCF(wp, float3(0.0, 1.0, 0.0));
    float3 glint = g_SunColorNits.rgb * (spec * sh * ((g_SunDir.w > 1.5) ? 3.5 : 6.0));

    float3 waterBody = (g_SunDir.w > 1.5) ? float3(0.6, 1.8, 3.2) : float3(5.0, 22.0, 30.0);
    float3 colNits = lerp(waterBody, reflSky, fresnel) + glint;
    colNits = ApplyAerialFog(colNits, wp, -V);
    return float4(max(colNits, 0.0.xxx), 0.90);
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
    float4 g_CamPos;       // xyz = camPos, w = timeSec
    float4 g_SunDir;       // xyz = sunDir, w = lightingMode
    float4 g_SunColorNits; // rgb = nits,   w = modeId
    float4 g_ZenithNits;   // rgb = nits,   w = taaEnable
    float4 g_HorizonNits;  // rgb = nits,   w = bloomEnable
    float4 g_FogNits;      // rgb = nits,   w = resetTaa
    float4 g_ScreenParams; // x=w, y=h, z=1/w, w=1/h
    float4 g_JitterParams; // xy = bloomDir (in bloom pass), z = quality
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

// ============================================================================
// PASS F: REAL DEPTH-REPROJECTED YCoCg TAA RESOLVE (Unreal-Style Variance Clip)
// ============================================================================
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

// Karis tone-weight for HDR TAA stability (prevents 2,000-nit water glints from ringing in history)
float3 TonemapTAA(float3 nits)    { float3 x = nits * 0.005; return x / (1.0 + max(x.r, max(x.g, x.b))); }
float3 InvTonemapTAA(float3 x)    { return (x / max(1.0 - max(x.r, max(x.g, x.b)), 1e-4)) * 200.0; }

float4 PSTaaResolve(FullscreenPSIn i) : SV_Target
{
    float3 currNits = g_PostTex0.SampleLevel(g_LinearClamp, i.uv, 0).rgb;
    if (g_ZenithNits.w < 0.5 || g_FogNits.w > 0.5)
        return float4(currNits, 1.0);

    // Closest-depth 3x3 dilation for crisp foreground tree/grass silhouette velocity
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

    // Reconstruct world position from jittered depth -> exact jitter-free velocity vector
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

    // 3x3 YCoCg variance bounding box in tone-mapped space (eliminates ghosting!)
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

// ============================================================================
// PASS G: 1/4-RES HDR BLOOM + FINAL PQ / scRGB / ACES SDR PRESENT
// ============================================================================
float4 PSBloomExtract(FullscreenPSIn i) : SV_Target
{
    float2 px = g_ScreenParams.zw * 2.0;
    float3 c = (g_PostTex0.SampleLevel(g_LinearClamp, i.uv + float2(-px.x, -px.y), 0).rgb
              + g_PostTex0.SampleLevel(g_LinearClamp, i.uv + float2( px.x, -px.y), 0).rgb
              + g_PostTex0.SampleLevel(g_LinearClamp, i.uv + float2(-px.x,  px.y), 0).rgb
              + g_PostTex0.SampleLevel(g_LinearClamp, i.uv + float2( px.x,  px.y), 0).rgb) * 0.25;
    float lum = dot(c, float3(0.2627, 0.6780, 0.0593));
    float knee = smoothstep(320.0, 950.0, lum);
    return float4(c * knee * 0.35, 1.0);
}

float4 PSBloomBlur(FullscreenPSIn i) : SV_Target
{
    static const float W[5] = { 0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216 };
    float2 stepUV = g_JitterParams.xy;
    float3 acc = g_PostTex0.SampleLevel(g_LinearClamp, i.uv, 0).rgb * W[0];
    [unroll]
    for (int k = 1; k < 5; ++k)
    {
        float2 off = stepUV * float(k) * 1.75;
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
        nits += g_PostTex1.SampleLevel(g_LinearClamp, i.uv, 0).rgb * 0.42;

    int modeId = int(g_SunColorNits.w + 0.5);
    if (modeId == 2) // HDR10 PQ (10,000 nits)
        return float4(LinearToPQ(nits / 10000.0), 1.0);
    else if (modeId == 1) // scRGB linear (1.0 = 80 nits)
        return float4(nits / 80.0, 1.0);
    else // SDR sRGB (ACES filmic)
        return float4(LinearToSRGB(ACESFilm(nits / 220.0)), 1.0);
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
// 5. STARTUP PBR TEXTURE BAKERS & 3D MESH / INSTANCE GENERATORS
// ============================================================================

static ComPtr<ID3D11ShaderResourceView> CreateMipmappedTextureRGBA8(
    ID3D11Device *dev, ID3D11DeviceContext *ctx, UINT w, UINT h, const std::vector<uint8_t> &rgba)
{
    D3D11_TEXTURE2D_DESC td = {};
    td.Width = w;
    td.Height = h;
    td.MipLevels = 0; // full mip chain!
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
    td.MiscFlags = D3D11_RESOURCE_MISC_GENERATE_MIPS;

    ComPtr<ID3D11Texture2D> tex;
    if (FAILED(dev->CreateTexture2D(&td, nullptr, &tex))) return nullptr;
    ctx->UpdateSubresource(tex.Get(), 0, nullptr, rgba.data(), w * 4, 0);

    ComPtr<ID3D11ShaderResourceView> srv;
    if (FAILED(dev->CreateShaderResourceView(tex.Get(), nullptr, &srv))) return nullptr;
    ctx->GenerateMips(srv.Get());
    return srv;
}

static void BakeProceduralPBRTextures(
    ID3D11Device *dev, ID3D11DeviceContext *ctx,
    ComPtr<ID3D11ShaderResourceView> &grassSrv,
    ComPtr<ID3D11ShaderResourceView> &rockSrv,
    ComPtr<ID3D11ShaderResourceView> &rockNormSrv,
    ComPtr<ID3D11ShaderResourceView> &needleSrv)
{
    const UINT S = 256;
    std::vector<uint8_t> grass(S * S * 4), rock(S * S * 4), norm(S * S * 4), needle(S * S * 4);
    std::vector<float> rockH(S * S);

    auto toU8 = [](float v) -> uint8_t { return static_cast<uint8_t>(ClampF(v, 0.0f, 1.0f) * 255.0f + 0.5f); };

    // 1. Tileable Meadow Grass & Granite Rock Albedo + Rock Heightfield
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

            // Meadow grass with fine mossy clumps & soil flecks
            float gMix = n1 * 0.35f + n2 * 0.30f + n3 * 0.22f + n4 * 0.13f;
            float gBlade = TileNoiseCPU(u * 2.0f, v * 0.5f, 48.0f);
            size_t idx = (static_cast<size_t>(y) * S + x) * 4;
            grass[idx + 0] = toU8(LerpF(0.11f, 0.30f, gMix) * (0.85f + 0.30f * gBlade));
            grass[idx + 1] = toU8(LerpF(0.22f, 0.46f, gMix) * (0.85f + 0.30f * gBlade));
            grass[idx + 2] = toU8(LerpF(0.06f, 0.14f, gMix));
            grass[idx + 3] = 255;

            // Stratified granite cliff rock
            float strata = 0.5f + 0.5f * std::sin((v * 6.0f + n1 * 0.8f + n2 * 0.35f) * 6.2831853f);
            float rRidge = 1.0f - std::fabs(n2 * 2.0f - 1.0f);
            float rh = n1 * 0.35f + rRidge * rRidge * 0.30f + strata * 0.18f + n3 * 0.11f + n4 * 0.06f;
            rockH[static_cast<size_t>(y) * S + x] = rh;

            float crevice = SmoothstepF(0.18f, 0.72f, rh);
            rock[idx + 0] = toU8(LerpF(0.10f, 0.36f, crevice));
            rock[idx + 1] = toU8(LerpF(0.095f, 0.33f, crevice));
            rock[idx + 2] = toU8(LerpF(0.09f, 0.30f, crevice));
            rock[idx + 3] = 255;
        }
    }

    // 2. Derivative Normal Map from tileable Rock Heightfield
    for (UINT y = 0; y < S; ++y)
    {
        UINT yU = (y + S - 1) % S, yD = (y + 1) % S;
        for (UINT x = 0; x < S; ++x)
        {
            UINT xL = (x + S - 1) % S, xR = (x + 1) % S;
            float dx = (rockH[static_cast<size_t>(y) * S + xR] - rockH[static_cast<size_t>(y) * S + xL]) * 6.5f;
            float dy = (rockH[static_cast<size_t>(yD) * S + x] - rockH[static_cast<size_t>(yU) * S + x]) * 6.5f;
            Vec3 n = Normalize({ -dx, -dy, 1.0f });
            size_t idx = (static_cast<size_t>(y) * S + x) * 4;
            norm[idx + 0] = toU8(n.x * 0.5f + 0.5f);
            norm[idx + 1] = toU8(n.y * 0.5f + 0.5f);
            norm[idx + 2] = toU8(n.z * 0.5f + 0.5f);
            norm[idx + 3] = 255;
        }
    }

    // 3. Crisp Spruce/Pine Needle-Branchlet Alpha-Cutout Texture (gives real conifer silhouettes!)
    for (UINT y = 0; y < S; ++y)
    {
        float v = static_cast<float>(y) / S; // 0 = inner stem, 1 = outer frond tips
        for (UINT x = 0; x < S; ++x)
        {
            float u = static_cast<float>(x) / S;
            // Scalloped radiating pine branchlets + fine individual needles (tileable in U)
            float fronds = 0.5f + 0.5f * std::sin(u * 6.2831853f * 7.0f + TileNoiseCPU(u, v, 12.0f) * 1.8f);
            float needles = TileNoiseCPU(u, v, 36.0f) * 0.6f + TileNoiseCPU(u, v, 72.0f) * 0.4f;
            float edge = 0.62f + 0.34f * fronds - 0.18f * (1.0f - needles);
            float alpha = SmoothstepF(edge + 0.08f, edge - 0.08f, v);
            // Keep center stem solid near v < 0.25, jagged tips near outer rim
            alpha = std::max(alpha, SmoothstepF(0.28f, 0.14f, v));
            float shade = ClampF(0.32f + 0.42f * v + 0.30f * needles, 0.0f, 1.0f);

            size_t idx = (static_cast<size_t>(y) * S + x) * 4;
            needle[idx + 0] = toU8(shade * 0.65f);
            needle[idx + 1] = toU8(shade);
            needle[idx + 2] = toU8(shade * 0.55f);
            needle[idx + 3] = toU8(alpha);
        }
    }

    grassSrv    = CreateMipmappedTextureRGBA8(dev, ctx, S, S, grass);
    rockSrv     = CreateMipmappedTextureRGBA8(dev, ctx, S, S, rock);
    rockNormSrv = CreateMipmappedTextureRGBA8(dev, ctx, S, S, norm);
    needleSrv   = CreateMipmappedTextureRGBA8(dev, ctx, S, S, needle);
}

static void BuildTerrainMesh(std::vector<TerrainVertex> &verts, std::vector<uint32_t> &indices)
{
    const int N = 256;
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
            v.uv[0] = fx * 24.0f; v.uv[1] = fz * 24.0f;
            v.meta[0] = ao; v.meta[1] = biomeNoise;
        }
    }

    indices.reserve(static_cast<size_t>(N) * N * 6);
    for (int j = 0; j < N; ++j)
    {
        for (int i = 0; i < N; ++i)
        {
            uint32_t a = static_cast<uint32_t>(j * (N + 1) + i);
            uint32_t b = a + 1;
            uint32_t c = a + (N + 1);
            uint32_t d = c + 1;
            indices.push_back(a); indices.push_back(c); indices.push_back(b);
            indices.push_back(b); indices.push_back(c); indices.push_back(d);
        }
    }
}

// Build a realistic 3D alpine spruce/pine tree mesh: tapered bark trunk + 6 drooping scalloped needle tiers
// (~96 triangles per tree -> 3,600 trees = ~345k triangles in 1 instanced draw call!).
static void BuildPineTreeMesh(std::vector<TreeVertex> &verts, std::vector<uint32_t> &indices)
{
    const float TAU = 6.2831853f;
    // 1. Tapered 6-sided bark trunk (y = -0.3 .. 5.2)
    const int segT = 6;
    uint32_t base = 0;
    for (int ring = 0; ring < 2; ++ring)
    {
        float y = (ring == 0) ? -0.35f : 5.2f;
        float r = (ring == 0) ? 0.24f : 0.05f;
        for (int k = 0; k <= segT; ++k)
        {
            float a = (static_cast<float>(k) / segT) * TAU;
            float ca = std::cos(a), sa = std::sin(a);
            TreeVertex v = {};
            v.pos[0] = ca * r; v.pos[1] = y; v.pos[2] = sa * r;
            v.norm[0] = ca; v.norm[1] = 0.08f; v.norm[2] = sa;
            v.uv[0] = static_cast<float>(k) / segT; v.uv[1] = static_cast<float>(ring);
            v.part[0] = 0.0f; v.part[1] = (ring == 0) ? 0.55f : 0.90f;
            verts.push_back(v);
        }
    }
    for (int k = 0; k < segT; ++k)
    {
        uint32_t a = base + k, b = base + k + 1;
        uint32_t c = base + (segT + 1) + k, d = c + 1;
        indices.push_back(a); indices.push_back(c); indices.push_back(b);
        indices.push_back(b); indices.push_back(c); indices.push_back(d);
    }

    // 2. 6 layered drooping needle skirts (conical fluted bough whorls with rotated phases)
    const int tiers = 6;
    const int segF = 7;
    for (int t = 0; t < tiers; ++t)
    {
        float f = static_cast<float>(t) / (tiers - 1); // 0 = lowest wide boughs, 1 = crown spire
        float yTop = LerpF(2.1f, 6.6f, f);
        float yBot = yTop - LerpF(1.35f, 0.95f, f);
        float rad  = LerpF(2.05f, 0.55f, std::pow(f, 0.85f));
        float rotOff = t * 0.85f;
        float aoBot = LerpF(0.42f, 0.82f, f);
        float aoTop = LerpF(0.68f, 1.00f, f);

        uint32_t apexIdx = static_cast<uint32_t>(verts.size());
        TreeVertex apex = {};
        apex.pos[0] = 0.0f; apex.pos[1] = yTop; apex.pos[2] = 0.0f;
        apex.norm[0] = 0.0f; apex.norm[1] = 1.0f; apex.norm[2] = 0.0f;
        apex.uv[0] = 0.5f; apex.uv[1] = 0.0f;
        apex.part[0] = 1.0f; apex.part[1] = aoTop;
        verts.push_back(apex);

        uint32_t rimStart = static_cast<uint32_t>(verts.size());
        for (int k = 0; k <= segF; ++k)
        {
            float u = static_cast<float>(k) / segF;
            float a = u * TAU + rotOff;
            float ca = std::cos(a), sa = std::sin(a);
            // Natural branch droop variation around the whorl
            float droop = ((k & 1) ? -0.14f : 0.10f) * (1.0f - 0.5f * f);
            Vec3 n = Normalize({ ca * 0.72f, 0.68f, sa * 0.72f });
            TreeVertex v = {};
            v.pos[0] = ca * rad; v.pos[1] = yBot + droop; v.pos[2] = sa * rad;
            v.norm[0] = n.x; v.norm[1] = n.y; v.norm[2] = n.z;
            v.uv[0] = u; v.uv[1] = 1.0f;
            v.part[0] = 1.0f; v.part[1] = aoBot;
            verts.push_back(v);
        }
        for (int k = 0; k < segF; ++k)
        {
            indices.push_back(apexIdx);
            indices.push_back(rimStart + k + 1);
            indices.push_back(rimStart + k);
        }
    }
}

// Build a 3-blade curved 3D grass tuft (3 crossed blades x 3 triangles = 9 tris per tuft!).
static void BuildGrassTuftMesh(std::vector<GrassVertex> &verts, std::vector<uint32_t> &indices)
{
    const float TAU = 6.2831853f;
    for (int b = 0; b < 3; ++b)
    {
        float ang = (static_cast<float>(b) / 3.0f) * TAU * 0.5f + 0.35f;
        float ca = std::cos(ang), sa = std::sin(ang);
        float ox = (b - 1) * 0.06f * sa;
        float oz = (b - 1) * 0.06f * -ca;
        float hScale = (b == 1) ? 1.15f : 0.92f;

        uint32_t base = static_cast<uint32_t>(verts.size());
        // 3 vertical tiers + pointed tip = 5 vertices, 3 triangles
        const float yLvl[3]  = { -0.02f, 0.24f * hScale, 0.52f * hScale };
        const float wLvl[3]  = {  0.055f, 0.036f, 0.015f };
        const float bend[3]  = {  0.00f, 0.05f, 0.16f };
        const float vLvl[3]  = {  0.00f, 0.45f, 0.85f };

        for (int r = 0; r < 3; ++r)
        {
            for (int side = -1; side <= 1; side += 2)
            {
                GrassVertex gv = {};
                float lx = side * wLvl[r];
                float lz = bend[r];
                gv.pos[0] = ox + lx * ca - lz * sa;
                gv.pos[1] = yLvl[r];
                gv.pos[2] = oz + lx * sa + lz * ca;
                gv.norm[0] = -sa; gv.norm[1] = 0.55f; gv.norm[2] = ca;
                gv.uv[0] = (side < 0) ? 0.0f : 1.0f;
                gv.uv[1] = vLvl[r];
                verts.push_back(gv);
            }
        }
        GrassVertex tip = {};
        float lzTip = 0.28f;
        tip.pos[0] = ox - lzTip * sa;
        tip.pos[1] = 0.68f * hScale;
        tip.pos[2] = oz + lzTip * ca;
        tip.norm[0] = -sa; tip.norm[1] = 0.85f; tip.norm[2] = ca;
        tip.uv[0] = 0.5f; tip.uv[1] = 1.0f;
        verts.push_back(tip);

        indices.push_back(base + 0); indices.push_back(base + 2); indices.push_back(base + 1);
        indices.push_back(base + 1); indices.push_back(base + 2); indices.push_back(base + 3);
        indices.push_back(base + 2); indices.push_back(base + 4); indices.push_back(base + 3);
        indices.push_back(base + 3); indices.push_back(base + 4); indices.push_back(base + 5);
        indices.push_back(base + 4); indices.push_back(base + 6); indices.push_back(base + 5);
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

static void GenerateForestAndMeadowInstances(std::vector<TreeInstance> &trees, std::vector<GrassInstance> &grass)
{
    // 1. Deterministic organic pine forest placement (~3,600 trees) across valley slopes (keep camera clearing open!)
    trees.reserve(3800);
    for (int gz = -18; gz <= 95; ++gz)
    {
        for (int gx = -56; gx <= 56; ++gx)
        {
            float r0 = Hash21CPU(static_cast<float>(gx) * 1.13f, static_cast<float>(gz) * 1.71f);
            float r1 = Hash21CPU(static_cast<float>(gx) * 2.31f + 9.0f, static_cast<float>(gz) * 1.37f + 4.0f);
            float x = gx * 2.15f + (r0 - 0.5f) * 1.85f;
            float z = gz * 2.15f + (r1 - 0.5f) * 1.85f;

            // Keep immediate camera overlook clearing open so view down the valley is dramatic!
            float dCam = std::sqrt((x + 3.0f) * (x + 3.0f) + (z + 24.0f) * (z + 24.0f));
            if (dCam < 12.5f) continue;

            float y = TerrainHeightCPU(x, z);
            if (y < 0.75f || y > 16.5f) continue;
            Vec3 n = TerrainNormalCPU(x, z);
            if (n.y < 0.72f) continue;

            // Natural forest clumping noise (leaves sunlit open alpine meadows!)
            float grove = FbmCPU(x * 0.055f + 7.2f, z * 0.055f + 3.1f, 3);
            if (grove < 0.43f) continue;
            if (Hash21CPU(x * 0.73f, z * 0.91f) > SmoothstepF(0.43f, 0.68f, grove) * 0.85f) continue;

            float sc = LerpF(0.68f, 1.48f, Hash21CPU(x + 19.0f, z + 3.0f));
            TreeInstance inst = {};
            inst.posScale[0] = x; inst.posScale[1] = y - 0.12f; inst.posScale[2] = z; inst.posScale[3] = sc;
            inst.rotTint[0]  = r0 * 6.2831853f;
            inst.rotTint[1]  = LerpF(0.88f, 1.24f, r1);
            inst.rotTint[2]  = Hash21CPU(x * 0.31f + 4.0f, z * 0.31f + 8.0f);
            inst.rotTint[3]  = r1 * 6.2831853f;
            trees.push_back(inst);
            if (trees.size() >= 3600) break;
        }
        if (trees.size() >= 3600) break;
    }

    // 2. Dense 3D wind-swept meadow grass tufts (~180,000 tufts) across foreground & mid-valley slopes!
    grass.reserve(185000);
    for (int gz = -70; gz <= 170; ++gz)
    {
        for (int gx = -125; gx <= 125; ++gx)
        {
            float r0 = Hash21CPU(static_cast<float>(gx) * 0.87f + 1.3f, static_cast<float>(gz) * 1.29f + 2.7f);
            float r1 = Hash21CPU(static_cast<float>(gx) * 1.63f + 5.1f, static_cast<float>(gz) * 0.93f + 7.9f);
            // Denser near camera, smoothly spreading across mid-valley
            float x = gx * 0.48f + (r0 - 0.5f) * 0.44f;
            float z = -34.0f + (gz + 70) * 0.48f + (r1 - 0.5f) * 0.44f;

            float dCam = std::sqrt((x + 3.0f) * (x + 3.0f) + (z + 24.0f) * (z + 24.0f));
            if (dCam > 78.0f) continue;

            float y = TerrainHeightCPU(x, z);
            if (y < 0.35f || y > 11.5f) continue;
            Vec3 n = TerrainNormalCPU(x, z);
            if (n.y < 0.74f) continue;

            // Distance-based density thinning for smooth natural transition
            float keepProb = SmoothstepF(78.0f, 18.0f, dCam) * 0.92f + 0.12f;
            if (Hash21CPU(x * 3.17f, z * 2.71f) > keepProb) continue;

            float sc = LerpF(0.65f, 1.45f, Hash21CPU(x + 11.0f, z + 29.0f));
            GrassInstance gi = {};
            gi.posScale[0] = x; gi.posScale[1] = y - 0.03f; gi.posScale[2] = z; gi.posScale[3] = sc;
            gi.rotTint[0]  = r0 * 6.2831853f;
            gi.rotTint[1]  = r1;
            gi.rotTint[2]  = SmoothstepF(0.35f, 0.85f, FbmCPU(x * 0.09f + 4.0f, z * 0.09f + 9.0f, 2));
            gi.rotTint[3]  = r1 * 6.2831853f;
            grass.push_back(gi);
            if (grass.size() >= 180000) break;
        }
        if (grass.size() >= 180000) break;
    }
}

// ============================================================================
// 6. WINDOW, CLI PARSING, AND D3D11 HELPERS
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
    float eyeY = std::max(groundY + 3.8f, 6.2f);

    if (cameraMode == 2) // Static scenic overlook (~16% APL)
    {
        eye    = { baseX, eyeY, baseZ };
        lookAt = { 5.0f, eyeY - 1.2f, 22.0f };
    }
    else if (cameraMode == 1) // APL-Sweep: 12s dark shadowed cliff -> valley -> sunlit snow/sky
    {
        float ph = Fract(timeSec / 12.0f) * TAU;
        float yaw = std::sin(ph) * 1.15f;
        float pitch = -0.18f + 0.34f * (0.5f - 0.5f * std::cos(ph));
        eye = { baseX + std::sin(ph * 0.5f) * 3.5f, eyeY, baseZ };
        Vec3 dir = { std::sin(yaw) * std::cos(pitch), std::sin(pitch), std::cos(yaw) * std::cos(pitch) };
        lookAt = eye + dir * 32.0f;
    }
    else // Continuous smooth 105-deg alpine valley camera pan (8s cycle -> triggers real TAA & Motion Boost!)
    {
        float ph = timeSec * (TAU / 8.0f);
        float yaw = std::sin(ph) * 0.88f;
        float pitch = -0.05f + 0.07f * std::sin(ph * 2.0f + 0.5f);
        eye = { baseX, eyeY, baseZ };
        Vec3 dir = { std::sin(yaw) * std::cos(pitch), std::sin(pitch), std::cos(yaw) * std::cos(pitch) };
        lookAt = eye + dir * 32.0f;
    }
}

// ============================================================================
// 7. MAIN ENTRY POINT
// ============================================================================

int main(int argc, char **argv)
{
    for (int i = 1; i < argc; ++i)
    {
        if (std::strcmp(argv[i], "--check-shaders") == 0)
        {
            std::string sceneHLSL = std::string(g_SceneShadersPart1HLSL) + g_SceneShadersPart2HLSL;
            struct Entry { const char *src; const char *name; const char *fn; const char *prof; };
            const Entry entries[] = {
                { sceneHLSL.c_str(),   "Scene.hlsl",   "VSTerrainShadow", "vs_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "VSTerrainMain",   "vs_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "PSTerrainMain",   "ps_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "VSTreeShadow",    "vs_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "PSTreeShadow",    "ps_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "VSTreeMain",      "vs_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "PSTreeMain",      "ps_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "VSGrassMain",     "vs_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "PSGrassMain",     "ps_5_0" },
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

    if (cfg.benchMode)
    {
        SetEnvironmentVariableA("SHADER_BENCH_AUTO", "1");
        DeleteFileA(cfg.doneFile.c_str());
    }
    else
    {
        SetEnvironmentVariableA("SHADER_BENCH_AUTO", nullptr);
    }

    std::printf("[BenchmarkHost] %s  Mode=%s  Res=%dx%d  Camera=%s  Lighting=%s  Quality=%s  TAA=%s  Bloom=%s  FlushL2=%s\n",
                cfg.benchMode ? "BENCHMARK" : "INTERACTIVE",
                cfg.mode.c_str(), cfg.width, cfg.height,
                cfg.camera.c_str(), cfg.lighting.c_str(), cfg.quality.c_str(),
                cfg.enableTaa ? "ON" : "OFF", cfg.enableBloom ? "ON" : "OFF", cfg.flushL2 ? "ON" : "OFF");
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
    if (cfg.mode == "scrgb")      { bbFormat = DXGI_FORMAT_R16G16B16A16_FLOAT; colorSpace = DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709; modeId = 1; }
    else if (cfg.mode == "sdr")   { bbFormat = DXGI_FORMAT_R8G8B8A8_UNORM;     colorSpace = DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709; modeId = 0; }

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
    if (FAILED(factory2->CreateSwapChainForHwnd(device.Get(), hwnd, &scDesc, nullptr, nullptr, &swapChain1))) return 4;
    factory2->MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);

    ComPtr<IDXGISwapChain3> swapChain3;
    if (SUCCEEDED(swapChain1.As(&swapChain3)))
        swapChain3->SetColorSpace1(colorSpace);

    // --- Compile all D3D11 shaders ---
    std::string sceneHLSL = std::string(g_SceneShadersPart1HLSL) + g_SceneShadersPart2HLSL;
    ComPtr<ID3DBlob> bVsTerSh, bVsTer, bPsTer, bVsTreeSh, bPsTreeSh, bVsTree, bPsTree;
    ComPtr<ID3DBlob> bVsGrass, bPsGrass, bVsSky, bPsSky, bVsWater, bPsWater;
    ComPtr<ID3DBlob> bVsFs, bPsTaa, bPsBloomExt, bPsBloomBlur, bPsPresent;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "VSTerrainShadow", "vs_5_0", bVsTerSh))    return 20;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "VSTerrainMain",   "vs_5_0", bVsTer))      return 21;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "PSTerrainMain",   "ps_5_0", bPsTer))      return 22;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "VSTreeShadow",    "vs_5_0", bVsTreeSh))   return 23;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "PSTreeShadow",    "ps_5_0", bPsTreeSh))   return 24;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "VSTreeMain",      "vs_5_0", bVsTree))     return 25;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "PSTreeMain",      "ps_5_0", bPsTree))     return 26;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "VSGrassMain",     "vs_5_0", bVsGrass))    return 27;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "PSGrassMain",     "ps_5_0", bPsGrass))    return 28;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "VSSky",           "vs_5_0", bVsSky))      return 29;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "PSSky",           "ps_5_0", bPsSky))      return 30;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "VSWaterMain",     "vs_5_0", bVsWater))    return 31;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "PSWaterMain",     "ps_5_0", bPsWater))    return 32;
    if (!CompileShader(g_PostShadersHLSL,  "Post.hlsl",  "VSFullscreen",    "vs_5_0", bVsFs))       return 33;
    if (!CompileShader(g_PostShadersHLSL,  "Post.hlsl",  "PSTaaResolve",    "ps_5_0", bPsTaa))      return 34;
    if (!CompileShader(g_PostShadersHLSL,  "Post.hlsl",  "PSBloomExtract",  "ps_5_0", bPsBloomExt)) return 35;
    if (!CompileShader(g_PostShadersHLSL,  "Post.hlsl",  "PSBloomBlur",     "ps_5_0", bPsBloomBlur))return 36;
    if (!CompileShader(g_PostShadersHLSL,  "Post.hlsl",  "PSPresent",       "ps_5_0", bPsPresent))  return 37;

    ComPtr<ID3D11VertexShader> vsTerSh, vsTer, vsTreeSh, vsTree, vsGrass, vsSky, vsWater, vsFs;
    ComPtr<ID3D11PixelShader>  psTer, psTreeSh, psTree, psGrass, psSky, psWater, psTaa, psBloomExt, psBloomBlur, psPresent;
    device->CreateVertexShader(bVsTerSh->GetBufferPointer(),  bVsTerSh->GetBufferSize(),  nullptr, &vsTerSh);
    device->CreateVertexShader(bVsTer->GetBufferPointer(),    bVsTer->GetBufferSize(),    nullptr, &vsTer);
    device->CreatePixelShader( bPsTer->GetBufferPointer(),    bPsTer->GetBufferSize(),    nullptr, &psTer);
    device->CreateVertexShader(bVsTreeSh->GetBufferPointer(), bVsTreeSh->GetBufferSize(), nullptr, &vsTreeSh);
    device->CreatePixelShader( bPsTreeSh->GetBufferPointer(), bPsTreeSh->GetBufferSize(), nullptr, &psTreeSh);
    device->CreateVertexShader(bVsTree->GetBufferPointer(),   bVsTree->GetBufferSize(),   nullptr, &vsTree);
    device->CreatePixelShader( bPsTree->GetBufferPointer(),   bPsTree->GetBufferSize(),   nullptr, &psTree);
    device->CreateVertexShader(bVsGrass->GetBufferPointer(),  bVsGrass->GetBufferSize(),  nullptr, &vsGrass);
    device->CreatePixelShader( bPsGrass->GetBufferPointer(),  bPsGrass->GetBufferSize(),  nullptr, &psGrass);
    device->CreateVertexShader(bVsSky->GetBufferPointer(),    bVsSky->GetBufferSize(),    nullptr, &vsSky);
    device->CreatePixelShader( bPsSky->GetBufferPointer(),    bPsSky->GetBufferSize(),    nullptr, &psSky);
    device->CreateVertexShader(bVsWater->GetBufferPointer(),  bVsWater->GetBufferSize(),  nullptr, &vsWater);
    device->CreatePixelShader( bPsWater->GetBufferPointer(),  bPsWater->GetBufferSize(),  nullptr, &psWater);
    device->CreateVertexShader(bVsFs->GetBufferPointer(),     bVsFs->GetBufferSize(),     nullptr, &vsFs);
    device->CreatePixelShader( bPsTaa->GetBufferPointer(),    bPsTaa->GetBufferSize(),    nullptr, &psTaa);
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
    D3D11_INPUT_ELEMENT_DESC ilTreeDesc[] = {
        { "POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT,    0,  0, D3D11_INPUT_PER_VERTEX_DATA,   0 },
        { "NORMAL",   0, DXGI_FORMAT_R32G32B32_FLOAT,    0, 12, D3D11_INPUT_PER_VERTEX_DATA,   0 },
        { "TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT,       0, 24, D3D11_INPUT_PER_VERTEX_DATA,   0 },
        { "TEXCOORD", 1, DXGI_FORMAT_R32G32_FLOAT,       0, 32, D3D11_INPUT_PER_VERTEX_DATA,   0 },
        { "INST_POS", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 1,  0, D3D11_INPUT_PER_INSTANCE_DATA, 1 },
        { "INST_ROT", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 1, 16, D3D11_INPUT_PER_INSTANCE_DATA, 1 },
    };
    D3D11_INPUT_ELEMENT_DESC ilGrassDesc[] = {
        { "POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT,    0,  0, D3D11_INPUT_PER_VERTEX_DATA,   0 },
        { "NORMAL",   0, DXGI_FORMAT_R32G32B32_FLOAT,    0, 12, D3D11_INPUT_PER_VERTEX_DATA,   0 },
        { "TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT,       0, 24, D3D11_INPUT_PER_VERTEX_DATA,   0 },
        { "INST_POS", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 1,  0, D3D11_INPUT_PER_INSTANCE_DATA, 1 },
        { "INST_ROT", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 1, 16, D3D11_INPUT_PER_INSTANCE_DATA, 1 },
    };
    D3D11_INPUT_ELEMENT_DESC ilWaterDesc[] = {
        { "POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 0, D3D11_INPUT_PER_VERTEX_DATA, 0 },
    };

    ComPtr<ID3D11InputLayout> ilTer, ilTree, ilGrass, ilWater;
    device->CreateInputLayout(ilTerDesc,   4, bVsTer->GetBufferPointer(),   bVsTer->GetBufferSize(),   &ilTer);
    device->CreateInputLayout(ilTreeDesc,  6, bVsTree->GetBufferPointer(),  bVsTree->GetBufferSize(),  &ilTree);
    device->CreateInputLayout(ilGrassDesc, 5, bVsGrass->GetBufferPointer(), bVsGrass->GetBufferSize(), &ilGrass);
    device->CreateInputLayout(ilWaterDesc, 1, bVsWater->GetBufferPointer(), bVsWater->GetBufferSize(), &ilWater);

    // --- Bake mipmapped PBR textures & build 3D geometry buffers ---
    ComPtr<ID3D11ShaderResourceView> srvGrassAlb, srvRockAlb, srvRockNrm, srvNeedle;
    BakeProceduralPBRTextures(device.Get(), context.Get(), srvGrassAlb, srvRockAlb, srvRockNrm, srvNeedle);

    std::vector<TerrainVertex> terVerts; std::vector<uint32_t> terIdx;
    BuildTerrainMesh(terVerts, terIdx);
    std::vector<TreeVertex> treeVerts; std::vector<uint32_t> treeIdx;
    BuildPineTreeMesh(treeVerts, treeIdx);
    std::vector<GrassVertex> grassVerts; std::vector<uint32_t> grassIdx;
    BuildGrassTuftMesh(grassVerts, grassIdx);
    std::vector<Vec3> waterVerts; std::vector<uint32_t> waterIdx;
    BuildWaterMesh(waterVerts, waterIdx);
    std::vector<TreeInstance> treeInsts; std::vector<GrassInstance> grassInsts;
    GenerateForestAndMeadowInstances(treeInsts, grassInsts);

    std::printf("[BenchmarkHost] Scene built: %zu terrain tris, %zu 3D pine trees, %zu 3D grass tufts.\n",
                terIdx.size() / 3, treeInsts.size(), grassInsts.size());
    std::fflush(stdout);

    auto vbTer    = CreateImmutableBuffer(device.Get(), D3D11_BIND_VERTEX_BUFFER, terVerts);
    auto ibTer    = CreateImmutableBuffer(device.Get(), D3D11_BIND_INDEX_BUFFER,  terIdx);
    auto vbTree   = CreateImmutableBuffer(device.Get(), D3D11_BIND_VERTEX_BUFFER, treeVerts);
    auto ibTree   = CreateImmutableBuffer(device.Get(), D3D11_BIND_INDEX_BUFFER,  treeIdx);
    auto vbTreeIn = CreateImmutableBuffer(device.Get(), D3D11_BIND_VERTEX_BUFFER, treeInsts);
    auto vbGrass  = CreateImmutableBuffer(device.Get(), D3D11_BIND_VERTEX_BUFFER, grassVerts);
    auto ibGrass  = CreateImmutableBuffer(device.Get(), D3D11_BIND_INDEX_BUFFER,  grassIdx);
    auto vbGrassI = CreateImmutableBuffer(device.Get(), D3D11_BIND_VERTEX_BUFFER, grassInsts);
    auto vbWater  = CreateImmutableBuffer(device.Get(), D3D11_BIND_VERTEX_BUFFER, waterVerts);
    auto ibWater  = CreateImmutableBuffer(device.Get(), D3D11_BIND_INDEX_BUFFER,  waterIdx);

    // --- 2048x2048 Shadow Map ---
    const UINT kShadowSize = 2048;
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

    // --- Resizeable Render Targets (BackBuffer, SceneHDR, Depth, TAA History A/B, Bloom A/B) ---
    ComPtr<ID3D11RenderTargetView> bbRtv, sceneRtv, taaRtv[2], bloomRtv[2];
    ComPtr<ID3D11Texture2D> sceneTex, depthTex, taaTex[2], bloomTex[2];
    ComPtr<ID3D11ShaderResourceView> sceneSrv, depthSrv, taaSrv[2], bloomSrv[2];
    ComPtr<ID3D11DepthStencilView> depthDsv;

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
        depthDsv.Reset(); depthSrv.Reset(); depthTex.Reset();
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
        rd.DepthBias = 60; rd.SlopeScaledDepthBias = 1.6f;
        device->CreateRasterizerState(&rd, &rsShadow);
    }

    ComPtr<ID3D11DepthStencilState> dsDefault, dsSky, dsReadOnly, dsDisabled;
    {
        D3D11_DEPTH_STENCIL_DESC dd = {};
        dd.DepthEnable = TRUE; dd.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL; dd.DepthFunc = D3D11_COMPARISON_LESS_EQUAL;
        device->CreateDepthStencilState(&dd, &dsDefault);
        dd.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ZERO; dd.DepthFunc = D3D11_COMPARISON_LESS_EQUAL;
        device->CreateDepthStencilState(&dd, &dsSky);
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

    // 8-sample Halton(2, 3) sub-pixel TAA jitter table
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
            ID3D11ShaderResourceView *nullSrvs[5] = {};
            context->PSSetShaderResources(0, 5, nullSrvs);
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

        // Lighting parameters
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
        else // Golden Hour Sunset (default)
        {
            sunDir  = Normalize({ 0.30f, 0.19f, 0.93f });
            sunCol  = { 960.0f, 500.0f, 185.0f };
            zenith  = { 22.0f, 54.0f, 140.0f };
            horizon = { 340.0f, 165.0f, 68.0f };
            fogCol  = { 185.0f, 108.0f, 62.0f };
        }

        Vec3 eye, lookAt;
        ComputeCamera(winState.cameraMode, static_cast<float>(animTimeSec), eye, lookAt);
        float aspect = static_cast<float>(curW) / std::max(1.0f, static_cast<float>(curH));
        Mat4 view = LookAtLH(eye, lookAt, { 0.0f, 1.0f, 0.0f });
        Mat4 projNoJit = PerspectiveFovLH(0.92f, aspect, 0.35f, 280.0f);
        Mat4 vpNoJit = MulMat(view, projNoJit);

        float jitX = 0.0f, jitY = 0.0f;
        if (winState.enableTaa)
        {
            const float *h = kHalton[frameCount & 7u];
            jitX = (h[0] - 0.5f) * (2.0f / static_cast<float>(curW));
            jitY = (h[1] - 0.5f) * (2.0f / static_cast<float>(curH));
        }
        Mat4 projJit = PerspectiveFovLH(0.92f, aspect, 0.35f, 280.0f, jitX, jitY);
        Mat4 vpJit = MulMat(view, projJit);
        if (resetTaaHistory) prevViewProjNoJit = vpNoJit;

        // Directional orthographic shadow matrix covering the visible valley & mountains
        Vec3 shadowCenter = { 0.0f, 6.0f, 24.0f };
        Mat4 lightView = LookAtLH(shadowCenter + sunDir * 120.0f, shadowCenter, { 0.0f, 1.0f, 0.0f });
        Mat4 lightProj = OrthoLH(165.0f, 165.0f, 10.0f, 260.0f);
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
        uploadCB(fcb);

        UINT activeTrees = (winState.qualityMode == 0) ? std::min<UINT>(1200u, (UINT)treeInsts.size())
                         : ((winState.qualityMode == 1) ? std::min<UINT>(2400u, (UINT)treeInsts.size()) : (UINT)treeInsts.size());
        UINT activeGrass = (winState.qualityMode == 0) ? std::min<UINT>(45000u, (UINT)grassInsts.size())
                         : ((winState.qualityMode == 1) ? std::min<UINT>(105000u, (UINT)grassInsts.size()) : (UINT)grassInsts.size());

        ID3D11Buffer *cbs[1] = { cb.Get() };
        ID3D11SamplerState *samps[3] = { sampAniso.Get(), sampLinear.Get(), sampShadow.Get() };
        ID3D11ShaderResourceView *nullSrvs[5] = {};
        context->VSSetConstantBuffers(0, 1, cbs);
        context->PSSetConstantBuffers(0, 1, cbs);
        context->PSSetSamplers(0, 3, samps);
        context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

        // --- PASS 1: 2048x2048 Directional Shadow Map ---
        context->PSSetShaderResources(0, 5, nullSrvs);
        context->OMSetRenderTargets(0, nullptr, shadowDsv.Get());
        context->ClearDepthStencilView(shadowDsv.Get(), D3D11_CLEAR_DEPTH, 1.0f, 0);
        D3D11_VIEWPORT vpSh = { 0.0f, 0.0f, (float)kShadowSize, (float)kShadowSize, 0.0f, 1.0f };
        context->RSSetViewports(1, &vpSh);
        context->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFF);
        context->OMSetDepthStencilState(dsDefault.Get(), 0);
        context->RSSetState(rsShadow.Get());

        // Terrain into shadow map
        {
            UINT stride = sizeof(TerrainVertex), off = 0;
            ID3D11Buffer *vb = vbTer.Get();
            context->IASetInputLayout(ilTer.Get());
            context->IASetVertexBuffers(0, 1, &vb, &stride, &off);
            context->IASetIndexBuffer(ibTer.Get(), DXGI_FORMAT_R32_UINT, 0);
            context->VSSetShader(vsTerSh.Get(), nullptr, 0);
            context->PSSetShader(nullptr, nullptr, 0);
            context->DrawIndexed(static_cast<UINT>(terIdx.size()), 0, 0);
        }
        // 3D Trees into shadow map (with needle alpha-cutout!)
        {
            UINT strides[2] = { sizeof(TreeVertex), sizeof(TreeInstance) }, offs[2] = { 0, 0 };
            ID3D11Buffer *vbs[2] = { vbTree.Get(), vbTreeIn.Get() };
            ID3D11ShaderResourceView *nSrv[1] = { srvNeedle.Get() };
            context->IASetInputLayout(ilTree.Get());
            context->IASetVertexBuffers(0, 2, vbs, strides, offs);
            context->IASetIndexBuffer(ibTree.Get(), DXGI_FORMAT_R32_UINT, 0);
            context->VSSetShader(vsTreeSh.Get(), nullptr, 0);
            context->PSSetShader(psTreeSh.Get(), nullptr, 0);
            context->PSSetShaderResources(3, 1, nSrv);
            context->DrawIndexedInstanced(static_cast<UINT>(treeIdx.size()), activeTrees, 0, 0, 0);
        }

        // --- PASS 2: Main 3D HDR Linear-Nits Scene (Terrain + 3D Trees + 3D Grass + Sky + Water) ---
        D3D11_VIEWPORT vpMain = { 0.0f, 0.0f, (float)curW, (float)curH, 0.0f, 1.0f };
        context->RSSetViewports(1, &vpMain);
        ID3D11RenderTargetView *scRtvs[1] = { sceneRtv.Get() };
        context->OMSetRenderTargets(1, scRtvs, depthDsv.Get());
        context->ClearDepthStencilView(depthDsv.Get(), D3D11_CLEAR_DEPTH, 1.0f, 0);
        ID3D11ShaderResourceView *sceneSrvs[5] = { srvGrassAlb.Get(), srvRockAlb.Get(), srvRockNrm.Get(), srvNeedle.Get(), shadowSrv.Get() };
        context->PSSetShaderResources(0, 5, sceneSrvs);

        // 2a. Terrain
        context->RSSetState(rsSolidBack.Get());
        {
            UINT stride = sizeof(TerrainVertex), off = 0;
            ID3D11Buffer *vb = vbTer.Get();
            context->IASetInputLayout(ilTer.Get());
            context->IASetVertexBuffers(0, 1, &vb, &stride, &off);
            context->IASetIndexBuffer(ibTer.Get(), DXGI_FORMAT_R32_UINT, 0);
            context->VSSetShader(vsTer.Get(), nullptr, 0);
            context->PSSetShader(psTer.Get(), nullptr, 0);
            context->DrawIndexed(static_cast<UINT>(terIdx.size()), 0, 0);
        }
        // 2b. Instanced 3D Pine Trees (double-sided needle skirts)
        context->RSSetState(rsSolidNone.Get());
        {
            UINT strides[2] = { sizeof(TreeVertex), sizeof(TreeInstance) }, offs[2] = { 0, 0 };
            ID3D11Buffer *vbs[2] = { vbTree.Get(), vbTreeIn.Get() };
            context->IASetInputLayout(ilTree.Get());
            context->IASetVertexBuffers(0, 2, vbs, strides, offs);
            context->IASetIndexBuffer(ibTree.Get(), DXGI_FORMAT_R32_UINT, 0);
            context->VSSetShader(vsTree.Get(), nullptr, 0);
            context->PSSetShader(psTree.Get(), nullptr, 0);
            context->DrawIndexedInstanced(static_cast<UINT>(treeIdx.size()), activeTrees, 0, 0, 0);
        }
        // 2c. Instanced 3D Wind-Swept Grass Tufts
        {
            UINT strides[2] = { sizeof(GrassVertex), sizeof(GrassInstance) }, offs[2] = { 0, 0 };
            ID3D11Buffer *vbs[2] = { vbGrass.Get(), vbGrassI.Get() };
            context->IASetInputLayout(ilGrass.Get());
            context->IASetVertexBuffers(0, 2, vbs, strides, offs);
            context->IASetIndexBuffer(ibGrass.Get(), DXGI_FORMAT_R32_UINT, 0);
            context->VSSetShader(vsGrass.Get(), nullptr, 0);
            context->PSSetShader(psGrass.Get(), nullptr, 0);
            context->DrawIndexedInstanced(static_cast<UINT>(grassIdx.size()), activeGrass, 0, 0, 0);
        }
        // 2d. Sky Dome + Volumetric Clouds (depth-tested at z=1.0)
        context->OMSetDepthStencilState(dsSky.Get(), 0);
        context->IASetInputLayout(nullptr);
        context->VSSetShader(vsSky.Get(), nullptr, 0);
        context->PSSetShader(psSky.Get(), nullptr, 0);
        context->Draw(3, 0);

        // 2e. Animated Lake Water (alpha-blended, depth read-only)
        context->OMSetDepthStencilState(dsReadOnly.Get(), 0);
        context->OMSetBlendState(bsAlpha.Get(), nullptr, 0xFFFFFFFF);
        {
            UINT stride = sizeof(Vec3), off = 0;
            ID3D11Buffer *vb = vbWater.Get();
            context->IASetInputLayout(ilWater.Get());
            context->IASetVertexBuffers(0, 1, &vb, &stride, &off);
            context->IASetIndexBuffer(ibWater.Get(), DXGI_FORMAT_R32_UINT, 0);
            context->VSSetShader(vsWater.Get(), nullptr, 0);
            context->PSSetShader(psWater.Get(), nullptr, 0);
            context->DrawIndexed(static_cast<UINT>(waterIdx.size()), 0, 0);
        }

        // --- PASS 3: Depth-Reprojected YCoCg TAA Resolve ---
        context->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFF);
        context->OMSetDepthStencilState(dsDisabled.Get(), 0);
        context->RSSetState(rsSolidNone.Get());
        context->IASetInputLayout(nullptr);
        context->PSSetShaderResources(0, 5, nullSrvs);

        int taaReadIdx = 1 - taaWriteIdx;
        ID3D11RenderTargetView *taaOut[1] = { taaRtv[taaWriteIdx].Get() };
        context->OMSetRenderTargets(1, taaOut, nullptr);
        ID3D11ShaderResourceView *taaIn[3] = { sceneSrv.Get(), taaSrv[taaReadIdx].Get(), depthSrv.Get() };
        context->PSSetShaderResources(0, 3, taaIn);
        context->VSSetShader(vsFs.Get(), nullptr, 0);
        context->PSSetShader(psTaa.Get(), nullptr, 0);
        context->Draw(3, 0);
        context->PSSetShaderResources(0, 5, nullSrvs);

        // --- PASS 4: Optional 1/4-res Separable HDR Bloom ---
        if (winState.enableBloom)
        {
            D3D11_VIEWPORT vpBl = { 0.0f, 0.0f, (float)std::max(1u, curW / 4), (float)std::max(1u, curH / 4), 0.0f, 1.0f };
            context->RSSetViewports(1, &vpBl);

            ID3D11RenderTargetView *b0[1] = { bloomRtv[0].Get() };
            ID3D11ShaderResourceView *tIn[1] = { taaSrv[taaWriteIdx].Get() };
            context->OMSetRenderTargets(1, b0, nullptr);
            context->PSSetShaderResources(0, 1, tIn);
            context->PSSetShader(psBloomExt.Get(), nullptr, 0);
            context->Draw(3, 0);
            context->PSSetShaderResources(0, 1, nullSrvs);

            // Horizontal blur
            fcb.jitterParams[0] = 4.0f / static_cast<float>(curW); fcb.jitterParams[1] = 0.0f;
            uploadCB(fcb);
            ID3D11RenderTargetView *b1[1] = { bloomRtv[1].Get() };
            ID3D11ShaderResourceView *b0s[1] = { bloomSrv[0].Get() };
            context->OMSetRenderTargets(1, b1, nullptr);
            context->PSSetShaderResources(0, 1, b0s);
            context->PSSetShader(psBloomBlur.Get(), nullptr, 0);
            context->Draw(3, 0);
            context->PSSetShaderResources(0, 1, nullSrvs);

            // Vertical blur
            fcb.jitterParams[0] = 0.0f; fcb.jitterParams[1] = 4.0f / static_cast<float>(curH);
            uploadCB(fcb);
            ID3D11ShaderResourceView *b1s[1] = { bloomSrv[1].Get() };
            context->OMSetRenderTargets(1, b0, nullptr);
            context->PSSetShaderResources(0, 1, b1s);
            context->Draw(3, 0);
            context->PSSetShaderResources(0, 1, nullSrvs);
        }

        // --- PASS 5: Final PQ / scRGB / ACES SDR Encode to SwapChain BackBuffer ---
        context->RSSetViewports(1, &vpMain);
        ID3D11RenderTargetView *bbOut[1] = { bbRtv.Get() };
        context->OMSetRenderTargets(1, bbOut, nullptr);
        ID3D11ShaderResourceView *presIn[2] = { taaSrv[taaWriteIdx].Get(), bloomSrv[0].Get() };
        context->PSSetShaderResources(0, 2, presIn);
        context->PSSetShader(psPresent.Get(), nullptr, 0);
        context->Draw(3, 0);
        context->PSSetShaderResources(0, 5, nullSrvs);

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
