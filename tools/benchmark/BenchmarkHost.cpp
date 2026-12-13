// Real-time D3D11/D3D12 Alpine Lake HDR scene for ReShade benchmarking.
// Procedural terrain, architecture, plants, water and volumetric clouds.
// Native D3D12 optionally enables DXR 1.1 and NVIDIA Streamline.
//
// Interactive hotkeys (double-click without --bench):
//   Home = ReShade overlay | F11 = Fullscreen | Space = Freeze/Resume image | R = Restart scene
//   C = Camera (Figure-eight / Static)     | 1/2/3 = Sunset / Daylight / Night
//   T = Toggle real TAA | A = Toggle GTAO + Contact Shadows | B = Toggle Bloom | I = Toggle balloons
//
// Builds with: cl /nologo /O2 /EHsc /W3 /std:c++17 BenchmarkHost.cpp d3d11.lib dxgi.lib d3dcompiler.lib user32.lib winmm.lib

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include "BenchSceneSync.h"
#include "SceneGpuProfiler.h"
#include <timeapi.h>
#include <d3d11.h>
#include <dxgi1_5.h>
#include <d3dcompiler.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <utility>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <string>
#include <thread>
#include <vector>

using Microsoft::WRL::ComPtr;
#include "ReferenceTest.h"
#include "LakeWaves.h"
#include "AlpineLighting.h"
#include "AlpineMaterials.h"
#define INSPECTION_ZOOM_HOST
#include "InspectionZoom.h"
#include "HdrImageReplay.h"

#ifdef BENCH_NATIVE_D3D12
#include "NativeD3D12.h"
#include "NativeD3D12RT.h"
#ifdef BENCH_DXR
#include "RtSelfTest.h"
#endif
#include "SceneGpuProfiler12.h"
// The original scene description is shared; native objects and command
// submission are implemented exclusively by the D3D12 backend.
#define ID3D11Device bench12::Device
#define ID3D11DeviceContext bench12::Context
#define ID3D11Texture2D bench12::Texture
#define ID3D11Buffer bench12::Buffer
#define ID3D11VertexShader bench12::Shader
#define ID3D11PixelShader bench12::Shader
#define ID3D11ComputeShader bench12::Shader
#define ID3D11ShaderResourceView bench12::View
#define ID3D11RenderTargetView bench12::View
#define ID3D11DepthStencilView bench12::View
#define ID3D11UnorderedAccessView bench12::View
#define ID3D11InputLayout bench12::Layout
#define ID3D11RasterizerState bench12::Raster
#define ID3D11DepthStencilState bench12::Depth
#define ID3D11BlendState bench12::Blend
#define ID3D11SamplerState bench12::Sampler
#define SceneGpuProfiler bench12::SceneProfiler
#define SaveReferenceNative bench12::saveNative
#define BENCH_BUFFER_ARG(x) (x).ReleaseAndGetAddressOf()
#else
#define BENCH_BUFFER_ARG(x) IID_PPV_ARGS(&(x))
#endif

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
// 2. DETERMINISTIC PROCEDURAL NOISE & ERODED ALPINE VALLEY + CRAGGY PEAKS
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

static float FrontMeadowMaskCPU(float x, float z)
{
    return SmoothstepF(22.0f, 68.0f, z) * (1.0f - SmoothstepF(40.0f, 82.0f, x));
}

// Connected left-hand range: keep the original massif and extend its
// ridgeline toward the outer edge and inner-left horizon. A smooth union
// joins the shoulders without seams, leaving the central valley unobstructed.
static float LeftMountainMaskCPU(float x, float z)
{
    auto lobe = [=](float cx, float cz, float rx, float rz) {
        float dx = (x-cx)/rx, dz = (z-cz)/rz;
        return 1.0f - SmoothstepF(0.0f, 1.0f, std::sqrt(dx*dx + dz*dz));
    };
    float main = lobe(-103.0f,112.0f,46.0f,58.0f);
    float outer = 0.85f*lobe(-125.0f,76.0f,46.0f,65.0f);
    float inner = 0.90f*lobe(-66.0f,166.0f,60.0f,78.0f);
    return 1.0f - (1.0f-main)*(1.0f-outer)*(1.0f-inner);
}

#include "AlpineScene.h"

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

    // Gentle sunlit meadow shelf right in front of the camera
    float dMeadow = std::sqrt((x + 2.0f) * (x + 2.0f) * 0.35f + (z + 18.0f) * (z + 18.0f));
    float meadowFlatten = SmoothstepF(22.0f, 7.0f, dMeadow);
    float meadowTarget = 2.6f + nMid * 1.4f - SmoothstepF(-14.0f, -2.0f, z) * 1.9f;
    h = LerpF(h, meadowTarget, meadowFlatten * 0.72f);

    // Dramatic eroded alpine mountain amphitheater with sharp granite arêtes, cliff gullies & rock strata!
    float distCenter = std::sqrt((x - 4.0f) * (x - 4.0f) + (z - 22.0f) * (z - 22.0f));
    float mtnMask = SmoothstepF(52.0f, 128.0f, distCenter);
    if (mtnMask > 0.001f)
    {
        // Multi-octave ridged multifractal granite crags & couloirs (eliminates smooth/flat mountain look!)
        float c1 = 1.0f - std::fabs(Noise2DCPU(x * 0.024f + 1.7f, z * 0.024f + 8.3f) * 2.0f - 1.0f);
        float c2 = 1.0f - std::fabs(Noise2DCPU(x * 0.062f + 6.1f, z * 0.062f + 2.9f) * 2.0f - 1.0f);
        float c3 = 1.0f - std::fabs(Noise2DCPU(x * 0.135f + 3.4f, z * 0.135f + 5.2f) * 2.0f - 1.0f);
        float crags = c1 * c1 * c1 * 28.0f + c2 * c2 * 9.5f + c3 * c3 * 3.2f;
        // Erosion gullies carving downward chutes into mountain flanks
        float gully = std::fabs(Noise2DCPU(x * 0.075f + nMacro * 2.2f, z * 0.075f + nMacro * 2.2f) * 2.0f - 1.0f);
        float baseRise = mtnMask * (16.0f + r0 * r0 * 24.0f + crags - (1.0f - gully) * 4.5f);
        // Subtle geological stepped rock cliff strata ledges
        float strata = std::sin((h + baseRise) * 0.72f + nMid * 3.4f) * 1.05f * mtnMask;
        // Open up the skyline without flattening the valley or changing lake level.
        h += 0.80f * (baseRise + strata);
    }

    // Camera faces +Z, so the negative-X ridge occupies the left skyline.
    // Replace that ridge with gently rolling foothills, preserving the lake
    // basin, foreground meadow and right-hand mountain. A broad smooth
    // transition avoids a visible cut or a cliff at the edge of the opening.
    float leftOpening = 1.0f - SmoothstepF(-30.0f, 8.0f, x);
    float cameraDist = std::sqrt((x + 3.0f) * (x + 3.0f) + (z + 24.0f) * (z + 24.0f));
    leftOpening *= SmoothstepF(18.0f, 45.0f, cameraDist);
    float foothill = 3.0f + std::max(h - 3.0f, 0.0f) * 0.10f;
    h = LerpF(h, std::min(h, foothill), leftOpening);
    // Replace the forward mountain mass with rounded, grass-covered hills.
    float frontMeadow = FrontMeadowMaskCPU(x, z);
    float hillNoise = FbmCPU(x * 0.023f + 11.0f, z * 0.023f + 19.0f, 3);
    float rolling = 2.0f + 10.0f * nMacro + 6.0f * hillNoise + 2.0f * nMid;
    float meadowHeight = -2.3f + (rolling + 2.3f) * lakeBasin;
    h = LerpF(h, std::min(h, meadowHeight), frontMeadow);
    // A low rolling shoulder on the left restores gentle elevation without
    // rebuilding a mountain or changing the lake basin and camera platform.
    float leftRise = leftOpening * lakeBasin * (1.0f - SmoothstepF(-12.0f, 0.0f, x));
    h += leftRise * (1.2f + 2.0f * hillNoise);

    // Keep the new mountain well behind the foreground and on the far left.
    // A rounded massif envelope with asymmetric ridged granite spurs,
    // erosion gullies and small strata gives a natural uneven silhouette.
    float leftMountain = LeftMountainMaskCPU(x, z);
    if (leftMountain > 0.0f)
    {
        float ridge = 1.0f - std::fabs(2.0f * Noise2DCPU(x*0.043f+17.3f,z*0.043f+8.1f)-1.0f);
        float crag = 1.0f - std::fabs(2.0f * Noise2DCPU(x*0.112f+4.7f,z*0.112f+9.4f)-1.0f);
        float erosion = std::fabs(2.0f * Noise2DCPU(x*0.079f+6.1f,z*0.079f+12.2f)-1.0f);
        float rise = 25.0f + 11.0f*ridge*ridge + 4.0f*crag*crag + 5.0f*nMacro - 3.5f*(1.0f-erosion);
        float strata = 0.65f*std::sin((h+rise*leftMountain)*0.81f+nMid*3.4f);
        h += leftMountain * lakeBasin * (rise + strata);
    }
    return alpine::shapeTerrain(x,z,h,nMacro,nMid);
}

static Vec3 TerrainNormalCPU(float x, float z)
{
    const float e = 0.38f;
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
    bool twilight = false;
    std::string mode = "pq";
    std::string dlss="off";
    uint32_t framegen=1;
    bool mfgUnlocker=false;
    std::string camera = "static";
    std::string lighting = "daylight";
    int width = 0;
    int height = 0;
    std::string doneFile = "bench_done.flag";
    int timeoutSec = 0;
    int fpsLimit = 120;
    float peakNits = 1300.0f;
    bool benchMode = false;
    bool referenceTest = false;
    unsigned ssaaSamples = 64;
    bool enableTaa = true;
    bool enableBloom = true;
    bool enableAo = true;
    bool flushL2 = false;
    bool enableBalloons = true;
    bool enableArtifactStress = false;
    bool stableArtifactStress = false; // opt-in inspection only; raw jitter is the test default
    bool legacyCloudMotion = false;
    bool legacyCloudShader = false;
    bool captureNativeFrame = false;
    bool twilightPreview = false;
    bool freezeAnimation = false, patterns = false, hdrStats = false, gpuProfile = false;
    bool fixedSceneStep = false;
    bool fullscreen = false;
    bool nativeReShade = false;
    int rtMode = 0; // 0=off, 2=high, 3=pathtraced
};

struct WindowState
{
    bool twilight = false;
    bool benchMode = false;
    bool streamline = false, dlss = false;
    bool fgActive = false, inspectionActive = false, renderedFrame = false;
    UINT renderWidth=0,renderHeight=0,outputWidth=0,outputHeight=0,fgMultiplier=1;
    bool fullscreenPending = false, fullscreenTarget = false;
    bool referenceTest = false;
    bool referenceReady = false;
    bool referenceCaptureRequested = false;
    int referenceView = 1; // 0=SSAA, 1=TAA, 2=difference
    bool isFullscreen = false;
    bool paused = false;
    bool freezeDirty = true; // scene settings changed: refresh paused snapshot
    bool patterns = false, hdrStats = false, gpuProfile = false;
    bool enableTaa = true;
    bool enableBloom = true;
    bool enableAo = true;
    int rtMode = 0;
    bool rtSupported = false;
    bool enableBalloons = true;
    bool enableArtifactStress = false;
    int cameraMode = 1;
    int lightingMode = 1;
    bool titleDirty = false;
    bool sceneResetPending = false;
    // Phase-indexed profiling is temporary, bounded and pointer-free.
    uint32_t bridgePhaseEpoch=0;
    ULONGLONG bridgePhaseDeadline=0;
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
    Mat4  lightViewProjNear;
    Mat4  lightViewProjFar;
    float camPos[4];
    float sunDir[4];
    float sunColorNits[4];
    float zenithNits[4];
    float horizonNits[4];
    float fogNits[4];
    float screenParams[4];
    float jitterParams[4];
    float sunScreen[4];
    float extraParams[4]; // x=aoEnable, y=frameMod64, z=shadowCascadePass, w=HDR peak nits
    float testParams[4]; // x=reference patterns, y=identical unjittered view, z=twilight; w=SSAA weight or legacy cloud motion in SL
    float temporalParams[4]; // x=previous animation time, y=stable stress sampling, zw=projection jitter
};

struct TerrainVertex   { float pos[3], norm[3], uv[2], meta[2]; };
struct BoulderVertex   { float pos[3], norm[3], uv[2]; };
struct BoulderInstance { float posScale[4], rotTint[4]; };
struct TreeVertex      { float pos[3], norm[3], uv[2], part[4]; }; // part: x=kind(0=bark,1=3Dleaf,2=conifer), y=ao, z=leafHash/flutter, w=heightFrac
struct TreeInstance    { float posScale[4], rotTint[4]; };
struct GrassVertex     { float pos[3], norm[3], uv[2], meta[2]; };
struct GrassInstance   { float posScale[4], rotTint[4]; };

// ============================================================================
// 4. EMBEDDED D3D11 SM5.0 HLSL SHADERS (All literals < 14KB for MSVC C2026)
// ============================================================================

static const char *g_SceneHLSL_Part1 = R"HLSL(
cbuffer FrameCB : register(b0)
{
    row_major float4x4 g_ViewProj;
    row_major float4x4 g_InvViewProj;
    row_major float4x4 g_ViewProjNoJit;
    row_major float4x4 g_PrevViewProjNoJit;
    row_major float4x4 g_LightViewProjNear;
    row_major float4x4 g_LightViewProjFar;
    float4 g_CamPos;
    float4 g_SunDir;
    float4 g_SunColorNits;
    float4 g_ZenithNits;
    float4 g_HorizonNits;
    float4 g_FogNits;
    float4 g_ScreenParams;
    float4 g_JitterParams;
    float4 g_SunScreen;
    float4 g_ExtraParams;
    float4 g_TestParams;
    float4 g_TemporalParams;
};

Texture2D<float4> g_TexGrassAlbedo   : register(t0);
Texture2D<float4> g_TexGrassNormal   : register(t1);
Texture2D<float4> g_TexRockAlbedo    : register(t2);
Texture2D<float4> g_TexRockNormal    : register(t3);
Texture2D<float4> g_TexBarkAlbedo    : register(t4);
Texture2D<float4> g_TexBarkNormal    : register(t5);
Texture2D<float4> g_TexSingleLeafAlb : register(t6);
Texture2D<float4> g_TexSingleLeafNrm : register(t7);
Texture2D<float4> g_TexConiferAlb    : register(t8);
Texture2D<float4> g_TexConiferNrm    : register(t9);
Texture2D<float4> g_TexGrassCardAlb  : register(t10);
Texture2D<float4> g_TexGrassCardNrm  : register(t11);
Texture2D<float>  g_TexShadowNear    : register(t12);
Texture2D<float>  g_TexShadowFar     : register(t13);
Texture2D<float>  g_TexSceneDepth    : register(t14);
Texture2D<float4> g_TexWaterRtRefl   : register(t15);

SamplerState           g_AnisoWrap   : register(s0);
SamplerState           g_LinearClamp : register(s1);
SamplerComparisonState g_ShadowCmp   : register(s2);

struct SceneMRT
{
    float4 direct  : SV_Target0;
    float4 ambient : SV_Target1;
#ifdef BENCH_MOTION
    float2 motion : SV_Target2;
    float depth : SV_Target3;
#endif
};

// Two spare FP16 MRT channels carry an octahedral normal (8+8 bits), CSM
// visibility (6 bits) and signs for animated surfaces and subtypes (structure or grass). All integers
// through 2048 are exact in half precision. Decode only with point loads.
void SetRtSurface(inout SceneMRT o, float3 N, float visibility, bool animated)
{
    float2 oct = N.xy / max(dot(abs(N), 1.0.xxx), 1e-6);
    if (N.z < 0.0)
        oct = (1.0 - abs(oct.yx)) * float2(oct.x < 0 ? -1 : 1, oct.y < 0 ? -1 : 1);
    uint2 q = uint2(saturate(oct * 0.5 + 0.5) * 255.0 + 0.5);
    uint sh = uint(saturate(visibility) * 63.0 + 0.5);
    float x = float(q.x + ((sh & 7u) << 8));
    o.direct.a = animated ? -1.0 - x : x;
    o.ambient.a = float(q.y + ((sh >> 3) << 8));
}
#ifdef BENCH_MOTION
float2 BenchMotion(float3 currentWorld, float3 previousWorld)
{
    float4 c=mul(float4(currentWorld,1),g_ViewProjNoJit);
    float4 p=mul(float4(previousWorld,1),g_PrevViewProjNoJit);
    if(c.w<=0.0001 || p.w<=0.0001) return float2(0,0);
    return (p.xy/p.w-c.xy/c.w)*float2(0.5,-0.5);
}
struct SkyWaterMRT { float4 color : SV_Target0; float2 motion : SV_Target1; float depth : SV_Target2; };
SkyWaterMRT BenchSkyWater(float4 color,float3 wp,float depth)
{
    SkyWaterMRT o; o.color=color; o.motion=BenchMotion(wp,wp); o.depth=depth; return o;
}
#define BENCH_SKYWATER_TYPE SkyWaterMRT
#define BENCH_SKYWATER_SEMANTIC
#define BENCH_SKYWATER_OUTPUT(color,wp,depth) BenchSkyWater(color,wp,depth)
#else
#define BENCH_SKYWATER_TYPE float4
#define BENCH_SKYWATER_SEMANTIC : SV_Target
#define BENCH_SKYWATER_OUTPUT(color,wp,depth) color
#endif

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

float EvalGGXSpecular(float3 N, float3 V, float3 L, float roughness, float F0)
{
    float ndl = saturate(dot(N, L));
    float ndv = max(dot(N, V), 1e-4);
    if (ndl <= 1e-4) return 0.0;
    float3 H = normalize(L + V);
    float ndh = saturate(dot(N, H));
    float vdh = saturate(dot(V, H));
    float a   = max(roughness * roughness, 0.025);
    float a2  = a * a;
    float d   = ndh * ndh * (a2 - 1.0) + 1.0;
    float D   = a2 / max(3.14159265 * d * d, 1e-5);
    float k   = (roughness + 1.0);
    k = (k * k) * 0.125;
    float Gv  = ndv / (ndv * (1.0 - k) + k);
    float Gl  = ndl / (ndl * (1.0 - k) + k);
    float F   = F0 + (1.0 - F0) * pow(1.0 - vdh, 5.0);
    return min((D * Gv * Gl * F) / max(4.0 * ndv * ndl, 1e-4), 4.5) * ndl;
}

float3 PerturbNormalCotangent(float3 N, float3 wp, float2 uv, float3 mapN, float strength)
{
    float3 dp1 = ddx(wp);
    float3 dp2 = ddy(wp);
    float2 duv1 = ddx(uv);
    float2 duv2 = ddy(uv);
    float3 dp2perp = cross(dp2, N);
    float3 dp1perp = cross(N, dp1);
    float3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    float3 B = dp2perp * duv1.y + dp1perp * duv2.y;
    float maxL = max(dot(T, T), dot(B, B));
    if (maxL < 1e-10) return N;
    float invmax = rsqrt(maxL);
    return normalize(N + (T * (mapN.x * invmax) + B * (mapN.y * invmax)) * strength);
}

static const float2 POISSON12[12] = {
    float2(-0.94201624, -0.39906216), float2( 0.94558609, -0.76890725),
    float2(-0.09418410, -0.92938870), float2( 0.34495938,  0.29387760),
    float2(-0.91588581,  0.45771432), float2(-0.81544232, -0.87912464),
    float2(-0.38277543,  0.27676845), float2( 0.97484398,  0.75648379),
    float2( 0.44323325, -0.97511554), float2( 0.53742981, -0.47373420),
    float2(-0.26496911, -0.41893023), float2( 0.79197514,  0.19090188)
};

float SampleShadowCSM(float3 worldPos, float3 worldNorm, float2 screenXY, float nearBiasScale)
{
    float ang = Hash21(screenXY * 0.5) * 6.2831853;
    float ca = cos(ang), sa = sin(ang);
    float2x2 rot = float2x2(ca, -sa, sa, ca);

    float3 nearN = dot(worldNorm, g_SunDir.xyz) >= 0.0 ? worldNorm : -worldNorm;
    float3 bNear = worldPos + nearN * (0.012 * nearBiasScale) + g_SunDir.xyz * (0.012 * nearBiasScale);
    float4 lp0 = mul(float4(bNear, 1.0), g_LightViewProjNear);
    float3 sc0 = lp0.xyz / max(lp0.w, 1e-5);
    float2 uv0 = float2(sc0.x * 0.5 + 0.5, 0.5 - sc0.y * 0.5);
    float edge0 = max(abs(uv0.x - 0.5), abs(uv0.y - 0.5));

    float sh0 = 1.0;
    bool nearValid = edge0 < 0.495 && sc0.z > 0.0 && sc0.z < 1.0;
    if (nearValid)
    {
        float r0 = 1.65 / 4096.0;
        float acc = 0.0;
        [unroll]
        for (int k = 0; k < 12; ++k)
            acc += g_TexShadowNear.SampleCmpLevelZero(g_ShadowCmp, uv0 + mul(rot, POISSON12[k]) * r0, sc0.z);
        sh0 = acc * (1.0 / 12.0);
        if (edge0 < 0.43) return sh0;
    }

    uint farWidth, farHeight;
    g_TexShadowFar.GetDimensions(farWidth, farHeight);
    float texelWorld = 290.0 / max(float(farWidth), 1.0);
    // Offset in the light-facing direction, never away from thin foliage casters.
    float3 biasN = dot(worldNorm, g_SunDir.xyz) >= 0.0 ? worldNorm : -worldNorm;
    float3 bFar = worldPos + biasN * (0.32 * texelWorld) + g_SunDir.xyz * (0.42 * texelWorld);
    float4 lp1 = mul(float4(bFar, 1.0), g_LightViewProjFar);
    float3 sc1 = lp1.xyz / max(lp1.w, 1e-5);
    float2 uv1 = float2(sc1.x * 0.5 + 0.5, 0.5 - sc1.y * 0.5);
    float sh1 = 1.0;
    if (uv1.x > 0.002 && uv1.x < 0.998 && uv1.y > 0.002 && uv1.y < 0.998 && sc1.z > 0.0 && sc1.z < 1.0)
    {
        float r1 = 1.25 / max(float(farWidth), 1.0);
        float acc = 0.0;
        [unroll]
        for (int k = 0; k < 8; ++k)
            acc += g_TexShadowFar.SampleCmpLevelZero(g_ShadowCmp, uv1 + mul(rot, POISSON12[k]) * r1, sc1.z);
        sh1 = acc * (1.0 / 8.0);
    }

    return nearValid ? lerp(sh0, sh1, smoothstep(0.43, 0.495, edge0)) : sh1;
}

// Approximate indirect hemispherical skylight and diffuse ground bounce.
// Only supplement surfaces missing direct light; never lift the output black
// level, bypass the shadow map, or add white light to material colors.
float3 EvalShadowFill(float3 N, float sunVisibility, float diffuse, float materialAO)
{
    if (g_SunDir.w > 1.5) return 0.0.xxx; // preserve the night preset
    float up = saturate(N.y * 0.5 + 0.5);
    float shade = 1.0 - saturate(sunVisibility * diffuse);
    float3 sky = lerp(g_HorizonNits.rgb, g_ZenithNits.rgb, 0.35 + 0.45 * up);
    // Small broad sky term plus reflected terrain light, strongest on side faces.
    float3 bounce = g_HorizonNits.rgb * float3(0.90, 1.0, 0.73) * (0.035 * (1.0 - up));
    float cavity = lerp(0.32, 1.0, saturate(materialAO));
    return (sky * 0.14 + bounce) * (shade * cavity);
}

float3 EvalNightLights(float3 wp, float3 n, float3 albedo)
{
    if (g_SunDir.w < 1.5) return 0.0.xxx;
    static const float3 LIGHTS[4] = {
        float3(-13.44, 4.12, 17.68),
        float3( -8.56, 4.12, 17.68),
        float3(-11.0,  4.38, 17.52),
        float3( -6.68, 4.12, 19.58)
    };
    float flick = 0.98 + 0.02 * sin(g_CamPos.w * 2.5);
    float3 acc = 0.0.xxx;
    [unroll]
    for (int i = 0; i < 4; ++i)
    {
        float3 toL = LIGHTS[i] - wp;
        float d2 = dot(toL, toL);
        float atten = (1-smoothstep(12,86,d2)) / (1.0 + d2 * 0.58);
        float ndl = saturate(dot(n, toL * rsqrt(max(d2, 1e-4))));
        acc += albedo * float3(285.0, 118.0, 34.0) * (atten * ndl * flick);

    }
    return acc;
}

)HLSL";
static const char *g_CloudParamsHLSL = R"HLSL(
// World-space cumulus volume. 3D lattice noise avoids the stacked 2D
// noise appearance and gives the sun ray the same cloud geometry as the view.
static const float CLOUD_BASE = 62.0;
static const float CLOUD_TOP = 100.0;
static const float CLOUD_EXTINCTION = 0.16;
static const float2 CLOUD_WIND = float2(0.65,0.24);

)HLSL";
static const char *g_CloudHLSL = R"HLSL(
float4 CloudHash4(float4 n)
{
#ifdef BENCH_SAFE_CLOUDS
    // Keep the original lattice hash and preserve each rounding boundary.
    // Fractional hashes are particularly sensitive to reassociation.
    precise float4 a=frac(n*0.1031);
    precise float4 b=a*(a+33.33);
    precise float4 c=b*(b+b);
    return frac(c);
#else
    n = frac(n * 0.1031);
    n *= n + 33.33;
    n *= n + n;
    return frac(n);
#endif
}

float CloudNoise3D(float3 p)
{
    float3 ip = floor(p);
    float3 f = frac(p);
    f = f * f * (3.0 - 2.0 * f);
    float n = dot(ip, float3(1.0, 157.0, 113.0));
    float4 a,b;
#ifdef BENCH_CLOUD_TABLE
    // The safe D3D12 sky pass reuses t0 for two exact XY lattice faces.
    // Avoid wrapping the noise field on very long animation runs.
    uint addr=uint(int(n)+131072);
    [branch] if(addr < 262144u-113u)
    {
        uint nextAddr=addr+113u;
        a=g_TexGrassAlbedo.Load(int3(addr&1023u,addr>>10u,0));
        b=g_TexGrassAlbedo.Load(int3(nextAddr&1023u,nextAddr>>10u,0));
    }
    else
#endif
    {
        a = CloudHash4(n + float4(0.0, 1.0, 157.0, 158.0));
        b = CloudHash4(n + float4(113.0, 114.0, 270.0, 271.0));
    }
    float4 z = lerp(a, b, f.z);
    return lerp(lerp(z.x, z.y, f.x), lerp(z.z, z.w, f.x), f.y);
}

// Adjacent volume and sunlight samples repeatedly hit the same weather
// cell. Cache the four fixed corner values, retaining full FP32 interpolation.
float CloudWeather(float2 p)
{
#ifdef BENCH_CLOUD_TABLE
    int2 cell=int2(floor(p))+32;
    [branch] if(all(uint2(cell)<128u))
    {
        int addr=cell.y*128+cell.x;
        float4 corners=g_TexGrassAlbedo.Load(int3(addr&1023,256+(addr>>10),0));
        float2 f=frac(p);
        float2 u=f*f*(3.0-2.0*f);
        float2 row=lerp(corners.xz,corners.yw,u.x);
        return lerp(row.x,row.y,u.y);
    }
#endif
    return Noise2D(p);
}

float CloudDensity(float3 p, bool detailed, out float filaments)
{
    filaments = 0.0;
    float h = (p.y - CLOUD_BASE) / (CLOUD_TOP - CLOUD_BASE);
    if (h <= 0.0 || h >= 1.0) return 0.0;
    float opening=1.0;
    if (g_SunDir.w > 0.5 && g_SunDir.w < 1.5)
    {
        float2 solarAxis = float2(-3.0,-24.0) + g_SunDir.xz * ((p.y-4.6)/max(g_SunDir.y,0.05));
        opening=smoothstep(10.0,25.0,length(p.xz-solarAxis));
        [branch] if(opening<=0.0) return 0.0;
    }
    float2 wind = CLOUD_WIND * g_CamPos.w;
    float2 advected = p.xz + wind;
    float weather = CloudWeather(advected * 0.009 + float2(13.1, 8.7));
    float cover = lerp(0.41, 0.56, weather);
    float profile = smoothstep(0.0, 0.13, h) * (1.0 - smoothstep(0.60, 1.0, h));
    float3 q = float3(advected.x * 0.028, (p.y - CLOUD_BASE) * 0.048, advected.y * 0.028);
    // Noise is in [0,1]. Stop only when even the maximum contribution
    // from all remaining octaves leaves the sample below cloud cover.
    float shape = 0.64 * CloudNoise3D(q);
#ifdef BENCH_CLOUD_TABLE
    [branch] if(shape+.36001 < cover) return 0;
#endif
    shape += 0.26 * CloudNoise3D(q * 2.07 + float3(7.2, 3.4, 9.1));
#ifdef BENCH_CLOUD_TABLE
    [branch] if(shape+.10001 < cover) return 0;
#endif
    // The last octave is non-negative. If the previous two already
    // saturate the density, it cannot change the profile or erosion.
#ifndef BENCH_WATER_REFLECTION
    [branch] if(shape-cover<.23810)
#endif
        shape += 0.10 * CloudNoise3D(q * 4.13 + float3(3.1, 11.7, 2.5));
    float density = saturate((shape - cover) * 4.2) * profile;
    // High-frequency erosion breaks up the cloud edges instead of adding
    // artificial contrast to the opaque cloud core.
    if (detailed && density > 0.001 && density < 1.0)
    {
        float detail = 0.65 * CloudNoise3D(q * 8.2 + 19.3)
                     + 0.35 * CloudNoise3D(q * 16.1 + 37.6);
        filaments = smoothstep(.26,.76,detail);
        density = max(0.0, density - (1.0 - detail) * 0.20 * (1.0 - density));
    }
    return density*opening;
}

float CloudSunTransmittance(float3 p, int lightSteps)
{
    // Integrate optical depth toward the sun across the remaining cloud layer.
    // A cheaper coarse density field is sufficient for soft volumetric shadows.
    float distanceToTop = (CLOUD_TOP - p.y) / max(g_SunDir.y, 0.05);
    float ds = distanceToTop / float(lightSteps);
    float opticalDepth = 0.0;
    [loop]
    for (int j = 0; j < lightSteps; ++j)
    {
        float unused;
        float3 sp = p + g_SunDir.xyz * ((float(j) + 0.5) * ds);
#ifdef BENCH_SAFE_CLOUDS
        // Same termination threshold, without a divergent loop exit.
        [branch] if(opticalDepth<=7.0)opticalDepth+=CloudDensity(sp,false,unused)*ds*CLOUD_EXTINCTION;
#else
        opticalDepth += CloudDensity(sp, false, unused) * ds * CLOUD_EXTINCTION;
        if (opticalDepth > 7.0) break;
#endif
    }
    return exp(-opticalDepth);
}

float CloudPhaseHG(float mu, float g)
{
    float d = max(1.0 + g * g - 2.0 * g * mu, 0.01);
    return (1.0 - g * g) / (d * sqrt(d)); // normalized relative to isotropic
}

float3 EvalSkyNitsWithCloudInfo(float3 origin, float3 rd, int cloudSteps, int lightSteps, float sunVisibility, bool includeDisc, out float2 cloudInfo)
{
    // x: representative ray distance, y: visible cloud opacity.
    // These are derived from the same extinction samples used for color.
    cloudInfo=0.0.xx;
    float elev = saturate(rd.y);
    bool isDay = (g_SunDir.w > 0.5 && g_SunDir.w < 1.5);
    bool isNight = (g_SunDir.w > 1.5);
    // Sky-only tuning: leave the incident sun/sky lighting constants used by
    // terrain, vegetation and shadow fill unchanged.
    float3 sky = lerp(g_HorizonNits.rgb, g_ZenithNits.rgb, pow(elev, 0.46)) * (isDay ? 0.86 : 1.0);
    float sunCos = dot(rd, g_SunDir.xyz);
    float mie = pow(saturate(sunCos), 10.0) * 0.42 + pow(saturate(sunCos), 80.0) * 1.85;
    sky += g_SunColorNits.rgb * sunVisibility * mie * (0.26 + 0.74 * exp(-elev * 3.0)) * (isDay ? 0.65 : 1.0);

    float discSize = isNight ? 0.99935 : 0.99905;
    float disc = includeDisc ? sunVisibility * smoothstep(discSize, discSize + 0.00050, sunCos) : 0.0;
    // A neutral daylight solar core reaches the existing 10,000-source-nit
    // shoulder endpoint even with TAA and modest extinction. Neutral RGB
    // ensures measured BT.2020 luminance Y reaches the target as well.
    // Keep the warm halo and all sunset/night coloration.
    if (isDay && g_SunColorNits.w > 0.5)
        sky = lerp(sky,float3(12000.0,12000.0,12000.0),disc);
    else
        sky += g_SunColorNits.rgb * disc * (isNight ? 2.6 : 5.2);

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
            sky += scol * star * 580.0 * smoothstep(0.04, 0.25, rd.y);
        }
    }

    if (rd.y > 0.035 && cloudSteps > 0)
    {
        float t0 = max(0.0, (CLOUD_BASE - origin.y) / rd.y);
        float t1 = min((CLOUD_TOP - origin.y) / rd.y, 1100.0);
        if (t1 > t0)
        {
            float dt = (t1 - t0) / float(cloudSteps);
            float trans = 1.0;
            float3 cLight = 0.0.xxx;
            float cloudMoment=0.0;
            // A restrained forward lobe creates silver linings while an
            // isotropic component keeps the cloud body luminous in daylight.
            // Extra forward scattering on exposed wisps. Reuse the erosion
            // field so the fine structure advects with the same cloud.
            float lining = isDay ? smoothstep(.72,.993,sunCos)*sunVisibility : 0.0;
            float phase = 0.68 + 0.24 * CloudPhaseHG(sunCos, 0.55)
                               + 0.08 * CloudPhaseHG(sunCos, -0.25);
            float3 ambient = lerp(g_ZenithNits.rgb, g_HorizonNits.rgb, 0.60) * 0.70;
            [loop]
            for (int i = 0; i < cloudSteps; ++i)
            {
                float3 cp = origin + rd * (t0 + (float(i) + 0.5) * dt);
                float filaments=0, dens=0;
#ifdef BENCH_SAFE_CLOUDS
                // Keep the fixed loop trip count, but mask density fetches
                // as well as lighting once the stop threshold is reached.
                [branch] if(trans>=.012)
#endif
                    dens = CloudDensity(cp, true, filaments);
                if (dens > 0.002)
                {
                    float sunT = CloudSunTransmittance(cp, lightSteps);
                    // Broad multiple-scattering approximation keeps shaded
                    // cloud interiors from becoming unnaturally black.
                    float multi = 0.18 * sqrt(sunT) + 0.10;
                    // Preserve self-shadowed interiors while giving thin, sun-facing
                    // cloud edges and dense billows distinct highlight structure.
                    float edgeLight = (1.0 - saturate(dens*1.5)) * sunT;
                    float bright = 0.96 + 0.18 * edgeLight + 0.08 * saturate(dens);
                    bright += lining * edgeLight * edgeLight * (.13 + .48 * filaments);
                    float3 lit = (ambient + g_SunColorNits.rgb * (bright * phase * sunT + multi)) * (isDay ? 0.82 : 1.0);
                    float a = 1.0 - exp(-dens * dt * CLOUD_EXTINCTION);
                    cLight += trans * lit * a;
                    cloudMoment += trans*a*(t0+(float(i)+0.5)*dt);
                    trans *= (1.0 - a);
#ifndef BENCH_SAFE_CLOUDS
                    if (trans < 0.012) break;
#endif
                }
            }
            float horizonWeight=smoothstep(0.035,0.13,rd.y);
            float opacity=1.0-trans;
            cloudInfo=float2(cloudMoment/max(opacity,1e-6),opacity*horizonWeight);
            sky = lerp(sky, sky * trans + cLight, horizonWeight);
        }
    }
    return max(sky, 0.0.xxx);
}
// Other callers only need radiance; FXC can eliminate the unused moment.
float3 EvalSkyNits(float3 origin,float3 rd,int cloudSteps,int lightSteps)
{
    float2 unused;
    return EvalSkyNitsWithCloudInfo(origin,rd,cloudSteps,lightSteps,1.0,true,unused);
}
)HLSL";

static const char *g_SceneHLSL_Part2 = R"HLSL(
// ============================================================================
// PASS A: HIGH-DETAIL ALPINE TERRAIN (Dual-Scale Tri-Planar Cliff Strata + Scree + Snow Gullies!)
// ============================================================================
struct TerrainVSIn { float3 pos : POSITION; float3 norm : NORMAL; float2 uv : TEXCOORD0; float2 meta : TEXCOORD1; };
struct TerrainPSIn { float4 pos : SV_Position; float3 worldPos : TEXCOORD0; float3 worldNrm : TEXCOORD1; float2 uv : TEXCOORD2; float2 meta : TEXCOORD3; };

float4 VSTerrainShadow(TerrainVSIn v) : SV_Position
{
    return mul(float4(v.pos, 1.0), (g_ExtraParams.z > 0.5) ? g_LightViewProjFar : g_LightViewProjNear);
}

TerrainPSIn VSTerrainMain(TerrainVSIn v)
{
    TerrainPSIn o;
    o.worldPos = v.pos; o.worldNrm = v.norm; o.uv = v.uv; o.meta = v.meta;
    o.pos = mul(float4(v.pos, 1.0), g_ViewProj);
    return o;
}

// Night-only sprites reuse the transparent geometry buffer and animation.
// Interactive fireflies are composited at output resolution after temporal AA.
TerrainPSIn VSWindowMain(TerrainVSIn v)
{
    TerrainPSIn o=VSTerrainMain(v);
    if(v.meta.x< -1.5)
    {
        float seed=v.meta.y;
        float t=g_CamPos.w;
        float phase=seed*6.2831853;
        float a=t*(.69+.38*seed)+phase;
        float b=t*1.41+4.3*phase;
        o.worldPos+=float3(.43*sin(a)+.11*sin(b),.18*cos(b)+.08*sin(2.4*a),.37*cos(a*.87+phase));
        o.pos=mul(float4(o.worldPos,1),g_ViewProj);
        // Keep the tiny emitter visible at the current draw resolution.
        float radius=max(.145,7.5*o.pos.w*g_ScreenParams.w);
        if(g_TestParams.z>.5)radius=.022*o.pos.w;
        o.pos.xy+=v.uv*radius*float2(g_ScreenParams.y*g_ScreenParams.z,1);
        float beat=sin(t*(1.68+.72*seed)+phase*3.1+.36*sin(a));
        o.meta.y=.045+.955*smoothstep(-.32,.85,beat);
    }
    return o;
}

// Match PSFireflyPresent exactly, including packed interpolator registers.
struct FireflyPresentIn {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD2;
    float2 meta : TEXCOORD3;
};
FireflyPresentIn VSFireflyPresent(TerrainVSIn v)
{
    TerrainPSIn src=VSWindowMain(v);
    FireflyPresentIn o;
    o.pos=src.pos; o.uv=src.uv; o.meta=src.meta;
    return o;
}

// Density in flue-local metres. Advect both noise octaves upward with
// the curling plume, expanding the eddies as the exhaust mixes with air.
float SmokeDensity(float3 p,float time)
{
    float h=p.y;
    if(h<0 || h>=6.8) return 0;
    float phase=h-time*1.04;
    float radius=.17+.185*h;
    float2 center=-float2(.26,.075)*h;
    center.x-=.045*h*h;
    center+=h*.062*float2(sin(phase*1.7),cos(phase*1.29));
    float2 r=(p.xz-center)/radius;
    float r2=dot(r,r);
    [branch] if(r2>2.65) return 0;
    float3 q=float3(r.x,phase*1.32,r.y);
    float billow=CloudNoise3D(q+13.8);
    float eddy=CloudNoise3D(q*2.83+7.6);
    float body=saturate(.91-.66*r2+1.14*(billow-.5)+.46*(eddy-.5));
    float fade=1-smoothstep(1.05,6.8,h);
    return body*body*fade*(1.60/(.24+radius));
}

// The proxy bounds integration to the chimney. Stop at opaque geometry
// and accumulate scattered radiance front to back in linear light.
float4 ChimneySmoke(TerrainPSIn i)
{
    float3 ray=i.worldPos-g_CamPos.xyz;
    ray/=max(.01,ray.z);
    float d=g_TexSceneDepth.Load(int3(i.pos.xy,0));
    float zn=g_SunScreen.z,zf=g_SunScreen.w;
    float sceneZ=zn*zf/max(zf-d*(zf-zn),1e-4);
    float endZ=min(3.6,(sceneZ-rcp(i.pos.w))/max(.01,mul(float4(ray,0),g_ViewProj).w));
    float3 entry=float3(i.uv,i.meta.y);
    float time=g_CamPos.w;
    float stepZ=lerp(.071,.225,saturate((entry.y+.5)*.24));
    float first=max(0.0,1.98-.075*max(entry.y,0)-8*stepZ);
    float3 sky=lerp(g_HorizonNits.rgb,g_ZenithNits.rgb,.24);
    float3 sunlight=g_SunColorNits.rgb*(g_SunDir.w>1.5 ? .012 : .137);
    float trans=1;
    float3 light=0.0.xxx;
    [loop] for(int j=0;j<16;++j) {
        float t=first+j*stepZ;
        if(t>=endZ) break;
        float ds=min(stepZ,endZ-t);
        float3 p=entry+ray*(t+.5*ds);
        float density=SmokeDensity(p,time);
        [branch] if(density>.001) {
            // Trace two short segments toward the light. The dense core
            // shades itself while translucent edges catch direct sunlight.
            float radius=.17+.185*p.y;
            float3 stepSun=g_SunDir.xyz*radius;
            float tau=radius*(.54*SmokeDensity(p+.27*stepSun,time)
                            +.92*SmokeDensity(p+stepSun,time));
            float3 source=sky*.255+sunlight*exp(-1.32*tau);
            float alpha=1-exp(-density*ds*length(ray));
            light+=trans*alpha*source;
            trans*=1-alpha;
        }
    }
    // The glass draw uses straight alpha.
    return float4(light/max(1-trans,1e-5),1-trans);
}

// A single transparent layer over the actual room. Leave the room depth
// and motion buffers intact for TAA, Streamline and ReShade. Fireflies
// use this shader only in the spatial/temporal reference-test path.
float4 PSWindowMain(TerrainPSIn i) : SV_Target
{
    [branch] if(i.meta.x< -1.5)
    {
        float r2=dot(i.uv,i.uv);
        // A tiny flat-topped core reaches the HDR shoulder endpoint at
        // full flash. Keep the soft core edge for AA, but no sprite halo.
        float core=exp2(-47*max(0.0,r2-.026));
        float alpha=i.meta.y*core;
        return float4(float3(.21,1,.047)*10000.0,alpha);
    }
    [branch] if(i.meta.x<0) return ChimneySmoke(i);
    float3 N=normalize(i.worldNrm);
    float3 V=normalize(g_CamPos.xyz-i.worldPos);
    float3 R=reflect(-V,N);
    float4 hit=0.0.xxxx;
    if(g_ExtraParams.x>1.5) {
        float4 traced=g_TexWaterRtRefl.Load(int3(i.pos.xy,0));
        hit=float4(traced.rgb,saturate(traced.a-2.0));
    }
    float3 reflection=hit.rgb;
    [branch] if(hit.a<1.0) {
        float3 sky=EvalSkyNits(i.worldPos,normalize(float3(R.x,max(.015,R.y),R.z)),10,3);
        float3 ground=g_HorizonNits.rgb*float3(.16,.22,.11);
        reflection=lerp(lerp(ground,sky,smoothstep(-.06,.08,R.y)),hit.rgb,hit.a);
    }
    // Combine the front and back air/glass interfaces of a thin sheet.
    float F=.042+.958*pow(1-saturate(dot(N,V)),5);
    float reflectance=2*F/(1+F);
    float2 edgeDistance=min(i.uv,1-i.uv)*i.meta;
    float rim=1-smoothstep(0,.035,min(edgeDistance.x,edgeDistance.y));
    float opacity=reflectance+(1-reflectance)*(.075+.24*rim);
    return float4(reflection*float3(.90,.98,1.0)*(reflectance/opacity),opacity);
}

)HLSL";
static const char *g_TerrainHLSL = R"HLSL(
// Three independent world-space scales retain readable distant cliffs and fine nearby grit.
void SampleRockLayer(float3 wp, float3 w, float scale, float2 offset, out float3 alb, out float3 grad)
{
    float2 ux = wp.zy * scale + offset;
    float2 uy = wp.xz * scale + offset.yx;
    float2 uz = wp.xy * scale - offset;
    alb = g_TexRockAlbedo.Sample(g_AnisoWrap, ux).rgb * w.x
        + g_TexRockAlbedo.Sample(g_AnisoWrap, uy).rgb * w.y
        + g_TexRockAlbedo.Sample(g_AnisoWrap, uz).rgb * w.z;
    float3 nx = g_TexRockNormal.Sample(g_AnisoWrap, ux).xyz * 2.0 - 1.0;
    float3 ny = g_TexRockNormal.Sample(g_AnisoWrap, uy).xyz * 2.0 - 1.0;
    float3 nz = g_TexRockNormal.Sample(g_AnisoWrap, uz).xyz * 2.0 - 1.0;
    // Convert tangent-space slopes into the corresponding world-space UV axes.
    grad = float3(0, nx.y, nx.x) * (w.x / max(nx.z, 0.30))
         + float3(ny.x, 0, ny.y) * (w.y / max(ny.z, 0.30))
         + float3(nz.x, nz.y, 0) * (w.z / max(nz.z, 0.30));
}

void SampleTriplanarRockDual(float3 wp, float3 N, out float3 outAlb, out float3 outNrm, out float outCrevice)
{
    float3 w = pow(abs(N), 4.0);
    w /= max(w.x + w.y + w.z, 1e-4);
    float3 a0, a1, a2, g0, g1, g2;
    SampleRockLayer(wp, w, 0.045, float2(0.13, 0.31), a0, g0);
    SampleRockLayer(wp, w, 0.145, float2(0.47, 0.19), a1, g1);
    SampleRockLayer(wp, w, 0.48, float2(0.73, 0.57), a2, g2);
    float strata = sin(wp.y * 0.72 + wp.x * 0.045 - wp.z * 0.026 + a0.r * 8.0) * 0.5 + 0.5;
    float3 mineral = lerp(float3(0.84, 0.89, 1.03), float3(1.14, 0.97, 0.81), strata);
    outAlb = (a0 * 0.40 + a1 * 0.38 + a2 * 0.22) * lerp(0.70, 1.30, saturate(a0.r * 2.8)) * mineral;
    outCrevice = saturate(a0.r * 1.65 + a1.r * 1.05 + a2.r * 0.55);
    float3 grad = g0 * 0.85 + g1 * 0.75 + g2 * 0.40;
    grad -= N * dot(N, grad); // preserve geometric normal on steep/negative faces
    outNrm = normalize(N + grad);
}

SceneMRT PSTerrainMain(TerrainPSIn i)
{
    float3 wp = i.worldPos;
    float3 N  = normalize(i.worldNrm);
    float3 V  = normalize(g_CamPos.xyz - wp);
    if(i.meta.x<0)
        return AlpineSurface(wp,N,i.uv,i.meta,i.pos);
    float  slope = saturate(N.y);

    float3 grassAlb = g_TexGrassAlbedo.Sample(g_AnisoWrap, wp.xz * 0.42).rgb
                    * lerp(0.72, 1.28, g_TexGrassAlbedo.Sample(g_AnisoWrap, wp.xz * 0.075).g);
    float3 grassNrm = g_TexGrassNormal.Sample(g_AnisoWrap, wp.xz * 0.42).xyz * 2.0 - 1.0;
    float3 gWorldN  = normalize(float3(N.x + grassNrm.x * 0.58, N.y, N.z + grassNrm.y * 0.58));

    float3 rockAlb, rockN;
    float rockCrev;
    SampleTriplanarRockDual(wp, N, rockAlb, rockN, rockCrev);

    // Let the displaced wall carry the large-scale lighting. Keep the
    // granite grain without flattening the facets with normal-map noise.
    float cliff=smoothstep(12,28,wp.x)*smoothstep(3,10,wp.y)*(1-smoothstep(.35,.68,slope));
    rockN=normalize(lerp(rockN,N,cliff*.54));

    // Rich alpine terrain biome layering: meadow -> mossy alpine heather -> rocky scree -> jagged cliffs -> snow gullies!
    float rockMask   = 1.0 - smoothstep(0.58, 0.83, slope - smoothstep(14.0, 28.0, wp.y) * 0.18);
    float screeMask  = smoothstep(0.55, 0.78, slope) * smoothstep(11.0, 22.0, wp.y) * (1.0 - rockMask);
    // Break the biome boundaries along small outcrops and pockets of soil.
    float grit = g_TexRockAlbedo.Sample(g_AnisoWrap,wp.xz*1.87).r;
    float relief = (rockCrev-.52)*.53+(grit-.26)*.82+(grassAlb.g-.21)*1.24;
    rockMask = smoothstep(.02,.98,rockMask+relief*(1-abs(2*rockMask-1)));
    float shoreMask = 1-smoothstep(.08,.98,wp.y+relief*.82);
    float wet = 1-smoothstep(.025,.39,wp.y+relief*.32);
    float trail = AlpineTrail(wp.xz,relief);
    // Snow settles realistically in high ledges, shaded couloirs & rock crevices (never a flat stripe!)
    float snowNoise  = (i.meta.y - 0.5) * 9.0 + (rockCrev - 0.5) * 5.5;
    float snowMask   = smoothstep(19.0, 29.0, wp.y + snowNoise) * smoothstep(0.46, 0.76, slope + (rockN.y - N.y) * 0.35);
    // Wind-scoured faces expose rock, with deeper drifts in north-facing gullies.
    float pocket=.55-N.z*.32-rockCrev*.42;
    snowMask=smoothstep(.10,.91,snowMask+(pocket+relief*.48)*snowMask*(1-snowMask)*2.1);
    float autumnMask = smoothstep(0.50, 0.78, i.meta.y) * smoothstep(0.70, 0.90, slope) * smoothstep(11.0, 2.0, wp.y);

    float frontMeadow = smoothstep(22.0, 68.0, wp.z) * (1.0 - smoothstep(40.0, 82.0, wp.x));
    // Same envelope as LeftMountainMaskCPU: grass at the base, granite
    // and natural alpine ledges higher up. Keep the continuous rock face.
    float leftMain = 1.0 - smoothstep(0.0,1.0,length((wp.xz-float2(-103.0,112.0))/float2(46.0,58.0)));
    float leftOuter = 0.85*(1.0-smoothstep(0.0,1.0,length((wp.xz-float2(-125.0,76.0))/float2(46.0,65.0))));
    float leftInner = 0.90*(1.0-smoothstep(0.0,1.0,length((wp.xz-float2(-66.0,166.0))/float2(60.0,78.0))));
    float leftMountain = 1.0 - (1.0-leftMain)*(1.0-leftOuter)*(1.0-leftInner);
    frontMeadow *= 1.0 - smoothstep(0.10,0.52,leftMountain) * smoothstep(12.0,24.0,wp.y);
    frontMeadow*=1-smoothstep(151,183,wp.z)*smoothstep(11,18,wp.y);
    rockMask *= lerp(1.0, 0.13, frontMeadow*(1-cliff));
    screeMask *= lerp(1.0, 0.10, frontMeadow);
    snowMask *= (1.0 - frontMeadow)*AlpineSnowCover(wp);
    autumnMask *= lerp(1.0, 0.45, frontMeadow);
    float gravel=max(trail,shoreMask);
    float3 detailN=normalize(lerp(gWorldN,rockN,max(max(rockMask,screeMask*.85),gravel*.72)));

    float3 meadowCol = lerp(grassAlb * float3(0.46, 0.68, 0.30), float3(0.24, 0.13, 0.032) * (0.65 + 0.65 * grassAlb.r), autumnMask * 0.48);
    float3 heatherCol = grassAlb * float3(0.36, 0.42, 0.22);
    meadowCol = lerp(meadowCol, heatherCol, smoothstep(10.0, 19.0, wp.y) * (1.0 - frontMeadow));
    float meadowPatch = Fbm4(wp.xz * 0.095 + float2(7.3, 21.4));
    meadowCol = lerp(meadowCol, grassAlb * lerp(float3(0.46, 0.75, 0.28), float3(0.68, 0.98, 0.39), meadowPatch), frontMeadow);

    float3 screeCol = lerp(rockAlb * 0.72, grassAlb * float3(0.35, 0.45, 0.22), 0.25);
    float3 shoreCol=lerp(float3(.21,.158,.085),rockAlb,smoothstep(.18,.37,grit))*(.85+relief*.39);
    float3 pathCol=lerp(float3(.112,.070,.037),float3(.27,.204,.123),saturate(rockCrev*.68+grit));
    pathCol*=.73+grit*.68+relief*.31;
    // Small pieces of aggregate in the packed earth. Let the verge grow in.
    pathCol=lerp(pathCol,rockAlb*.77, .44*smoothstep(.29,.42,grit));
    detailN=normalize(lerp(detailN,N,trail*.44));
    // Bright snow retains granular diffuse texture and wind-sculpted relief.
    // Mip-filtered world-space texture avoids distant glitter and aliasing.
    float snowGrain = g_TexRockAlbedo.Sample(g_AnisoWrap,wp.xz*2.4).g;
    float snowRipple = g_TexRockAlbedo.Sample(g_AnisoWrap,wp.xz*float2(0.55,1.8)).r;
    float snowRelief = saturate(0.50*rockCrev+0.30*snowGrain+0.20*snowRipple);
    float3 snowCol = float3(0.94,0.97,1.0)*lerp(0.68,1.0,snowRelief);
    float3 snowN = normalize(lerp(N,rockN,0.28));
    detailN = normalize(lerp(detailN,snowN,snowMask));

    float3 albedo = lerp(meadowCol, screeCol, screeMask);
    albedo = lerp(albedo, rockAlb * 0.88, rockMask);
    albedo=lerp(albedo,pathCol,trail);
    albedo=lerp(albedo,shoreCol,shoreMask);
    albedo*=1-.49*wet;
    // Refracted light bands only reach submerged terrain under the sun.
    [branch] if(wp.y<0 && g_SunDir.w<1.5) {
        float2 p=wp.xz-wp.y*g_SunDir.xz*.65;
        float2 w=sin(p*float2(3.2,4.7)+g_CamPos.w*float2(1.7,-2.1));
        float ridges=abs(sin(p.x*4.8+w.y)+cos(p.y*4.2+w.x));
        albedo*=1+.64*(1-smoothstep(.04,.31,ridges))*smoothstep(0,.35,-wp.y)*exp(wp.y*.43);
    }
    albedo = lerp(albedo, snowCol, snowMask);

    float sh  = SampleShadowCSM(wp, N, i.pos.xy, 1.0);
    float ndl = saturate(dot(detailN, g_SunDir.xyz));
    float ao  = saturate(i.meta.x * lerp(0.65, 1.05, lerp(1.0, rockCrev, max(rockMask, screeMask))));

    float rough = lerp(lerp(0.72, 0.48, rockMask), 0.28, max(snowMask, shoreMask * 0.8));
    rough = lerp(rough,lerp(0.38,0.57,snowRelief),snowMask);
    rough=lerp(rough,.21+.12*grit,wet);
    float sun = g_ExtraParams.x > 1.5 ? 1.0 : sh;
    float specGGX = EvalGGXSpecular(detailN, V, g_SunDir.xyz, rough, 0.04) * sun;

    float3 direct = albedo * g_SunColorNits.rgb * (ndl * sun * 1.65) + g_SunColorNits.rgb * (specGGX * 0.72);
    float3 ambSky = lerp(g_HorizonNits.rgb * 0.045, g_ZenithNits.rgb * 0.145, saturate(detailN.y * 0.5 + 0.5)) * ao;
    float3 bounce = g_HorizonNits.rgb * (0.022 * saturate(-detailN.y * 0.5 + 0.5) * ao);
    float3 ambient = albedo * (ambSky + bounce + EvalShadowFill(detailN, sh, ndl, ao)) + EvalNightLights(wp, detailN, albedo);

    SceneMRT o;
    o.direct  = float4(max(direct, 0.0.xxx), 1.0);
    o.ambient = float4(max(ambient, 0.0.xxx), 1.0);
#ifdef BENCH_MOTION
    o.motion=BenchMotion(wp,wp); o.depth=i.pos.z;
#endif
    if (g_ExtraParams.x > 1.5) SetRtSurface(o, N, sh, false);
    return o;
}

)HLSL";

static const char *g_SceneHLSL_Part2b = R"HLSL(
// ============================================================================
// PASS B: INSTANCED 3D GRANITE BOULDERS & MOUNTAIN CRAG OUTCROPS (2,200 rocks!)
// ============================================================================
struct BoulderVSIn { float3 pos : POSITION; float3 norm : NORMAL; float2 uv : TEXCOORD0; float4 posScale : INST_POS; float4 rotTint : INST_ROT; };
struct BoulderPSIn { float4 pos : SV_Position; float3 worldPos : TEXCOORD0; float3 worldNrm : TEXCOORD1; float2 meta : TEXCOORD2; };

float3 TransformBoulder(BoulderVSIn v, out float3 outN)
{
    float cy = cos(v.rotTint.x), sy = sin(v.rotTint.x);
    float cp = cos(v.rotTint.y), sp = sin(v.rotTint.y);
    float3 p = v.pos * v.posScale.w, n = v.norm;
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
    return mul(float4(TransformBoulder(v, n), 1.0), (g_ExtraParams.z > 0.5) ? g_LightViewProjFar : g_LightViewProjNear);
}

BoulderPSIn VSBoulderMain(BoulderVSIn v)
{
    float3 n;
    float3 wp = TransformBoulder(v, n);
    BoulderPSIn o;
    o.worldPos = wp; o.worldNrm = n; o.meta = v.rotTint.zw;
    o.pos = mul(float4(wp, 1.0), g_ViewProj);
    return o;
}

SceneMRT PSBoulderMain(BoulderPSIn i)
{
    float3 wp = i.worldPos;
    float3 N  = normalize(i.worldNrm);
    float3 V  = normalize(g_CamPos.xyz - wp);

    float3 rockAlb, rockN; float crev;
    SampleTriplanarRockDual(wp * 1.5, N, rockAlb, rockN, crev);
    float3 mossAlb = g_TexGrassAlbedo.Sample(g_AnisoWrap, wp.xz * 0.9).rgb * float3(0.42, 0.72, 0.26);
    float mossMask = smoothstep(0.45, 0.85, rockN.y) * i.meta.x * smoothstep(22.0, 12.0, wp.y);
    float snowTop  = AlpineSnowCover(wp)*smoothstep(21.0, 29.0, wp.y) * smoothstep(0.55, 0.82, rockN.y);
    float3 albedo  = lerp(rockAlb * lerp(0.55, 0.98, i.meta.y), mossAlb, mossMask * 0.82);
    albedo = lerp(albedo, float3(0.85, 0.90, 0.96), snowTop * 0.85);

    float waterline=1-smoothstep(.035,.48,wp.y+(crev-.45)*.26);
    albedo*=1-.51*waterline;
    float sh  = SampleShadowCSM(wp, N, i.pos.xy, 1.0);
    float ndl = saturate(dot(rockN, g_SunDir.xyz));
    float sun = g_ExtraParams.x > 1.5 ? 1.0 : sh;
    float specGGX = EvalGGXSpecular(rockN, V, g_SunDir.xyz, lerp(lerp(0.40, 0.76, mossMask),.19,waterline), 0.04) * sun;

    float3 direct  = albedo * g_SunColorNits.rgb * (ndl * sun * 1.62) + g_SunColorNits.rgb * (specGGX * 0.72);
    float3 ambSky  = lerp(g_HorizonNits.rgb * 0.042, g_ZenithNits.rgb * 0.135, saturate(rockN.y * 0.5 + 0.5));
    float rockAO = lerp(0.55, 1.0, crev);
    float3 ambient = albedo * (ambSky * rockAO + EvalShadowFill(rockN, sh, ndl, rockAO)) + EvalNightLights(wp, rockN, albedo);

    SceneMRT o;
    o.direct  = float4(max(direct, 0.0.xxx), 1.0);
    o.ambient = float4(max(ambient, 0.0.xxx), 1.0);
#ifdef BENCH_MOTION
    o.motion=BenchMotion(wp,wp); o.depth=i.pos.z;
#endif
    if (g_ExtraParams.x > 1.5) SetRtSurface(o, N, sh, false);
    return o;
}

// ============================================================================
// PASS C: REAL 3D INDIVIDUAL-LEAF BROADLEAF TREES + 3D BOTTLE-BRUSH CONIFERS
// ============================================================================
struct TreeVSIn { float3 pos : POSITION; float3 norm : NORMAL; float2 uv : TEXCOORD0; float4 part : TEXCOORD1; float4 posScale : INST_POS; float4 rotTint : INST_ROT; };
struct TreePSIn { float4 pos : SV_Position; float3 worldPos : TEXCOORD0; float3 worldNrm : TEXCOORD1; float2 uv : TEXCOORD2; float4 meta : TEXCOORD3; float leafVar : TEXCOORD4;
#ifdef BENCH_MOTION
    float3 prevWorld : TEXCOORD5;
#endif
};

float3 TransformTreePos(TreeVSIn v, out float3 outNorm, float t)
{
    float c = cos(v.rotTint.x), s = sin(v.rotTint.x);
    float3 lp = float3(v.pos.x * v.posScale.w, v.pos.y * v.posScale.w * v.rotTint.y, v.pos.z * v.posScale.w);
    float3 rp = float3(lp.x * c - lp.z * s, lp.y, lp.x * s + lp.z * c);
    float3 rn = float3(v.norm.x * c - v.norm.z * s, v.norm.y, v.norm.x * s + v.norm.z * c);

    float hFrac = v.part.w;
    float sway = sin(t * 1.15 + v.rotTint.w + v.posScale.x * 0.11 + v.posScale.z * 0.09) * 0.22 * hFrac * hFrac * v.posScale.w;
    // Per-leaf independent flutter using leafHash (v.part.z) so every single 3D leaf shimmers organically!
    float flutterAmt = (v.part.x > 0.5) ? .033 * (1.0-v.uv.y) : 0.0;
    float flutter = sin(t * 5.2 + v.rotTint.w * 2.1 + v.part.z * 18.0 + rp.x * 2.5 + rp.z * 2.0) * flutterAmt * v.posScale.w;
    // A passing gust bends the canopy as one body. Only tips flutter.
    sway*=.78+.32*sin(t*.73+v.posScale.x*.17+v.posScale.z*.13);
    rp.x += sway + flutter;
    rp.y += flutter * 0.45;
    rp.z += sway * 0.40 - flutter * 0.55;

    // Inverse-transpose correction for the per-instance vertical stretch.
    rn.y /= max(v.rotTint.y, 0.001);
    outNorm = normalize(rn);
    return v.posScale.xyz + rp;
}

struct TreeShadowPSIn { float4 pos : SV_Position; float2 uv : TEXCOORD0; float kind : TEXCOORD1; };

TreeShadowPSIn VSTreeShadow(TreeVSIn v)
{
    float3 n;
    float3 wp = TransformTreePos(v, n, g_CamPos.w);
    TreeShadowPSIn o;
    o.pos  = mul(float4(wp, 1.0), (g_ExtraParams.z > 0.5) ? g_LightViewProjFar : g_LightViewProjNear);
    o.uv   = v.uv;
    o.kind = v.part.x;
    return o;
}

void PSTreeShadow(TreeShadowPSIn i)
{
    // This draw contains bark and leaves. Compute gradients before
    // branching to retain exactly the original anisotropic mip selection.
    float2 du=ddx(i.uv), dv=ddy(i.uv);
    [branch] if(i.kind>0.5)
        clip(g_TexSingleLeafAlb.SampleGrad(g_AnisoWrap,i.uv,du,dv).a-0.40);
}

TreePSIn VSTreeMain(TreeVSIn v)
{
    float3 n;
    float3 wp = TransformTreePos(v, n, g_CamPos.w);
    TreePSIn o;
    o.worldPos = wp; o.worldNrm = n; o.uv = v.uv;
    o.meta     = float4(v.part.x, v.part.y, v.rotTint.z, v.part.w);
    o.leafVar  = v.part.z;
#ifdef BENCH_MOTION
    float3 prevN; o.prevWorld=TransformTreePos(v,prevN,g_TemporalParams.x);
#endif
    o.pos      = mul(float4(wp, 1.0), g_ViewProj);
    return o;
}

SceneMRT PSTreeMain(TreePSIn i, bool isFrontFace : SV_IsFrontFace)
{
    float3 wp   = i.worldPos;
    float3 V    = normalize(g_CamPos.xyz - wp);
    float  kind = i.meta.x;

    float3 baseN = normalize(i.worldNrm);
    // Wood tubes supply outward normals. Only flip two-sided foliage.
    float3 faceN = (kind < .5 || isFrontFace) ? baseN : -baseN;
    // Derivatives must be computed before divergent material branches.
    float3 dp1=ddx(wp), dp2=ddy(wp);
    float2 du1=ddx(i.uv), du2=ddy(i.uv);
    float3 dp2perp=cross(dp2,faceN), dp1perp=cross(faceN,dp1);
    float3 tangent=dp2perp*du1.x+dp1perp*du2.x;
    float3 bitangent=dp2perp*du1.y+dp1perp*du2.y;
    float3 leafGeoN=faceN;

    float3 N = baseN, specN = baseN, albedo;
    float  sssWeight = 0.0, roughness = 0.72, specScale = 0.30;

    [branch] if (kind < 0.5)
    {
        float4 bark=g_TexBarkAlbedo.SampleGrad(g_AnisoWrap,i.uv,du1,du2);
        float3 barkNrm=g_TexBarkNormal.SampleGrad(g_AnisoWrap,i.uv,du1,du2).xyz*2.0-1.0;
        float maxL=max(dot(tangent,tangent),dot(bitangent,bitangent));
        float3 barkGeoN=faceN;
        if(maxL>=1e-10)
        {
            float invmax=rsqrt(maxL);
            barkGeoN=normalize(faceN+(tangent*(barkNrm.x*invmax)+bitangent*(barkNrm.y*invmax))*.78);
        }
        N = barkGeoN; specN = barkGeoN;
        float moss=smoothstep(.42,.79,Noise2D(wp.xz*1.9+wp.y*.65)+.17*baseN.z)*(1-smoothstep(.04,.37,i.meta.w));
        albedo=lerp(bark.rgb*float3(.87,.83,.76),float3(.067,.12,.028),moss*.73);
        roughness=lerp(.94,.64,bark.a); specScale=.12+.21*bark.a;
    }
    else // REAL INDIVIDUAL 3D GEOMETRIC LEAF!
    {
        float4 leafAlb=g_TexSingleLeafAlb.SampleGrad(g_AnisoWrap,i.uv,du1,du2);
        clip(leafAlb.a - 0.40);
        float4 leafNrm=g_TexSingleLeafNrm.SampleGrad(g_AnisoWrap,i.uv,du1,du2);
        float maxL=max(dot(tangent,tangent),dot(bitangent,bitangent));
        if(maxL>=1e-10)
        {
            float invmax=rsqrt(maxL);
            float3 mapN=leafNrm.xyz*2.0-1.0;
            leafGeoN=normalize(faceN+(tangent*(mapN.x*invmax)+bitangent*(mapN.y*invmax))*0.90);
        }
        // True 3D individual leaf face + vein normal for sparkling specular & crisp self-shading!
        N = normalize(lerp(faceN, leafGeoN, 0.65));
        specN = leafGeoN;
        float aut = smoothstep(.60,.99,i.meta.z+.17*(i.meta.w-.6)+.14*(i.leafVar-.5));
        float lv  = i.leafVar; // unique per-leaf shade diversity!
        float3 summerLeaf = lerp(float3(0.24, 0.48, 0.14), float3(0.56, 0.70, 0.22), saturate(lv * 0.65 + i.meta.w * 0.45));
        float3 autumnLeaf = lerp(float3(0.56, 0.20, 0.04), float3(0.95, 0.50, 0.08), saturate(lv * 0.70 + i.meta.w * 0.35));
        albedo    = leafAlb.rgb * lerp(summerLeaf, autumnLeaf, aut) * lerp(0.74, 1.24, frac(lv * 13.7));
        albedo*=lerp(float3(.64,.81,.82),float3(1.19,1.04,.87),saturate(.64*i.meta.y+.36*i.meta.w));
        sssWeight = lerp(.48,.96,leafNrm.a);
        // Broaden highlights when a leaf spans only a few render pixels.
        float smallLeaf=smoothstep(.06,.32,max(length(du1),length(du2)));
        roughness=lerp(lerp(.42,.24,leafNrm.a),.54,smallLeaf);
        specScale=lerp(1.02,.58,smallLeaf);
    }

    float sh  = SampleShadowCSM(wp, baseN, i.pos.xy, 0.75);
    float ndl = saturate(dot(N, g_SunDir.xyz) * 0.86 + 0.14);
    float ao  = saturate(i.meta.y);
    float distant = smoothstep(25.0, 65.0, length(g_CamPos.xyz - wp));
    // Tighten distant canopy lighting using the existing per-leaf cavity AO.
    // This complements real shadow-map visibility rather than replacing it.
    float cavity = lerp(1.0, lerp(0.58, 1.0, ao), distant);
    float faceLight = kind > 0.5 ? abs(dot(leafGeoN, g_SunDir.xyz)) : saturate(dot(N, g_SunDir.xyz));
    ndl = lerp(ndl, faceLight, distant * 0.70) * cavity;

    float specGGX = EvalGGXSpecular(specN, V, g_SunDir.xyz, roughness, 0.045) * sh * ao;
    // Strictly zero sun backlighting when in mountain/terrain shadow (prevents glowing leaves behind peaks!)
    float transmission=.68*pow(saturate(dot(-V,g_SunDir.xyz)),3.0)+.32*saturate(dot(-faceN,g_SunDir.xyz));
    float backLit = transmission * sssWeight * sh * (0.35 + 0.65 * i.meta.w) * lerp(1.0, 0.72 * cavity, distant);

    float3 direct  = albedo * (g_SunColorNits.rgb * (ndl * sh * 1.65) + g_SunColorNits.rgb * float3(1.08, 1.24, 0.44) * (backLit * 1.00))
                   + g_SunColorNits.rgb * (specGGX * specScale);
    // Direct sun is blocked by the canopy, but diffuse sky arrives from other directions.
    float skyShadowFloor = g_SunDir.w > 1.5 ? lerp(0.56, 0.38, distant) : lerp(0.68, 0.56, distant);
    float3 ambSky  = lerp(g_HorizonNits.rgb * 0.036, g_ZenithNits.rgb * 0.135, saturate(N.y * 0.5 + 0.5)) * ao * lerp(skyShadowFloor, 1.0, sh);
    float3 ambient = albedo * (ambSky + EvalShadowFill(N, sh, ndl, ao) * 0.85) + EvalNightLights(wp, N, albedo);

    SceneMRT o;
    o.direct  = float4(max(direct, 0.0.xxx), 1.0);
    o.ambient = float4(max(ambient, 0.0.xxx), 1.0);
#ifdef BENCH_MOTION
    o.motion=BenchMotion(wp,i.prevWorld); o.depth=i.pos.z;
#endif
    if (g_ExtraParams.x > 1.5) SetRtSurface(o, faceN, sh, true);
    return o;
}
)HLSL";

static const char *g_SceneHLSL_Part3 = R"HLSL(
// ============================================================================
// PASS D: ULTRA-DENSE 3-TIER GRASS (CASTS REAL SHADOWS INTO 4K CASCADE 0!)
// ============================================================================
struct GrassVSIn { float3 pos : POSITION; float3 norm : NORMAL; float2 uv : TEXCOORD0; float2 meta : TEXCOORD1; float4 posScale : INST_POS; float4 rotTint : INST_ROT; };
struct GrassPSIn { float4 pos : SV_Position; float3 worldPos : TEXCOORD0; float3 worldNrm : TEXCOORD1; float2 uv : TEXCOORD2; float4 meta : TEXCOORD3; nointerpolation float dewSeed : TEXCOORD4;
#ifdef BENCH_MOTION
    float3 prevWorld : TEXCOORD5;
#endif
};

float3 TransformGrassPos(GrassVSIn v, out float3 outNorm, out float outGust, float t)
{
    float c = cos(v.rotTint.x), s = sin(v.rotTint.x);
    float tip = v.meta.x, bend = tip * tip;
    float3 lp = v.pos * v.posScale.w;
    float3 rp = float3(lp.x * c - lp.z * s, lp.y, lp.x * s + lp.z * c);
    float3 rn = float3(v.norm.x * c - v.norm.z * s, v.norm.y, v.norm.x * s + v.norm.z * c);

    float gust1 = sin(t * 2.1 + v.posScale.x * 0.17 + v.posScale.z * 0.13) * 0.5 + 0.5;
    float gust2 = sin(t * 3.4 - v.posScale.x * 0.24 + v.posScale.z * 0.21 + 1.4) * 0.5 + 0.5;
    outGust = gust1 * 0.68 + gust2 * 0.32;
    float micro=sin(t*5.4+v.rotTint.w+v.pos.x*5.1+v.pos.z*4.8)*.036;
    float stiffness=lerp(1.0,.62,v.meta.y);
    outGust*=.72+.28*sin(.81*t+v.posScale.x*.27+v.posScale.z*.11);
    float push=(.07+.30*outGust+micro)*bend*v.posScale.w*stiffness;
    rn.x+=push*.43; rn.z+=push*.20;
    rp.x += push; rp.z += push * 0.46; rp.y -= abs(push) * 0.25;

    outNorm = normalize(lerp(rn, float3(0.0, 1.0, 0.0), 0.30));
    return v.posScale.xyz + rp;
}

struct GrassShadowPSIn { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
GrassShadowPSIn VSGrassShadow(GrassVSIn v)
{
    float3 n; float gust;
    float3 wp=TransformGrassPos(v,n,gust,g_CamPos.w);
    GrassShadowPSIn o;
    o.pos=mul(float4(wp,1),g_ExtraParams.z>.5 ? g_LightViewProjFar : g_LightViewProjNear);
    o.uv=v.uv;
    return o;
}

void PSGrassShadow(GrassShadowPSIn i)
{
    // Match the visible cutout so gaps between blades transmit sunlight.
    // Shadow texels use the light footprint, independent of DLSS mip bias.
    clip(g_TexGrassCardAlb.SampleBias(g_LinearClamp,i.uv,-.35).a-.36);
}

GrassPSIn VSGrassShared(GrassVSIn v)
{
    float3 n; float gust;
    float3 wp = TransformGrassPos(v, n, gust, g_CamPos.w);
    GrassPSIn o;
    o.worldPos = wp; o.worldNrm = n; o.uv = v.uv;
    o.meta = float4(v.meta.x, v.rotTint.z, gust, v.meta.y);
    o.dewSeed = v.rotTint.y;
#ifdef BENCH_MOTION
    float3 prevN; float prevGust; o.prevWorld=TransformGrassPos(v,prevN,prevGust,g_TemporalParams.x);
#endif
    o.pos = mul(float4(wp, 1.0), g_ViewProj);
    return o;
}

SceneMRT ShadeGrassPBR(GrassPSIn i, float3 albedo, float3 diffN, float3 specN, float roughness, float dewSpec)
{
    float3 wp  = i.worldPos;
    float3 V   = normalize(g_CamPos.xyz - wp);
    float  tip = i.meta.x;

    float sh  = SampleShadowCSM(wp, float3(0.0, 1.0, 0.0), i.pos.xy, .55);
    float ndl = saturate(dot(diffN, g_SunDir.xyz) * 0.80 + 0.20);
    float ao  = lerp(0.14, 1.0, pow(tip, 0.78));

    float specGGX = EvalGGXSpecular(specN, V, g_SunDir.xyz, roughness, 0.04) * sh * (0.35 + 0.65 * tip);
    float backLit = pow(saturate(dot(-V, g_SunDir.xyz)), 3.4) * tip * sh * (0.45 + 0.55 * i.meta.z);
    float3 specTint = lerp(float3(1.0, 0.96, 0.84), normalize(albedo + 0.04) * 1.35, 0.32);

    backLit+=.19*tip*sh*saturate(dot(-diffN,g_SunDir.xyz));
    float3 direct  = albedo * (g_SunColorNits.rgb * (ndl * sh * 1.62) + g_SunColorNits.rgb * float3(1.06, 1.22, 0.40) * (backLit * 1.05))
                   + g_SunColorNits.rgb * (specTint * (specGGX * 0.78) + dewSpec * sh);
    float3 ambSky  = lerp(g_HorizonNits.rgb * 0.042, g_ZenithNits.rgb * 0.140, tip) * ao;
    // Indirect fill entering the clump is attenuated along with skylight.
    float3 fill=EvalShadowFill(diffN,sh,ndl,ao)*lerp(.24,.92,ao);
    float3 ambient = albedo * (ambSky + fill) + EvalNightLights(wp, diffN, albedo);

    SceneMRT o;
    o.direct  = float4(max(direct, 0.0.xxx), 1.0);
    o.ambient = float4(max(ambient, 0.0.xxx), 1.0);
#ifdef BENCH_MOTION
    o.motion=BenchMotion(wp,i.prevWorld); o.depth=i.pos.z;
#endif
    if (g_ExtraParams.x > 1.5) {
        SetRtSurface(o,diffN,sh,true);
        o.ambient.a=-1.0-o.ambient.a; // both signs set identify grass in the RT tile
    }
    return o;
}

SceneMRT PSNearGrassMain(GrassPSIn i, bool isFrontFace : SV_IsFrontFace)
{
    float tip = i.meta.x;
    float3 N  = normalize(isFrontFace ? i.worldNrm : -i.worldNrm);

    float across = i.uv.x * 2.0 - 1.0;
    float3 rightEst = normalize(cross(float3(0.0, 1.0, 0.0), N) + float3(0.001, 0.0, 0.001));
    float ridge = sin(across * 12.0) * 0.10;
    float3 specN = normalize(N + rightEst * (across * 0.55 + ridge) + float3(0.0, (0.5 - tip) * 0.25, 0.0));

    float3 rootCol  = float3(0.011, 0.036, 0.008);
    float3 lushTip  = lerp(float3(0.068, 0.210, 0.030), float3(0.205, 0.175, 0.028), i.meta.y);
    float3 stalkTip = lerp(float3(0.24, 0.18, 0.036), float3(0.32, 0.22, 0.042), i.meta.y);
    float3 tipCol   = lerp(lushTip, stalkTip, i.meta.w * smoothstep(0.50, 0.95, tip));

    float rib=.80+.15*(1.0-abs(across))+.13*exp2(-abs(across)*13);
    float dryTip=smoothstep(.67,1,tip)*smoothstep(.54,.96,i.dewSeed);
    tipCol=lerp(tipCol,float3(.36,.25,.078),dryTip*.67);
    // Sparse analytic droplet highlights anchored in blade UVs (no animated
    // screen-space noise). Curved droplet normals produce real view/light-
    // dependent glints with smooth coverage and the existing TAA.
    float dewSpec = 0.0;
    if (i.dewSeed > 0.82 && g_SunDir.w < 1.5)
    {
        float2 q = (i.uv-float2(0.50,lerp(0.46,0.84,frac(i.dewSeed*23.7))))/float2(0.24,0.047);
        float r2 = dot(q,q);
        float coverage = 1.0-smoothstep(0.72,1.0,r2);
        float3 dropN = normalize(N*sqrt(max(1.0-r2,0.04))+rightEst*q.x+float3(0,1,0)*q.y);
        float3 halfV = normalize(normalize(g_CamPos.xyz-i.worldPos)+g_SunDir.xyz);
        dewSpec = coverage * pow(saturate(dot(dropN,halfV)),32.0)*2.8;
    }
    return ShadeGrassPBR(i, lerp(rootCol, tipCol, tip) * rib, N, specN, lerp(0.36, 0.24, tip),dewSpec);
}

SceneMRT PSMidGrassMain(GrassPSIn i, bool isFrontFace : SV_IsFrontFace)
{
    float4 cardAlb = g_TexGrassCardAlb.Sample(g_AnisoWrap, i.uv);
    float4 cardNrm = g_TexGrassCardNrm.Sample(g_AnisoWrap, i.uv);
    float3 baseN   = normalize(isFrontFace ? i.worldNrm : -i.worldNrm);
    float3 specN   = PerturbNormalCotangent(baseN, i.worldPos, i.uv, cardNrm.xyz * 2.0 - 1.0, 0.92);
    clip(cardAlb.a - 0.36);

    float3 tint  = lerp(float3(0.62, 0.86, 0.54), float3(0.96, 0.78, 0.40), i.meta.y);
    float3 diffN = normalize(lerp(baseN, specN, 0.45));
    return ShadeGrassPBR(i, cardAlb.rgb * tint, diffN, specN, lerp(0.40, 0.26, cardNrm.a),0.0);
}

// ============================================================================
// PASS E: HDR SKY DOME (Depth-Tested at z = 1.0)
// ============================================================================
struct FullscreenPSIn { float4 pos : SV_Position; float2 uv : TEXCOORD0; };

FullscreenPSIn VSSky(uint id : SV_VertexID)
{
    FullscreenPSIn o;
    o.uv  = float2((id == 1) ? 2.0 : 0.0, (id == 2) ? 2.0 : 0.0);
    o.pos = float4(o.uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.999999, 1.0);
    return o;
}

)HLSL";
static const char *g_BalloonHLSL = R"HLSL(
// The rainbow balloon flies over the valley, ahead of the far ridge.
// Scale the envelope and drift with distance to keep the framing.
float BalloonSize(int id) { return id==0 ? 2.65 : (id==1 ? 2.8 : 3.8); }
float3 BalloonCenter(int id,float time)
{
    float3 base=id==0 ? float3(-31,31.5,64) : (id==1 ? float3(-25,58,118) : float3(38,51,115));
    float phase=float(id)*1.71;
    float3 drift=float3(-5.0*sin(time*.045+phase),.75*sin(time*.34+phase),
                        -2.8*sin(time*.045+phase+.3));
    return base+drift*(id==0 ? .62 : 1.0);
}

// A tight quad bounds each ray intersection. Only the analytic surface
// writes depth, so trees and terrain can cover individual parts of it.
struct BalloonPSIn {
    float4 pos : SV_Position;
    float3 world : TEXCOORD0;
    nointerpolation uint index : TEXCOORD1;
};

BalloonPSIn VSBalloon(uint vid : SV_VertexID)
{
    BalloonPSIn o;
    uint k=vid%6u;
    o.index=vid/6u;
    float3 center=BalloonCenter(int(o.index),g_CamPos.w);
    float3 view=normalize(center-g_CamPos.xyz);
    float3 right=normalize(cross(float3(0,1,0),view));
    float3 up=cross(view,right);
    float x=(k==1u || k==2u || k==4u) ? 1.16 : -1.16;
    float y=(k==2u || k>=4u) ? 1.24 : -2.20;
    o.world=center+(x*right+y*up)*BalloonSize(int(o.index));
    o.pos=mul(float4(o.world,1),g_ViewProj);
    return o;
}

void BalloonEllipsoid(float3 ro,float3 rd,float3 center,float3 radii,
                      int hemisphere,int material,inout float nearest,
                      inout float3 normal,inout int part)
{
    float3 q=(ro-center)/radii, d=rd/radii;
    float a=dot(d,d), b=dot(q,d), c=dot(q,q)-1.0;
    float disc=b*b-a*c;
    if(disc<0.0) return;
    float root=sqrt(disc);
    float2 ts=float2(-b-root,-b+root)/a;
    [unroll] for(int k=0;k<2;++k)
    {
        float t=ts[k];
        float3 p=ro+rd*t-center;
        if(t>0.0 && t<nearest && (hemisphere==0 ||
           (hemisphere>0 && p.y>=0.0) || (hemisphere<0 && p.y<=0.0)))
        {
            nearest=t; normal=normalize(p/(radii*radii)); part=material;
        }
    }
}

void BalloonBasket(float3 ro,float3 rd,inout float nearest,inout float3 normal,inout int part)
{
    const float3 center=float3(0,-1.80,0), halfSize=float3(0.19,0.155,0.16);
    float3 q=ro-center;
    float3 invD=1.0/float3(abs(rd.x)<1e-6?(rd.x<0?-1e-6:1e-6):rd.x,
                         abs(rd.y)<1e-6?(rd.y<0?-1e-6:1e-6):rd.y,
                         abs(rd.z)<1e-6?(rd.z<0?-1e-6:1e-6):rd.z);
    float3 lo=(-halfSize-q)*invD, hi=(halfSize-q)*invD;
    float3 near3=min(lo,hi), far3=max(lo,hi);
    float t=max(near3.x,max(near3.y,near3.z));
    float exitT=min(far3.x,min(far3.y,far3.z));
    if(t>0.0 && t<nearest && t<=exitT)
    {
        nearest=t;
        normal=near3.x>=near3.y && near3.x>=near3.z?float3(-sign(rd.x),0,0):
               (near3.y>=near3.z?float3(0,-sign(rd.y),0):float3(0,0,-sign(rd.z)));
        part=2;
    }
}

// Slender suspension cables between throat and basket corners. Intersect
// the finite cylinder surface; cable thickness is slightly exaggerated for
// readability at the authored distance, not a screen-space outline.
void BalloonCable(float3 ro,float3 rd,float3 a,float3 b,
                  inout float nearest,inout float3 normal,inout int part)
{
    float3 axis=b-a, q=ro-a;
    float len2=dot(axis,axis);
    float3 dPerp=rd-axis*(dot(rd,axis)/len2);
    float3 qPerp=q-axis*(dot(q,axis)/len2);
    float aa=dot(dPerp,dPerp), bb=dot(dPerp,qPerp);
    float cc=dot(qPerp,qPerp)-0.011*0.011;
    float disc=bb*bb-aa*cc;
    if(aa<1e-8 || disc<0.0) return;
    float t=(-bb-sqrt(disc))/aa;
    float3 p=q+rd*t;
    float u=dot(p,axis)/len2;
    if(t>0.0 && t<nearest && u>=0.0 && u<=1.0)
    {
        nearest=t; normal=normalize(p-axis*u); part=3;
    }
}

float BalloonStripe(float x,float width,float footprint)
{
    float d=abs(frac(x+0.5)-0.5);
    float coverage=1.0-smoothstep(max(0.0,width-footprint*0.5),width+footprint*0.5,d);
    return lerp(coverage,saturate(2.0*width),smoothstep(0.22,0.70,footprint));
}

float3 BalloonPalette(int id,int panel,int row)
{
    // Linear BT.2020 fabric reflectances, deliberately not pure primaries.
    // Warm rainbow, blue/cream and silver satin.
    if(id==0)
    {
        int c=panel%4;
        return c==0?float3(0.78,0.065,0.045):c==1?float3(0.90,0.54,0.045):
               c==2?float3(0.86,0.83,0.57):float3(0.14,0.39,0.72);
    }
    if(id==1)
        return (panel+row)%3==0?float3(0.84,0.86,0.79):float3(0.045,0.24,0.68);
    return float3(0.85,0.86,0.88);
}

// Antialiased ink strokes on the silver envelope, with a range of spatial
// frequencies and contrast levels for highlight recovery/sharpening tests.
float BalloonInkLine(float2 p,float2 a,float2 b,float width,float aa)
{
    float2 ab=b-a;
    float t=saturate(dot(p-a,ab)/max(dot(ab,ab),1e-6));
    float d=length(p-a-ab*t);
    return 1.0-smoothstep(max(0.0,width-aa*0.5),width+aa*0.5,d);
}

float3 BalloonSilverPrint(float3 p,float pixelLocal,float az)
{
    // Fixed artwork in envelope space. The emblem faces the valley camera
    // and wraps around the circumference instead of facing the screen.
    float turn=frac(az-0.35+0.5)-0.5;
    float2 q=float2(turn*6.2831853,p.y+0.23);
    float aa=max(0.006,pixelLocal/max(0.40,length(p.xz)));
    float rad=length(q);
    float fineRing=1.0-smoothstep(max(0.0,0.012-aa*0.5),0.012+aa*0.5,abs(rad-0.46));
    float outer=1.0-smoothstep(max(0.0,0.025-aa*0.5),0.025+aa*0.5,abs(rad-0.64));
    float inner=1.0-smoothstep(max(0.0,0.009-aa*0.5),0.009+aa*0.5,abs(rad-0.56));
    // Printed alpine panorama with distinct long edges, diagonal peaks and
    // finer secondary ridgelines. Keep the line art broad enough to resolve.
    float mountain=max(BalloonInkLine(q,float2(-0.49,-0.17),float2(-0.22,0.22),0.021,aa),
                       BalloonInkLine(q,float2(-0.22,0.22),float2(-0.02,-0.08),0.021,aa));
    mountain=max(mountain,BalloonInkLine(q,float2(-0.13,-0.01),float2(0.12,0.34),0.020,aa));
    mountain=max(mountain,BalloonInkLine(q,float2(0.12,0.34),float2(0.49,-0.17),0.020,aa));
    float ridge=max(BalloonInkLine(q,float2(0.12,0.34),float2(0.17,0.04),0.009,aa),
                    BalloonInkLine(q,float2(-0.22,0.22),float2(-0.27,-0.04),0.009,aa));
    float base=BalloonInkLine(q,float2(-0.42,-0.26),float2(0.42,-0.26),0.014,aa);
    float2 sunP=q-float2(-0.36,0.28);
    float sun=1.0-smoothstep(max(0.0,0.075-aa*0.5),0.075+aa*0.5,length(sunP));
    // Subtle guilloche and engraved diagonal lines on otherwise bright fabric.
    float hatchArea=(1.0-smoothstep(0.36,0.43,abs(q.x)))*
                    (1.0-smoothstep(0.075,0.13,abs(q.y+0.36)));
    float hatch=BalloonStripe(q.x*13.0+q.y*8.0,0.12,aa*15.3)*hatchArea;
    float scrollArea=(1.0-smoothstep(0.59,0.68,abs(q.x)))*
                     (1.0-smoothstep(0.09,0.13,abs(q.y-0.78)));
    float scroll=BalloonStripe(q.y*13.0+0.32*sin(q.x*20.0),0.10,aa*14.0)*scrollArea;
    float strong=saturate(max(max(outer*0.68,mountain),base*0.7)+sun*0.75);
    float subtle=saturate(max(max(fineRing*0.25,inner*0.30),ridge*0.58)+hatch*0.27+scroll*0.22);
    float3 silver=float3(0.85,0.86,0.88);
    // Gray-blue ink rather than emissive or clipped black/white graphics.
    return lerp(lerp(silver,float3(0.34,0.37,0.41),subtle),
                float3(0.12,0.15,0.19),strong*0.82);
}

float4 EvalSkyStress(float2 ndc,float3 rd);
SceneMRT PSBalloon(BalloonPSIn i, out float sceneDepth : SV_Depth)
{
    int id=int(i.index);
    float3 origin=g_CamPos.xyz;
    float3 rd=normalize(i.world-origin);
    // Keep the optional wire and specular target in front of the two
    // distant balloons. The nearer envelope is on the other side of the rig.
    float2 ndc=i.pos.xy*g_ScreenParams.zw*float2(2,-2)+float2(-1,1);
    float4 stress=EvalSkyStress(ndc,rd);
    float tScene=g_CamPos.w;
    float3 center=BalloonCenter(id,tScene);
    float size=BalloonSize(id);
    float3 offset=origin-center;
    float phase=float(id)*1.71;
    // A small angular sway of the whole envelope and basket.
    float tilt=0.025*sin(tScene*0.65+phase), ct=cos(tilt), st=sin(tilt);
    float3 ro=float3(ct*offset.x+st*offset.y,-st*offset.x+ct*offset.y,offset.z)/size;
    float3 ray=float3(ct*rd.x+st*rd.y,-st*rd.x+ct*rd.y,rd.z);
    float nearest=1e5;
    float3 localN=0.0.xxx;
    int localPart=-1;
    BalloonEllipsoid(ro,ray,0.0.xxx,float3(1,1.04,1),1,0,nearest,localN,localPart);
    BalloonEllipsoid(ro,ray,0.0.xxx,float3(1,1.28,1),-1,0,nearest,localN,localPart);
    BalloonEllipsoid(ro,ray,float3(0,-1.23,0),float3(0.24,0.24,0.24),0,1,nearest,localN,localPart);
    BalloonBasket(ro,ray,nearest,localN,localPart);
    [unroll] for(int k=0;k<4;++k)
    {
        float2 side=float2(k%2==0?-1.0:1.0,k<2?-1.0:1.0);
        BalloonCable(ro,ray,float3(side.x*0.11,-1.41,side.y*0.11),
                     float3(side.x*0.17,-1.65,side.y*0.14),nearest,localN,localPart);
    }
    if(localPart<0) discard;
    float nearestWorld=nearest*size;
    float3 N=float3(ct*localN.x-st*localN.y,st*localN.x+ct*localN.y,localN.z);
    float3 p=ro+ray*nearest;
    int part=localPart;
    float3 V=-rd, L=g_SunDir.xyz;
    float3 hit=origin+rd*nearestWorld;
#ifdef BENCH_MOTION
    // p is the winning intersection in normalized envelope/basket/cable
    // local space. Apply the same balloon's prior rigid transform to it.
    // Inverse of the current ray-space rotation: Rz(+tilt)*p*size + center.
    float prevTime=g_TemporalParams.x;
    float3 prevCenter=BalloonCenter(id,prevTime);
    float prevTilt=0.025*sin(prevTime*0.65+phase);
    float pc=cos(prevTilt),ps=sin(prevTilt);
    float3 previousWorld=prevCenter+size*float3(pc*p.x-ps*p.y,ps*p.x+pc*p.y,p.z);
    // Exact zero object motion on pause/history reset; avoid reconstruction
    // roundoff when the pose has not changed.
    if(prevTime==tScene)previousWorld=hit;
#endif
    float pixelLocal=max(nearestWorld*1.10*g_ScreenParams.w/size,0.001);
    float3 albedo=float3(0.22,0.10,0.035);
    float rough=0.68;
    float fabric=0.0;
    float seamShade=1.0;
    if(part==0 || part==1)
    {
        // Sixteen sewn gores and horizontal panel rows. Circumferential
        // filtering fades seams at poles and wherever the fabric is unresolved.
        float az=atan2(p.z,p.x)/6.2831853+0.5+float(id)*0.073+
                 0.018*sin(tScene*0.11+float(id));
        float around=frac(az)*16.0;
        float rows=(p.y+1.50)*3.2;
        float radius=max(length(p.xz),0.055);
        float aaU=pixelLocal*16.0/(6.2831853*radius);
        float aaV=pixelLocal*3.2;
        float seam=max(BalloonStripe(around,0.024,aaU),BalloonStripe(rows,0.018,aaV));
        int panel=(int)floor(around);
        int row=(int)floor(rows);
        // Colored long gores with a few checkered decorative bands.
        int colorRow=(row==3 || row==5)?row:0;
        // Blend adjacent colored gores only across the projected pixel
        // footprint; retain sharp readable seams without pole aliasing.
        float edge=min(frac(around),1.0-frac(around));
        int adjacent=(panel+(frac(around)<0.5?15:1))%16;
        float edgeBlend=0.5*(1.0-smoothstep(0.0,max(0.001,aaU*0.5),edge));
        albedo=lerp(BalloonPalette(id,panel,colorRow),
                    BalloonPalette(id,adjacent,colorRow),edgeBlend);
        float band=1.0-smoothstep(0.055,0.10,abs(p.y-0.60));
        albedo=lerp(albedo,float3(0.86,0.86,0.73),band*0.72);
        float cap=smoothstep(0.86,1.04,p.y);
        albedo=lerp(albedo,float3(0.72,0.72,0.63),cap);
        if(id==2 && part==0)
        {
            // Fixed print azimuth (no independent texture drift).
            float printAz=atan2(p.z,p.x)/6.2831853+0.5+float(id)*0.073;
            albedo=BalloonSilverPrint(p,pixelLocal,printAz);
        }
        float variation=Hash21(float2(panel,row)+float(id)*17.0);
        // Subtle ripstop weave and sewn ridges, only where resolved.
        float weaveFade=1.0-smoothstep(0.018,0.060,pixelLocal);
        float weave=sin(around*18.849556)*sin(rows*25.13274);
        float panelFade=1.0-smoothstep(0.30,0.85,max(aaU,aaV));
        albedo*=1.0+(variation-0.5)*0.055*panelFade+weave*0.022*weaveFade;
        seamShade=1.0-0.15*seam;
        if(part==1) albedo=float3(0.17,0.095,0.045);
        fabric=part==0?1.0:0.35;
        // Silver-coated satin cloth remains a fabric, not a chrome sphere.
        rough=(id==2 && part==0)?0.43:0.72;
    }
    else if(part==2)
    {
        float weave=BalloonStripe(p.y*40.0,0.10,pixelLocal*40.0)*
                    BalloonStripe((p.x+p.z)*37.0,0.12,pixelLocal*37.0);
        albedo*=1.0+0.22*weave;
        if(p.y>-1.68) albedo*=0.58;
    }
    else albedo=float3(0.055,0.045,0.035);

    float3 cloudEntry=center+L*max(0.0,(CLOUD_BASE-center.y)/max(L.y,0.05));
    float sunT=CloudSunTransmittance(cloudEntry,8);
    float ndl=saturate(dot(N,L));
    float3 ground=g_HorizonNits.rgb*float3(0.15,0.19,0.12)+
                  g_SunColorNits.rgb*float3(0.025,0.040,0.018);
    float up=saturate(N.y*0.5+0.5);
    float3 surface;
    [branch] if((id==0 || id==1) && part==0)
    {
        // Matte nylon integrates a whole hemisphere of skylight. Diffuse
        // light inside the envelope reaches even the side facing away
        // from the sun, with less transmission at the gathered skirt.
        float3 skyFill=lerp(g_HorizonNits.rgb,g_ZenithNits.rgb,.38);
        float3 diffuse=lerp(ground,skyFill,.34+.61*up);
        float skirt=smoothstep(-1.26,-.70,p.y);
        // The blue canopy has an opaque lining. Its sewn panels remain
        // visible even in direct alignment with the low sun or moon.
        float through=id==0 ? lerp(.035,.105,skirt)*(.82+.18*N.y) : 0.0;
        float3 sunlight=g_SunColorNits.rgb*sunT*(through+.78*ndl);
        surface=albedo*seamShade*(diffuse+sunlight);
    }
    else
    {
        float3 skyDir=normalize(float3(0.30*N.x,0.88,0.30*N.z));
        float3 cloudSky=EvalSkyNits(hit,skyDir,10,3);
        float3 ambient=lerp(ground,cloudSky,0.28+0.62*up);
        float3 direct=g_SunColorNits.rgb*(ndl*sunT*1.45);
        float satin=(id==2 && part==0)?1.0:0.0;
        float spec=EvalGGXSpecular(N,V,L,rough,lerp(0.04,0.12,satin));
        float grazing=pow(1.0-saturate(dot(N,V)),2.0);
        float back=saturate(-dot(N,L));
        float forward=saturate(dot(rd,L));
        float transmission=fabric*back*(0.075+0.26*grazing)*(0.55+0.45*forward)*sunT;
        float3 sheen=cloudSky*(satin*(0.055+0.22*grazing));
        surface=albedo*seamShade*(ambient+direct+g_SunColorNits.rgb*transmission+sheen)
                +g_SunColorNits.rgb*(spec*sunT*0.38);
    }
    // Only the air between the eye and the opaque hit contributes haze.
    // Sampling the background here projected the sun, moon and stars
    // through the envelope even though the depth test was correct.
    float trans=exp(-nearestWorld*0.00032);
    float3 air=lerp(g_HorizonNits.rgb,g_ZenithNits.rgb,pow(saturate(rd.y),.46));
    float3 radiance=max(lerp(air,surface,trans),0.0.xxx);
    float4 projected=mul(float4(hit,1),g_ViewProj);
    sceneDepth=projected.z/projected.w;
    // The material is already lit. Use the same composite bypass as lamps.
    SceneMRT o;
    o.direct=float4(stress.rgb+radiance*(1-stress.a),2048.0);
    o.ambient=0.0.xxxx;
#ifdef BENCH_MOTION
    o.motion=lerp(BenchMotion(hit,previousWorld),BenchMotion(hit,hit),stress.a);
    o.depth=sceneDepth;
#endif
    return o;
}
)HLSL";
static const char *g_LakeSunHLSL = R"HLSL(
// Evaluate directional highlights in the depth-tested water draw so opaque
// grass coverage and specular radiance enter the same temporal sample.
float3 LakeSunGlints(float3 N,float3 V,float2 roughness,float visibility)
{
    [branch] if(visibility<=0) return 0.0.xxx;
    float3 L=g_SunDir.xyz;
    float nl=dot(N,L);
    float nv=dot(N,V);
    if(min(nl,nv)<=0) return 0.0.xxx;

    // Anisotropic GGX in the tangent frame of the actual wave. The same
    // normal directs the sky and traced reflections. No extra slope gain.
    float2 windAxis=LakeWindAxis();
    float3 windDir=float3(windAxis.x,0,windAxis.y);
    float3 T=normalize(windDir-N*dot(windDir,N));
    float3 B=cross(N,T);
    float3 H=normalize(V+L);
    float2 h=float2(dot(H,T),dot(H,B))/roughness;
    float nh=saturate(dot(N,H));
    float d=dot(h,h)+nh*nh;
    float distribution=rcp(3.14159265*roughness.x*roughness.y*d*d);

    // Height-correlated Smith visibility, including the incident cosine.
    float2 v=roughness*float2(dot(V,T),dot(V,B));
    float2 l=roughness*float2(dot(L,T),dot(L,B));
    float masking=.5*nl/max(.0001,nl*sqrt(nv*nv+dot(v,v))+nv*sqrt(nl*nl+dot(l,l)));
    float fresnel=.0204+.9796*pow(1-saturate(dot(V,H)),5);
    // Lift well-aligned facets without brightening the whole lake.
    float specular=distribution*masking*fresnel;
    float peakGain=lerp(1.0,3.8,smoothstep(.025,.34,specular));
    float3 glint=g_SunColorNits.rgb*(visibility*specular*peakGain);
    return all(isfinite(glint)) ? glint : 0.0.xxx;
}
)HLSL";

static const char *g_SkyWaterHLSL = R"HLSL(

// World-anchored artifact stress rig, sampled BEFORE TAA/SSAA and HDR
// encoding. Open wire lattice reveals subpixel aliasing against clouds;
// isolated subpixel reflectors on a dark plate expose firefly amplification.
// No screen-space or frame-random noise: camera rotation and sample jitter
// are the only sources of changing subpixel coverage in this fixed target.
float StressSegmentDistance(float2 p, float2 a, float2 b)
{
    float2 d=b-a;
    return length(p-a-d*saturate(dot(p-a,d)/max(dot(d,d),1e-8)));
}

bool EvalArtifactStressNits(float3 origin, float3 rd, out float3 result)
{
    result=0.0.xxx;
    if (rd.z<=0.001) return false;
    float t=(78.0-origin.z)/rd.z;
    if (t<=0.0) return false;
    // Near the upper-central sky, clear of the distant balloon envelopes.
    float2 p=(origin+t*rd).xy-float2(18.0,39.0);
    if (abs(p.x)>6.6 || abs(p.y)>3.4) return false;
    float night=g_SunDir.w>1.5 ? 0.10 : 1.0;
    float3 metal=float3(9.0,12.0,15.0)*night;

    // Left: open lattice of dark wires, with widths spanning subpixel
    // through several pixels at 3440x1440. No analytical coverage smoothing:
    // spatial reference integration and TAA determine the true coverage.
    if (p.x<-0.35)
    {
        float2 q=p+float2(3.45,0.0);
        bool frame=(abs(abs(q.x)-2.9)<0.075 && abs(q.y)<3.05) ||
                   (abs(abs(q.y)-3.0)<0.075 && abs(q.x)<2.95);
        bool wire=false;
        if (abs(q.x)<2.85 && abs(q.y)<2.95)
        {
            float k=clamp(floor((q.x+2.55)/0.70+0.5),0.0,7.0);
            float x=-2.55+k*0.70;
            float radius=0.010+0.010*k;
            wire=abs(q.x-x)<radius;
            wire=wire || StressSegmentDistance(q,float2(-2.85,-2.9),float2(2.85,2.9))<0.022;
            wire=wire || StressSegmentDistance(q,float2(-2.85,2.9),float2(2.85,-2.9))<0.038;
            wire=wire || abs(q.y-0.65)<0.016 || abs(q.y+0.85)<0.052;
        }
        if (frame || wire) { result=metal; return true; }
        return false;
    }

    // Right: matte charcoal reflector plate with a sparse grid of fixed
    // bright, tiny circular highlights. Distinct sizes and radiance levels
    // make bright isolated pixels, subpixel dots and small highlight clusters.
    float2 q=p-float2(3.3,0.0);
    if (abs(q.x)>2.85 || abs(q.y)>2.85) return false;
    if (abs(q.x)>2.72 || abs(q.y)>2.72) { result=metal*2.0; return true; }
    float3 base=float3(4.0,5.5,7.0)*night;
    float2 cell=floor((q+2.6)/1.04);
    float2 f=frac((q+2.6)/1.04)-0.5;
    float id=cell.x+5.0*cell.y;
    float2 offset=float2(frac(id*0.61803399),frac(id*0.38196601))-0.5;
    float2 local=f*1.04-offset*0.30;
    float radius=0.014+0.014*fmod(id,5.0);
    float radiance=lerp(900.0,10000.0,frac(id*0.27182818+0.2));
    float3 tint=lerp(float3(1.0,0.86,0.68),1.0.xxx,frac(id*0.41421356));
    result=base;
    if (dot(local,local)<radius*radius) result=tint*radiance*night;
    return true;
}

// Cancel the projection's Halton offset when sampling the stationary test
// target. The sky/scene itself retains its normal temporal sampling.
float3 StressRay(float2 ndc)
{
    float4 w=mul(float4(ndc+g_TemporalParams.zw,1,1),g_InvViewProj);
    return normalize(w.xyz/w.w-g_CamPos.xyz);
}
float4 StableStressCoverage(float2 ndc)
{
    float3 ray=StressRay(ndc);
    // Cheap conservative reject: the rig occupies a small part of the sky.
    // The projected pixel footprint gives an expanded test at low resolution.
    float2 p=(g_CamPos.xyz+(78.0-g_CamPos.z)/max(ray.z,0.001)*ray).xy-float2(18,39);
    float2 margin=abs(ddx(p))+abs(ddy(p))+0.01;
    if(ray.z<=0.001 || any(abs(p)>float2(6.6,3.4)+margin))return 0.0.xxxx;
    float4 accum=0.0.xxxx;
    // Fixed 4x4 subpixel grid, integrated in linear HDR, not PQ.
    // Unlike a single jittered sample, narrow wires/glints retain coverage
    // without on/off changes every Halton phase.
    [loop] for(int y=0;y<4;++y)
    {
        [loop] for(int x=0;x<4;++x)
        {
            float2 o=(float2(x,y)+0.5)/4.0-0.5;
            float3 r=StressRay(ndc+o*float2(2,-2)*g_ScreenParams.zw);
            float3 n;
            if(EvalArtifactStressNits(g_CamPos.xyz,r,n))accum+=float4(n,1.0);
        }
    }
    return accum*(1.0/16.0);
}
float4 EvalSkyStress(float2 ndc,float3 rd)
{
    float4 stress=0.0.xxxx;
    [branch] if (g_JitterParams.z > 0.5)
    {
        [branch] if(g_TemporalParams.y>0.5)
            stress=StableStressCoverage(ndc);
        else
        {
            float3 raw;
            if(EvalArtifactStressNits(g_CamPos.xyz,rd,raw))stress=float4(raw,1.0);
        }
    }
    return stress;
}
BENCH_SKYWATER_TYPE PSSky(FullscreenPSIn i) BENCH_SKYWATER_SEMANTIC
{
    float2 ndc=float2(i.uv.x*2.0-1.0,1.0-i.uv.y*2.0);
    float4 wp4=mul(float4(ndc,1.0,1.0),g_InvViewProj);
    float3 rd=normalize(wp4.xyz/wp4.w-g_CamPos.xyz);
    float4 stress=EvalSkyStress(ndc,rd);
    if(stress.a>=1.0)return BENCH_SKYWATER_OUTPUT(float4(stress.rgb,1.0),wp4.xyz/wp4.w,1.0);
    const int cloudSteps = 48;
    const int lightSteps = 8;
#ifdef BENCH_MOTION
    float2 cloudInfo;
    float3 sky=EvalSkyNitsWithCloudInfo(g_CamPos.xyz,rd,cloudSteps,lightSteps,1.0,true,cloudInfo);
    SkyWaterMRT o=BenchSkyWater(float4(stress.rgb+sky*(1.0-stress.a),1.0),wp4.xyz/wp4.w,1.0);
    // Cloud density is sampled at world.xz + wind*time. A density feature
    // therefore moves in the opposite direction to the sampling offset.
    // Reproject its previous world position, not a stationary far-plane point.
    // Hardware sky depth remains unchanged; only the SL depth MRT is updated.
    [branch] if(g_TestParams.w<0.5 && cloudInfo.y>1e-5)
    {
        float3 currentWorld=g_CamPos.xyz+rd*cloudInfo.x;
        float dt=g_CamPos.w-g_TemporalParams.x;
        float2 delta=CLOUD_WIND*dt;
        float3 previousWorld=currentWorld+float3(delta.x,0,delta.y);
        float4 clip=mul(float4(currentWorld,1),g_ViewProjNoJit);
        // Transparent edges have mixed clear-sky/cloud radiance. Fade the
        // motion/depth contribution rather than switching abruptly.
        float coverage=smoothstep(0.02,0.65,cloudInfo.y)*(1.0-stress.a);
        o.motion=lerp(o.motion,BenchMotion(currentWorld,previousWorld),coverage);
        o.depth=lerp(1.0,saturate(clip.z/max(clip.w,1e-5)),coverage);
    }
    return o;
#else
    float3 sky=EvalSkyNits(g_CamPos.xyz, rd, cloudSteps, lightSteps);
    return BENCH_SKYWATER_OUTPUT(float4(stress.rgb+sky*(1.0-stress.a), 1.0),wp4.xyz/wp4.w,1.0);
#endif
}

// ============================================================================
// PASS F: DEPTH-AWARE ANIMATED ALPINE LAKE WATER
// ============================================================================
struct WaterVSIn { float3 pos : POSITION; };
struct WaterPSIn { float4 pos : SV_Position; float3 worldPos : TEXCOORD0; };

WaterPSIn VSWaterMain(WaterVSIn v)
{
    WaterPSIn o;
    o.worldPos = v.pos;
    o.pos      = mul(float4(v.pos, 1.0), g_ViewProj);
    return o;
}

float LinearizeDepth(float d)
{
    float zn = g_SunScreen.z, zf = g_SunScreen.w;
    return (zn * zf) / max(zf - d * (zf - zn), 1e-4);
}

struct LakeOutput
{
    float4 color : SV_Target0;
#ifdef BENCH_MOTION
    float2 motion : SV_Target1;
    float depth : SV_Target2;
    float2 sunMask : SV_Target3;
#else
    float2 sunMask : SV_Target1;
#endif
};

LakeOutput PSWaterMain(WaterPSIn i)
{
    float3 wp = i.worldPos;
    float3 V  = normalize(g_CamPos.xyz - wp);
    float  t  = g_CamPos.w;

    // Depth is a discontinuous geometry buffer, not a filterable colour map.
    float bgDepth = LinearizeDepth(g_TexSceneDepth.Load(int3(i.pos.xy,0)).r);
    float myDepth = LinearizeDepth(i.pos.z);
    float waterThickness = max(bgDepth - myDepth, 0.0);

    float range=length(g_CamPos.xyz-wp);
    float path=waterThickness*range/max(myDepth,.01);
    float2 roughness;
    float3 wn=LakeSurface(wp.xz,t,range,V,g_ScreenParams.w,roughness);
    float3 reflDir=LakeReflection(-V,wn);
    float fresnel=.0204+.9796*pow(1-saturate(dot(V,wn)),5);
    bool tracedLake=g_ExtraParams.x>1.5;

    const int reflClouds = 20;
    const int reflLightSteps = 4;
    float sh=SampleShadowCSM(wp,float3(0,1,0),i.pos.xy,1.0);
    float4 rtRefl = 0.0.xxxx;
    if (tracedLake)
    {
        rtRefl = g_TexWaterRtRefl.Load(int3(i.pos.xy, 0));
        // Reject non-finite samples, invalid rays and pane reflections.
        if(!all(isfinite(rtRefl)) || rtRefl.a>=2.0 || rtRefl.a < -2.0) rtRefl=0.0.xxxx;
        // Negative coverage encodes an occluded solar ray even for sky misses.
        if(rtRefl.a<0) {
            rtRefl.a=saturate(-1.0-rtRefl.a);
            sh=0;
        }
    }
    // A fully covered mountain or tree reflection needs no cloud ray march.
    float3 reflSky = max(rtRefl.rgb,0.0.xxx);
    [branch] if (rtRefl.a < 1.0)
    {
        float2 unused;
        float3 sky=EvalSkyNitsWithCloudInfo(wp,reflDir,reflClouds,reflLightSteps,sh,g_SunDir.w>1.5,unused);
        if(!all(isfinite(sky))) sky=lerp(g_HorizonNits.rgb,g_ZenithNits.rgb,pow(saturate(reflDir.y),.46));
        // Keep indirect sky light in shade. Reflected geometry carries
        // its own lighting, independent of visibility at the lake surface.
        reflSky=lerp(sky*(.62+.38*sh),rtRefl.rgb,rtRefl.a);
    }

    // The sky already includes the broad solar halo. Keep the existing
    // moon response; daylight GGX is added below after computing foam.
    float3 glint=0.0.xxx;
    if(g_SunDir.w>1.5) {
        float nh=saturate(dot(wn,normalize(g_SunDir.xyz+V)));
        float spec=.14*pow(nh,65)+.39*pow(nh,340)+.72*pow(nh,1120);
        glint=g_SunColorNits.rgb*(3.5*sh*spec);
    }

    // The existing opaque draw supplies the actual submerged rock and lake
    // bed. Fade it by optical path length, preserving clear water at shore.
    float3 deep=g_SunDir.w>1.5 ? float3(.19,.62,1.24) : float3(1.6,9.2,15.4);
    float3 shoal=g_SunDir.w>1.5 ? float3(.56,2.4,2.5) : float3(11,46,39);
    float3 trans=exp(-path*float3(1.12,.47,.31));
    float3 scatter=lerp(deep,shoal,trans)*(.30+.70*sh);
    float opacity=1-exp(-path*.66);
    float crest=sin(dot(wp.xz,float2(2.1,3.8))-t*2.7+wn.x*12);
    float foam=(1-smoothstep(.03,.38,path))*smoothstep(.23,.94,crest+2.5*wn.z);
    foam*=smoothstep(.0,.052,path);
    float3 bubbles=g_SunColorNits.rgb*(.18*sh)+g_HorizonNits.rgb*(.18+.12*sh);
    float alpha=fresnel+(1-fresnel)*opacity;
    float3 radiance=scatter*opacity*(1-fresnel)+reflSky*fresnel+glint;
    // Convert premultiplied terms to the host's SRC_ALPHA blend convention.
    float3 colNits=lerp(radiance,bubbles,foam*.54);
    // Previously this was added after TAA/DLSS using a single jittered
    // visibility mask. Thin grass could toggle bright glints over already
    // resolved foreground pixels. Depth-tested radiance now enters AA.
    [branch] if(g_SunDir.w<1.5)
        colNits+=LakeSunGlints(wn,V,roughness,sh*smoothstep(.06,.32,path)*(1-.54*foam));
    alpha=lerp(alpha,1.0,foam*.54);
    colNits/=max(alpha,.02);
    LakeOutput o;
    o.color=float4(max(colNits,0.0.xxx),alpha);
#ifdef BENCH_MOTION
    o.motion=BenchMotion(wp,wp);
    o.depth=i.pos.z;
#endif
    // Separate direct solar visibility from coverage of reflected objects.
    o.sunMask=float2(sh*smoothstep(.06,.32,path)*(1-.54*foam),1.0);
    return o;
}
)HLSL";

static const char *g_SceneHLSL_Flowers = R"HLSL(
struct FlowerPSIn { float4 pos : SV_Position; float3 wp : TEXCOORD0; float3 normal : TEXCOORD1; float2 uv : TEXCOORD2; float4 meta : TEXCOORD3;
#ifdef BENCH_MOTION
    float3 prevWorld : TEXCOORD5;
#endif
};

float3 FlowerWorld(GrassVSIn v, out float3 N, float t)
{
    float c = cos(v.rotTint.x), s = sin(v.rotTint.x);
    float3 p = v.pos * v.posScale.w;
    float variation = saturate(v.rotTint.y);
    float targetHeight = v.rotTint.w; // precomputed per stem on CPU
    float species = fmod(v.rotTint.z,3.0);
    float bloomY = species < 0.5 ? 0.58 : (species < 1.5 ? 0.52 : 0.62);
    float baseHeight = bloomY * v.posScale.w;
    float stemStretch = max(1.0, targetHeight / max(baseHeight, 0.001));
    float bend = saturate(v.meta.x);
    p.y += bend * baseHeight * (stemStretch - 1.0);
    // Give each stem a fixed resting lean before applying the gust.
    float lean = lerp(-0.24,0.32,variation);
    float lc=cos(lean), ls=sin(lean);
    p.xy=float2(p.x*lc+p.y*ls,p.y*lc-p.x*ls);
    float3 r = float3(p.x*c-p.z*s,p.y,p.x*s+p.z*c);
    float3 localN = v.norm;
    if (v.meta.y < 0.5) localN.y /= stemStretch;
    localN.xy=float2(localN.x*lc+localN.y*ls,localN.y*lc-localN.x*ls);
    N = normalize(float3(localN.x*c-localN.z*s,localN.y,localN.x*s+localN.z*c));
    // Match the travelling grass gust, with a different response time
    // per stem. Tilt the bloom with the tangent at the top of the stem.
    float gust=sin(t*2.1+dot(v.posScale.xz,float2(.17,.13)));
    float wind=.042+.088*gust+.047*sin(t*3.7+variation*6.2831853+v.posScale.z*.17);
    float push=wind*bend*bend*baseHeight*stemStretch;
    r.xz+=push*float2(1,.45);
    float slope=2.0*wind*bend;
    if(v.meta.y>.5)
    {
        float3 offset=(v.pos-float3(.07,bloomY,.025))*v.posScale.w;
        float2 radial=float2(offset.x*c-offset.z*s,offset.x*s+offset.z*c);
        r.y-=slope*dot(radial,float2(1,.45));
        if(v.meta.y<1.5)
        {
            // Petal tips flex independently. Keep the throat attached.
            float flutter=.014*sin(t*6.1+variation*9.0+dot(radial,float2(22,17)));
            r.y+=flutter*v.uv.y*v.uv.y;
            N.xz-=radial*(flutter*130.0*v.uv.y);
        }
    }
    N = normalize(N-float3(0,slope*(N.x+0.45*N.z),0));
    return v.posScale.xyz+r;
}
float4 VSFlowerShadow(GrassVSIn v) : SV_Position
{
    float3 n; float3 wp = FlowerWorld(v,n,g_CamPos.w);
    return mul(float4(wp,1),g_ExtraParams.z>0.5?g_LightViewProjFar:g_LightViewProjNear);
}
FlowerPSIn VSFlowerMain(GrassVSIn v)
{
    FlowerPSIn o;
    o.wp=FlowerWorld(v,o.normal,g_CamPos.w); o.pos=mul(float4(o.wp,1),g_ViewProj);
#ifdef BENCH_MOTION
    float3 prevN; o.prevWorld=FlowerWorld(v,prevN,g_TemporalParams.x);
#endif
    o.uv=v.uv; o.meta=float4(v.meta,v.rotTint.z,v.rotTint.y); return o;
}
SceneMRT PSFlowerMain(FlowerPSIn i)
{
    float3 V=normalize(g_CamPos.xyz-i.wp), N=normalize(i.normal);
    if(dot(N,V)<0) N=-N;
    float part=i.meta.y;
    float3 albedo=lerp(float3(0.025,0.095,0.012),float3(0.09,0.27,0.035),i.meta.x);
    float rough=0.48;
    if(part>0.5 && part<1.5)
    {
        float species=fmod(i.meta.z,3.0);
        float3 petal=species<0.5?float3(0.86,0.88,0.81):(species<1.5?float3(0.94,0.65,0.028):float3(0.27,0.09,0.72));
        // Alternate saturated red, orange and blue cultivars reuse the same
        // geometry/draw batches; values authored in linear BT.2020.
        if(i.meta.z>=3.0)
            petal=species<0.5?float3(0.91,0.025,0.012):(species<1.5?float3(0.98,0.22,0.012):float3(0.035,0.09,0.95));
        float u=abs(i.uv.x*2-1);
        float vein=.965+.035*cos(u*21-i.uv.y*3)-.12*pow(1-saturate(u),8);
        float throat=1-smoothstep(.10,.51,i.uv.y+.15*u);
        albedo=lerp(petal,petal*float3(.86,.61,.32),throat)*vein*lerp(.83,1.07,i.meta.w);
        albedo=lerp(albedo,1.0.xxx,smoothstep(.72,1,i.uv.y)*.083);
        rough=species>0.5&&species<1.5?0.25:0.37;
    }
    else if(part>1.5) {
        float disc=length(i.uv-.5)*2;
        float pollen=Noise2D(i.uv*12);
        albedo=lerp(float3(.29,.084,.013),float3(.98,.55,.026),smoothstep(.07,.65,disc))*(.69+.56*pollen);
        rough=.62;
    }
    float sh=SampleShadowCSM(i.wp,N,i.pos.xy,0.65);
    float diffuse=part>0.5?abs(dot(N,g_SunDir.xyz)):saturate(dot(N,g_SunDir.xyz));
    float back=.08;
    if(part>.5 && part<1.5)
    {
        // Thin edges transmit more light than the dense pigmented throat.
        // Leave the colour in the diffuse term and respect the shadow map.
        float forward=saturate(dot(-V,g_SunDir.xyz));
        float thickness=lerp(.36,1.0,smoothstep(.12,.94,i.uv.y));
        float transmitted=.29*saturate(dot(-N,g_SunDir.xyz))+.54*forward*forward*forward;
        back=.08+thickness*transmitted;
    }
    float spec=EvalGGXSpecular(N,V,g_SunDir.xyz,rough,0.045)*sh;
    float3 direct=g_SunColorNits.rgb*(albedo*((1.45*diffuse+back)*sh)+spec*0.85);
    float3 sky=lerp(g_HorizonNits.rgb*0.055,g_ZenithNits.rgb*0.16,saturate(N.y*0.5+0.5));
    SceneMRT o;
    o.direct=float4(max(direct,0.0.xxx),1);
    float flowerAO=lerp(0.45,1.0,i.meta.x);
    o.ambient=float4(max(albedo*(sky*flowerAO+EvalShadowFill(N,sh,diffuse,flowerAO)*0.85)+EvalNightLights(i.wp,N,albedo),0.0.xxx),1);
#ifdef BENCH_MOTION
    o.motion=BenchMotion(i.wp,i.prevWorld); o.depth=i.pos.z;
#endif
    if (g_ExtraParams.x > 1.5) SetRtSurface(o, N, sh, true);
    return o;
}
)HLSL";

static const char *g_PostHLSL_Part1 = R"HLSL(
cbuffer FrameCB : register(b0)
{
    row_major float4x4 g_ViewProj;
    row_major float4x4 g_InvViewProj;
    row_major float4x4 g_ViewProjNoJit;
    row_major float4x4 g_PrevViewProjNoJit;
    row_major float4x4 g_LightViewProjNear;
    row_major float4x4 g_LightViewProjFar;
    float4 g_CamPos;
    float4 g_SunDir;
    float4 g_SunColorNits;
    float4 g_ZenithNits;
    float4 g_HorizonNits;
    float4 g_FogNits;
    float4 g_ScreenParams;
    float4 g_JitterParams;
    float4 g_SunScreen;
    float4 g_ExtraParams;
    float4 g_TestParams;
    float4 g_TemporalParams;
};

Texture2D<float4> g_PostTex0 : register(t0);
Texture2D<float4> g_PostTex1 : register(t1);
Texture2D<float>  g_DepthTex   : register(t2);
Texture2D<float4> g_PostTex2   : register(t3);
Texture2D<float4> g_RtLightTex : register(t4);

SamplerState g_LinearClamp : register(s1);

struct FullscreenPSIn { float4 pos : SV_Position; float2 uv : TEXCOORD0; };

FullscreenPSIn VSFullscreen(uint id : SV_VertexID)
{
    FullscreenPSIn o;
    o.uv  = float2((id == 1) ? 2.0 : 0.0, (id == 2) ? 2.0 : 0.0);
    o.pos = float4(o.uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    return o;
}

float LinearizeDepthPost(float d)
{
    float zn = g_SunScreen.z, zf = g_SunScreen.w;
    return (zn * zf) / max(zf - d * (zf - zn), 1e-4);
}

float3 ReconstructWorldPos(float2 uv, float d)
{
    float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    float4 wp4 = mul(float4(ndc, d, 1.0), g_InvViewProj);
    return wp4.xyz / max(wp4.w, 1e-5);
}

float IGN(float2 p) { return frac(52.9829189 * frac(dot(p, float2(0.06711056, 0.00583715)))); }

float2 PSAoAndContactShadow(FullscreenPSIn i) : SV_Target
{
    if (g_ExtraParams.x < 0.5) return float2(1.0, 1.0);

    float d0 = g_DepthTex.SampleLevel(g_LinearClamp, i.uv, 0).r;
    if (d0 >= 0.99995) return float2(1.0, 1.0);

    float2 px = g_ScreenParams.zw;
    if(g_TestParams.z>.5 && LinearizeDepthPost(d0)>45) return float2(1,1);
    float3 wp0 = ReconstructWorldPos(i.uv, d0);
    float  z0  = LinearizeDepthPost(d0);

    float dL = g_DepthTex.SampleLevel(g_LinearClamp, i.uv - float2(px.x, 0.0), 0).r;
    float dR = g_DepthTex.SampleLevel(g_LinearClamp, i.uv + float2(px.x, 0.0), 0).r;
    float dU = g_DepthTex.SampleLevel(g_LinearClamp, i.uv - float2(0.0, px.y), 0).r;
    float dD = g_DepthTex.SampleLevel(g_LinearClamp, i.uv + float2(0.0, px.y), 0).r;

    float3 dpdx = (abs(dR - d0) < abs(d0 - dL)) ? (ReconstructWorldPos(i.uv + float2(px.x, 0.0), dR) - wp0)
                                                 : (wp0 - ReconstructWorldPos(i.uv - float2(px.x, 0.0), dL));
    float3 dpdy = (abs(dD - d0) < abs(d0 - dU)) ? (ReconstructWorldPos(i.uv + float2(0.0, px.y), dD) - wp0)
                                                 : (wp0 - ReconstructWorldPos(i.uv - float2(0.0, px.y), dU));
    float3 N = normalize(cross(dpdy, dpdx));
    if (dot(N, g_CamPos.xyz - wp0) < 0.0) N = -N;

    float rnd1 = IGN(i.pos.xy + g_ExtraParams.y * float2(5.588238, 11.176476));
    float rnd2 = IGN(i.pos.xy * 1.37 + g_ExtraParams.y * float2(9.13, 3.71) + 17.0);

    float worldRadius = clamp(0.85 + z0 * 0.032, 0.85, 2.8);
    float maxScreenPx = clamp((worldRadius * g_ScreenParams.y * 0.65) / max(z0, 0.5), 6.0, 44.0);
    float occSum = 0.0;
    float invRadius2=1.0/(worldRadius*worldRadius);
    [unroll]
    for (int sl = 0; sl < 3; ++sl)
    {
        float ang = (float(sl) + rnd1) * (3.14159265 / 3.0);
        float2 dir = float2(cos(ang), sin(ang)) * px;
        [unroll]
        for (int side = -1; side <= 1; side += 2)
        {
            float maxH = 0.0;
            [unroll]
            for (int st = 1; st <= 4; ++st)
            {
                float fracS = (float(st) - 0.5 + 0.5 * rnd2) * 0.25;
                float rPx = max(1.5, fracS * fracS * maxScreenPx);
                float2 suv = i.uv + dir * (float(side) * rPx);
                if (suv.x <= 0.001 || suv.x >= 0.999 || suv.y <= 0.001 || suv.y >= 0.999) continue;
                float ds = g_DepthTex.SampleLevel(g_LinearClamp, suv, 0).r;
                if (ds >= 0.99995) continue;
                float3 diff = ReconstructWorldPos(suv, ds) - wp0;
                float len2 = dot(diff, diff);
                float invL = rsqrt(max(len2, 1e-6));
                float falloff = saturate(1.0 - len2 * invRadius2);
                float nd = dot(N, diff * invL);
                maxH = max(maxH, saturate((nd - 0.14) / 0.86) * falloff);
            }
            occSum += maxH;
        }
    }
    float gtao = saturate(1.0 - (occSum * (1.0 / 6.0)) * 1.18);
    if(g_TestParams.z>.5) return float2(gtao,1);

    float rayLen = clamp(0.32 + z0 * 0.042, 0.35, 2.4);
    float3 rayStart = wp0 + N * (0.012 + z0 * 0.0015) + g_SunDir.xyz * (0.018 + z0 * 0.0018);
    float3 rayEnd   = rayStart + g_SunDir.xyz * rayLen;
    float4 cStart   = mul(float4(rayStart, 1.0), g_ViewProj);
    float4 cEnd     = mul(float4(rayEnd,   1.0), g_ViewProj);

    float contactVis = 1.0;
    if (cEnd.w > 0.05)
    {
        float3 nStart = cStart.xyz / max(cStart.w, 1e-5);
        float3 nEnd   = cEnd.xyz   / max(cEnd.w,   1e-5);
        float2 uvStart = float2(nStart.x * 0.5 + 0.5, 0.5 - nStart.y * 0.5);
        float2 uvEnd   = float2(nEnd.x   * 0.5 + 0.5, 0.5 - nEnd.y   * 0.5);
        float  zStart  = LinearizeDepthPost(nStart.z);
        float  zEnd    = LinearizeDepthPost(nEnd.z);
        float  thickness = clamp(0.11 + z0 * 0.022, 0.12, 0.85);
        float  bias      = 0.010 + z0 * 0.0016;

        float shadowHit = 0.0;
        [unroll]
        for (int k = 0; k < 16; ++k)
        {
            float t = (float(k) + rnd2) * (1.0 / 16.0);
            if(shadowHit>=1.0-t*t) break;
            float2 ruv = lerp(uvStart, uvEnd, t);
            if (ruv.x <= 0.001 || ruv.x >= 0.999 || ruv.y <= 0.001 || ruv.y >= 0.999) break;
            float rZ = lerp(zStart, zEnd, t);
            float sZ = LinearizeDepthPost(g_DepthTex.SampleLevel(g_LinearClamp, ruv, 0).r);
            float diffZ = rZ - sZ;
            if (diffZ > bias && diffZ < thickness)
            {
                float fade = (1.0 - t * t) * smoothstep(thickness, thickness * 0.35, diffZ);
                shadowHit = max(shadowHit, fade);
            }
        }
        contactVis = saturate(1.0 - shadowHit * 0.92);
    }

    return float2(gtao, contactVis);
}

float2 PSAoBlur(FullscreenPSIn i) : SV_Target
{
    float d0 = g_DepthTex.SampleLevel(g_LinearClamp, i.uv, 0).r;
    if (d0 >= 0.99995) return float2(1.0, 1.0);
    float z0 = LinearizeDepthPost(d0);
    float2 px = g_ScreenParams.zw;

    float2 acc = 0.0.xx;
    float  wSum = 0.0;
    [unroll]
    for (int y = -1; y <= 1; ++y)
    {
        [unroll]
        for (int x = -1; x <= 1; ++x)
        {
            float2 suv = i.uv + float2(x, y) * px * 1.25;
            float zs = LinearizeDepthPost(g_DepthTex.SampleLevel(g_LinearClamp, suv, 0).r);
            float wd = exp(-abs(zs - z0) / max(0.025 * z0, 0.03));
            float w  = wd * ((x == 0 && y == 0) ? 1.5 : 1.0);
            acc  += g_PostTex0.SampleLevel(g_LinearClamp, suv, 0).rg * w;
            wSum += w;
        }
    }
    return acc / max(wSum, 1e-4);
}

// Soft fragments of cloud shade follow the sky wind. Project receivers
// along the sun so grass tips and the ground share the same penumbra.
// Only the sun term is attenuated, once, for both raster and traced light.
float MeadowSun(float3 wp)
{
    float2 meadow=(wp.xz-float2(-2,-6))/float2(17,19);
    float fade=(1-smoothstep(.55,1.0,dot(meadow,meadow)))*
               smoothstep(.1,.9,wp.y)*(1-smoothstep(4.5,7.0,wp.y));
    [branch] if(fade<=0.0) return 1.0;
    float2 dir=normalize(CLOUD_WIND);
    float2 q=wp.xz+(2.0-wp.y)*g_SunDir.xz/g_SunDir.y-float2(3.0,-6.0);
    float cycle=36.0*length(CLOUD_WIND);
    float u=cycle*(frac(dot(q,dir)/cycle+g_CamPos.w/36.0+.5)-.5);
    float v=dot(q,float2(-dir.y,dir.x));
    // The mask reaches zero before the periodic seam in the wind direction.
    float2 lobe=float2(u+.96*sin(.63*v),v+1.32*sin(.43*u+.8))/float2(7.6,9.3);
    float d=dot(lobe,lobe)+.15*sin(.87*u+.63*v)+.08*sin(.55*u-1.08*v);
    return 1.0-.23*fade*(1-smoothstep(.18,1.16,d));
}

float4 PSComposite(FullscreenPSIn i) : SV_Target
{
    [branch] if(g_TestParams.z>.5){
        int3 xy=int3(i.pos.xy,0);
        float3 rgb=g_PostTex1.Load(xy).rgb;
        float ao=saturate(g_PostTex2.Load(xy).x);
        float ambient=1-smoothstep(29,108,max(rgb.r,max(rgb.g,rgb.b)));
        return float4(rgb*lerp(1,ao*ao,.77*ambient),1);
    }
    int3 pixel = int3(i.pos.xy, 0);
    float d0 = g_DepthTex.Load(pixel);
    if (d0 >= 0.99995)
    {
        if (g_ExtraParams.x > 1.5) discard;
        return float4(0.0, 0.0, 0.0, 1.0);
    }

    float4 sunBuffer = g_PostTex0.Load(pixel);
    if(sunBuffer.a==2048.0) return float4(sunBuffer.rgb,1);
    float4 skyBuffer = g_PostTex1.Load(pixel);
    float3 wp=ReconstructWorldPos(i.uv,d0);
    float3 direct = sunBuffer.rgb;
    if(g_SunDir.w<1.5) direct*=MeadowSun(wp);
    float3 ambient = skyBuffer.rgb;
    float3 colNits;
    [branch] if (g_ExtraParams.x > 1.5)
    {
        float4 rtLight = g_RtLightTex.Load(pixel);
        float a = sunBuffer.a;
        float b = skyBuffer.a < 0.0 ? -1.0 - skyBuffer.a : skyBuffer.a;
        // The animated foliage pass already includes shadowing from moving
        // blades and leaves. Static receivers keep contact from those casters
        // without multiplying two estimates of the same sun occlusion.
        float csm = (floor(max(a, 0.0) / 256.0) + 8.0 * floor(b / 256.0)) / 63.0;
        float sun = a < 0.0 ? 1.0 : min(csm, saturate(rtLight.a));
        colNits = direct * sun + ambient * rtLight.rgb;
    }
    else
    {
        float2 aoSh = 1.0.xx;
        [branch] if(g_ExtraParams.x>0.5) aoSh=g_PostTex2.SampleLevel(g_LinearClamp,i.uv,0).rg;

        float aoRaw = saturate(aoSh.x);
        // Keep tight crevices and contact shadows, but avoid multiplying an already
        // occluded indirect-light term by a second overly aggressive AO response.
        float gtao = g_SunDir.w > 1.5 ? pow(aoRaw, 1.45) : lerp(0.08, 1.0, pow(aoRaw, 1.20));
        float contactSh = saturate(aoSh.y);
        colNits  = direct * contactSh + ambient * gtao;
    }

    // Aerial perspective starts beyond the shoreline. The foreground,
    // night blacks and the separate sky/sun path keep their original exposure.
    if(g_SunDir.w<1.5)
    {
        float3 ray=wp-g_CamPos.xyz;
        float dist=length(ray);
        float forward=pow(saturate(dot(ray/max(dist,.001),g_SunDir.xyz)),8);
        float3 air=g_HorizonNits.rgb*.45+g_SunColorNits.rgb*forward*.075;
        float density=(1-exp(-max(dist-50,0)*.0011))*lerp(1.0,.62,saturate(ray.y/44));
        colNits=lerp(colNits,air,density);
    }
    return float4(max(colNits, 0.0.xxx), 1.0);
}
)HLSL";



static const char *g_PostHLSL_Part2 = R"HLSL(
float3 RGBToYCoCg(float3 c)
{
    return float3(
        0.25 * c.r + 0.50 * c.g + 0.25 * c.b,
        0.50 * c.r - 0.50 * c.b,
       -0.25 * c.r + 0.50 * c.g - 0.25 * c.b);
}

float3 YCoCgToRGB(float3 y)
{
    return float3(y.x + y.y - y.z, y.x + y.z, y.x - y.y - y.z);
}

float3 TonemapTAA(float3 nits) { float3 x = nits * 0.005; return x / (1.0 + max(x.r, max(x.g, x.b))); }
float3 InvTonemapTAA(float3 x) { return (x / max(1.0 - max(x.r, max(x.g, x.b)), 1e-4)) * 200.0; }

float3 SampleHistoryCatmullRom(float2 uv)
{
    float2 texSize = g_ScreenParams.xy, invSize = g_ScreenParams.zw;
    float2 samplePos = uv * texSize;
    float2 tc1 = floor(samplePos - 0.5) + 0.5;
    float2 f = samplePos - tc1, f2 = f * f, f3 = f2 * f;

    float2 w0 = f2 - 0.5 * (f3 + f);
    float2 w1 = 1.5 * f3 - 2.5 * f2 + 1.0;
    float2 w3 = 0.5 * (f3 - f2);
    float2 w2 = 1.0 - w0 - w1 - w3;

    float2 w12 = w1 + w2;
    float2 tc0 = (tc1 - 1.0) * invSize, tc3 = (tc1 + 2.0) * invSize;
    float2 tc12 = (tc1 + w2 / max(w12, 1e-5)) * invSize;

    float3 s0 = TonemapTAA(g_PostTex1.SampleLevel(g_LinearClamp, float2(tc12.x, tc0.y),  0).rgb);
    float3 s1 = TonemapTAA(g_PostTex1.SampleLevel(g_LinearClamp, float2(tc0.x,  tc12.y), 0).rgb);
    float3 s2 = TonemapTAA(g_PostTex1.SampleLevel(g_LinearClamp, float2(tc12.x, tc12.y), 0).rgb);
    float3 s3 = TonemapTAA(g_PostTex1.SampleLevel(g_LinearClamp, float2(tc3.x,  tc12.y), 0).rgb);
    float3 s4 = TonemapTAA(g_PostTex1.SampleLevel(g_LinearClamp, float2(tc12.x, tc3.y),  0).rgb);

    float cw0 = w12.x * w0.y, cw1 = w0.x * w12.y, cw2 = w12.x * w12.y, cw3 = w3.x * w12.y, cw4 = w12.x * w3.y;
    return max((s0 * cw0 + s1 * cw1 + s2 * cw2 + s3 * cw3 + s4 * cw4) / max(cw0 + cw1 + cw2 + cw3 + cw4, 1e-4), 0.0.xxx);
}

float4 PSTaaResolve(FullscreenPSIn i) : SV_Target
{
    float3 currNits = g_PostTex0.SampleLevel(g_LinearClamp, i.uv, 0).rgb;
    if (g_ZenithNits.w < 0.5 || g_FogNits.w > 0.5) return float4(currNits, 1.0);

    float2 px = g_ScreenParams.zw;
    float2 velUV=0.0.xx, prevUV=i.uv;
    // Identical unjittered matrices produce exactly zero reprojection motion.
    [branch] if(g_TestParams.y<0.5)
    {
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
    
        float3 wp = ReconstructWorldPos(bestUV, bestDepth);
        float4 currClip = mul(float4(wp, 1.0), g_ViewProjNoJit);
        float4 prevClip = mul(float4(wp, 1.0), g_PrevViewProjNoJit);
        float2 currN = currClip.xy / max(currClip.w, 1e-5);
        float2 prevN = prevClip.xy / max(prevClip.w, 1e-5);
        velUV = float2((currN.x - prevN.x) * 0.5, (prevN.y - currN.y) * 0.5);
        prevUV = i.uv - velUV;
    }

    if (prevUV.x < 0.0 || prevUV.x > 1.0 || prevUV.y < 0.0 || prevUV.y > 1.0)
        return float4(currNits, 1.0);

    float3 m1 = 0.0.xxx, m2 = 0.0.xxx;
    [unroll]
    for (int y = -1; y <= 1; ++y)
    {
        [unroll]
        for (int x = -1; x <= 1; ++x)
        {
            float3 s = RGBToYCoCg(TonemapTAA(g_PostTex0.SampleLevel(g_LinearClamp, i.uv + float2(x, y) * px, 0).rgb));
            m1 += s; m2 += s * s;
        }
    }
    m1 *= (1.0 / 9.0); m2 *= (1.0 / 9.0);
    float3 sigma = sqrt(max(m2 - m1 * m1, 0.0.xxx));
    float3 history;
    [branch] if(g_TestParams.y>0.5)
        history=TonemapTAA(g_PostTex1.Load(int3(int2(i.pos.xy),0)).rgb);
    else
        history=SampleHistoryCatmullRom(prevUV);
    float3 histTM = clamp(RGBToYCoCg(history), m1 - sigma * 1.10, m1 + sigma * 1.10);
    float3 currTM = RGBToYCoCg(TonemapTAA(currNits));
    float alpha = lerp(0.11, 0.24, saturate(length(velUV * g_ScreenParams.xy) * 0.08));
    return float4(max(InvTonemapTAA(max(YCoCgToRGB(lerp(histTM, currTM, alpha)), 0.0.xxx)), 0.0.xxx), 1.0);
}

// Night fireflies are deliberately near-pure green HDR test emitters.
// Exclude their signature from bloom only, never from scene colour.
// Test each tap before downsampling so isolated flashes cannot seed a halo.
float3 NightBloomTap(float3 c)
{
    float other=max(c.r,c.b);
    return c*smoothstep(.40,.72,other/max(c.g,1e-4));
}

float4 PSBloomExtract(FullscreenPSIn i) : SV_Target
{
    float2 px = g_ScreenParams.zw * 2.0;
    float3 a = g_PostTex0.SampleLevel(g_LinearClamp, i.uv + float2(-px.x, -px.y), 0).rgb;
    float3 b = g_PostTex0.SampleLevel(g_LinearClamp, i.uv + float2( px.x, -px.y), 0).rgb;
    float3 d = g_PostTex0.SampleLevel(g_LinearClamp, i.uv + float2(-px.x,  px.y), 0).rgb;
    float3 e = g_PostTex0.SampleLevel(g_LinearClamp, i.uv + float2( px.x,  px.y), 0).rgb;
    [branch] if(g_SunDir.w>1.5)
    {
        a=NightBloomTap(a); b=NightBloomTap(b);
        d=NightBloomTap(d); e=NightBloomTap(e);
    }
    float3 c = (a+b+d+e)*.25;
    float lum = dot(c, float3(0.2627, 0.6780, 0.0593));
    float3 bloom = c * smoothstep(380.0, 1100.0, lum) * 0.30;

    // Retain local HDR bloom only; no broad artificial sun-shaft/haze veil.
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
    const float m1 = 0.1593017578125, m2 = 78.84375, c1 = 0.8359375, c2 = 18.8515625, c3 = 18.6875;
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

// Map the scene's original 10,000-nit HDR range into the requested display range.
// Leave the lower 80% of the target range untouched. Above that knee, a
// continuously differentiable rational shoulder retains highlight gradients.
// A single linear-RGB multiplier preserves chromaticity (no channel clipping
// or saturation loss). The brightest channel is bounded, not just luminance.
float3 MapHDRPeak(float3 nits, float peakNits)
{
    const float sourcePeak = 10000.0;
    float knee = peakNits * 0.80;
    float maxRGB = max(nits.r, max(nits.g, nits.b));
    if (maxRGB <= knee) return nits;

    float headroom = peakNits - knee;
    float x = min(maxRGB, sourcePeak) - knee;
    // Unit slope at the knee; sourcePeak maps exactly to peakNits.
    float shoulder = max(0.0, 1.0 / headroom - 1.0 / (sourcePeak - knee));
    float mapped = min(peakNits, knee + x / (1.0 + x * shoulder));
    return nits * (mapped / maxRGB);
}

// Scene RGB and HDR reference patterns use linear BT.2020 primaries.
// scRGB is extended linear BT.709; negative channels are legal and necessary
// for wide-gamut colors. Never clamp them in the HDR path.
float3 BT2020To709(float3 rgb)
{
    return float3(dot(rgb,float3(1.660491,-0.587641,-0.072850)),
                  dot(rgb,float3(-0.124550,1.132900,-0.008349)),
                  dot(rgb,float3(-0.018151,-0.100579,1.118730)));
}

float3 ReferenceNits(float2 uv, float2 pixel, float peak)
{
    // Four horizontal bands. All values are display-referred, before PQ/scRGB
    // encoding and deliberately bypass scene TAA, bloom and peak shoulder.
    float x=saturate(uv.x), y=saturate(uv.y);
    if(y<0.25)
    {
        // Log shadow ramp, midtone ramp, linear highlight ramp, peak steps.
        if(x<0.25) return (x<0.012?0.0:0.01*pow(1000.0,saturate(x*4.0))).xxx;
        if(x<0.50) return lerp(10.0,min(200.0,peak),frac(x*4.0)).xxx;
        if(x<0.75) return lerp(min(200.0,peak),peak,frac(x*4.0)).xxx;
        float stepId=min(9.0,floor(frac(x*4.0)*10.0));
        return (peak*(0.55+0.05*stepId)).xxx;
    }
    if(y<0.50)
    {
        // One-, two-, four- and eight-pixel neutral checkerboards.
        float period=exp2(floor(min(x*4.0,3.0)));
        float check=fmod(floor(pixel.x/period)+floor(pixel.y/period),2.0);
        return lerp(2.0,y<0.375?min(200.0,peak):peak,check).xxx;
    }
    if(y<0.75)
    {
        // Six wide-gamut hue strips with saturation and intensity gradients.
        float sector=min(5.0,floor(x*6.0)), sat=frac(x*6.0);
        float3 hue=sector<1.0?float3(1,0,0):sector<2.0?float3(1,1,0):
                   sector<3.0?float3(0,1,0):sector<4.0?float3(0,1,1):
                   sector<5.0?float3(0,0,1):float3(1,0,1);
        float level=lerp(min(40.0,peak),peak,saturate((y-0.50)*4.0));
        return lerp(1.0.xxx,hue,sat)*level;
    }
    // Near-white texture patches: progressively smaller local contrast
    // (20%, 10%, 4%, 1%) at 80-100% of peak, with multiscale detail.
    float band=min(3.0,floor(x*4.0));
    float contrast=band<1.0?0.20:band<2.0?0.10:band<3.0?0.04:0.01;
    float detail=0.5+0.25*sin(pixel.x*0.21)*cos(pixel.y*0.17)
                    +0.15*sin(pixel.x*0.83+pixel.y*0.49);
    return (peak*(1.0-contrast*saturate(detail))).xxx;
}

float3 SamplePresentScene(float2 uv)
{
    float3 nits=g_PostTex0.SampleLevel(g_LinearClamp,uv,0).rgb;
    if(g_HorizonNits.w>0.5)
        nits+=g_PostTex1.SampleLevel(g_LinearClamp,uv,0).rgb*((g_SunDir.w>.5 && g_SunDir.w<1.5) ? .32 : .40);
    return nits;
}
float4 EncodePresentNits(float3 nits,int modeId)
{
    if (modeId == 2)      return float4(LinearToPQ(nits / 10000.0), 1.0);
    else if (modeId == 1) return float4(BT2020To709(nits) / 80.0, 1.0);
    else                  return float4(LinearToSRGB(ACESFilm(max(BT2020To709(nits),0.0.xxx) / 200.0)), 1.0);
}
float4 PSPresent(FullscreenPSIn i) : SV_Target
{
    int modeId=int(g_SunColorNits.w+0.5);
    float3 nits;
    [branch] if(g_TestParams.x>0.5)
        nits=ReferenceNits(i.uv,i.pos.xy,modeId==0?100.0:g_ExtraParams.w);
    else {
        nits=SamplePresentScene(i.uv);
        if(modeId!=0)nits=MapHDRPeak(nits,g_ExtraParams.w);
    }
    return EncodePresentNits(nits,modeId);
}

// Fireflies have no temporal history or bloom input. Reuse the resolved
// scene as the background, then composite in linear light before PQ.
struct FireflyPresentIn {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD2;
    float2 meta : TEXCOORD3;
};
float4 PSFireflyPresent(FireflyPresentIn i) : SV_Target
{
    // An analytic soft edge at output resolution, with a tiny peak plateau.
    float2 footprint=fwidth(i.uv);
    float core=exp2(-47*max(0.0,dot(i.uv,i.uv)-max(.026,.25*dot(footprint,footprint))));
    float alpha=i.meta.y*core;
    if(g_TestParams.z>.5){
        float d2=dot(i.uv,i.uv);
        float pin=exp2(-2450*max(0,d2-.00135));
        float aura=.011*exp2(-111*d2)+.0023*exp2(-7*d2);
        float sparkle=.019*exp2(-1500*min(i.uv.x*i.uv.x,i.uv.y*i.uv.y)-24*d2);
        alpha=i.meta.y*saturate(pin+aura+sparkle);
    }
    clip(alpha-0.00005);
    float2 uv=i.pos.xy*g_ScreenParams.zw;
    // The opaque depth buffer is at the jittered input resolution.
    // Filter visibility tests rather than interpolating disparate depths.
    uint w,h;
    g_DepthTex.GetDimensions(w,h);
    float2 p=(uv+g_TemporalParams.zw*float2(.5,-.5))*float2(w,h)-.5;
    int2 base=int2(floor(p));
    float2 f=frac(p);
    int2 hi=int2(w,h)-1;
    float4 z=float4(
        g_DepthTex.Load(int3(clamp(base,int2(0,0),hi),0)),
        g_DepthTex.Load(int3(clamp(base+int2(1,0),int2(0,0),hi),0)),
        g_DepthTex.Load(int3(clamp(base+int2(0,1),int2(0,0),hi),0)),
        g_DepthTex.Load(int3(clamp(base+int2(1,1),int2(0,0),hi),0)));
    float4 visible=step(i.pos.z-1e-6,z);
    alpha*=lerp(lerp(visible.x,visible.y,f.x),lerp(visible.z,visible.w,f.x),f.y);
    clip(alpha-0.00005);
    float3 insect=g_TestParams.z>.5?float3(.724,1,.068):float3(.21,1,.047);
    float3 nits=lerp(SamplePresentScene(uv),insect*10000.0,alpha);
    int modeId=int(g_SunColorNits.w+0.5);
    if(modeId!=0)nits=MapHDRPeak(nits,g_ExtraParams.w);
    return EncodePresentNits(nits,modeId);
}
)HLSL";

static const char *g_FlushL2ShaderHLSL = R"HLSL(
RWStructuredBuffer<uint> g_Scratch : register(u0);
[numthreads(256, 1, 1)]
void CSFlushL2(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x * 16u;
    if (idx < 16777216u) g_Scratch[idx] = g_Scratch[idx] + 1u;
}
)HLSL";

// ============================================================================
// 5. MULTITHREADED 1024x1024 PBR + SINGLE BOTANICAL LEAF & CONIFER BAKERS
// ============================================================================

static inline uint8_t ToU8(float v) { return static_cast<uint8_t>(ClampF(v, 0.0f, 1.0f) * 255.0f + 0.5f); }

struct CpuMipChain
{
    UINT baseW = 0, baseH = 0;
    std::vector<std::vector<uint8_t>> mips;
    std::vector<UINT> widths, heights;
};

static CpuMipChain BuildMipChainCPU(UINT w, UINT h, std::vector<uint8_t> baseRgba, float preserveAlphaCutoff = 0.0f, bool isNormalMap = false, float minCoverageScale = 1.0f)
{
    CpuMipChain mc;
    mc.baseW = w; mc.baseH = h;
    mc.mips.push_back(std::move(baseRgba));
    mc.widths.push_back(w);
    mc.heights.push_back(h);

    auto measureCoverage = [&](const std::vector<uint8_t> &buf, float cut, float scale) -> float {
        size_t n = buf.size() / 4, pass = 0;
        for (size_t i = 0; i < n; ++i)
            if (std::min(1.0f, (buf[i * 4 + 3] / 255.0f) * scale) >= cut) ++pass;
        return static_cast<float>(pass) / std::max<size_t>(1, n);
    };
    float targetCov = (preserveAlphaCutoff > 0.0f) ? measureCoverage(mc.mips[0], preserveAlphaCutoff, 1.0f) : 0.0f;

    UINT cw = w, ch = h;
    while (cw > 1 || ch > 1)
    {
        UINT nw = std::max(1u, cw / 2), nh = std::max(1u, ch / 2);
        const auto &src = mc.mips.back();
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
                if (isNormalMap)
                {
                    Vec3 n = Normalize({ (r / wSum) * 2.0f - 1.0f, (g / wSum) * 2.0f - 1.0f, (b / wSum) * 2.0f - 1.0f });
                    dst[di + 0] = ToU8(n.x * 0.5f + 0.5f); dst[di + 1] = ToU8(n.y * 0.5f + 0.5f);
                    dst[di + 2] = ToU8(n.z * 0.5f + 0.5f); dst[di + 3] = ToU8(a);
                }
                else
                {
                    dst[di + 0] = ToU8(r / wSum); dst[di + 1] = ToU8(g / wSum);
                    dst[di + 2] = ToU8(b / wSum); dst[di + 3] = ToU8(a);
                }
            }
        }
        if (preserveAlphaCutoff > 0.0f && targetCov > 0.02f && nw >= 8)
        {
            // A filtered silhouette can gain as well as lose coverage.
            float lo = minCoverageScale, hi = 3.2f;
            for (int it = 0; it < 7; ++it)
            {
                float mid = 0.5f * (lo + hi);
                if (measureCoverage(dst, preserveAlphaCutoff, mid) < targetCov) lo = mid; else hi = mid;
            }
            float sc = 0.5f * (lo + hi);
            for (size_t i = 3; i < dst.size(); i += 4) dst[i] = ToU8((dst[i] / 255.0f) * sc);
        }
        mc.mips.push_back(std::move(dst));
        mc.widths.push_back(nw); mc.heights.push_back(nh);
        cw = nw; ch = nh;
    }
    return mc;
}

static ComPtr<ID3D11ShaderResourceView> UploadMipChain(ID3D11Device *dev, const CpuMipChain &mc)
{
    D3D11_TEXTURE2D_DESC td = {};
    td.Width = mc.baseW; td.Height = mc.baseH;
    td.MipLevels = static_cast<UINT>(mc.mips.size());
    td.ArraySize = 1; td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc.Count = 1; td.Usage = D3D11_USAGE_IMMUTABLE;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE;

    std::vector<D3D11_SUBRESOURCE_DATA> sub(mc.mips.size());
    for (size_t i = 0; i < mc.mips.size(); ++i)
    {
        sub[i].pSysMem = mc.mips[i].data();
        sub[i].SysMemPitch = mc.widths[i] * 4;
    }
    ComPtr<ID3D11Texture2D> tex;
    if (FAILED(dev->CreateTexture2D(&td, sub.data(), &tex))) return nullptr;
    ComPtr<ID3D11ShaderResourceView> srv;
    if (FAILED(dev->CreateShaderResourceView(tex.Get(), nullptr, &srv))) return nullptr;
    return srv;
}

#include "TwilightAir.h"
#include "TwilightShaders.h"
#ifndef BENCH_NATIVE_D3D12
#include "TwilightPreview.h"
#endif

// CloudNoise3D hashes integer corners. The wind and viewing direction
// change the interpolation weights, but the corner values are immutable.
// Keep the float rounding boundaries of the strict D3D12 CloudHash4.
static ComPtr<ID3D11ShaderResourceView> CreateCloudLattice(ID3D11Device* dev)
{
    constexpr UINT width=1024,height=256,count=width*height;
    std::vector<float> hashes(count+158);
    for(UINT i=0;i<hashes.size();++i) {
        float a=Fract(float(int(i)-int(count/2))*.1031f);
        float b=a*(a+33.33f);
        hashes[i]=Fract(b*(b+b));
    }
    // Append 128x128 weather cells to the existing SRV. CloudWeather
    // falls back to the original hash for long-running wind offsets.
    constexpr UINT weatherSide=128,weatherCount=weatherSide*weatherSide;
    std::vector<std::array<float,4>> faces(count+weatherCount);
    for(UINT i=0;i<count;++i)
        faces[i]={hashes[i],hashes[i+1],hashes[i+157],hashes[i+158]};
    for(UINT i=0;i<weatherCount;++i) {
        float x=float(i%weatherSide)-32.f,y=float(i/weatherSide)-32.f;
        faces[count+i]={Hash21CPU(x,y),Hash21CPU(x+1,y),Hash21CPU(x,y+1),Hash21CPU(x+1,y+1)};
    }
    D3D11_TEXTURE2D_DESC td={};
    td.Width=width;td.Height=height+weatherCount/width;td.MipLevels=1;td.ArraySize=1;
    td.Format=DXGI_FORMAT_R32G32B32A32_FLOAT;td.SampleDesc.Count=1;
    td.Usage=D3D11_USAGE_IMMUTABLE;td.BindFlags=D3D11_BIND_SHADER_RESOURCE;
    D3D11_SUBRESOURCE_DATA data={};
    data.pSysMem=faces.data();data.SysMemPitch=width*sizeof(faces[0]);
    ComPtr<ID3D11Texture2D> texture;
    ComPtr<ID3D11ShaderResourceView> view;
    if(FAILED(dev->CreateTexture2D(&td,&data,&texture)) ||
       FAILED(dev->CreateShaderResourceView(texture.Get(),nullptr,&view))) return nullptr;
    return view;
}

struct BotanicalCanvas
{
    UINT S;
    std::vector<float> r, g, b, a, nx, ny, nz, gloss;
    explicit BotanicalCanvas(UINT s)
        : S(s), r(s*s, 0), g(s*s, 0), b(s*s, 0), a(s*s, 0),
          nx(s*s, 0), ny(s*s, 0), nz(s*s, 1), gloss(s*s, 0.35f) {}

    void Blend(int x, int y, float cr, float cg, float cb, float ca, float cnx, float cny, float cnz, float cGloss)
    {
        if (x < 0 || y < 0 || x >= (int)S || y >= (int)S || ca <= 0.002f) return;
        size_t i = static_cast<size_t>(y) * S + x;
        float outA = ca + a[i] * (1.0f - ca);
        if (outA > 1e-4f)
        {
            float wNew = ca / outA, wOld = 1.0f - wNew;
            r[i] = cr * wNew + r[i] * wOld; g[i] = cg * wNew + g[i] * wOld; b[i] = cb * wNew + b[i] * wOld;
            nx[i] = cnx * wNew + nx[i] * wOld; ny[i] = cny * wNew + ny[i] * wOld; nz[i] = cnz * wNew + nz[i] * wOld;
            gloss[i] = cGloss * wNew + gloss[i] * wOld; a[i] = outA;
        }
    }

    void DrawSegment(float x0, float y0, float x1, float y1, float w0, float w1,
                     float r0, float g0, float b0, float r1, float g1, float b1, float gls)
    {
        float pad = std::max(w0, w1) + 2.0f;
        int minX = std::max(0, static_cast<int>(std::floor(std::min(x0, x1) - pad)));
        int maxX = std::min((int)S - 1, static_cast<int>(std::ceil(std::max(x0, x1) + pad)));
        int minY = std::max(0, static_cast<int>(std::floor(std::min(y0, y1) - pad)));
        int maxY = std::min((int)S - 1, static_cast<int>(std::ceil(std::max(y0, y1) + pad)));
        float dx = x1 - x0, dy = y1 - y0, len2 = std::max(dx * dx + dy * dy, 1e-5f);
        float invLen = 1.0f / std::sqrt(len2), pxDir = -dy * invLen, pyDir = dx * invLen;

        for (int y = minY; y <= maxY; ++y)
            for (int x = minX; x <= maxX; ++x)
            {
                float qx0 = x + 0.5f - x0, qy0 = y + 0.5f - y0;
                float t = ClampF((qx0 * dx + qy0 * dy) / len2, 0.0f, 1.0f);
                float qx = qx0 - dx * t, qy = qy0 - dy * t;
                float dist = std::sqrt(qx * qx + qy * qy), rad = LerpF(w0, w1, t);
                float cov = SmoothstepF(rad + 0.9f, rad - 0.5f, dist);
                if (cov <= 0.002f) continue;

                float across = ClampF((qx * pxDir + qy * pyDir) / std::max(rad, 0.5f), -1.0f, 1.0f);
                float cnx = pxDir * across * 0.72f, cny = pyDir * across * 0.72f;
                float cnz = std::sqrt(std::max(0.15f, 1.0f - cnx * cnx - cny * cny));
                float shade = 0.80f + 0.24f * (1.0f - std::fabs(across));
                Blend(x, y, LerpF(r0, r1, t) * shade, LerpF(g0, g1, t) * shade, LerpF(b0, b1, t) * shade, cov, cnx, cny, cnz, gls);
            }
    }

    void ExportWithDilation(std::vector<uint8_t> &outAlb, std::vector<uint8_t> &outNrm) const
    {
        std::vector<float> dr = r, dg = g, db = b, da = a, dnx = nx, dny = ny, dnz = nz, dgl = gloss;
        for (int pass = 0; pass < 4; ++pass)
        {
            std::vector<float> nr = dr, ng = dg, nb = db, na = da, nnx = dnx, nny = dny, nnz = dnz, ngl = dgl;
            for (UINT y = 0; y < S; ++y)
                for (UINT x = 0; x < S; ++x)
                {
                    size_t i = static_cast<size_t>(y) * S + x;
                    if (da[i] > 0.05f) continue;
                    float sr = 0, sg = 0, sb = 0, snx = 0, sny = 0, snz = 0, sgl = 0, sw = 0;
                    for (int dy = -1; dy <= 1; ++dy)
                    {
                        int yy = static_cast<int>(y) + dy; if (yy < 0 || yy >= (int)S) continue;
                        for (int dx = -1; dx <= 1; ++dx)
                        {
                            int xx = static_cast<int>(x) + dx; if (xx < 0 || xx >= (int)S) continue;
                            size_t j = static_cast<size_t>(yy) * S + xx;
                            if (da[j] > 0.05f) {
                                sr += dr[j]; sg += dg[j]; sb += db[j];
                                snx += dnx[j]; sny += dny[j]; snz += dnz[j]; sgl += dgl[j]; sw += 1.0f;
                            }
                        }
                    }
                    if (sw > 0.0f) {
                        float inv = 1.0f / sw;
                        nr[i] = sr * inv; ng[i] = sg * inv; nb[i] = sb * inv;
                        nnx[i] = snx * inv; nny[i] = sny * inv; nnz[i] = snz * inv; ngl[i] = sgl * inv; na[i] = 0.06f;
                    }
                }
            dr.swap(nr); dg.swap(ng); db.swap(nb); da.swap(na);
            dnx.swap(nnx); dny.swap(nny); dnz.swap(nnz); dgl.swap(ngl);
        }
        outAlb.resize(static_cast<size_t>(S) * S * 4);
        outNrm.resize(static_cast<size_t>(S) * S * 4);
        for (size_t i = 0; i < static_cast<size_t>(S) * S; ++i)
        {
            outAlb[i * 4 + 0] = ToU8(dr[i]); outAlb[i * 4 + 1] = ToU8(dg[i]);
            outAlb[i * 4 + 2] = ToU8(db[i]); outAlb[i * 4 + 3] = ToU8(a[i]);
            Vec3 n = Normalize({ dnx[i], dny[i], std::max(dnz[i], 0.15f) });
            outNrm[i * 4 + 0] = ToU8(n.x * 0.5f + 0.5f); outNrm[i * 4 + 1] = ToU8(n.y * 0.5f + 0.5f);
            outNrm[i * 4 + 2] = ToU8(n.z * 0.5f + 0.5f); outNrm[i * 4 + 3] = ToU8(dgl[i]);
        }
    }
};

struct BakedTextures
{
    ComPtr<ID3D11ShaderResourceView> grassAlb, grassNrm, rockAlb, rockNrm, barkAlb, barkNrm;
    ComPtr<ID3D11ShaderResourceView> singleLeafAlb, singleLeafNrm, coniferAlb, coniferNrm, grassCardAlb, grassCardNrm;
};

static BakedTextures BakeAllTexturesParallel(ID3D11Device *dev)
{
    const UINT S = 1024;
    const UINT SL = 512; // 512x512 crisp single botanical oak/birch leaf mapped 1:1 onto EVERY individual 3D leaf!
    CpuMipChain mcGrassA, mcGrassN, mcRockA, mcRockN, mcBarkA, mcBarkN;
    CpuMipChain mcLeafA, mcLeafN, mcConifA, mcConifN, mcGCardA, mcGCardN;

    auto buildNormalFromH = [&](const std::vector<float> &H, float strength) -> std::vector<uint8_t> {
        std::vector<uint8_t> dst(static_cast<size_t>(S) * S * 4);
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
                dst[idx + 0] = ToU8(n.x * 0.5f + 0.5f); dst[idx + 1] = ToU8(n.y * 0.5f + 0.5f);
                dst[idx + 2] = ToU8(n.z * 0.5f + 0.5f); dst[idx + 3] = 255;
            }
        }
        return dst;
    };

    // Thread 1: 1024x1024 Ground + Fractured Granite + Furrowed Bark
    std::thread tSurf([&]() {
        std::vector<uint8_t> grass(S * S * 4), rock(S * S * 4), bark(S * S * 4);
        std::vector<float> grassH(S * S), rockH(S * S), barkH(S * S);
        for (UINT y = 0; y < S; ++y)
        {
            float v = static_cast<float>(y) / S;
            for (UINT x = 0; x < S; ++x)
            {
                float u = static_cast<float>(x) / S;
                float n1 = TileNoiseCPU(u, v, 8.0f), n2 = TileNoiseCPU(u, v, 16.0f);
                float n3 = TileNoiseCPU(u, v, 32.0f), n4 = TileNoiseCPU(u, v, 64.0f), n5 = TileNoiseCPU(u, v, 128.0f);
                size_t p = static_cast<size_t>(y) * S + x, idx = p * 4;

                float gMix = n1 * 0.30f + n2 * 0.26f + n3 * 0.20f + n4 * 0.14f + n5 * 0.10f;
                float thatch = TileNoiseCPU(u * 2.0f, v * 0.5f, 64.0f);
                grassH[p] = gMix * 0.65f + thatch * 0.35f;
                grass[idx + 0] = ToU8(LerpF(0.05f, 0.18f, gMix) * (0.85f + 0.30f * thatch));
                grass[idx + 1] = ToU8(LerpF(0.13f, 0.33f, gMix) * (0.85f + 0.30f * thatch));
                grass[idx + 2] = ToU8(LerpF(0.03f, 0.085f, gMix));
                grass[idx + 3] = 255;

                // Bold fractured alpine granite cliff rock (deep fissures + sharp sunlit facets + mineral grit!)
                float strata = 0.5f + 0.5f * std::sin((v * 9.0f + n1 * 0.95f + n2 * 0.38f) * 6.2831853f);
                float rRidge = 1.0f - std::fabs(n2 * 2.0f - 1.0f);
                float crack1 = 1.0f - std::fabs(n3 * 2.0f - 1.0f);
                float crack2 = 1.0f - std::fabs(n4 * 2.0f - 1.0f);
                float fault = SmoothstepF(0.015f, 0.12f, std::fabs(n2 - 0.5f + (n1 - 0.5f) * 0.17f));
                float fissure = SmoothstepF(0.018f, 0.095f, std::fabs(n3 - 0.5f + (n4 - 0.5f) * 0.12f));
                float grit = TileNoiseCPU(u, v, 256.0f);
                float rh = n1 * 0.20f + rRidge * rRidge * 0.22f + strata * 0.16f
                         + crack1 * crack1 * 0.12f + crack2 * crack2 * 0.06f
                         + fault * 0.13f + fissure * 0.07f + n5 * 0.025f + grit * 0.015f;
                rockH[p] = rh;
                float crev = SmoothstepF(0.12f, 0.75f, rh) * LerpF(0.58f, 1.0f, fault * fissure);
                float mineral = SmoothstepF(0.30f, 0.72f, n4 * 0.55f + n5 * 0.30f + grit * 0.15f);
                rock[idx + 0] = ToU8(LerpF(0.065f, 0.48f, crev) * LerpF(0.86f, 1.10f, mineral));
                rock[idx + 1] = ToU8(LerpF(0.060f, 0.44f, crev) * LerpF(0.92f, 1.05f, mineral));
                rock[idx + 2] = ToU8(LerpF(0.058f, 0.41f, crev) * LerpF(1.10f, 0.91f, mineral));
                rock[idx + 3] = 255;

                // Periodic elongated bark plates. Warp before looking up the
                // two nearest cells so fissures follow the grain across seams.
                float warpU=u+.026f*(n1-.5f)+.008f*(n3-.5f)+.002f*(n5-.5f);
                float warpV=v+.044f*(n2-.5f)+.012f*(n4-.5f);
                float px=warpU*26,py=warpV*8;
                int ix=int(std::floor(px)),iy=int(std::floor(py));
                float first=10,second=10,plate=0;
                for(int j=iy-1;j<=iy+1;++j) for(int i=ix-1;i<=ix+1;++i) {
                    int cx=(i+26)%26,cy=(j+8)%8;
                    float seed=Hash21CPU(cx,cy);
                    float dx=px-i-.16f-.68f*seed;
                    float dy=py-j-.16f-.68f*Hash21CPU(cy+43,cx);
                    float dist=dx*dx+dy*dy;
                    if(dist<first) { second=first; first=dist; plate=seed; }
                    else second=std::min(second,dist);
                }
                float rim=SmoothstepF(.012f,.28f,second-first);
                float fibre=TileNoiseCPU(warpU*5,warpV,24);
                float split=SmoothstepF(.024f,.13f,std::fabs(fibre-.48f));
                float pores=TileNoiseCPU(warpU*4,warpV,75);
                float lichen=SmoothstepF(.62f,.76f,.48f*n1+.27f*n3+.16f*n5+.09f*grit);
                barkH[p]=rim*(.28f+.14f*plate)+.10f*split+.086f*fibre+.058f*pores+.042f*grit+.035f*lichen;
                float shade=(.30f+.70f*rim)*(.64f+.36f*split)*(.51f+.45f*plate+.36f*pores+.24f*grit);
                bark[idx+0]=ToU8(LerpF(.024f+.148f*shade,.228f,lichen));
                bark[idx+1]=ToU8(LerpF(.016f+.108f*shade,.248f,lichen));
                bark[idx+2]=ToU8(LerpF(.013f+.077f*shade,.159f,lichen));
                bark[idx+3]=ToU8(rim*split);
            }
        }
        mcGrassA = BuildMipChainCPU(S, S, std::move(grass));
        mcGrassN = BuildMipChainCPU(S, S, buildNormalFromH(grassH, 7.5f), 0.0f, true);
        mcRockA  = BuildMipChainCPU(S, S, std::move(rock));
        mcRockN  = BuildMipChainCPU(S, S, buildNormalFromH(rockH, 17.0f), 0.0f, true);
        mcBarkA  = BuildMipChainCPU(S, S, std::move(bark));
        mcBarkN  = BuildMipChainCPU(S, S, buildNormalFromH(barkH, 5.2f), 0.0f, true);
    });

    // Thread 2: 512x512 ULTRA-CRISP SINGLE BOTANICAL LEAF (for 10,500 REAL 3D INDIVIDUAL LEAVES PER TREE!)
    std::thread tLeaf([&]() {
        BotanicalCanvas c(SL);
        // Short woody petiole stem at bottom (v = 1.0 -> 0.88)
        c.DrawSegment(256.0f, 506.0f, 256.0f, 430.0f, 7.0f, 5.0f, 0.18f, 0.14f, 0.06f, 0.22f, 0.24f, 0.08f, 0.35f);
        // Full serrated veined oak/birch leaf lamina spanning y = 448 (u=0) -> y = 18 (u=1)
        const float yBase = 450.0f, yTip = 18.0f, leafLen = yBase - yTip, halfMaxW = 198.0f;
        for (UINT y = 0; y < SL; ++y)
        {
            float u = (yBase - (y + 0.5f)) / leafLen;
            if (u < -0.02f || u > 1.02f) continue;
            for (UINT x = 0; x < SL; ++x)
            {
                float v = ((x + 0.5f) - 256.0f) / halfMaxW; // -1..+1 across leaf width
                if (std::fabs(v) > 1.15f) continue;

                // Botanical ovoid/serrated silhouette
                float prof = std::sin(ClampF(u, 0.0f, 1.0f) * 3.14159265f);
                prof = std::pow(std::max(prof, 0.0f), 0.68f) * (1.0f - 0.16f * u);
                float side=v>0 ? 1.f:-1.f;
                float margin=SmoothstepF(.02f,.22f,u)*SmoothstepF(.99f,.71f,u);
                float tooth=Fract(u*32+.18f*side+.16f*std::sin(u*38));
                float serrate=1+margin*(.045f*std::sin(u*37+side*.4f)+.037f*(tooth-.5f));
                float edgePx=(prof*serrate-std::fabs(v))*halfMaxW;
                float cov=SmoothstepF(-1.2f,1.2f,edgePx);
                if(cov<=.002f) continue;

                // Asymmetric, arcing secondary veins with smaller forks
                // towards the margin. Tie the relief to the pigment pattern.
                float across=std::fabs(v);
                float midrib=SmoothstepF(.041f,.004f,across)*(1-.73f*u);
                float path=u*9.3f-across*(1.44f+1.82f*u+1.1f*across)+.12f*side+.12f*std::sin(u*15);
                float rib=Fract(path+.5f)-.5f;
                float lateral=SmoothstepF(.068f,.006f,std::fabs(rib))*(1-.65f*across);
                float fork=Fract(path*2.6f+across*6.2f+.5f)-.5f;
                float fine=SmoothstepF(.086f,.008f,std::fabs(fork))*SmoothstepF(.08f,.48f,across);
                float veins=lateral+.32f*fine;
                float cells=Noise2DCPU(x*.097f,y*.086f);
                float pigment=Noise2DCPU(x*.024f+cells*.15f,y*.031f);
                float microCell=.14f*(cells-.5f)+.25f*(pigment-.45f)+.10f*SmoothstepF(10,0,edgePx);
                float relief=rib*(.44f+4.4f*lateral)+.18f*fine;
                float nX=side*(.21f+across*.16f+relief+.19f*midrib)+.1f*(cells-.5f);
                float nY=(.45f-u)*.31f+relief;
                float nZ = std::sqrt(std::max(0.22f, 1.0f - ClampF(nX * nX + nY * nY, 0.0f, 0.78f)));

                float fold = (v > 0.0f) ? 1.06f : 0.92f;
                float baseShade = (0.76f + 0.30f * u + microCell) * fold;
                float cr = ClampF(0.32f * baseShade + midrib * 0.14f + veins * 0.06f, 0.0f, 1.0f);
                float cg = ClampF(0.68f * baseShade + midrib * 0.18f + veins * 0.10f, 0.0f, 1.0f);
                float cb = ClampF(0.18f * baseShade + midrib * 0.05f, 0.0f, 1.0f);
                float gls = ClampF(0.84f - midrib * 0.45f - veins * 0.25f, 0.22f, 0.96f);
                c.Blend(x, y, cr, cg, cb, cov, nX, nY, nZ, gls);
            }
        }
        std::vector<uint8_t> alb, nrm;
        c.ExportWithDilation(alb, nrm);
        mcLeafA = BuildMipChainCPU(SL, SL, std::move(alb), 0.40f, false, .50f);
        mcLeafN = BuildMipChainCPU(SL, SL, std::move(nrm), 0.0f, true);
    });

    // Thread 3: 1024x1024 COMPACT 3D CONIFER SPRUCE BOTTLE-BRUSH SHOOT (~900 fine normal-mapped needles!)
    std::thread tConif([&]() {
        BotanicalCanvas c(S);
        c.DrawSegment(512.0f, 998.0f, 512.0f, 60.0f, 8.0f, 2.0f, 0.14f, 0.085f, 0.045f, 0.18f, 0.11f, 0.055f, 0.25f);
        auto drawNeedles = [&](float x0, float y0, float x1, float y1, int count, float nLenBase, float seed) {
            float ang = std::atan2(y1 - y0, x1 - x0);
            for (int i = 0; i < count; ++i)
            {
                float t = static_cast<float>(i) / std::max(1, count - 1);
                float px = LerpF(x0, x1, t), py = LerpF(y0, y1, t);
                for (int side = -1; side <= 1; side += 2)
                {
                    float r0 = Hash21CPU(seed + i * 2.3f, side * 7.1f), r1 = Hash21CPU(seed + i * 5.1f, side * 3.7f);
                    float nAng = ang + side * LerpF(0.38f, 1.05f, r0);
                    float nLen = nLenBase * LerpF(0.65f, 1.18f, r1) * (1.0f - 0.30f * t);
                    float bright = LerpF(0.62f, 1.24f, r0);
                    c.DrawSegment(px, py, px + std::cos(nAng) * nLen, py + std::sin(nAng) * nLen, 3.2f, 0.8f,
                                  0.028f * bright, 0.105f * bright, 0.032f * bright,
                                  0.095f * bright, 0.295f * bright, 0.072f * bright, LerpF(0.58f, 0.90f, r1));
                }
            }
        };
        drawNeedles(512.0f, 975.0f, 512.0f, 55.0f, 96, 85.0f, 1.0f);
        for (int b = 0; b < 14; ++b)
        {
            float t = LerpF(0.08f, 0.88f, static_cast<float>(b) / 13.0f);
            float side = (b & 1) ? 1.0f : -1.0f;
            float bx0 = 512.0f, by0 = LerpF(975.0f, 110.0f, t);
            float bLen = LerpF(420.0f, 130.0f, std::pow(t, 0.80f));
            float bAng = -1.5708f + side * LerpF(0.95f, 0.45f, t);
            float bx1 = bx0 + std::cos(bAng) * bLen, by1 = by0 + std::sin(bAng) * bLen;
            c.DrawSegment(bx0, by0, bx1, by1, 4.2f, 1.2f, 0.14f, 0.085f, 0.045f, 0.17f, 0.11f, 0.055f, 0.25f);
            drawNeedles(bx0, by0, bx1, by1, 24, LerpF(65.0f, 36.0f, t), 20.0f + b * 17.0f);
        }
        std::vector<uint8_t> alb, nrm;
        c.ExportWithDilation(alb, nrm);
        mcConifA = BuildMipChainCPU(S, S, std::move(alb), 0.40f, false, .50f);
        mcConifN = BuildMipChainCPU(S, S, std::move(nrm), 0.0f, true);
    });

    // Thread 4: 1024x1024 CRISP MULTI-BLADE MEADOW GRASS CARD (~82 normal-mapped arching grass blades!)
    std::thread tGrassCard([&]() {
        BotanicalCanvas c(S);
        for (int i = 0; i < 82; ++i)
        {
            float r0 = Hash21CPU(i * 3.17f, 1.23f), r1 = Hash21CPU(i * 7.41f, 5.89f), r2 = Hash21CPU(i * 2.71f, 9.13f);
            float bx = LerpF(44.0f, 980.0f, (i + 0.5f) / 82.0f) + (r0 - 0.5f) * 32.0f;
            float hPx = LerpF(400.0f, 955.0f, r1), lean = (r2 - 0.5f) * 380.0f, wBase = LerpF(9.5f, 18.0f, r0);
            bool isGolden = (r2 > 0.84f);
            float br0 = 0.012f, bg0 = 0.042f, bb0 = 0.010f;
            float br1 = isGolden ? 0.28f : LerpF(0.065f, 0.165f, r0);
            float bg1 = isGolden ? 0.22f : LerpF(0.20f,  0.32f, r1);
            float bb1 = isGolden ? 0.038f : 0.032f;

            const int segs = 6;
            float px = bx, py = 1022.0f;
            for (int k = 1; k <= segs; ++k)
            {
                float t0 = static_cast<float>(k - 1) / segs, t1 = static_cast<float>(k) / segs;
                float nx = bx + lean * t1 * t1;
                float ny = 1022.0f - hPx * t1 + std::fabs(lean) * 0.15f * t1 * t1;
                c.DrawSegment(px, py, nx, ny, LerpF(wBase, 1.3f, t0), LerpF(wBase, 0.5f, t1),
                              LerpF(br0, br1, t0), LerpF(bg0, bg1, t0), LerpF(bb0, bb1, t0),
                              LerpF(br0, br1, t1), LerpF(bg0, bg1, t1), LerpF(bb0, bb1, t1), LerpF(0.45f, 0.88f, t1));
                px = nx; py = ny;
            }
        }
        std::vector<uint8_t> alb, nrm;
        c.ExportWithDilation(alb, nrm);
        mcGCardA = BuildMipChainCPU(S, S, std::move(alb), 0.36f, false, .50f);
        mcGCardN = BuildMipChainCPU(S, S, std::move(nrm), 0.0f, true);
    });

    tSurf.join(); tLeaf.join(); tConif.join(); tGrassCard.join();

    BakedTextures out;
    out.grassAlb      = UploadMipChain(dev, mcGrassA);
    out.grassNrm      = UploadMipChain(dev, mcGrassN);
    out.rockAlb       = UploadMipChain(dev, mcRockA);
    out.rockNrm       = UploadMipChain(dev, mcRockN);
    out.barkAlb       = UploadMipChain(dev, mcBarkA);
    out.barkNrm       = UploadMipChain(dev, mcBarkN);
    out.singleLeafAlb = UploadMipChain(dev, mcLeafA);
    out.singleLeafNrm = UploadMipChain(dev, mcLeafN);
    out.coniferAlb    = UploadMipChain(dev, mcConifA);
    out.coniferNrm    = UploadMipChain(dev, mcConifN);
    out.grassCardAlb  = UploadMipChain(dev, mcGCardA);
    out.grassCardNrm  = UploadMipChain(dev, mcGCardN);
    return out;
}

// ============================================================================
// 6. HIGH-POLY 3D MESH BUILDERS (REAL 3D INDIVIDUAL LEAVES + 307 BRANCHES!)
// ============================================================================

#include "AlpineMesh.h"
#include "TwilightLake.h"
#include "SceneCulling.h"

static constexpr int terrainCells=512;
static constexpr float terrainSpan=270.f, terrainMinZ=-45.f;

static void BuildTerrainMesh(std::vector<TerrainVertex> &verts, std::vector<uint32_t> &indices, std::vector<TerrainVertex>& panes, std::vector<DrawRange>& blocks)
{
    constexpr int N = terrainCells;
    constexpr float span = terrainSpan, half = span * 0.5f;
    verts.resize(static_cast<size_t>(N + 1) * (N + 1));

    for (int j = 0; j <= N; ++j)
    {
        float fz = static_cast<float>(j) / N, z = terrainMinZ + fz * span;
        for (int i = 0; i <= N; ++i)
        {
            float fx = static_cast<float>(i) / N, x = -half + fx * span;
            float y = TerrainHeightCPU(x, z);
            Vec3 n = TerrainNormalCPU(x, z);
            TerrainVertex &v = verts[static_cast<size_t>(j) * (N + 1) + i];
            v.pos[0] = x; v.pos[1] = y; v.pos[2] = z;
            v.norm[0] = n.x; v.norm[1] = n.y; v.norm[2] = n.z;
            v.uv[0] = fx * 28.0f; v.uv[1] = fz * 28.0f;
            v.meta[0] = ClampF(0.55f + 0.45f * n.y, 0.35f, 1.0f);
            v.meta[1] = FbmCPU(x * 0.045f + 2.1f, z * 0.045f + 8.4f, 3);
        }
    }
    alpine::carveCliff(verts,N+1);
    indices.reserve(static_cast<size_t>(N) * N * 6);
    constexpr int tile=32;
    static_assert(N%tile==0);
    for(int z=0;z<N;z+=tile) for(int x=0;x<N;x+=tile) {
        UINT first=UINT(indices.size());
        for(int j=z;j<z+tile;++j) for(int i=x;i<x+tile;++i) {
            uint32_t a=uint32_t(j*(N+1)+i),b=a+1,c=a+N+1,d=c+1;
            indices.insert(indices.end(),{a,c,b,b,c,d});
        }
        blocks.push_back(IndexRange(verts,indices,first,UINT(indices.size())-first));
    }
    UINT sceneryStart=UINT(indices.size());
    alpine::Mesh scenery{verts,indices};
    size_t firstStructure=verts.size();
    scenery.chalet(panes);
    scenery.landing();
    scenery.bake(firstStructure);
    // Match the exact diagonal and elevation of the rasterized path bed.
    // The stones use their own rim darkening and stay out of the box bake.
    scenery.trailStones([&](float x,float z) {
        float gx=(x+half)*(N/span),gz=(z-terrainMinZ)*(N/span);
        int i=int(gx),j=int(gz);
        float u=gx-i,w=gz-j;
        const TerrainVertex* q=&verts[j*(N+1)+i];
        float a=q[0].pos[1],b=q[1].pos[1],c=q[N+1].pos[1],d=q[N+2].pos[1];
        return u+w<=1 ? a+(b-a)*u+(c-a)*w : d+(c-d)*(1-u)+(b-d)*(1-w);
    });
    blocks.push_back(IndexRange(verts,indices,sceneryStart,UINT(indices.size())-sceneryStart));
}

static void BuildBoulderMesh(std::vector<BoulderVertex> &verts, std::vector<uint32_t> &indices)
{
    const int stacks = 10, slices = 16;
    const float PI = 3.14159265f;
    for (int j = 0; j <= stacks; ++j)
    {
        float v = static_cast<float>(j) / stacks, phi = v * PI;
        for (int i = 0; i <= slices; ++i)
        {
            float u = static_cast<float>(i) / slices, theta = u * PI * 2.0f;
            Vec3 dir = { std::sin(phi) * std::cos(theta), std::cos(phi), std::sin(phi) * std::sin(theta) };
            float n = Noise2DCPU(dir.x * 2.4f + 3.1f, dir.z * 2.4f + dir.y * 1.9f + 7.2f);
            float n2 = Noise2DCPU(dir.x * 5.2f + 9.4f, dir.y * 5.2f - dir.z * 4.1f);
            float rad = 0.68f + 0.46f * n + 0.16f * n2;
            Vec3 p = { dir.x * rad * 1.18f, dir.y * rad * 0.78f, dir.z * rad * 1.05f };
            BoulderVertex bv = {};
            bv.pos[0] = p.x; bv.pos[1] = p.y; bv.pos[2] = p.z;
            bv.norm[0] = dir.x; bv.norm[1] = dir.y; bv.norm[2] = dir.z;
            bv.uv[0] = u; bv.uv[1] = v;
            verts.push_back(bv);
        }
    }
    for (int j = 0; j < stacks; ++j)
        for (int i = 0; i < slices; ++i)
        {
            uint32_t a = static_cast<uint32_t>(j * (slices + 1) + i);
            uint32_t b = a + 1, c = a + (slices + 1), d = c + 1;
            indices.push_back(a); indices.push_back(b); indices.push_back(c);
            indices.push_back(b); indices.push_back(d); indices.push_back(c);
        }
    std::vector<Vec3> acc(verts.size(), { 0, 0, 0 });
    for (size_t k = 0; k < indices.size(); k += 3)
    {
        Vec3 p0 = { verts[indices[k]].pos[0], verts[indices[k]].pos[1], verts[indices[k]].pos[2] };
        Vec3 p1 = { verts[indices[k+1]].pos[0], verts[indices[k+1]].pos[1], verts[indices[k+1]].pos[2] };
        Vec3 p2 = { verts[indices[k+2]].pos[0], verts[indices[k+2]].pos[1], verts[indices[k+2]].pos[2] };
        Vec3 fn = Cross(p1 - p0, p2 - p0);
        acc[indices[k]] = acc[indices[k]] + fn; acc[indices[k+1]] = acc[indices[k+1]] + fn; acc[indices[k+2]] = acc[indices[k+2]] + fn;
    }
    for (size_t i = 0; i < verts.size(); ++i)
    {
        Vec3 n = Normalize(acc[i]);
        verts[i].norm[0] = n.x; verts[i].norm[1] = n.y; verts[i].norm[2] = n.z;
    }
}

static void AppendWoodTube(
    std::vector<TreeVertex> &verts, std::vector<uint32_t> &indices,
    const std::vector<Vec3> &pts, const std::vector<float> &rads, int radialSegs, float maxTreeH)
{
    const float TAU = 6.2831853f;
    uint32_t base = static_cast<uint32_t>(verts.size());
    int rings = static_cast<int>(pts.size());
    // Whole turns keep the seam closed. Use arc length to keep bark
    // features the same height on the trunk and on shorter limbs.
    float repeats=std::max(1.f,std::round(TAU*rads.front()*.68f));
    float phase=Hash21CPU(pts.front().x+pts.front().y,pts.front().z);
    float along=phase;
    Vec3 previousSide{};
    for (int r = 0; r < rings; ++r)
    {
        Vec3 tang = (r == 0) ? Normalize(pts[1] - pts[0])
                  : ((r == rings - 1) ? Normalize(pts[r] - pts[r - 1]) : Normalize(pts[r + 1] - pts[r - 1]));
        Vec3 refUp = (std::fabs(tang.y) < 0.92f) ? Vec3{ 0, 1, 0 } : Vec3{ 1, 0, 0 };
        // Transport the tube frame along the limb to avoid twisted bark.
        Vec3 side1 = r==0 ? Normalize(Cross(refUp,tang)) :
            Normalize(previousSide-tang*Dot(previousSide,tang));
        previousSide=side1;
        Vec3 side2 = Cross(tang, side1);
        if(r) along+=Length(pts[r]-pts[r-1])*.77f;
        float vCoord = static_cast<float>(r) / std::max(1, rings - 1);
        for (int k = 0; k <= radialSegs; ++k)
        {
            float u = static_cast<float>(k) / radialSegs, a = u * TAU;
            Vec3 n = Normalize(side1 * std::cos(a) + side2 * std::sin(a));
            float fluting = 1.0f + .065f*std::cos(a*5+vCoord*1.35f)
                                   + .04f*std::sin(a*3-vCoord*2.83f);
            Vec3 p = pts[r] + n * (rads[r]*fluting);
            TreeVertex tv = {};
            tv.pos[0] = p.x; tv.pos[1] = p.y; tv.pos[2] = p.z;
            tv.norm[0] = n.x; tv.norm[1] = n.y; tv.norm[2] = n.z;
            tv.uv[0] = u*repeats+phase; tv.uv[1] = along;
            tv.part[0] = 0.0f;
            tv.part[1] = LerpF(0.42f, 0.92f, ClampF(p.y / maxTreeH, 0.0f, 1.0f));
            tv.part[2] = 0.0f;
            tv.part[3] = ClampF(p.y / maxTreeH, 0.0f, 1.0f);
            verts.push_back(tv);
        }
    }
    for (int r = 0; r < rings - 1; ++r)
        for (int k = 0; k < radialSegs; ++k)
        {
            uint32_t a = base + r * (radialSegs + 1) + k;
            uint32_t b = a + 1, c = a + (radialSegs + 1), d = c + 1;
            indices.push_back(a); indices.push_back(c); indices.push_back(b);
            indices.push_back(b); indices.push_back(c); indices.push_back(d);
        }
}

// Append ONE REAL 3D INDIVIDUAL CURVED GEOMETRIC LEAF (4 verts, 2 tris, genuine 3D cup/arch, zero sprite blob!)
static void AppendSingle3DLeaf(
    std::vector<TreeVertex> &verts, std::vector<uint32_t> &indices,
    Vec3 stemPos, Vec3 dir, Vec3 upHint, float len, float halfW,
    Vec3 crownCenter, float ao, float leafHash, float maxTreeH)
{
    Vec3 fwd = Normalize(dir);
    Vec3 right = Normalize(Cross(upHint, fwd));
    Vec3 up = Normalize(Cross(fwd, right));
    Vec3 crownN = Normalize(stemPos - crownCenter + Vec3{ 0.0f, 0.35f, 0.0f });
    // Blend 55% real individual 3D leaf face normal + 45% spherical crown normal -> true 3D sparkling volume!
    Vec3 n = Normalize(LerpV(up, crownN, 0.45f));
    float hFrac = ClampF(stemPos.y / maxTreeH, 0.0f, 1.0f);

    // Subtle genuine 3D curvature (cupped edges + natural leaf-tip droop)
    float droop = len * (.06f+.23f*leafHash);
    float twist=halfW*(leafHash-.5f)*.82f;
    Vec3 pBL = stemPos - right * halfW;
    Vec3 pBR = stemPos + right * halfW;
    Vec3 pTL = stemPos + fwd * len - right * halfW - up * (droop+twist);
    Vec3 pTR = stemPos + fwd * len + right * halfW - up * (droop-twist);

    uint32_t base = static_cast<uint32_t>(verts.size());
    Vec3 pts[4] = { pBL, pBR, pTL, pTR };
    float uvs[4][2] = { { 0.0f, 1.0f }, { 1.0f, 1.0f }, { 0.0f, 0.0f }, { 1.0f, 0.0f } };
    for (int k = 0; k < 4; ++k)
    {
        TreeVertex tv = {};
        tv.pos[0] = pts[k].x; tv.pos[1] = pts[k].y; tv.pos[2] = pts[k].z;
        Vec3 bladeN=Normalize(n+right*((k&1)?.19f:-.19f)+fwd*(k>=2?.14f:-.12f));
        tv.norm[0] = bladeN.x; tv.norm[1] = bladeN.y; tv.norm[2] = bladeN.z;
        tv.uv[0] = uvs[k][0]; tv.uv[1] = uvs[k][1];
        tv.part[0] = 1.0f; // real individual 3D broadleaf
        tv.part[1] = ao;
        tv.part[2] = leafHash;
        tv.part[3] = hFrac;
        verts.push_back(tv);
    }
    indices.push_back(base + 0); indices.push_back(base + 2); indices.push_back(base + 1);
    indices.push_back(base + 1); indices.push_back(base + 2); indices.push_back(base + 3);
}

// Scatter a true 3D volumetric cluster of real individual geometric leaves around a 3D twig segment!
static void Scatter3DLeafCluster(
    std::vector<TreeVertex> &verts, std::vector<uint32_t> &indices,
    Vec3 center, float clusterRad, int leafCount, float minLen, float maxLen,
    Vec3 crownCenter, float maxTreeH, float seed)
{
    // Leaves grow alternately along slender radial shoots instead of
    // floating in a spherical cloud around a twig endpoint.
    int shoots=leafCount>60 ? 8 : 6;
    Vec3 outward=Normalize(center-crownCenter+Vec3{0,.4f,0});
    std::array<Vec3,8> tips{};
    for(int k=0;k<shoots;++k) {
        float a=k*2.399963f+seed;
        float pitch=Hash21CPU(seed+12,k)*1.6f-.76f;
        Vec3 d=Normalize(Vec3{std::cos(a),pitch,std::sin(a)}+outward*.52f);
        tips[k]=center+d*(clusterRad*(.67f+.38f*Hash21CPU(k+3,seed+7)));
        AppendWoodTube(verts,indices,{center,tips[k]},{.008f,.002f},3,maxTreeH);
    }
    for (int i = 0; i < leafCount; ++i)
    {
        float r0=Hash21CPU(seed+i*3.17f,1.23f),r1=Hash21CPU(seed+i*7.41f,5.89f);
        float r2=Hash21CPU(seed+i*2.71f,9.13f),r3=Hash21CPU(seed+i*5.33f,4.17f);
        int k=i%shoots,rank=i/shoots,count=1+(leafCount-1-k)/shoots;
        Vec3 stemPos=LerpV(center,tips[k],.08f+.9f*(rank+.45f*r0)/float(count));
        Vec3 axis=Normalize(tips[k]-center);
        Vec3 across=Normalize(Cross({0,1,0},axis));
        float angle=rank*2.39996f+seed+k;
        Vec3 radial=across*std::cos(angle)+Cross(axis,across)*std::sin(angle);
        Vec3 leafDir=Normalize(axis*.43f+radial+Vec3{0,.27f*r1-.12f,0});
        Vec3 upHint=Normalize(Vec3{(r2-.5f)*.86f,.88f,(r3-.5f)*.86f});
        float len = LerpF(minLen, maxLen, r3);
        float halfW = len * LerpF(0.32f, 0.44f, r0);
        float distCrown = Length(stemPos - crownCenter);
        float ao = ClampF(0.18f + distCrown * 0.17f + (stemPos.y - 3.2f) * 0.08f, 0.16f, 0.98f);
        AppendSingle3DLeaf(verts, indices, stemPos, leafDir, upHint, len, halfW, crownCenter, ao, r2, maxTreeH);
    }
}

// REAL 3D INDIVIDUAL-LEAF BROADLEAF TREE (ZERO 2D SPRITE BLOBS!)
// Hero LOD: 307 real 3D branches + ~10,800 REAL INDIVIDUAL 3D LEAVES (10-16cm each!)
// Far  LOD: 54 real 3D branches + ~2,800 REAL INDIVIDUAL 3D LEAVES (20-30cm each for full distant canopy!)
static void BuildBroadleafTreeMesh(std::vector<TreeVertex> &verts, std::vector<uint32_t> &indices, bool heroLod)
{
    const float maxH = 9.4f;
    const Vec3 crownCenter = { 0.0f, 6.2f, 0.0f };
    const float GOLDEN = 2.3999632f;

    int trunkRings = heroLod ? 12 : 7, trunkSegs = heroLod ? 12 : 7;
    std::vector<Vec3> trunkPts; std::vector<float> trunkRads;
    for (int r = 0; r < trunkRings; ++r)
    {
        float t = static_cast<float>(r) / (trunkRings - 1);
        float y = LerpF(-0.35f, 6.1f, t);
        float bendX = std::sin(t * 2.6f) * 0.26f;
        float bendZ = std::cos(t * 2.0f - 0.5f) * 0.20f - 0.14f;
        float flare = (r == 0) ? 0.22f : ((r == 1) ? 0.08f : 0.0f);
        trunkPts.push_back({ bendX, y, bendZ });
        trunkRads.push_back(LerpF(0.48f, 0.09f, std::pow(t, 0.68f)) + flare);
    }
    AppendWoodTube(verts, indices, trunkPts, trunkRads, trunkSegs, maxH);

    if (heroLod)
    {
        for (int rt = 0; rt < 5; ++rt)
        {
            float a = rt * (6.2831853f / 5.0f) + 0.35f;
            AppendWoodTube(verts, indices,
                { { std::cos(a) * 0.32f, 0.52f, std::sin(a) * 0.32f },
                  { std::cos(a) * 0.85f, 0.12f, std::sin(a) * 0.85f },
                  { std::cos(a) * 1.45f, -0.22f, std::sin(a) * 1.45f } },
                { 0.16f, 0.095f, 0.035f }, 5, maxH);
        }
    }

    int numPrimary = heroLod ? 18 : 12;
    int secPerPrim = heroLod ? 4  : 3;
    int tertPerSec = heroLod ? 3  : 0;

    for (int b = 0; b < numPrimary; ++b)
    {
        float f = static_cast<float>(b) / std::max(1, numPrimary - 1);
        float yStart = LerpF(3.15f, 5.95f, f);
        float ty = ClampF((yStart + 0.35f) / 6.45f, 0.0f, 1.0f);
        float azim = b * GOLDEN + 0.3f, elev = LerpF(0.42f, 1.10f, f);
        float len  = LerpF(3.55f, 1.75f, f * f), r0 = LerpF(0.16f, 0.068f, f);

        azim+=(Hash21CPU(b,9.8f)-.5f)*.46f;
        elev+=(Hash21CPU(b,34.2f)-.5f)*.31f;
        len*=.83f+.29f*Hash21CPU(b+3,78);
        Vec3 p0 = { std::sin(ty * 2.6f) * 0.26f, yStart, std::cos(ty * 2.0f - 0.5f) * 0.20f - 0.14f };
        Vec3 dir = Normalize({ std::cos(azim) * std::cos(elev), std::sin(elev), std::sin(azim) * std::cos(elev) });
        Vec3 p1 = p0 + dir * (len * 0.36f) + Vec3{ 0.0f, 0.18f, 0.0f };
        Vec3 p2 = p0 + dir * (len * 0.72f) + Vec3{ 0.0f, 0.26f, 0.0f };
        Vec3 p3 = p0 + dir * len + Vec3{ 0.0f, 0.08f + 0.35f * f, 0.0f };
        AppendWoodTube(verts, indices, { p0, p1, p2, p3 }, { r0, r0 * 0.72f, r0 * 0.44f, 0.022f }, heroLod ? 5 : 4, maxH);

        for (int s = 0; s < secPerPrim; ++s)
        {
            float st = LerpF(0.30f, 0.92f, static_cast<float>(s) / std::max(1, secPerPrim - 1));
            Vec3 sOrigin=st<.36f ? LerpV(p0,p1,st/.36f) :
                (st<.72f ? LerpV(p1,p2,(st-.36f)/.36f) : LerpV(p2,p3,(st-.72f)/.28f));
            float rS = Hash21CPU(b * 11.3f + s * 4.1f, 2.7f);
            float side = (s & 1) ? 1.0f : -1.0f;
            float sAz = azim + side * LerpF(0.45f, 0.95f, rS);
            float sEl = LerpF(0.16f, 0.78f, rS * 0.7f + f * 0.3f);
            float sLen = len * LerpF(0.38f, 0.58f, 1.0f - st * 0.5f);
            Vec3 sDir = Normalize({ std::cos(sAz) * std::cos(sEl), std::sin(sEl), std::sin(sAz) * std::cos(sEl) });
            Vec3 sp1 = sOrigin + sDir * (sLen * 0.52f) + Vec3{ 0.0f, 0.10f, 0.0f };
            Vec3 sp2 = sOrigin + sDir * sLen;
            float sr0 = r0 * LerpF(0.54f, 0.32f, st);
            AppendWoodTube(verts, indices, { sOrigin, sp1, sp2 }, { sr0, sr0 * 0.58f, 0.014f }, 4, maxH);

            if (heroLod)
            {
                // Order 3: 3 real 3D tertiary twigs + 44 real individual 3D leaves clustered in true 3D around each twig!
                // (216 twigs x 44 = 9,504 leaves + 1,300 apex/crown leaves = ~10,800 REAL 3D LEAVES per tree!)
                for (int tw = 0; tw < tertPerSec; ++tw)
                {
                    float twT = LerpF(0.42f, 0.96f, static_cast<float>(tw) / std::max(1, tertPerSec - 1));
                    Vec3 twOrig=twT<.52f ? LerpV(sOrigin,sp1,twT/.52f) : LerpV(sp1,sp2,(twT-.52f)/.48f);
                    float rT = Hash21CPU(b * 19.1f + s * 7.3f + tw * 3.1f, 5.9f);
                    float rU = Hash21CPU(b * 5.7f + s * 13.7f + tw * 9.3f, 8.1f);
                    float twAz = sAz + ((tw & 1) ? 0.58f : -0.58f) + (rT - 0.5f) * 0.5f;
                    float twEl = LerpF(-0.08f, 0.72f, rU);
                    Vec3 twDir = Normalize({ std::cos(twAz) * std::cos(twEl), std::sin(twEl), std::sin(twAz) * std::cos(twEl) });
                    float twLen = LerpF(0.55f, 0.95f, rT);
                    Vec3 twTip = twOrig + twDir * twLen;
                    AppendWoodTube(verts, indices, { twOrig, twTip }, { sr0 * 0.42f, 0.008f }, 3, maxH);

                    float seed = b * 97.0f + s * 23.0f + tw * 7.0f;
                    Scatter3DLeafCluster(verts, indices, LerpV(twOrig, twTip, 0.72f), 0.72f, 44, 0.11f, 0.19f, crownCenter, maxH, seed);
                }
            }
            else
            {
                // Far LOD: 70 real 3D leaves per secondary branch (36 branches x 70 = 2,520 + 280 apex = ~2,800 real 3D leaves!)
                float seed = b * 83.0f + s * 19.0f;
                Scatter3DLeafCluster(verts, indices, LerpV(sp1, sp2, 0.65f), 1.05f, 70, 0.22f, 0.34f, crownCenter, maxH, seed);
            }
        }
    }

    // Lush 3D leafy crown apex dome
    int apexPts = heroLod ? 22 : 10;
    for (int s = 0; s < apexPts; ++s)
    {
        float a = s * GOLDEN, r0 = Hash21CPU(s * 7.1f, 3.3f), r1 = Hash21CPU(s * 3.9f, 8.2f);
        float rad = LerpF(0.4f, 1.9f, r0);
        Vec3 cPos = { std::cos(a) * rad, LerpF(6.7f, 8.3f, r1), std::sin(a) * rad };
        AppendWoodTube(verts,indices,{trunkPts.back(),cPos},{.043f,.009f},4,maxH);
        Scatter3DLeafCluster(verts, indices, cPos, heroLod ? 0.85f : 1.05f, heroLod ? 58 : 28,
                             heroLod ? 0.11f : 0.22f, heroLod ? 0.19f : 0.34f, crownCenter, maxH, 5000.0f + s * 37.0f);
    }
}

static void BuildNearGrassClumpMesh(std::vector<GrassVertex> &verts, std::vector<uint32_t> &indices)
{
    const float TAU = 6.2831853f;
    const int blades = 9;
    for (int b = 0; b < blades; ++b)
    {
        float r0 = Hash21CPU(b * 4.13f, 2.71f), r1 = Hash21CPU(b * 8.37f, 6.19f);
        float ang = (static_cast<float>(b) / blades) * TAU + (r0 - 0.5f) * 0.45f;
        float ca = std::cos(ang), sa = std::sin(ang);
        float radialOff = (b == 0) ? 0.0f : LerpF(0.035f, 0.15f, r1);
        float ox = ca * radialOff, oz = sa * radialOff;
        float isStalk = (b == blades - 1) ? 1.0f : 0.0f;
        float hScale = isStalk ? 1.28f : LerpF(0.72f, 1.18f, r0);
        float splay=LerpF(.105f,.34f,r1);
        float twist=(Hash21CPU(b,3.8f)-.5f)*1.85f;
        float widthScale=isStalk?.40f:.64f+.37f*r0;

        uint32_t base = static_cast<uint32_t>(verts.size());
        const float yLvl[3] = { -0.03f, 0.22f * hScale, 0.48f * hScale };
        const float wLvl[3] = {  0.036f, 0.024f, 0.010f };
        const float bLvl[3] = {  0.00f, splay * 0.28f, splay * 0.72f };
        const float tLvl[3] = {  0.00f, 0.42f, 0.80f };

        for (int r = 0; r < 3; ++r)
            for (int side = -1; side <= 1; side += 2)
            {
                GrassVertex gv = {};
                float lx=side*wLvl[r]*widthScale,lz=bLvl[r];
                float angle=ang+twist*tLvl[r],sn=std::sin(angle),cs=std::cos(angle);
                gv.pos[0]=ox-lx*sn+lz*ca; gv.pos[1]=yLvl[r]; gv.pos[2]=oz+lx*cs+lz*sa;
                Vec3 ng=Normalize({cs*.60f-side*.18f*sn,.51f+tLvl[r]*.54f,sn*.60f+side*.18f*cs});
                gv.norm[0]=ng.x;gv.norm[1]=ng.y;gv.norm[2]=ng.z;
                gv.uv[0] = (side < 0) ? 0.0f : 1.0f; gv.uv[1] = tLvl[r]; gv.meta[0] = tLvl[r]; gv.meta[1] = isStalk;
                verts.push_back(gv);
            }
        GrassVertex tip = {};
        tip.pos[0] = ox + splay * 1.15f * ca; tip.pos[1] = 0.64f * hScale; tip.pos[2] = oz + splay * 1.15f * sa;
        tip.norm[0] = ca * 0.34f; tip.norm[1] = 0.93f; tip.norm[2] = sa * 0.34f;
        tip.uv[0] = 0.5f; tip.uv[1] = 1.0f; tip.meta[0] = 1.0f; tip.meta[1] = isStalk;
        verts.push_back(tip);

        indices.push_back(base + 0); indices.push_back(base + 2); indices.push_back(base + 1);
        indices.push_back(base + 1); indices.push_back(base + 2); indices.push_back(base + 3);
        indices.push_back(base + 2); indices.push_back(base + 4); indices.push_back(base + 3);
        indices.push_back(base + 3); indices.push_back(base + 4); indices.push_back(base + 5);
        indices.push_back(base + 4); indices.push_back(base + 6); indices.push_back(base + 5);
    }
}

static void BuildMidGrassCardMesh(std::vector<GrassVertex> &verts, std::vector<uint32_t> &indices)
{
    const float PI = 3.14159265f;
    for (int c = 0; c < 3; ++c)
    {
        float ang = (static_cast<float>(c) / 3.0f) * PI + 0.25f;
        float ca = std::cos(ang), sa = std::sin(ang);
        uint32_t base = static_cast<uint32_t>(verts.size());
        const float w = 0.56f, h = 0.74f;
        for (int row = 0; row < 2; ++row)
        {
            float t = static_cast<float>(row), y = (row == 0) ? -0.06f : h, arch = (row == 1) ? 0.14f : 0.0f;
            for (int side = -1; side <= 1; side += 2)
            {
                GrassVertex gv = {};
                gv.pos[0] = side * w * ca - arch * sa; gv.pos[1] = y; gv.pos[2] = side * w * sa + arch * ca;
                gv.norm[0] = -sa * 0.34f; gv.norm[1] = 0.94f; gv.norm[2] = ca * 0.34f;
                gv.uv[0] = (side < 0) ? 0.0f : 1.0f; gv.uv[1] = 1.0f - t; gv.meta[0] = t; gv.meta[1] = 0.0f;
                verts.push_back(gv);
            }
        }
        indices.push_back(base + 0); indices.push_back(base + 2); indices.push_back(base + 1);
        indices.push_back(base + 1); indices.push_back(base + 2); indices.push_back(base + 3);
    }
}

static void BuildWaterMesh(std::vector<Vec3> &verts, std::vector<uint32_t> &indices)
{
    // The surface is flat; all waves are evaluated in world space.
    // A single quad avoids thousands of unnecessary coplanar edges.
    verts={{-90.0f,0.0f,-42.0f},{90.0f,0.0f,-42.0f},
           {-90.0f,0.0f,198.0f},{90.0f,0.0f,198.0f}};
    indices={0,2,1,1,2,3};
}

// Instanced geometry: tapered stem, two folded leaves, cupped individual petals and raised pollen disk.
static void BuildWildflowerMesh(std::vector<GrassVertex> &verts,std::vector<uint32_t> &indices,int species)
{
    const float tau=6.2831853f, height=species==2?0.62f:(species==1?0.52f:0.58f);
    const int petals=species==0?10:(species==1?5:6);
    const float radius=species==0?0.12f:(species==1?0.10f:0.11f);
    auto vertex=[&](Vec3 p,Vec3 n,float u,float v,float part)->uint32_t {
        GrassVertex g={}; n=Normalize(n);
        g.pos[0]=p.x;g.pos[1]=p.y;g.pos[2]=p.z;
        g.norm[0]=n.x;g.norm[1]=n.y;g.norm[2]=n.z;
        g.uv[0]=u;g.uv[1]=v;g.meta[0]=part>0.5f?1.0f:ClampF(p.y/height,0,1);g.meta[1]=part;
        verts.push_back(g); return static_cast<uint32_t>(verts.size()-1);
    };
    auto tri=[&](uint32_t a,uint32_t b,uint32_t c){indices.push_back(a);indices.push_back(b);indices.push_back(c);};
    const Vec3 top={0.07f,height,0.025f};
    const int sides=5;
    uint32_t stem=static_cast<uint32_t>(verts.size());
    for(int r=0;r<3;++r){
        float t=r*0.5f; Vec3 center=top*t; center.y-=(1-t)*0.045f;
        for(int k=0;k<sides;++k){
            float a=k*tau/sides;Vec3 n={std::cos(a),0,std::sin(a)};
            vertex(center+n*LerpF(0.015f,0.007f,t),n,k/float(sides),t,0);
        }
    }
    for(int r=0;r<2;++r)for(int k=0;k<sides;++k){
        uint32_t a=stem+r*sides+k,b=stem+r*sides+(k+1)%sides;
        tri(a,b,a+sides);tri(b,b+sides,a+sides);
    }
    for(int l=0;l<2;++l){
        float a=l*2.6f+0.6f,t=0.25f+l*0.25f;
        Vec3 f={std::cos(a),0,std::sin(a)},side={-f.z,0,f.x};
        Vec3 root=top*t,mid=root+f*0.13f+Vec3{0,0.07f,0},tip=root+f*0.25f+Vec3{0,0.10f,0};
        uint32_t b=vertex(root,{0,1,0},0.5f,0,0);
        vertex(mid+side*0.045f,{0,1,0},0,0.5f,0);vertex(mid+Vec3{0,0.028f,0},{0,1,0},0.5f,0.5f,0);
        vertex(mid-side*0.045f,{0,1,0},1,0.5f,0);vertex(tip,{0,1,0},0.5f,1,0);
        tri(b,b+1,b+2);tri(b,b+2,b+3);tri(b+1,b+4,b+2);tri(b+2,b+4,b+3);
    }
    for(int k=0;k<petals;++k){
        float variation=Hash21CPU(k+8,species+7);
        float a=(k+.13f*(variation-.5f))*tau/petals;Vec3 f={std::cos(a),0,std::sin(a)},side={-f.z,0,f.x};
        float w=radius*(species==0?0.24f:0.43f),cup=species==1?0.065f:(species==2?0.038f:-0.012f);
        cup+=(variation-.48f)*.03f;
        float reach=radius*(.87f+.22f*variation);
        Vec3 root=top+f*(radius*.12f),mid=top+f*(reach*.58f)+Vec3{0,cup*.49f,0};
        Vec3 tip=top+f*(reach*.89f)+Vec3{0,cup,0}+side*((variation-.5f)*w*.36f);
        Vec3 n=Normalize(Vec3{0,1,0}-f*(cup/radius));
        uint32_t b=vertex(root,n,0.5f,0,1);
        vertex(mid-side*w,n-side*0.35f,0,0.55f,1);vertex(mid+Vec3{0,0.018f,0},n,0.5f,0.55f,1);
        vertex(mid+side*w,n+side*0.35f,1,0.55f,1);
        vertex(tip-side*(w*0.45f),n-side*0.20f,0.15f,1,1);vertex(tip+side*(w*0.45f),n+side*0.20f,0.85f,1,1);
        vertex(tip+f*(reach*.12f)-Vec3{0,.005f,0},n+f*.23f,.50f,1,1);
        tri(b,b+1,b+2);tri(b,b+2,b+3);tri(b+1,b+4,b+2);tri(b+2,b+4,b+5);tri(b+2,b+5,b+3);
        tri(b+4,b+6,b+5);
    }
    uint32_t center=vertex(top+Vec3{0,0.037f,0},{0,1,0},0.5f,0.5f,2);
    for(int k=0;k<10;++k){float a=k*tau/10;Vec3 f={std::cos(a),0,std::sin(a)};
        vertex(top+f*(radius*0.29f)+Vec3{0,0.014f,0},f*0.5f+Vec3{0,1,0},.5f+.5f*f.x,.5f+.5f*f.z,2);}
    for(int k=0;k<10;++k)tri(center,center+1+k,center+1+(k+1)%10);
}
struct SceneInstances
{
    std::vector<TreeInstance> broadHero, broadFar;
    std::vector<BoulderInstance> boulders;
    std::vector<GrassInstance> nearGrass, midGrass, farGrass;
    std::array<std::vector<GrassInstance>,3> flowers;
};

// Check the rendered root bed, including the displaced cliff lips. Trees
// on a small flat spot surrounded by exposed granite still lack soil.
static bool HasTreeSoil(const std::vector<TerrainVertex>& grid,
                        const std::vector<BoulderInstance>& rocks,
                        float x,float y,float z,float root)
{
    if(y<.75f || y>15.5f) return false;
    constexpr float cellsPerMetre=terrainCells/terrainSpan;
    int ix=int((x+.5f*terrainSpan)*cellsPerMetre+.5f);
    int iz=int((z-terrainMinZ)*cellsPerMetre+.5f);
    // Include vertices that carveCliff can move into the root circle.
    int reach=int(std::ceil((root+1.6f)*cellsPerMetre));
    if(ix<reach || ix+reach>terrainCells || iz<reach || iz+reach>terrainCells) return false;
    for(int j=iz-reach;j<=iz+reach;++j) for(int i=ix-reach;i<=ix+reach;++i) {
        const auto& v=grid[j*(terrainCells+1)+i];
        float dx=v.pos[0]-x,dz=v.pos[2]-z;
        if(dx*dx+dz*dz>root*root) continue;
        // Match the fully grass-covered side of PSTerrainMain's rock mask.
        float up=.83f+.18f*SmoothstepF(14,28,v.pos[1]);
        if(v.norm[1]<up || v.pos[1]>16 || v.pos[1]<.35f ||
           std::fabs(v.pos[1]-y)>.58f*root) return false;
    }
    for(const auto& rock:rocks) {
        float dx=x-rock.posScale[0],dz=z-rock.posScale[2];
        float limit=root*.72f+1.38f*rock.posScale[3];
        if(dx*dx+dz*dz<limit*limit && rock.posScale[1]+1.1f*rock.posScale[3]>y-.2f)
            return false;
    }
    return true;
}

// Use the actual mesh's horizontal crown extent, not a fixed trunk radius.
// A slightly smaller effective radius allows occasional outer leaf tips to
// meet while preventing the main crowns from merging into dense clumps.
static float TreeCrownRadius(const std::vector<TreeVertex> &vertices)
{
    float radiusSq = 0.0f;
    for (const auto &v : vertices)
        radiusSq = std::max(radiusSq, v.pos[0] * v.pos[0] + v.pos[2] * v.pos[2]);
    return 0.72f * std::sqrt(radiusSq);
}

static void EnforceTreeSpacing(std::vector<TreeInstance> &nearTrees,
                               std::vector<TreeInstance> &farTrees,
                               size_t handPlacedCount,
                               float nearRadius, float farRadius)
{
    struct Candidate { size_t index; bool isFar; float priority; };
    struct Accepted { float x, z, radius; };
    std::vector<Candidate> order;
    std::vector<Accepted> accepted;
    std::vector<uint8_t> nearKeep(nearTrees.size(), 0), farKeep(farTrees.size(), 0);
    handPlacedCount = std::min(handPlacedCount, nearTrees.size());
    for (size_t i = 0; i < handPlacedCount; ++i)
        order.push_back({i, false, -2.0f}); // prioritize authored foreground trees
    auto add = [&](const std::vector<TreeInstance> &trees, size_t start, bool isFar) {
        for (size_t i = start; i < trees.size(); ++i)
        {
            const auto &t = trees[i];
            float priority = Hash21CPU(t.posScale[0] * 1.93f + 17.1f, t.posScale[2] * 2.71f + 8.3f);
            order.push_back({i, isFar, priority});
        }
    };
    add(nearTrees, handPlacedCount, false);
    add(farTrees, 0, true);
    // Fixed seed derived from world coordinates; avoids scan-line bias and
    // applies the same spacing rule across the near/far LOD boundary.
    std::stable_sort(order.begin(), order.end(), [](const Candidate &a, const Candidate &b) {
        return a.priority < b.priority;
    });
    for (const auto &c : order)
    {
        const auto &t = c.isFar ? farTrees[c.index] : nearTrees[c.index];
        float radius = (c.isFar ? farRadius : nearRadius) * t.posScale[3];
        bool clear = true;
        for (const auto &a : accepted)
        {
            float dx = t.posScale[0] - a.x, dz = t.posScale[2] - a.z;
            float minSpacing = std::max(4.25f, radius + a.radius + 0.15f);
            if (dx * dx + dz * dz < minSpacing * minSpacing) { clear = false; break; }
        }
        if (!clear) continue;
        accepted.push_back({t.posScale[0], t.posScale[2], radius});
        (c.isFar ? farKeep : nearKeep)[c.index] = 1;
    }
    // Keep original instance ordering for deterministic rendering.
    auto compact = [](std::vector<TreeInstance> &trees, const std::vector<uint8_t> &keep) {
        size_t out = 0;
        for (size_t i = 0; i < trees.size(); ++i)
            if (keep[i]) trees[out++] = trees[i];
        trees.resize(out);
    };
    size_t before = nearTrees.size() + farTrees.size();
    compact(nearTrees, nearKeep);
    compact(farTrees, farKeep);
    std::printf("[BenchmarkHost] Tree spacing: %zu -> %zu trees (effective crown radii %.2f / %.2f m)\n",
        before, nearTrees.size() + farTrees.size(), nearRadius, farRadius);
}

static SceneInstances GenerateSceneInstances(const std::vector<TerrainVertex>& terrain,
                                             float nearCrownRadius, float farCrownRadius)
{
    SceneInstances sc;
    const float camX = -3.0f, camZ = -24.0f;

    // 1. Hand-placed Hero Foreground Broadleaf Trees (10,800 REAL 3D leaves + 307 branches each!)
    struct HeroSpec { float x, z, scale, tint; };
    // Keep the original slot as it seeds the rotation, height and sway.
    const HeroSpec rightMeadowTree = { 10.2f, -11.0f, 1.34f, 0.28f };
    const HeroSpec heroes[] = {
        { -13.0f, -12.5f, 1.28f, 0.84f },
        rightMeadowTree,
        { -16.8f,  -4.5f, 1.26f, 0.22f },
        {  14.2f,  -2.0f, 1.30f, 0.78f },
        { -19.0f,   5.5f, 1.13f, 0.42f },
        {  16.5f,   7.0f, 1.35f, 0.35f },
        { -20.5f, -19.5f, 1.18f, 0.18f },
        {  13.5f, -20.5f, 1.14f, 0.90f },
    };
    for (size_t i = 0; i < sizeof(heroes) / sizeof(heroes[0]); ++i)
    {
        float y = TerrainHeightCPU(heroes[i].x, heroes[i].z);
        if (y < 0.45f) continue;
        TreeInstance ti = {};
        ti.posScale[0] = heroes[i].x; ti.posScale[1] = y - 0.18f; ti.posScale[2] = heroes[i].z; ti.posScale[3] = heroes[i].scale;
        ti.rotTint[0]  = i * 1.17f; ti.rotTint[1] = .87f+.33f*Hash21CPU(float(i),19); ti.rotTint[2] = heroes[i].tint; ti.rotTint[3] = i * 0.93f;
        sc.broadHero.push_back(ti);
    }

    const size_t heroCount = sc.broadHero.size();

    // 2. Lush Broadleaf Forest across the valley & lower mountain slopes (leaf trees only!)
    sc.broadHero.reserve(210); sc.broadFar.reserve(1680);
    for (int gz = -18; gz <= 96; ++gz)
    {
        for (int gx = -56; gx <= 56; ++gx)
        {
            float r0 = Hash21CPU(gx * 1.13f, gz * 1.71f), r1 = Hash21CPU(gx * 2.31f + 9.0f, gz * 1.37f + 4.0f);
            float x = gx * 2.30f + (r0 - 0.5f) * 2.0f, z = gz * 2.30f + (r1 - 0.5f) * 2.0f;

            float dCam = std::sqrt((x - camX) * (x - camX) + (z - camZ) * (z - camZ));
            if (dCam < 16.5f || alpine::clearGround(x,z,4.5f)) continue;
            if (z<18 && z>-19 && std::fabs(x+3+(z+24)*.18f)<7.8f) continue;
            if (z > -22.0f && z < 8.0f && std::fabs(x + 1.5f) < 8.5f) continue;

            float y = TerrainHeightCPU(x, z);
            if (y < 0.70f || y > 19.5f) continue;
            if (TerrainNormalCPU(x, z).y < 0.68f) continue;

            float grove = FbmCPU(x * 0.052f + 7.2f, z * 0.052f + 3.1f, 3);
            float minGrove = (y > 14.0f) ? 0.50f : 0.42f;
            if (grove < minGrove || Hash21CPU(x * 0.73f, z * 0.91f) > SmoothstepF(minGrove, 0.72f, grove) * 0.85f) continue;

            float altShrink = (y > 13.5f) ? LerpF(0.92f, 0.60f, (y - 13.5f) / 6.0f) : 1.0f;
            TreeInstance inst = {};
            inst.posScale[0] = x; inst.posScale[1] = y - 0.15f; inst.posScale[2] = z;
            inst.posScale[3] = LerpF(0.76f, 1.44f, Hash21CPU(x + 19.0f, z + 3.0f)) * altShrink;
            inst.rotTint[0]  = r0 * 6.2831853f; inst.rotTint[1] = LerpF(0.88f, 1.22f, r1);
            inst.rotTint[2]  = Hash21CPU(x * 0.31f + 4.0f, z * 0.31f + 8.0f); inst.rotTint[3] = r1 * 6.2831853f;

            bool isNear = (dCam < 48.0f);
            if (isNear && sc.broadHero.size() < 200)       sc.broadHero.push_back(inst);
            else if (!isNear && sc.broadFar.size() < 1650) sc.broadFar.push_back(inst);
        }
    }

    // Halve each LOD's instance population after generation, preserving coverage
    // over the full original scan area and keeping the hand-placed hero trees.
    auto halveTrees = [](std::vector<TreeInstance> &trees, size_t keepFirst) {
        const size_t target = trees.size() / 2;
        keepFirst = std::min(keepFirst, target);
        const size_t remaining = trees.size() - keepFirst;
        const size_t wanted = target - keepFirst;
        for (size_t j = 0; j < wanted; ++j)
        {
            // Midpoint of each evenly spaced bucket (no first-half spatial bias).
            const size_t src = keepFirst + ((2 * j + 1) * remaining) / (2 * wanted);
            trees[keepFirst + j] = trees[src];
        }
        trees.resize(target);
    };
    size_t retainedHandPlaced = std::min(heroCount, sc.broadHero.size() / 2);
    halveTrees(sc.broadHero, heroCount);
    halveTrees(sc.broadFar, 0);
    const size_t beforeRemoval = sc.broadHero.size();
    // Remove the closest visible left-hand hero tree in the static view.
    // Do this after thinning so every other tree retains its original position,
    // rotation and selection. Both the main and shadow draws use this list.
    sc.broadHero.erase(std::remove_if(sc.broadHero.begin(), sc.broadHero.end(),
        [](const TreeInstance &t) {
            return t.posScale[0] == -13.0f && t.posScale[2] == -12.5f;
        }), sc.broadHero.end());
    const size_t removed = beforeRemoval - sc.broadHero.size();
    retainedHandPlaced -= std::min(retainedHandPlaced, removed);
    EnforceTreeSpacing(sc.broadHero, sc.broadFar, retainedHandPlaced, nearCrownRadius, farCrownRadius);

    // 3. 2,200 Sculpted 3D Granite Boulders, Shoreline Rocks & Distant Mountain Scree / Crag Outcrops!
    sc.boulders.reserve(2250);
    // 3a. Valley floor, meadow outcrops & lakeshore boulders (~700)
    for (int gz = -22; gz <= 75; ++gz)
    {
        for (int gx = -45; gx <= 45; ++gx)
        {
            float r0 = Hash21CPU(gx * 3.11f + 1.7f, gz * 2.19f + 4.3f);
            if (r0 < 0.85f) continue;
            float r1 = Hash21CPU(gx * 1.73f + 8.1f, gz * 4.07f + 2.9f);
            float x = gx * 2.2f + (r0 - 0.5f) * 2.0f, z = gz * 2.2f + (r1 - 0.5f) * 2.0f;
            if (std::sqrt((x - camX) * (x - camX) + (z - camZ) * (z - camZ)) < 5.5f) continue;
            float y = TerrainHeightCPU(x, z);
            if (y < -0.45f || y > 18.0f) continue;
            bool nearShore = (y > -0.45f && y < 1.6f);
            Vec3 groundN = TerrainNormalCPU(x, z);
            // Loose boulders settle on the valley floor and gentle ledges,
            // not on steep cliff faces where round rocks look glued on.
            if (groundN.y < 0.76f) continue;
            if (!nearShore && groundN.y > 0.86f && r1 < 0.65f) continue;

            float bScale = LerpF(0.45f, nearShore ? 1.85f : 2.0f, Hash21CPU(x * 0.9f, z * 1.3f));
            // Reject ledge-straddling stones; bury the lower part against the
            // lowest adjacent ground rather than suspending it on a slope.
            float support = bScale * 0.65f;
            float bed = std::min(y, std::min(std::min(TerrainHeightCPU(x-support,z),TerrainHeightCPU(x+support,z)),
                                          std::min(TerrainHeightCPU(x,z-support),TerrainHeightCPU(x,z+support))));
            if (y-bed > 0.50f*bScale) continue;
            BoulderInstance bi = {};
            bi.posScale[0] = x; bi.posScale[1] = bed - bScale * 0.24f; bi.posScale[2] = z; bi.posScale[3] = bScale;
            bi.rotTint[0]  = r0 * 6.2831853f; bi.rotTint[1] = (r1 - 0.5f) * 0.55f;
            bi.rotTint[2]  = (y > 0.35f) ? LerpF(0.35f, 0.95f, r1) : 0.08f; bi.rotTint[3] = Hash21CPU(x + 3.0f, z + 11.0f);
            sc.boulders.push_back(bi);
            if (sc.boulders.size() >= 700) break;
        }
        if (sc.boulders.size() >= 700) break;
    }
    // 3b. Sparse embedded scree on stable mountain shelves; exposed cliffs use the terrain mesh.
    for (int gz = 10; gz <= 98; ++gz)
    {
        for (int gx = -56; gx <= 56; ++gx)
        {
            float r0 = Hash21CPU(gx * 5.23f + 2.1f, gz * 3.77f + 7.9f);
            if (r0 < 0.86f) continue;
            float r1 = Hash21CPU(gx * 2.91f + 6.3f, gz * 6.13f + 1.7f);
            float x = gx * 2.35f + (r0 - 0.5f) * 2.1f, z = gz * 2.35f + (r1 - 0.5f) * 2.1f;
            float dCenter = std::sqrt((x - 4.0f) * (x - 4.0f) + (z - 22.0f) * (z - 22.0f));
            if (dCenter < 48.0f || FrontMeadowMaskCPU(x,z)>0.55f) continue;
            float y = TerrainHeightCPU(x, z);
            if (y < 9.0f || y > 56.0f) continue;
            // Keep the steep rock wall continuous: its existing eroded terrain
            // mesh and tri-planar strata supply the exposed cliff detail.
            // Discrete scree stones are confined to stable, gentler shelves.
            Vec3 groundN = TerrainNormalCPU(x, z);
            if (groundN.y < 0.88f) continue;
            float screePatch = FbmCPU(x * 0.10f + 13.2f, z * 0.10f + 7.1f, 3);
            if (screePatch < 0.46f) continue;
            float bScale = LerpF(0.42f, 1.30f, Hash21CPU(x * 1.9f, z * 0.8f));
            float support = bScale * 0.65f;
            float bed = std::min(y, std::min(std::min(TerrainHeightCPU(x-support,z),TerrainHeightCPU(x+support,z)),
                                          std::min(TerrainHeightCPU(x,z-support),TerrainHeightCPU(x,z+support))));
            if (y-bed > 0.35f*bScale) continue;
            BoulderInstance bi = {};
            bi.posScale[0] = x; bi.posScale[1] = bed - bScale * 0.32f; bi.posScale[2] = z; bi.posScale[3] = bScale;
            bi.rotTint[0]  = r0 * 6.2831853f; bi.rotTint[1] = (r1 - 0.5f) * 0.24f;
            bi.rotTint[2]  = SmoothstepF(22.0f, 11.0f, y) * 0.65f;
            bi.rotTint[3]  = Hash21CPU(x + 9.0f, z + 5.0f);
            sc.boulders.push_back(bi);
            if (sc.boulders.size() >= 2200) break;
        }
        if (sc.boulders.size() >= 2200) break;
    }

    // 4. 135,000 Foreground 9-Blade 3D Grass Clumps (cast shadows into Cascade 0!)
    // Shared moisture bands keep height and straw colour continuous across LODs.
    auto finishClump=[](GrassInstance& gi,float x,float z) {
        float moisture=SmoothstepF(.23f,.69f,FbmCPU(x*.15f+61,z*.15f+17,3));
        float verge=SmoothstepF(.43f,1.27f,alpine::pathDistance(x,z));
        gi.posScale[3]*=(.78f+.37f*moisture)*(.55f+.45f*verge);
        gi.rotTint[2]=ClampF(gi.rotTint[2]*.74f+(1-moisture)*.34f,0,1);
    };
    sc.nearGrass.reserve(140000);
    const float cellNear = 0.132f;
    for (int gz = -90; gz <= 245; ++gz)
    {
        for (int gx = -240; gx <= 240; ++gx)
        {
            float r0 = Hash21CPU(gx * 0.87f + 1.3f, gz * 1.29f + 2.7f), r1 = Hash21CPU(gx * 1.63f + 5.1f, gz * 0.93f + 7.9f);
            float x = camX + gx * cellNear + (r0 - 0.5f) * cellNear * 0.95f;
            float z = camZ + gz * cellNear + (r1 - 0.5f) * cellNear * 0.95f;
            float dx = x - camX, dz = z - camZ, d2 = dx * dx + dz * dz;
            if (d2 > 31.0f * 31.0f || dz < -6.5f) continue;
            if (Hash21CPU(x * 7.13f, z * 5.91f) > SmoothstepF(31.5f, 14.0f, std::sqrt(d2)) * 0.96f) continue;
            float y = TerrainHeightCPU(x, z);
            if (y < 0.30f || y > 11.5f || TerrainNormalCPU(x, z).y < 0.74f) continue;

            GrassInstance gi = {};
            gi.posScale[0] = x; gi.posScale[1] = y - 0.03f; gi.posScale[2] = z;
            gi.posScale[3] = LerpF(0.68f, 1.48f, Hash21CPU(x * 2.1f + 11.0f, z * 2.3f + 29.0f));
            gi.rotTint[0]  = r0 * 6.2831853f; gi.rotTint[1] = r1;
            gi.rotTint[2]  = SmoothstepF(0.32f, 0.86f, FbmCPU(x * 0.11f + 4.0f, z * 0.11f + 9.0f, 2));
            gi.rotTint[3]  = r1 * 6.2831853f;
            finishClump(gi,x,z);
            sc.nearGrass.push_back(gi);
            if (sc.nearGrass.size() >= 135000) break;
        }
        if (sc.nearGrass.size() >= 135000) break;
    }

    // 5. 165,000 Mid-Range Normal-Mapped Meadow Clumps
    sc.midGrass.reserve(170000);
    const float cellMid = 0.39f;
    for (int gz = -20; gz <= 245; ++gz)
    {
        for (int gx = -185; gx <= 185; ++gx)
        {
            float r0 = Hash21CPU(gx * 1.41f + 3.1f, gz * 0.97f + 6.3f), r1 = Hash21CPU(gx * 0.79f + 8.7f, gz * 1.53f + 1.9f);
            float x = camX + gx * cellMid + (r0 - 0.5f) * cellMid * 0.92f;
            float z = camZ + gz * cellMid + (r1 - 0.5f) * cellMid * 0.92f;
            float dist = std::sqrt((x - camX) * (x - camX) + (z - camZ) * (z - camZ));
            if (dist < 13.0f || dist > 76.0f) continue;
            float keepProb = SmoothstepF(13.0f, 21.0f, dist) * SmoothstepF(76.0f, 34.0f, dist) * 0.94f + 0.06f;
            if (Hash21CPU(x * 3.71f, z * 4.19f) > keepProb) continue;
            float y = TerrainHeightCPU(x, z);
            if (y < 0.30f || y > 13.0f || TerrainNormalCPU(x, z).y < 0.72f) continue;

            GrassInstance gi = {};
            gi.posScale[0] = x; gi.posScale[1] = y - 0.04f; gi.posScale[2] = z;
            gi.posScale[3] = LerpF(0.86f, 1.65f, Hash21CPU(x + 17.0f, z + 23.0f));
            gi.rotTint[0]  = r0 * 6.2831853f; gi.rotTint[1] = r1;
            gi.rotTint[2]  = SmoothstepF(0.32f, 0.86f, FbmCPU(x * 0.09f + 4.0f, z * 0.09f + 9.0f, 2));
            gi.rotTint[3]  = r1 * 6.2831853f;
            finishClump(gi,x,z);
            sc.midGrass.push_back(gi);
            if (sc.midGrass.size() >= 165000) break;
        }
        if (sc.midGrass.size() >= 165000) break;
    }

    // 6. 120,000 Far Hillside Normal-Mapped Meadow Clumps (up to mountain foothills y=17m)
    sc.farGrass.reserve(125000);
    const float cellFar = 0.85f;
    for (int gz = 40; gz <= 292; ++gz)
    {
        for (int gx = -145; gx <= 145; ++gx)
        {
            float r0 = Hash21CPU(gx * 2.17f + 4.3f, gz * 1.31f + 9.1f), r1 = Hash21CPU(gx * 1.07f + 6.7f, gz * 2.43f + 2.3f);
            float x = camX + gx * cellFar + (r0 - 0.5f) * cellFar * 0.90f;
            float z = camZ + gz * cellFar + (r1 - 0.5f) * cellFar * 0.90f;
            float dist = std::sqrt((x - camX) * (x - camX) + (z - camZ) * (z - camZ));
            if (dist < 60.0f || dist > 245.0f || z > 224.0f) continue;
            if (dist > 158.0f && FrontMeadowMaskCPU(x,z)<0.4f) continue;
            float y = TerrainHeightCPU(x, z);
            if (y < 0.35f || y > 17.0f || TerrainNormalCPU(x, z).y < 0.68f) continue;

            GrassInstance gi = {};
            gi.posScale[0] = x; gi.posScale[1] = y - 0.06f; gi.posScale[2] = z;
            gi.posScale[3] = LerpF(1.35f, 2.35f, Hash21CPU(x + 31.0f, z + 13.0f));
            gi.rotTint[0]  = r0 * 6.2831853f; gi.rotTint[1] = r1;
            gi.rotTint[2]  = SmoothstepF(0.32f, 0.86f, FbmCPU(x * 0.08f + 4.0f, z * 0.08f + 9.0f, 2));
            gi.rotTint[3]  = r1 * 6.2831853f;
            finishClump(gi,x,z);
            sc.farGrass.push_back(gi);
            if (sc.farGrass.size() >= 120000) break;
        }
        if (sc.farGrass.size() >= 120000) break;
    }

    // Organic colony patches: irregular local density and coherent color
    // families, with several small companion stems rather than a visible grid.
    for(int gz=0;gz<263;++gz)for(int gx=-125;gx<=110;++gx)
    {
        float r0=Hash21CPU(gx*2.71f+3.1f,gz*1.93f+8.4f),r1=Hash21CPU(gx*4.21f+9.7f,gz*3.17f+2.4f);
        float cx=gx*0.85f+(r0-0.5f)*0.84f,cz=-17.0f+gz*0.85f+(r1-0.5f)*0.84f;
        float patch=FbmCPU(cx*0.085f+7.3f,cz*0.085f+21.4f,3);
        float local=FbmCPU(cx*0.32f+17.2f,cz*0.32f+4.6f,2);
        float density=SmoothstepF(0.33f,0.63f,patch)*SmoothstepF(0.20f,0.60f,local);
        if(Hash21CPU(cx*8.3f+2,cz*6.7f)>density*0.82f)continue;
        int stems=1+(r0>0.40f?1:0)+(r1>0.65f?1:0);
        float speciesPatch=FbmCPU(cx*0.055f+19.1f,cz*0.055f+3.7f,3);
        int colonySpecies=speciesPatch<0.38f?0:(speciesPatch<0.54f?1:2);
        bool colonyVivid=Hash21CPU(std::floor(cx/3.5f)+23.1f,std::floor(cz/3.5f)+9.7f)<0.36f;
        for(int k=0;k<stems;++k)
        {
            float seed=Hash21CPU(cx*3.7f+k*13.1f,cz*4.3f+k*7.9f);
            float seed2=Hash21CPU(cx*5.3f+k*4.7f,cz*1.7f+k*17.3f);
            float angle=seed*6.2831853f, radius=k==0?0.0f:LerpF(0.14f,0.34f,seed2);
            float x=cx+radius*std::cos(angle),z=cz+radius*std::sin(angle);
            float mask=FrontMeadowMaskCPU(x,z);
            if(z>224 || x>80 || (z>40 && mask<0.22f))continue;
            float y=TerrainHeightCPU(x,z);
            if(y<0.45f||y>17.0f||TerrainNormalCPU(x,z).y<0.78f)continue;
            int species=seed2>0.93f?(colonySpecies+1)%3:colonySpecies;
            float dist=std::sqrt((x-camX)*(x-camX)+(z-camZ)*(z-camZ));
            GrassInstance g={};
            g.posScale[0]=x;g.posScale[1]=y-0.08f;g.posScale[2]=z;
            g.posScale[3]=LerpF(0.55f,0.94f,seed)*LerpF(1.0f,1.12f,SmoothstepF(20.0f,75.0f,dist));
            g.rotTint[0]=angle;g.rotTint[1]=Hash21CPU(x+31.7f,z+17.9f);
            g.rotTint[2]=static_cast<float>(species+(colonyVivid?3:0));
            // Bake the stem height once, not for every vertex in every pass.
            float mid=SmoothstepF(13.0f,34.0f,dist), distant=SmoothstepF(60.0f,100.0f,dist);
            float v=g.rotTint[1];
            g.rotTint[3]=LerpF(LerpF(LerpF(0.56f,0.90f,v),LerpF(0.68f,1.02f,v),mid),LerpF(0.78f,1.16f,v),distant);
            sc.flowers[species].push_back(g);
        }
    }
    for(auto &flowers:sc.flowers){
        std::sort(flowers.begin(),flowers.end(),[](const GrassInstance &a,const GrassInstance &b){return a.rotTint[1]<b.rotTint[1];});
        if(flowers.size()>12000)flowers.resize(12000);
    }
    // Small groups near the foreground trail give the camera a readable
    // scale reference. Keep stems out of the worn track and vary bloom time.
    for(int patch=0;patch<18;++patch) {
        float z0=-19.2f+1.53f*patch;
        float x0=alpine::pathX(z0)+(patch%2 ? -1.f : 1.f)*(1.12f+.78f*Hash21CPU(patch,19));
        for(int k=0;k<11;++k) {
            float a=2.39996f*k+patch,r=.24f*std::sqrt(float(k));
            float x=x0+r*std::cos(a),z=z0+r*std::sin(a);
            float h=TerrainHeightCPU(x,z);
            if(h<.35f || alpine::clearGround(x,z,.15f) || TerrainNormalCPU(x,z).y<.71f)continue;
            int species=(patch+(k==8?1:0))%3;
            float seed=Hash21CPU(k+9,patch+7);
            // Vivid red, orange and blue colonies frame the near approach.
            bool vivid=patch==2 || patch==3 || patch==7 || patch%5==1;
            float headHeight=.52f+.34f*Hash21CPU(patch,k+5)+(vivid?.12f:0.f);
            GrassInstance stem={{x,h-.055f,z,.47f+.29f*seed},
                 {a,seed,float(species+(vivid?3:0)),headHeight}};
            sc.flowers[species].push_back(stem);
        }
    }
    // Clear all grass LODs and flowers from the approach and foundations.
    // Thin progressively at the margin instead of ending every blade in a line.
    auto edge=[](const GrassInstance& g) {
        float x=g.posScale[0],z=g.posScale[2];
        if(z>30 || x>18 || x<-24) return false;
        return alpine::clearGround(x,z,Hash21CPU(x*7,z*11)*.51f-.19f);
    };
    for(auto grasses:{&sc.nearGrass,&sc.midGrass,&sc.farGrass,&sc.flowers[0],&sc.flowers[1],&sc.flowers[2]})
        grasses->erase(std::remove_if(grasses->begin(),grasses->end(),edge),grasses->end());
    sc.boulders.erase(std::remove_if(sc.boulders.begin(),sc.boulders.end(),[](const BoulderInstance& b){
        return alpine::clearGround(b.posScale[0],b.posScale[2],b.posScale[3]*1.18f);
    }),sc.boulders.end());
    // Filter after thinning and placement so removing an outcrop tree
    // doesn't re-seed the forest. DXR and raster share the filtered lists.
    auto onRock=[&](const TreeInstance& tree) {
        const auto& p=tree.posScale;
        // Reserve the original foreground tree on the grassy near bank.
        if(p[0]==rightMeadowTree.x && p[2]==rightMeadowTree.z) return false;
        return !HasTreeSoil(terrain,sc.boulders,p[0],TerrainHeightCPU(p[0],p[2]),p[2],
                            std::max(.82f,1.08f*p[3]));
    };
    for(auto trees:{&sc.broadHero,&sc.broadFar})
        trees->erase(std::remove_if(trees->begin(),trees->end(),onRock),trees->end());

    // Clear loose stones from its roots after filtering all other trees,
    // so the rest of the forest keeps exactly the same rock exclusions.
    auto atRoots=[&](const BoulderInstance& b) {
        float dx=b.posScale[0]-rightMeadowTree.x, dz=b.posScale[2]-rightMeadowTree.z;
        float radius=1.08f*rightMeadowTree.scale+1.38f*b.posScale[3];
        return dx*dx+dz*dz<radius*radius;
    };
    sc.boulders.erase(std::remove_if(sc.boulders.begin(),sc.boulders.end(),atRoots),sc.boulders.end());
    return sc;
}

static void AddAlpineGroves(std::vector<TerrainVertex>& terrain, std::vector<uint32_t>& indices,
                            const SceneInstances& sc,std::vector<DrawRange>& blocks)
{
    alpine::Mesh mesh{terrain,indices};
    std::vector<Vec3> planted;
    // Groups of varying height with wind gaps. Stay off the central lake
    // corridor and reject positions occupied by mature broadleaf crowns.
    for(int j=0;j<20;++j) for(int i=0;i<38;++i) {
        float x=-111+i*6+4*Hash21CPU(i,j),z=29+j*6+4*Hash21CPU(j+87,i);
        if(std::fabs(x-8)<21 || FbmCPU(x*.045f+2,z*.045f,3)<.43f)continue;
        float y=TerrainHeightCPU(x,z);
        float seed=Hash21CPU(i*3.1f,j*4.2f);
        float height=6.3f+7.6f*seed;
        if(y<4 || !HasTreeSoil(terrain,sc.boulders,x,y,z,.65f+.046f*height))continue;
        auto crowd=[&](const TreeInstance& tree) {
            float dx=x-tree.posScale[0],dz=z-tree.posScale[2];
            float r=2.1f+tree.posScale[3]*2.9f;
            return dx*dx+dz*dz<r*r;
        };
        if(std::any_of(sc.broadHero.begin(),sc.broadHero.end(),crowd) ||
           std::any_of(sc.broadFar.begin(),sc.broadFar.end(),crowd))continue;
        bool overlap=false;
        for(auto p:planted)if((x-p.x)*(x-p.x)+(z-p.z)*(z-p.z)<16)overlap=true;
        if(overlap)continue;
        Vec3 base={x,y-.24f,z};
        UINT first=UINT(indices.size());
        mesh.spruce(base,height,seed*90);
        blocks.push_back(IndexRange(terrain,indices,first,UINT(indices.size())-first));
        planted.push_back(base);
    }
}

// ============================================================================
// 7. WINDOW, CLI PARSING, DPI AWARENESS & D3D11 HELPERS
// ============================================================================

static void EnableNativeDpiAwareness()
{
    if (HMODULE hUser32 = GetModuleHandleW(L"user32.dll"))
    {
        using SetDpiCtxFn = BOOL(WINAPI *)(DPI_AWARENESS_CONTEXT);
        if (auto fn = reinterpret_cast<SetDpiCtxFn>(GetProcAddress(hUser32, "SetProcessDpiAwarenessContext")))
            if (fn(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)) return;
    }
    SetProcessDPIAware();
}

static const wchar_t *CameraLabel(int m)   { return m == 1 ? L"Static" : L"Figure-eight"; }
static const wchar_t *LightingLabel(int m) { return (m == 1) ? L"Daylight" : ((m == 2) ? L"Night" : L"Sunset"); }
static const wchar_t *RtModeLabel(int m) { return m == 2 ? L"High" : (m == 3 ? L"PT" : L"OFF"); }

static void UpdateInteractiveTitle(HWND hwnd, const WindowState &st)
{
    if (st.benchMode) return;
    if (st.referenceTest)
    {
        const wchar_t *view = !st.referenceReady ? L"Generating reference..." :
            (st.referenceView==0 ? L"SSAA" : st.referenceView==1 ? L"TAA" : L"Difference");
        wchar_t title[256];
        std::swprintf(title, 256, L"HDR Reference | %ls | J:Artifact stress %ls | R:Reference T:TAA U:Toggle D:Difference K:Capture Wheel:Zoom Drag:Pan Z:Reset Esc:Exit",
            view, st.enableArtifactStress ? L"ON" : L"OFF");
        SetWindowTextW(hwnd, title);
        return;
    }
    if(st.twilight){
        wchar_t title[320];
        std::swprintf(title,320,L"Twilight Lake | C:Camera %ls | R:Restart | %ls | B:Bloom %ls | I:Balloon %ls | A:AO %ls | Space:Pause | F11:Fullscreen | H:Stats | G:GPU",
            CameraLabel(st.cameraMode),st.dlss?L"DLSS":(st.enableTaa?L"T:TAA ON":L"T:TAA OFF"),
            st.enableBloom?L"ON":L"OFF",st.enableBalloons?L"ON":L"OFF",st.enableAo?L"ON":L"OFF");
        SetWindowTextW(hwnd,title);
        return;
    }
    if(st.streamline){
        wchar_t title[416];
        std::swprintf(title,416,L"QD-OLED HDR | %ls | R:Restart scene | C:Cam %ls | 1/2/3:Light %ls | X:RT %ls | A:AO %ls | B:Bloom %ls | I:Balloons %ls | J:Stress %ls | P:Patterns %ls | H:Stats %ls | G:GPU %ls | Space:%ls | F11:FS",
            st.dlss?L"DLSS (T locked)":(st.enableTaa?L"T:TAA ON":L"T:TAA OFF"),CameraLabel(st.cameraMode),LightingLabel(st.lightingMode),
            st.rtSupported?RtModeLabel(st.rtMode):L"N/A",
            st.enableAo?L"ON":L"OFF",st.enableBloom?L"ON":L"OFF",st.enableBalloons?L"ON":L"OFF",st.enableArtifactStress?L"ON":L"OFF",st.patterns?L"ON":L"OFF",st.hdrStats?L"ON":L"OFF",st.gpuProfile?L"ON":L"OFF",st.paused?L"Frozen":L"Live");
        SetWindowTextW(hwnd,title);return;
    }
    wchar_t buf[416];
    std::swprintf(
        buf, 416,
        L"QD-OLED HDR | R:Restart scene | C:Cam %s | 1/2/3:Light %s | T:TAA %s | X:RT %s | A:AO %s | B:Bloom %s | I:Balloons %s | J:Stress %s | P:Patterns %s | H:Stats %s | G:GPU %s | Space:%s | F11:FS",
        CameraLabel(st.cameraMode), LightingLabel(st.lightingMode),
        st.enableTaa ? L"ON" : L"OFF", st.rtSupported ? RtModeLabel(st.rtMode) : L"N/A",
        st.enableAo ? L"ON" : L"OFF", st.enableBloom ? L"ON" : L"OFF",
        st.enableBalloons ? L"ON" : L"OFF", st.enableArtifactStress ? L"ON" : L"OFF", st.patterns ? L"ON" : L"OFF",
        st.hdrStats ? L"ON" : L"OFF", st.gpuProfile ? L"ON" : L"OFF", st.paused ? L"Frozen" : L"Live");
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
            SetWindowPos(hwnd, HWND_TOP, mi.rcMonitor.left, mi.rcMonitor.top,
                         mi.rcMonitor.right - mi.rcMonitor.left, mi.rcMonitor.bottom - mi.rcMonitor.top,
                         SWP_NOOWNERZORDER | SWP_FRAMECHANGED);
            st.isFullscreen = true;
        }
    }
    else
    {
        const DWORD restored=st.streamline?(WS_OVERLAPPEDWINDOW&~(WS_THICKFRAME|WS_MAXIMIZEBOX|WS_MINIMIZEBOX)):WS_OVERLAPPEDWINDOW;
        SetWindowLongW(hwnd, GWL_STYLE, (style & ~WS_POPUP) | restored);
        SetWindowPlacement(hwnd, &st.savedPlacement);
        SetWindowPos(hwnd, nullptr, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOOWNERZORDER | SWP_FRAMECHANGED);
        st.isFullscreen = false;
    }
}

static LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam)
{
    WindowState *st = reinterpret_cast<WindowState *>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    static inspection_zoom::Mouse zoom;
    if(st && !st->benchMode && !st->bridgePhaseEpoch && zoom.handle(hwnd,msg,wParam,lParam))return 0;
    switch (msg)
    {
    // Fixed, pointer-free commands from the locally authorized benchmark bridge.
    // 0: protocol/version and state; 1: scene reset; 2..13: explicit settings.
    case WM_APP + 0x36:
        if (!st || st->referenceTest) return 0;
        if (wParam == 0)
            return 0x36000000 | (st->paused ? 1 : 0) | (st->enableTaa ? 2 : 0)
                | (st->enableAo ? 4 : 0) | (st->enableBloom ? 8 : 0)
                | (st->enableBalloons ? 16 : 0) | (st->enableArtifactStress ? 32 : 0)
                | (st->patterns ? 64 : 0) | (st->gpuProfile ? 128 : 0)
                | (st->hdrStats ? 256 : 0) | (st->isFullscreen ? 512 : 0)
                | (st->cameraMode << 10) | (st->lightingMode << 11)
                | (st->benchMode ? 8192 : 0) | (st->sceneResetPending ? 16384 : 0);
        // Optional telemetry queries (no pointers, no arbitrary data).
        // Zero dimensions until a target has been created; old hosts return 0.
        if (wParam == 14 && lParam == 0) return (st->renderWidth & 0xffffu) | (st->renderHeight << 16);
        if (wParam == 15 && lParam == 0) return (st->outputWidth & 0xffffu) | (st->outputHeight << 16);
        if (wParam == 16 && lParam == 0)
            return 0x37000000 | (st->streamline?1:0) | (st->dlss?2:0) |
                (st->fgActive?4:0) | (st->inspectionActive?8:0) | (st->renderedFrame?16:0) |
                ((st->fgMultiplier & 15u)<<8);
        if(wParam==19&&lParam==0)return 0x38000000; // phase protocol v1
        if(wParam==18&&lParam==0){
            st->bridgePhaseEpoch=0;st->bridgePhaseDeadline=0;
            SetEnvironmentVariableA("X36_BENCH_PHASE",nullptr);
            return 1;
        }
        if(wParam==17&&lParam>0&&static_cast<uint64_t>(lParam)<=0x7fffffffu){
            inspection_zoom::View view;
            if(st->benchMode||st->bridgePhaseEpoch||st->fullscreenPending||st->needsResize||
                st->gpuProfile||st->hdrStats||inspection_zoom::ReadView(view)||IsIconic(hwnd))return 0;
            st->bridgePhaseEpoch=static_cast<uint32_t>(lParam);
            st->bridgePhaseDeadline=GetTickCount64()+240000;
            st->sceneResetPending=true;
            return 1;
        }
        if(st->bridgePhaseEpoch)return 0; // no scene mutations during a window
        if (wParam == 1 && lParam == 0) { st->sceneResetPending = true; return 1; }
        // Only automated benchmarks have fixed scene settings. Streamline
        // supports live controls, except disabling DLSS's temporal path.
        if (st->benchMode) return 0;
        if (wParam == 12) {
            if (lParam < 0 || lParam > 2) return 0;
            st->lightingMode = int(lParam);
        } else {
            if (lParam != 0 && lParam != 1) return 0;
            const bool v = lParam != 0;
            switch (wParam) {
            case 2: st->paused = v; break;
            case 3: if(st->dlss&&!v)return 0; st->enableTaa = v; break;
            case 4: st->enableAo = v; break;
            case 5: st->enableBloom = v; break;
            case 6: st->enableBalloons = v; break;
            case 7: st->enableArtifactStress = v; break;
            case 8: st->patterns = v; break;
            case 9: st->gpuProfile = v; st->titleDirty = true; return 1;
            case 10: st->hdrStats = v; st->titleDirty = true; return 1;
            case 11: st->cameraMode = int(lParam); break;
            case 13:
                if(st->streamline){st->fullscreenTarget=v;st->fullscreenPending=true;}
                else if (st->isFullscreen != v) ToggleBorderlessFullscreen(hwnd, *st);
                break;
            default: return 0;
            }
        }
        st->freezeDirty = true; st->titleDirty = true;
        return 1;
    case WM_CLOSE:
        // Defer destruction until the render loop has disabled FG and
        // drained the GPU. WM_CLOSE may also arrive via the bridge.
        PostQuitMessage(0); return 0;
    case WM_DESTROY: PostQuitMessage(0); return 0;
    case WM_SIZE:
        if (st && wParam != SIZE_MINIMIZED)
        {
            UINT w = LOWORD(lParam), h = HIWORD(lParam);
            if (w >= 64 && h >= 64) { st->pendingWidth = w; st->pendingHeight = h; st->needsResize = true; }
        }
        return 0;
    case WM_KEYDOWN:
        if (st && st->referenceTest)
        {
            if (wParam==VK_ESCAPE) { PostQuitMessage(0); return 0; }
            if (wParam=='J' && !(lParam & (1L<<30)))
            {
                st->enableArtifactStress = !st->enableArtifactStress;
                // The render loop invalidates and rebuilds both reference views
                // before accepting another capture.
                return 0;
            }
            if (st->referenceReady && !(lParam & (1L<<30)))
            {
                if (wParam=='R') st->referenceView=0;
                else if (wParam=='T') st->referenceView=1;
                else if (wParam=='U') st->referenceView=st->referenceView==0 ? 1 : 0;
                else if (wParam=='D') st->referenceView=2;
                else if (wParam=='K' && st->referenceView!=2) st->referenceCaptureRequested=true;
                else break;
                UpdateInteractiveTitle(hwnd,*st); return 0;
            }
            break;
        }
        if (st && wParam == VK_ESCAPE) { PostQuitMessage(0); return 0; }
        if(st&&st->bridgePhaseEpoch)return 0; // preserve the agreed workload
        if (st && !st->benchMode)
        {
            if (wParam == VK_F11 && !(lParam & (1L<<30))) {
                if(st->streamline){st->fullscreenTarget=!st->isFullscreen;st->fullscreenPending=true;}
                else ToggleBorderlessFullscreen(hwnd, *st);
                return 0;
            }
            if (wParam == 'R' && !(lParam & (1L << 30))) {
                st->sceneResetPending = true;
                return 0;
            }
            if (wParam == VK_SPACE && !(lParam & (1L << 30))) { st->paused = !st->paused; st->freezeDirty = true; st->titleDirty = true; return 0; }
            if (wParam == 'I' && !(lParam & (1L << 30))) { st->enableBalloons = !st->enableBalloons; st->freezeDirty = true; st->titleDirty = true; return 0; }
            if (wParam == 'J' && !(lParam & (1L << 30))) { st->enableArtifactStress = !st->enableArtifactStress; st->freezeDirty = true; st->titleDirty = true; return 0; }
            if (wParam == 'P' && !(lParam & (1L << 30))) { st->patterns = !st->patterns; st->freezeDirty = true; st->titleDirty = true; return 0; }
            if (wParam == 'H' && !(lParam & (1L << 30))) { st->hdrStats = !st->hdrStats; st->titleDirty = true; return 0; }
            if (wParam == 'G' && !(lParam & (1L << 30))) { st->gpuProfile = !st->gpuProfile; st->titleDirty = true; return 0; }
            if (wParam == 'C' && !(lParam & (1L << 30)))      { st->cameraMode = 1 - st->cameraMode; st->freezeDirty = true; st->titleDirty = true; return 0; }
            if(st->twilight && (wParam=='1'||wParam=='2'||wParam=='3'||wParam=='J')) return 0;
            if (wParam == '1' && !(lParam & (1L << 30)))      { st->lightingMode = 0; st->freezeDirty = true; st->titleDirty = true; return 0; }
            if (wParam == '2' && !(lParam & (1L << 30)))      { st->lightingMode = 1; st->freezeDirty = true; st->titleDirty = true; return 0; }
            if (wParam == '3' && !(lParam & (1L << 30)))      { st->lightingMode = 2; st->freezeDirty = true; st->titleDirty = true; return 0; }
            if (wParam == 'T' && !(lParam & (1L<<30))) {
                if(st->dlss){std::printf("[BenchmarkHost] TAA is replaced by DLSS; restart with --dlss off to change AA.\n");return 0;}
                st->enableTaa = !st->enableTaa; st->freezeDirty = true; st->titleDirty = true; return 0;
            }
            if (wParam == 'A' && !(lParam & (1L << 30)))      { st->enableAo = !st->enableAo; st->freezeDirty = true; st->titleDirty = true; return 0; }
            if (wParam == 'X' && !(lParam & (1L << 30))) {
                if (st->rtSupported) { st->rtMode = st->rtMode == 0 ? 2 : (st->rtMode == 2 ? 3 : 0); st->freezeDirty = true; st->titleDirty = true; }
                else std::printf("[DXR] Hardware DXR 1.1 raytracing is unavailable on this backend/GPU.\n");
                return 0;
            }
            if (wParam == 'B' && !(lParam & (1L << 30)))      { st->enableBloom = !st->enableBloom; st->freezeDirty = true; st->titleDirty = true; return 0; }
        }
        break;
    default: break;
    }
    return DefWindowProcW(hwnd, msg, wParam, lParam);
}

// "pan", "figure-eight" and legacy "apl-sweep"/"sweep" select the same loop.
static int ParseCameraMode(const std::string &s)   { return (s == "static" || s == "still") ? 1 : 0; }
static int ParseLightingMode(const std::string &s) { return (s == "daylight" || s == "day") ? 1 : ((s == "night" || s == "dark") ? 2 : 0); }

static HostConfig ParseArgs(int argc, char **argv)
{
    HostConfig cfg;
    for (int i = 1; i < argc; ++i)
    {
        if (std::strcmp(argv[i], "--bench") == 0) cfg.benchMode = true;
        else if (std::strcmp(argv[i], "--reference-test") == 0) cfg.referenceTest = true;
        else if (std::strcmp(argv[i], "--ssaa-samples") == 0)
        {
            const char *value=(i+1<argc)?argv[++i]:"";
            if (std::strcmp(value,"16")==0) cfg.ssaaSamples=16;
            else if (std::strcmp(value,"64")==0) cfg.ssaaSamples=64;
            else if (std::strcmp(value,"256")==0) cfg.ssaaSamples=256;
            else { std::fprintf(stderr,"--ssaa-samples must be 16, 64 or 256.\n"); std::exit(EXIT_FAILURE); }
        }
        else if (std::strcmp(argv[i], "--dlss") == 0) {
            if(i+1>=argc)throw std::runtime_error("--dlss requires off/dlaa/quality/balanced/performance/ultraperformance");
            cfg.dlss=argv[++i];
            if(cfg.dlss!="off"&&cfg.dlss!="dlaa"&&cfg.dlss!="quality"&&cfg.dlss!="balanced"&&cfg.dlss!="performance"&&cfg.dlss!="ultraperformance")throw std::runtime_error("Invalid DLSS mode");
        }
        else if (std::strcmp(argv[i], "--mfg-unlocker") == 0) cfg.mfgUnlocker=true;
        else if (std::strcmp(argv[i], "--framegen") == 0) {
            if(i+1>=argc)throw std::runtime_error("--framegen requires 1 (off), 2, 3, 4, 5 or 6");
            std::string n=argv[++i];if(n.size()!=1||n[0]<'1'||n[0]>'6')throw std::runtime_error("Invalid FG multiplier");
            cfg.framegen=uint32_t(n[0]-'0');
        }
        else if (std::strcmp(argv[i], "--mode") == 0 && i + 1 < argc)     cfg.mode = argv[++i];
        else if (std::strcmp(argv[i], "--camera") == 0 && i + 1 < argc)   cfg.camera = argv[++i];
        else if (std::strcmp(argv[i], "--lighting") == 0 && i + 1 < argc) cfg.lighting = argv[++i];
        // Consume old quality arguments for script compatibility; always render high.
        else if (std::strcmp(argv[i], "--quality") == 0 && i + 1 < argc) ++i;
        else if (std::strcmp(argv[i], "--no-balloons") == 0) cfg.enableBalloons = false;
        else if (std::strcmp(argv[i], "--artifact-stress") == 0) cfg.enableArtifactStress = true;
        else if (std::strcmp(argv[i], "--no-artifact-stress") == 0) cfg.enableArtifactStress = false;
        else if (std::strcmp(argv[i], "--raw-artifact-stress") == 0) cfg.stableArtifactStress = false;
        else if (std::strcmp(argv[i], "--stable-artifact-stress") == 0) cfg.stableArtifactStress = true;
        else if (std::strcmp(argv[i], "--legacy-cloud-motion") == 0) cfg.legacyCloudMotion = true;
        // The combined sky pass is permanent. Accept old flags for compatibility.
        else if (std::strcmp(argv[i], "--legacy-sky-pass") == 0 ||
                 std::strcmp(argv[i], "--split-sky-pass") == 0) {}
        else if (std::strcmp(argv[i], "--legacy-cloud-shader") == 0) cfg.legacyCloudShader = true;
        else if (std::strcmp(argv[i], "--twilight-preview")==0) cfg.twilightPreview=true;
        else if (std::strcmp(argv[i], "--capture-native-frame") == 0) cfg.captureNativeFrame = true;
        else if (std::strcmp(argv[i], "--no-taa") == 0)                   cfg.enableTaa = false;
        else if (std::strcmp(argv[i], "--no-bloom") == 0)                 cfg.enableBloom = false;
        else if (std::strcmp(argv[i], "--no-ao") == 0)                    cfg.enableAo = false;
        else if (std::strcmp(argv[i], "--flush-l2") == 0)                 cfg.flushL2 = true;
        else if (std::strcmp(argv[i], "--rt") == 0 || std::strcmp(argv[i], "--rt-mode") == 0)
        {
            if (i + 1 < argc && argv[i + 1][0] != '-')
            {
                std::string m = argv[++i];
                if (m == "off" || m == "0") cfg.rtMode = 0;
                else if (m == "high" || m == "2") cfg.rtMode = 2;
                else if (m == "pathtraced" || m == "pt" || m == "ultra" || m == "3") cfg.rtMode = 3;
                else throw std::runtime_error("Invalid --rt mode (expected off/high/pt)");
            }
            else
            {
                cfg.rtMode = 2; // default --rt -> high
            }
        }
        else if (std::strcmp(argv[i], "--freeze-animation") == 0) cfg.freezeAnimation = true;
        else if (std::strcmp(argv[i], "--fixed-scene-step") == 0) cfg.fixedSceneStep = true;
        else if (std::strcmp(argv[i], "--reshade-native") == 0) cfg.nativeReShade = true;
        else if (std::strcmp(argv[i], "--fullscreen") == 0) cfg.fullscreen = true;
        else if (std::strcmp(argv[i], "--windowed") == 0) cfg.fullscreen = false;
        else if (std::strcmp(argv[i], "--freeze-jitter") == 0) cfg.enableTaa = false; // legacy alias
        else if (std::strcmp(argv[i], "--patterns") == 0) cfg.patterns = true;
        else if (std::strcmp(argv[i], "--hdr-stats") == 0) cfg.hdrStats = true;
        else if (std::strcmp(argv[i], "--gpu-profile") == 0) cfg.gpuProfile = true;
        else if (std::strcmp(argv[i], "--width") == 0 && i + 1 < argc)    cfg.width = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--height") == 0 && i + 1 < argc)   cfg.height = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--done-file") == 0 && i + 1 < argc) cfg.doneFile = argv[++i];
        else if (std::strcmp(argv[i], "--timeout") == 0 && i + 1 < argc)  cfg.timeoutSec = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--fps") == 0 && i + 1 < argc)      cfg.fpsLimit = std::max(0, std::atoi(argv[++i]));
        else if (std::strcmp(argv[i], "--peak-nits") == 0)
        {
            char *end = nullptr;
            const char *value = (i + 1 < argc) ? argv[++i] : "";
            float peak = std::strtof(value, &end);
            if (end == value || *end != '\0' || !std::isfinite(peak) || peak < 100.0f || peak > 10000.0f)
            {
                std::fprintf(stderr, "[BenchmarkHost] ERROR: --peak-nits requires a number from 100 to 10000.\n");
                std::exit(EXIT_FAILURE);
            }
            cfg.peakNits = peak;
        }
    }
    if(cfg.twilightPreview){
#ifdef BENCH_NATIVE_D3D12
        throw std::runtime_error("--twilight-preview uses BenchmarkHost11.exe");
#else
        if(cfg.referenceTest||cfg.benchMode||cfg.captureNativeFrame||cfg.dlss!="off"||cfg.framegen!=1||
           cfg.nativeReShade||cfg.fullscreen)
            throw std::runtime_error("Twilight preview requires standalone D3D11.");
        cfg.lighting="twilight";cfg.mode="sdr";cfg.camera="static";
        cfg.enableTaa=false;cfg.patterns=false;cfg.freezeAnimation=false;
        if(cfg.width<=0)cfg.width=1920;
        if(cfg.height<=0)cfg.height=1080;
#endif
    }
    if(cfg.captureNativeFrame){
        if(cfg.referenceTest||cfg.benchMode||cfg.dlss!="off"||cfg.framegen!=1||cfg.mode!="pq")
            throw std::runtime_error("--capture-native-frame requires ordinary PQ rendering, without DLSS/FG or reference/bench mode");
        if(cfg.width<=0)cfg.width=3440;
        if(cfg.height<=0)cfg.height=1440;
        cfg.camera="static";cfg.freezeAnimation=true;cfg.enableTaa=false;
        cfg.enableBloom=false;cfg.enableAo=false;cfg.patterns=false;cfg.flushL2=false;
    }
    if (cfg.referenceTest)
    {
        if (cfg.benchMode || (cfg.mode!="pq" && cfg.mode!="scrgb") || cfg.patterns)
        { std::fprintf(stderr,"Reference mode requires PQ or scRGB, and cannot be combined with --bench or --patterns.\n"); std::exit(EXIT_FAILURE); }
        if (cfg.width<=0) cfg.width=3440;
        if (cfg.height<=0) cfg.height=1440;
        cfg.camera="static"; cfg.freezeAnimation=true; cfg.enableTaa=false;
        cfg.enableAo=false; cfg.enableBloom=false; cfg.flushL2=false;
        cfg.hdrStats=false; cfg.gpuProfile=false;
    }
    else if (cfg.benchMode)
    {
        if (cfg.width <= 0) cfg.width = 3440;
        if (cfg.height <= 0) cfg.height = 1440;
        if (cfg.timeoutSec <= 0) cfg.timeoutSec = 300;
    }
    else
    {
        int sw = GetSystemMetrics(SM_CXSCREEN), sh = GetSystemMetrics(SM_CYSCREEN);
        if (cfg.width <= 0)  cfg.width  = std::max(1280, (sw * 92) / 100);
        if (cfg.height <= 0) cfg.height = std::max(720,  (sh * 90) / 100);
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

static bool CompileShader(const char *src, const char *name, const char *entry, const char *target, ComPtr<ID3DBlob> &outBlob, UINT flags=D3DCOMPILE_OPTIMIZATION_LEVEL3)
{
    ComPtr<ID3DBlob> errBlob;
    HRESULT hr = D3DCompile(src, std::strlen(src), name, nullptr, nullptr, entry, target, flags, 0, &outBlob, &errBlob);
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
    if(data.empty()) return {};
    D3D11_BUFFER_DESC bd = {};
    bd.ByteWidth = static_cast<UINT>(data.size() * sizeof(T));
    bd.Usage = D3D11_USAGE_IMMUTABLE; bd.BindFlags = bindFlags;
    D3D11_SUBRESOURCE_DATA sd = {}; sd.pSysMem = data.data();
    ComPtr<ID3D11Buffer> buf;
    dev->CreateBuffer(&bd, &sd, &buf);
    return buf;
}

// Conservative world-space bounds for fully animated broadleaf meshes.
// The radius covers all rotations, vertical stretch, sway and leaf flutter.
struct TreeMeshBounds { float radial, minY, maxY; };
static TreeMeshBounds MeasureTreeBounds(const std::vector<TreeVertex>& mesh)
{
    if(mesh.empty())return {};
    TreeMeshBounds b={0.0f,mesh.front().pos[1],mesh.front().pos[1]};
    for(const auto& v:mesh)
    {
        b.radial=std::max(b.radial,std::sqrt(v.pos[0]*v.pos[0]+v.pos[2]*v.pos[2]));
        b.minY=std::min(b.minY,v.pos[1]); b.maxY=std::max(b.maxY,v.pos[1]);
    }
    return b;
}
struct InstanceSphere { Vec3 center; float radius; };
static std::vector<InstanceSphere> BuildTreeSpheres(const std::vector<TreeInstance>& instances,const TreeMeshBounds& b)
{
    std::vector<InstanceSphere> result; result.reserve(instances.size());
    for(const auto& t:instances)
    {
        float s=std::fabs(t.posScale[3]), sy=t.posScale[3]*t.rotTint[1];
        float halfY=0.5f*(b.maxY-b.minY)*std::fabs(sy);
        float radial=b.radial*s;
        result.push_back({{t.posScale[0],t.posScale[1]+0.5f*(b.maxY+b.minY)*sy,t.posScale[2]},
                          std::sqrt(radial*radial+halfY*halfY)+0.50f*s+0.05f});
    }
    return result;
}
static std::vector<DrawRange> BuildVegetationTiles(std::vector<GrassInstance>& instances,float cellSize,float radiusScale,float heightScale,bool flowers=false)
{
    auto key=[&](const GrassInstance& a){
        return std::make_pair(int(std::floor(a.posScale[2]/cellSize)),int(std::floor(a.posScale[0]/cellSize)));
    };
    std::stable_sort(instances.begin(),instances.end(),[&](const GrassInstance& a,const GrassInstance& b){return key(a)<key(b);});
    std::vector<DrawRange> tiles;
    for(size_t first=0;first<instances.size();)
    {
        size_t last=first;
        auto cell=key(instances[first]);
        Vec3 mn={1e9f,1e9f,1e9f},mx={-1e9f,-1e9f,-1e9f};
        while(last<instances.size() && key(instances[last])==cell)
        {
            const auto& a=instances[last++];
            float s=std::fabs(a.posScale[3]);
            // Grass card width plus maximum wind displacement; flowers
            // include stem lean, leaves, bloom and animation at full height.
            float radius=radiusScale*s+(flowers?0.70f:0.05f);
            float h=flowers?std::max(a.rotTint[3],0.62f*s)+0.30f:heightScale*s+0.05f;
            mn.x=std::min(mn.x,a.posScale[0]-radius);mx.x=std::max(mx.x,a.posScale[0]+radius);
            mn.z=std::min(mn.z,a.posScale[2]-radius);mx.z=std::max(mx.z,a.posScale[2]+radius);
            mn.y=std::min(mn.y,a.posScale[1]-0.30f*s-0.10f);mx.y=std::max(mx.y,a.posScale[1]+h);
        }
        tiles.push_back({static_cast<UINT>(first),static_cast<UINT>(last-first),
                         (mn+mx)*0.5f,(mx-mn)*0.5f});
        first=last;
    }
    return tiles;
}
static void ComputeCamera(int cameraMode, float timeSec, Vec3 &eye, Vec3 &lookAt)
{
    const float baseX = -3.0f, baseZ = -24.0f;
    const float eyeY = std::max(TerrainHeightCPU(baseX, baseZ) + 2.35f, 4.6f);
    eye = { baseX, eyeY, baseZ };

    if (cameraMode == 1)
    {
        lookAt = { 2.5f, eyeY - 0.5f, 20.0f };
        return;
    }

    // A horizontal figure eight in angular space (Gerono lemniscate).
    // Reparameterize by spherical arc length so that the camera does not
    // slow down at the outer turns, where yaw velocity approaches zero.
    // The table is constructed once; each frame needs only a binary search.
    static constexpr int segments = 2048;
    static constexpr double tau = 6.28318530717958647692;
    static constexpr double yawAmplitude = 0.68, pitchAmplitude = 0.16;
    const double centerPitch = std::atan2(-0.5,std::sqrt(5.5*5.5+44.0*44.0));
    static const auto arc = [centerPitch]() {
        std::array<double,segments+1> distances{};
        // Spherical angular speed: sqrt((cos(pitch)*dyaw)^2 + dpitch^2).
        // Midpoint quadrature preserves a smooth periodic timing map.
        for (int k=1; k<=segments; ++k)
        {
            double p = (k-0.5)*tau/segments;
            double pitch = centerPitch+pitchAmplitude*std::sin(2.0*p);
            double dyaw = yawAmplitude*std::cos(p)*std::cos(pitch);
            double dpitch = 2.0*pitchAmplitude*std::cos(2.0*p);
            distances[k] = distances[k-1]+std::sqrt(dyaw*dyaw+dpitch*dpitch)*tau/segments;
        }
        return distances;
    }();
    const double distance = double(Fract(timeSec/12.0f))*arc.back();
    const auto it = std::upper_bound(arc.begin(),arc.end(),distance);
    const size_t hi = std::min(static_cast<size_t>(it-arc.begin()),arc.size()-1);
    const size_t lo = hi-1;
    const double fraction = (distance-arc[lo])/(arc[hi]-arc[lo]);
    const double ph = (double(lo)+fraction)*tau/segments;
    const float centerYaw = std::atan2(2.5f-baseX,20.0f-baseZ);
    const float yaw = centerYaw + static_cast<float>(yawAmplitude*std::sin(ph));
    const float pitch = static_cast<float>(centerPitch+pitchAmplitude*std::sin(2.0*ph));
    Vec3 dir = { std::sin(yaw)*std::cos(pitch), std::sin(pitch), std::cos(yaw)*std::cos(pitch) };
    lookAt = eye + dir*32.0f;
}

// ============================================================================
// 8. MAIN ENTRY POINT
// ============================================================================

static float DecodePQ10(unsigned int code)
{
    double p=std::pow(code/1023.0,1.0/78.84375);
    return static_cast<float>(10000.0*std::pow(std::max(p-0.8359375,0.0)/std::max(18.8515625-18.6875*p,1e-10),1.0/0.1593017578125));
}

static float DecodeHalf(uint16_t v)
{
    int exp=(v>>10)&31, mant=v&1023;
    if(exp==31) return 0.0f;
    float value=exp==0?std::ldexp(float(mant),-24):std::ldexp(float(1024+mant),exp-25);
    return (v&0x8000)?-value:value;
}

static void FormatHDRStats(const D3D11_MAPPED_SUBRESOURCE &map,UINT width,UINT height,int mode,float peak,wchar_t *out,size_t outCount)
{
    static const auto pq=[](){std::array<float,1024> t={};for(unsigned i=0;i<t.size();++i)t[i]=DecodePQ10(i);return t;}();
    static const auto half=[](){std::array<float,65536> t={};for(unsigned i=0;i<t.size();++i)t[i]=80.0f*DecodeHalf(static_cast<uint16_t>(i));return t;}();
    std::array<uint64_t,10001> hist={};
    uint64_t thresholds[4]={}, nearPeak=0, rgbPeak=0;
    double sum=0.0; float maxY=0.0f;
    const uint64_t count=uint64_t(width)*height;
    for(UINT y=0;y<height;++y)
    {
        const auto *row=static_cast<const uint8_t*>(map.pData)+size_t(y)*map.RowPitch;
        for(UINT x=0;x<width;++x)
        {
            float r,g,b,Y,maxRGB;
            if(mode==2)
            {
                uint32_t v=reinterpret_cast<const uint32_t*>(row)[x];
                r=pq[v&1023];g=pq[(v>>10)&1023];b=pq[(v>>20)&1023];
                Y=0.2627f*r+0.6780f*g+0.0593f*b;
                maxRGB=std::max(r,std::max(g,b));
            }
            else
            {
                const uint16_t *v=reinterpret_cast<const uint16_t*>(row)+size_t(x)*4;
                r=half[v[0]];g=half[v[1]];b=half[v[2]];
                Y=0.2126f*r+0.7152f*g+0.0722f*b;
                // Return to BT.2020 for a comparable channel-peak statistic.
                float rr=0.627404f*r+0.329283f*g+0.043313f*b;
                float gg=0.069097f*r+0.919540f*g+0.011362f*b;
                float bb=0.016391f*r+0.088013f*g+0.895595f*b;
                maxRGB=std::max(rr,std::max(gg,bb));
            }
            Y=std::max(Y,0.0f);sum+=Y;maxY=std::max(maxY,Y);
            ++hist[static_cast<size_t>(std::min(10000.0f,Y))];
            thresholds[0]+=Y>=400.0f; thresholds[1]+=Y>=800.0f;
            thresholds[2]+=Y>=1000.0f; thresholds[3]+=Y>=1200.0f;
            nearPeak+=Y>=0.98f*peak; rgbPeak+=maxRGB>=0.98f*peak;
        }
    }
    auto percentile=[&](double p){uint64_t total=0,target=static_cast<uint64_t>(std::ceil(p*count));
        for(size_t i=0;i<hist.size();++i){total+=hist[i];if(total>=target)return double(i);}return 10000.0;};
    const double factor=100.0/std::max<uint64_t>(1,count),avg=sum/std::max<uint64_t>(1,count);
    std::swprintf(out,outCount,L"HOST HDR (pre-ReShade) | Peak %.0f nits\nAPL %.2f%% (mean / peak) | Mean %.1f | Max Y %.1f nits\nP95 %.0f | P99 %.0f nits (1-nit bins)\n>=400: %.2f%% | >=800: %.2f%% | >=1000: %.2f%% | >=1200: %.2f%%\nNear peak (98%%): Y %.2f%% | max RGB %.2f%%",
        peak,avg*100.0/peak,avg,double(maxY),percentile(0.95),percentile(0.99),
        thresholds[0]*factor,thresholds[1]*factor,thresholds[2]*factor,thresholds[3]*factor,nearPeak*factor,rgbPeak*factor);
}

static int RunBenchmark(int argc, char **argv)
{
    EnableNativeDpiAwareness();
    for(int i=1;i<argc;++i)if(std::strcmp(argv[i],"--check-zoom")==0)return inspection_zoom::SelfTest();
    // Image replay bypasses the entire scene renderer and its post-processing.
    int replayResult=0;
#ifndef BENCH_NATIVE_D3D12
    if (TryRunHdrReplay(replayResult)) return replayResult;
#else
    for(int i=1;i<argc;++i) {
#ifdef BENCH_DXR
        if(std::strcmp(argv[i],"--check-rt-filter")==0)return bench12::TestRtFilter();
#endif
        if(std::strcmp(argv[i],"--check-native12")==0)return bench12::SelfTest();
        if(std::strcmp(argv[i],"--image")==0||std::strcmp(argv[i],"--image-folder")==0||std::strcmp(argv[i],"--check-replay")==0){
            std::fprintf(stderr,"Native D3D12 scene preview: image replay remains available in BenchmarkHost11.exe.\n");return 70;
        }
    }
    SetEnvironmentVariableW(L"X36_NSIGHT_MARKERS",L"1");
#endif

    std::string sceneHLSL = std::string(g_SceneHLSL_Part1) + g_CloudParamsHLSL + g_CloudHLSL + kLakeHlsl + kAlpineLighting + g_AlpineMaterials + g_SceneHLSL_Part2 + g_TerrainHLSL + g_SceneHLSL_Part2b + g_SceneHLSL_Part3 + g_BalloonHLSL + g_LakeSunHLSL + g_SkyWaterHLSL + g_SceneHLSL_Flowers;
    std::string postHLSL  = std::string(g_CloudParamsHLSL) + g_PostHLSL_Part1 + g_PostHLSL_Part2;
    for(int i=1;i<argc;++i)if(std::strcmp(argv[i],"--check-motion-shaders")==0)sceneHLSL="#define BENCH_MOTION 1\n"+sceneHLSL;
    const std::string referenceHLSL = postHLSL + g_ReferenceHLSL;
#ifdef BENCH_NATIVE_D3D12
    for(int i=1;i<argc;++i)if(std::strcmp(argv[i],"--check-firefly-pipeline")==0){
        ComPtr<ID3DBlob> vb,pb;
        if(!CompileShader(sceneHLSL.c_str(),"Scene.hlsl","VSFireflyPresent","vs_5_0",vb) ||
           !CompileShader(postHLSL.c_str(),"Post.hlsl","PSFireflyPresent","ps_5_0",pb))return 99;
        ComPtr<ID3D11Device> dev;
        ComPtr<ID3D11DeviceContext> ctx;
        if(FAILED(bench12::Create(true,&dev,&ctx)))return 99;
        ComPtr<ID3D11VertexShader> vs;
        ComPtr<ID3D11PixelShader> ps;
        ComPtr<ID3D11InputLayout> il;
        D3D11_INPUT_ELEMENT_DESC desc[]={
            {"POSITION",0,DXGI_FORMAT_R32G32B32_FLOAT,0,0,D3D11_INPUT_PER_VERTEX_DATA,0},
            {"NORMAL",0,DXGI_FORMAT_R32G32B32_FLOAT,0,12,D3D11_INPUT_PER_VERTEX_DATA,0},
            {"TEXCOORD",0,DXGI_FORMAT_R32G32_FLOAT,0,24,D3D11_INPUT_PER_VERTEX_DATA,0},
            {"TEXCOORD",1,DXGI_FORMAT_R32G32_FLOAT,0,32,D3D11_INPUT_PER_VERTEX_DATA,0}};
        if(FAILED(dev->CreateVertexShader(vb->GetBufferPointer(),vb->GetBufferSize(),nullptr,&vs)) ||
           FAILED(dev->CreatePixelShader(pb->GetBufferPointer(),pb->GetBufferSize(),nullptr,&ps)) ||
           FAILED(dev->CreateInputLayout(desc,4,vb->GetBufferPointer(),vb->GetBufferSize(),&il)))return 99;
        vs->name="vsFireflyPresent";ps->name="psFireflyPresent";
        ctx->VSSetShader(vs.Get(),nullptr,0);ctx->PSSetShader(ps.Get(),nullptr,0);
        ctx->IASetInputLayout(il.Get());
        ctx->OMSetDepthStencilState(nullptr,0);ctx->OMSetBlendState(nullptr,nullptr,~0u);
        for(auto format:{DXGI_FORMAT_R10G10B10A2_UNORM,DXGI_FORMAT_R16G16B16A16_FLOAT,DXGI_FORMAT_R8G8B8A8_UNORM}){
            auto view=bench12::adopt(new bench12::View);view->format=format;
            bench12::View* targets[]={view.Get()};
            ctx->OMSetRenderTargets(1,targets,nullptr);
            ctx->pipeline();
        }
        ctx->clearBindings();ctx->graphics.clear();
        std::printf("[BenchmarkHost] Firefly PSO check passed (PQ, scRGB, SDR).\n");
        return 0;
    }
#endif

    for (int i = 1; i < argc; ++i)
    {
        if (std::strcmp(argv[i], "--check-shaders") == 0 || std::strcmp(argv[i],"--check-motion-shaders")==0)
        {
            struct Entry { const char *src; const char *name; const char *fn; const char *prof; };
            const Entry entries[] = {
                { sceneHLSL.c_str(),   "Scene.hlsl",   "VSTerrainShadow",      "vs_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "VSTerrainMain",        "vs_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "VSWindowMain",           "vs_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "VSFireflyPresent",       "vs_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "PSWindowMain",         "ps_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "PSTerrainMain",        "ps_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "VSBoulderShadow",      "vs_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "VSBoulderMain",        "vs_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "PSBoulderMain",        "ps_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "VSTreeShadow",         "vs_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "PSTreeShadow",         "ps_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "VSTreeMain",           "vs_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "PSTreeMain",           "ps_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "VSFlowerShadow",       "vs_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "VSFlowerMain",         "vs_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "PSFlowerMain",         "ps_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "VSGrassShadow",        "vs_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "PSGrassShadow",       "ps_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "VSGrassShared",        "vs_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "PSNearGrassMain",      "ps_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "PSMidGrassMain",       "ps_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "VSBalloon",            "vs_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "PSBalloon",            "ps_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "VSSky",                "vs_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "PSSky",                "ps_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "VSWaterMain",          "vs_5_0" },
                { sceneHLSL.c_str(),   "Scene.hlsl",   "PSWaterMain",          "ps_5_0" },
                { postHLSL.c_str(),    "Post.hlsl",    "VSFullscreen",         "vs_5_0" },
                { postHLSL.c_str(),    "Post.hlsl",    "PSAoAndContactShadow", "ps_5_0" },
                { postHLSL.c_str(),    "Post.hlsl",    "PSAoBlur",             "ps_5_0" },
                { postHLSL.c_str(),    "Post.hlsl",    "PSComposite",          "ps_5_0" },
                { postHLSL.c_str(),    "Post.hlsl",    "PSTaaResolve",         "ps_5_0" },
                { postHLSL.c_str(),    "Post.hlsl",    "PSBloomExtract",       "ps_5_0" },
                { postHLSL.c_str(),    "Post.hlsl",    "PSBloomBlur",          "ps_5_0" },
                { postHLSL.c_str(),    "Post.hlsl",    "PSPresent",            "ps_5_0" },
                { postHLSL.c_str(),    "Post.hlsl",    "PSFireflyPresent",     "ps_5_0" },
                { referenceHLSL.c_str(), "Reference.hlsl", "PSReferenceSum", "ps_5_0" },
                { referenceHLSL.c_str(), "Reference.hlsl", "PSReferenceOutput", "ps_5_0" },
                { referenceHLSL.c_str(), "Reference.hlsl", "PSReferenceDifference", "ps_5_0" },
                { g_FlushL2ShaderHLSL, "FlushL2.hlsl", "CSFlushL2",            "cs_5_0" },
            };
            for (const auto &e : entries)
            {
                ComPtr<ID3DBlob> blob;
                if (!CompileShader(e.src, e.name, e.fn, e.prof, blob)) return 99;
            }
            const std::string safeSky="#define BENCH_SAFE_CLOUDS 1\n"+sceneHLSL;
            ComPtr<ID3DBlob> safeSkyBlob;
            if(!CompileShader(safeSky.c_str(),"SafeSky.hlsl","PSSky","ps_5_0",safeSkyBlob,
                D3DCOMPILE_OPTIMIZATION_LEVEL1|D3DCOMPILE_IEEE_STRICTNESS))return 99;
            std::printf("[BenchmarkHost] --check-shaders OK: all %zu SM5.0 HLSL shaders compiled cleanly!\n",
                        sizeof(entries) / sizeof(entries[0]));
            return 0;
        }
    }

    bool checkMotionPipelines=false, debugD3D12=false;
#ifdef BENCH_NATIVE_D3D12
    for(int i=1;i<argc;++i){
        if(std::strcmp(argv[i],"--check-motion-pipelines")==0)checkMotionPipelines=true;
        if(std::strcmp(argv[i],"--debug-d3d12")==0)debugD3D12=true;
    }
    if(checkMotionPipelines)sceneHLSL="#define BENCH_MOTION 1\n"+sceneHLSL;
    if(checkMotionPipelines||debugD3D12){
        ComPtr<ID3D12Debug> debug;
        if(SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug)))){debug->EnableDebugLayer();std::fprintf(stderr,"[D3D12] Debug layer enabled.\n");}
        else std::fprintf(stderr,"[D3D12] Debug layer unavailable (Windows Graphics Tools optional feature).\n");
    }
#endif
    HostConfig cfg = ParseArgs(argc, argv);
    cfg.twilight=cfg.lighting=="twilight";
    if(cfg.twilight){
        if(cfg.rtMode) std::printf("[Twilight] Using the dusk raster renderer with planar reflections.\n");
        cfg.rtMode=0;
        sceneHLSL+=kTwilightAirHlsl;
        sceneHLSL+=kTwilightHlsl;
        sceneHLSL+=kTwilightWaterHlsl;
    }
    if(cfg.nativeReShade){
#ifdef BENCH_NATIVE_D3D12
        if(cfg.benchMode||cfg.referenceTest||cfg.captureNativeFrame||checkMotionPipelines)
            throw std::runtime_error("--reshade-native is for interactive D3D12 landscape profiling");
        bench12::NativeReShade::prepare();
        if(cfg.framegen>1)
            std::fprintf(stderr,"[Native ReShade] Experimental with FG: effects run once before each host Present, not independently on generated frames.\n");
#else
        throw std::runtime_error("--reshade-native requires BenchmarkHost12.exe");
#endif
    }
    const int windowedWidth=cfg.width,windowedHeight=cfg.height;
    MONITORINFO startupMonitor={sizeof(MONITORINFO)};
    if(cfg.fullscreen){
        if(cfg.benchMode||cfg.referenceTest||cfg.captureNativeFrame||checkMotionPipelines)
            throw std::runtime_error("--fullscreen is for the interactive landscape host");
        // Resolve native output dimensions before Streamline initialization,
        // render-target allocation or any swapchain creation.
        const POINT primaryPoint={0,0};
        if(!GetMonitorInfoW(MonitorFromPoint(primaryPoint,MONITOR_DEFAULTTOPRIMARY),&startupMonitor))
            throw std::runtime_error("Cannot determine fullscreen monitor bounds");
        cfg.width=startupMonitor.rcMonitor.right-startupMonitor.rcMonitor.left;
        cfg.height=startupMonitor.rcMonitor.bottom-startupMonitor.rcMonitor.top;
    }
#ifdef BENCH_NATIVE_D3D12
    // Keep the hardware-validated sky variant as the D3D12 default.
    const bool safeClouds=!cfg.legacyCloudShader;
#else
    const bool safeClouds=false;
#endif
    const bool useSR=cfg.dlss!="off",useFG=cfg.framegen>1,useSL=useSR||useFG;
    if(cfg.mfgUnlocker&&cfg.framegen<3)throw std::runtime_error("--mfg-unlocker requires --framegen 3 or higher");
    std::printf("[BenchmarkHost] Output size: %dx%d (camera: %s).\n",cfg.width,cfg.height,cfg.camera.c_str());
#ifndef BENCH_STREAMLINE
    if(useSL)throw std::runtime_error("DLSS/FG require BenchmarkHost12.exe built with Streamline");
#else
    bench12::Streamline streamline;
    struct SLGuard { ~SLGuard(){bench12::activeStreamline=nullptr;} } slGuard;
    if(useSL){
        if(cfg.referenceTest||cfg.benchMode)
            throw std::runtime_error("DLSS/FG preview is interactive, not reference or automated sweep mode");
        if(cfg.mode!="pq"&&cfg.mode!="scrgb")throw std::runtime_error("DLSS preview requires HDR");
        if(useFG&&cfg.mode!="pq")throw std::runtime_error("DLSS-G requires PQ HDR10 (scRGB unsupported)");
        streamline.start(cfg.dlss,cfg.framegen,cfg.width,cfg.height,cfg.mfgUnlocker);
        bench12::activeStreamline=&streamline;
        sceneHLSL="#define BENCH_MOTION 1\n"+sceneHLSL;
        if(useSR)cfg.enableTaa=true;
    }
#endif
    if (cfg.mode != "sdr") std::printf("[BenchmarkHost] HDR peak: %.1f nits\n", cfg.peakNits);
    BenchSceneSync sceneSync;
    LONG sceneEpoch=0;
    if (cfg.benchMode)
    {
        SetEnvironmentVariableA("SHADER_BENCH_AUTO", "1");
        DeleteFileA(cfg.doneFile.c_str());
        if(!sceneSync.Open(true))
        {
            std::fprintf(stderr,"[BenchmarkHost] Failed to initialize deterministic scene synchronization.\n");
            return 50;
        }
        SetEnvironmentVariableA("SHADER_BENCH_SCENE_SYNC","1");
    }
    else               { SetEnvironmentVariableA("SHADER_BENCH_AUTO", nullptr); }
    SetEnvironmentVariableA("SHADER_BENCH_REFERENCE", cfg.referenceTest ? "1" : nullptr);
    SetEnvironmentVariableA("SHADER_BENCH_REFERENCE_MODE", cfg.referenceTest ? cfg.mode.c_str() : nullptr);
    SetEnvironmentVariableA("SHADER_BENCH_REFERENCE_CAPTURE", nullptr);
    inspection_zoom::Start(!cfg.benchMode && !cfg.twilightPreview);
    SetEnvironmentVariableA("X36_BENCH_PHASE",nullptr);

    HINSTANCE hInst = GetModuleHandleW(nullptr);
    WNDCLASSEXW wc = {};
    wc.cbSize = sizeof(wc); wc.style = CS_OWNDC; wc.lpfnWndProc = WndProc;
    wc.hInstance = hInst; wc.hCursor = LoadCursorA(nullptr, IDC_ARROW);
    wc.lpszClassName = L"QDOLEDShaderBenchHost";
    RegisterClassExW(&wc);

    // Streamline windows support F11 and explicit native-size transitions.
    // Avoid interactive drag-resizing while FG owns presentation.
    const DWORD windowedStyle=useSL?(WS_OVERLAPPEDWINDOW&~(WS_THICKFRAME|WS_MAXIMIZEBOX|WS_MINIMIZEBOX)):WS_OVERLAPPEDWINDOW;
    DWORD winStyle = (cfg.benchMode || cfg.referenceTest || cfg.fullscreen) ? (WS_POPUP | WS_VISIBLE) :
        (windowedStyle | WS_VISIBLE);
    RECT rect = { 0, 0, cfg.width, cfg.height };
    AdjustWindowRect(&rect, winStyle, FALSE);
    int winW = rect.right - rect.left, winH = rect.bottom - rect.top;
    int posX = cfg.benchMode ? 0 : std::max(0, (GetSystemMetrics(SM_CXSCREEN) - winW) / 2);
    int posY = cfg.benchMode ? 0 : std::max(0, (GetSystemMetrics(SM_CYSCREEN) - winH) / 2);
    if(cfg.fullscreen){
        posX=startupMonitor.rcMonitor.left;posY=startupMonitor.rcMonitor.top;
        winW=cfg.width;winH=cfg.height;
    }

    HWND hwnd = (checkMotionPipelines||cfg.twilightPreview)?nullptr:CreateWindowExW(
        0, wc.lpszClassName,
        cfg.benchMode ? L"QD-OLED 3D HDR Landscape Benchmark [Running - ESC to abort]" : L"QD-OLED 3D HDR Landscape Host",
        winStyle, posX, posY, winW, winH, nullptr, nullptr, hInst, nullptr);
    if (!hwnd && !checkMotionPipelines && !cfg.twilightPreview) return 1;

    WindowState winState;
    winState.twilight     = cfg.twilight;
    winState.benchMode    = cfg.benchMode;
    winState.streamline  = useSL;
    winState.dlss        = useSR;
    winState.fgMultiplier=cfg.framegen;
    winState.referenceTest = cfg.referenceTest;
    winState.isFullscreen=cfg.fullscreen;
    winState.fullscreenTarget=cfg.fullscreen;
    if(cfg.fullscreen){
        // F11 can return directly to a sensible normal window even though
        // no windowed swapchain or window placement existed at startup.
        RECT normal={0,0,windowedWidth,windowedHeight};
        AdjustWindowRect(&normal,windowedStyle,FALSE);
        const LONG workW=startupMonitor.rcWork.right-startupMonitor.rcWork.left;
        const LONG workH=startupMonitor.rcWork.bottom-startupMonitor.rcWork.top;
        const LONG w=std::min(workW,normal.right-normal.left);
        const LONG h=std::min(workH,normal.bottom-normal.top);
        const LONG x=(workW-w)/2,y=(workH-h)/2;
        winState.savedPlacement.showCmd=SW_SHOWNORMAL;
        winState.savedPlacement.rcNormalPosition={x,y,x+w,y+h};
    }
    winState.cameraMode   = ParseCameraMode(cfg.camera);
    winState.lightingMode = cfg.twilight ? 2 : ParseLightingMode(cfg.lighting);
    winState.enableTaa    = cfg.enableTaa;
    winState.enableBloom  = cfg.enableBloom;
    winState.enableAo     = cfg.enableAo;
    winState.rtMode       = cfg.rtMode;
    winState.enableBalloons = cfg.enableBalloons;
    winState.enableArtifactStress = cfg.enableArtifactStress;
    winState.paused = cfg.freezeAnimation;
    winState.patterns = cfg.patterns;
    winState.hdrStats = cfg.hdrStats && !cfg.benchMode && cfg.mode != "sdr";
    winState.gpuProfile = cfg.gpuProfile && !cfg.benchMode;
    if(hwnd){
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(&winState));
        UpdateInteractiveTitle(hwnd, winState);
        ShowWindow(hwnd, SW_SHOW);
        SetForegroundWindow(hwnd);
        SetFocus(hwnd);
    }

    ComPtr<IDXGIFactory2> factory2;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory2)))) return 3;

    D3D_FEATURE_LEVEL fl = D3D_FEATURE_LEVEL_11_0;
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
#ifdef BENCH_NATIVE_D3D12
    if(FAILED(bench12::Create(checkMotionPipelines,&device,&context)))return 2;
    std::printf("[BenchmarkHost] Native D3D12 landscape backend.\n");
#else
    if (FAILED(D3D11CreateDevice(nullptr, cfg.twilightPreview?D3D_DRIVER_TYPE_WARP:D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, &fl, 1, D3D11_SDK_VERSION, &device, nullptr, &context)))
        return 2;
#endif

    BOOL allowTearing = FALSE;
    ComPtr<IDXGIFactory5> factory5;
    if (SUCCEEDED(factory2.As(&factory5)))
        factory5->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &allowTearing, sizeof(allowTearing));

    DXGI_FORMAT bbFormat = DXGI_FORMAT_R10G10B10A2_UNORM;
    DXGI_COLOR_SPACE_TYPE colorSpace = DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
    int modeId = 2;
    if (cfg.mode == "scrgb")    { bbFormat = DXGI_FORMAT_R16G16B16A16_FLOAT; colorSpace = DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709; modeId = 1; }
    else if (cfg.mode == "sdr") { bbFormat = DXGI_FORMAT_R8G8B8A8_UNORM;     colorSpace = DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709; modeId = 0; }

    UINT scFlags = ((cfg.benchMode || useSL) && allowTearing) ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0;
    DXGI_SWAP_CHAIN_DESC1 scDesc = {};
    scDesc.Width = static_cast<UINT>(cfg.width); scDesc.Height = static_cast<UINT>(cfg.height);
    scDesc.Format = bbFormat; scDesc.SampleDesc.Count = 1;
    scDesc.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT; scDesc.BufferCount = 2;
    scDesc.Scaling = DXGI_SCALING_STRETCH; scDesc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    scDesc.AlphaMode = DXGI_ALPHA_MODE_IGNORE; scDesc.Flags = scFlags;

#ifdef BENCH_NATIVE_D3D12
    auto swapChain1=bench12::adopt(new bench12::Swapchain);
    if(!checkMotionPipelines&&FAILED(swapChain1->init(factory2.Get(),context.Get(),hwnd,scDesc)))return 4;
#else
    ComPtr<IDXGISwapChain1> swapChain1;
    ComPtr<ID3D11Texture2D> previewTarget;
    if(cfg.twilightPreview){
        D3D11_TEXTURE2D_DESC desc={};
        desc.Width=cfg.width;desc.Height=cfg.height;desc.MipLevels=desc.ArraySize=1;
        desc.Format=bbFormat;desc.SampleDesc.Count=1;
        desc.BindFlags=D3D11_BIND_RENDER_TARGET;
        if(FAILED(device->CreateTexture2D(&desc,nullptr,&previewTarget)))return 4;
    }else if (FAILED(factory2->CreateSwapChainForHwnd(device.Get(), hwnd, &scDesc, nullptr, nullptr, &swapChain1))) return 4;
#endif
    std::fprintf(stderr,"[BenchmarkHost] Swapchain ready. Configuring HDR output.\n");
    if(hwnd)factory2->MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);

    ComPtr<IDXGISwapChain3> swapChain3;
#ifdef BENCH_NATIVE_D3D12
    swapChain3=swapChain1->native;
    if(swapChain3)
#else
    if (swapChain1 && SUCCEEDED(swapChain1.As(&swapChain3)))
#endif
    {
        HRESULT hr=swapChain3->SetColorSpace1(colorSpace);
        if ((cfg.referenceTest||useSL||cfg.nativeReShade) && FAILED(hr)) { std::fprintf(stderr,"Reference mode: HDR color space rejected.\n"); return 60; }
    }
    else if (cfg.referenceTest||cfg.nativeReShade) return 60;
#ifdef BENCH_NATIVE_D3D12
    if(cfg.nativeReShade)
        swapChain1->nativeReShade.initialize(context->core->queue.Get(),swapChain3.Get(),colorSpace);
#endif

    std::fprintf(stderr,"[BenchmarkHost] Compiling landscape graphics shaders.\n");
    // --- Compile graphics shaders ---
    ComPtr<ID3DBlob> bVsFlowerSh,bVsFlower,bPsFlower;
    ComPtr<ID3DBlob> bVsTerSh, bVsTer, bPsTer, bPsWindow, bVsBldSh, bVsBld, bPsBld;
    ComPtr<ID3DBlob> bVsTreeSh, bPsTreeSh, bVsTree, bPsTree;
    ComPtr<ID3DBlob> bVsGrassSh, bPsGrassSh, bVsGrass, bPsNearGrass, bPsMidGrass, bVsSky, bPsSky, bVsBalloon, bPsBalloon, bVsWater, bPsWater;
    ComPtr<ID3DBlob> bVsFs, bPsAo, bPsAoBlur, bPsComp, bPsTaa, bPsBloomExt, bPsBloomBlur, bPsPresent, bPsFireflyPresent;
    if (!CompileShader(sceneHLSL.c_str(),"Scene.hlsl","VSFlowerShadow","vs_5_0",bVsFlowerSh)) return 48;
    if (!CompileShader(sceneHLSL.c_str(),"Scene.hlsl","VSFlowerMain","vs_5_0",bVsFlower)) return 48;
    if (!CompileShader(sceneHLSL.c_str(),"Scene.hlsl","PSFlowerMain","ps_5_0",bPsFlower)) return 48;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "VSTerrainShadow",      "vs_5_0", bVsTerSh))     return 20;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", cfg.twilight?"VSTwilight":"VSTerrainMain", "vs_5_0", bVsTer))       return 21;
    ComPtr<ID3DBlob> bVsWindow,bVsFireflyPresent;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "VSWindowMain", "vs_5_0", bVsWindow)) return 49;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "VSFireflyPresent", "vs_5_0", bVsFireflyPresent)) return 49;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "PSWindowMain",         "ps_5_0", bPsWindow))   return 49;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", cfg.twilight?"PSTwilight":"PSTerrainMain", "ps_5_0", bPsTer))       return 22;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "VSBoulderShadow",      "vs_5_0", bVsBldSh))     return 23;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "VSBoulderMain",        "vs_5_0", bVsBld))       return 24;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "PSBoulderMain",        "ps_5_0", bPsBld))       return 25;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "VSTreeShadow",         "vs_5_0", bVsTreeSh))    return 26;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "PSTreeShadow",         "ps_5_0", bPsTreeSh))    return 27;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "VSTreeMain",           "vs_5_0", bVsTree))      return 28;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "PSTreeMain",           "ps_5_0", bPsTree))      return 29;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "VSGrassShadow",        "vs_5_0", bVsGrassSh))   return 30;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "PSGrassShadow",        "ps_5_0", bPsGrassSh))   return 30;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "VSGrassShared",        "vs_5_0", bVsGrass))     return 31;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "PSNearGrassMain",      "ps_5_0", bPsNearGrass)) return 32;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "PSMidGrassMain",       "ps_5_0", bPsMidGrass))  return 33;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "VSSky",                "vs_5_0", bVsSky))       return 34;
    ComPtr<ID3D11ShaderResourceView> cloudLattice;
    if(!cfg.twilight && safeClouds && !checkMotionPipelines) cloudLattice=CreateCloudLattice(device.Get());
    std::string skyHLSL=safeClouds?"#define BENCH_SAFE_CLOUDS 1\n"+sceneHLSL:sceneHLSL;
    if(cloudLattice) skyHLSL="#define BENCH_CLOUD_TABLE 1\n"+skyHLSL;
    const UINT skyFlags=safeClouds?(D3DCOMPILE_OPTIMIZATION_LEVEL1|D3DCOMPILE_IEEE_STRICTNESS):D3DCOMPILE_OPTIMIZATION_LEVEL3;
    std::printf("[BenchmarkHost] Sky shader: %s.\n",safeClouds?"strict FP / masked cloud loops":"original");
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "VSBalloon", "vs_5_0", bVsBalloon)) return 35;
    if (!CompileShader(skyHLSL.c_str(), "Scene.hlsl", "PSBalloon", "ps_5_0", bPsBalloon,skyFlags)) return 35;
    if (!CompileShader(skyHLSL.c_str(), "Scene.hlsl", "PSSky", "ps_5_0", bPsSky,skyFlags))return 35;
    if (!CompileShader(sceneHLSL.c_str(), "Scene.hlsl", "VSWaterMain",          "vs_5_0", bVsWater))     return 36;
    // Keep the known-good analytic cloud path for water reflections. The
    // sky retains its lattice optimization; the water path has different
    // ray directions and uses the original FXC optimization flags.
    const std::string waterHLSL="#define BENCH_WATER_REFLECTION 1\n"+sceneHLSL;
    if (!CompileShader(waterHLSL.c_str(), "Scene.hlsl", "PSWaterMain", "ps_5_0", bPsWater)) return 37;
    if (!CompileShader(postHLSL.c_str(),  "Post.hlsl",  "VSFullscreen",         "vs_5_0", bVsFs))        return 38;
    if (!CompileShader(postHLSL.c_str(),  "Post.hlsl",  "PSAoAndContactShadow", "ps_5_0", bPsAo))        return 39;
    if (!CompileShader(postHLSL.c_str(),  "Post.hlsl",  "PSAoBlur",             "ps_5_0", bPsAoBlur))    return 40;
    if (!CompileShader(postHLSL.c_str(),  "Post.hlsl",  "PSComposite",          "ps_5_0", bPsComp))      return 41;
    if (!CompileShader(postHLSL.c_str(),  "Post.hlsl",  "PSTaaResolve",         "ps_5_0", bPsTaa))       return 42;
    if (!CompileShader(postHLSL.c_str(),  "Post.hlsl",  "PSBloomExtract",       "ps_5_0", bPsBloomExt))  return 43;
    if (!CompileShader(postHLSL.c_str(),  "Post.hlsl",  "PSBloomBlur",          "ps_5_0", bPsBloomBlur)) return 44;
    if (!CompileShader(postHLSL.c_str(),  "Post.hlsl",  "PSPresent",            "ps_5_0", bPsPresent))   return 45;
    if (!CompileShader(postHLSL.c_str(),  "Post.hlsl",  "PSFireflyPresent",     "ps_5_0", bPsFireflyPresent)) return 45;

    ComPtr<ID3D11VertexShader> vsFlowerSh,vsFlower;
    ComPtr<ID3D11PixelShader> psFlower;
    if(FAILED(device->CreateVertexShader(bVsFlowerSh->GetBufferPointer(),bVsFlowerSh->GetBufferSize(),nullptr,&vsFlowerSh)) ||
       FAILED(device->CreateVertexShader(bVsFlower->GetBufferPointer(),bVsFlower->GetBufferSize(),nullptr,&vsFlower)) ||
       FAILED(device->CreatePixelShader(bPsFlower->GetBufferPointer(),bPsFlower->GetBufferSize(),nullptr,&psFlower))) return 48;
    ComPtr<ID3D11VertexShader> vsTerSh, vsTer, vsWindow, vsFireflyPresent, vsBldSh, vsBld, vsTreeSh, vsTree, vsGrassSh, vsGrass, vsSky, vsBalloon, vsWater, vsFs;
    ComPtr<ID3D11PixelShader>  psTer, psWindow, psBld, psTreeSh, psTree, psGrassSh, psNearGrass, psMidGrass, psSky, psBalloon, psWater;
    ComPtr<ID3D11PixelShader>  psAo, psAoBlur, psComp, psTaa, psBloomExt, psBloomBlur, psPresent, psFireflyPresent;
    device->CreateVertexShader(bVsTerSh->GetBufferPointer(),     bVsTerSh->GetBufferSize(),     nullptr, &vsTerSh);
    if(FAILED(device->CreateVertexShader(bVsWindow->GetBufferPointer(),bVsWindow->GetBufferSize(),nullptr,&vsWindow))) return 49;
    if(FAILED(device->CreateVertexShader(bVsFireflyPresent->GetBufferPointer(),bVsFireflyPresent->GetBufferSize(),nullptr,&vsFireflyPresent))) return 49;
    device->CreateVertexShader(bVsTer->GetBufferPointer(),       bVsTer->GetBufferSize(),       nullptr, &vsTer);
    if(FAILED(device->CreatePixelShader(bPsWindow->GetBufferPointer(),bPsWindow->GetBufferSize(),nullptr,&psWindow))) return 49;
    device->CreatePixelShader( bPsTer->GetBufferPointer(),       bPsTer->GetBufferSize(),       nullptr, &psTer);
    device->CreateVertexShader(bVsBldSh->GetBufferPointer(),     bVsBldSh->GetBufferSize(),     nullptr, &vsBldSh);
    device->CreateVertexShader(bVsBld->GetBufferPointer(),       bVsBld->GetBufferSize(),       nullptr, &vsBld);
    device->CreatePixelShader( bPsBld->GetBufferPointer(),       bPsBld->GetBufferSize(),       nullptr, &psBld);
    device->CreateVertexShader(bVsTreeSh->GetBufferPointer(),    bVsTreeSh->GetBufferSize(),    nullptr, &vsTreeSh);
    device->CreatePixelShader( bPsTreeSh->GetBufferPointer(),    bPsTreeSh->GetBufferSize(),    nullptr, &psTreeSh);
    device->CreateVertexShader(bVsTree->GetBufferPointer(),      bVsTree->GetBufferSize(),      nullptr, &vsTree);
    device->CreatePixelShader( bPsTree->GetBufferPointer(),      bPsTree->GetBufferSize(),      nullptr, &psTree);
    device->CreateVertexShader(bVsGrassSh->GetBufferPointer(),   bVsGrassSh->GetBufferSize(),   nullptr, &vsGrassSh);
    device->CreateVertexShader(bVsGrass->GetBufferPointer(),     bVsGrass->GetBufferSize(),     nullptr, &vsGrass);
    if(FAILED(device->CreatePixelShader(bPsGrassSh->GetBufferPointer(),bPsGrassSh->GetBufferSize(),nullptr,&psGrassSh))) return 30;
    device->CreatePixelShader( bPsNearGrass->GetBufferPointer(), bPsNearGrass->GetBufferSize(), nullptr, &psNearGrass);
    device->CreatePixelShader( bPsMidGrass->GetBufferPointer(),  bPsMidGrass->GetBufferSize(),  nullptr, &psMidGrass);
    if(FAILED(device->CreateVertexShader(bVsBalloon->GetBufferPointer(),bVsBalloon->GetBufferSize(),nullptr,&vsBalloon)) ||
       FAILED(device->CreatePixelShader(bPsBalloon->GetBufferPointer(),bPsBalloon->GetBufferSize(),nullptr,&psBalloon))) return 35;
    device->CreateVertexShader(bVsSky->GetBufferPointer(),       bVsSky->GetBufferSize(),       nullptr, &vsSky);
    device->CreatePixelShader( bPsSky->GetBufferPointer(),       bPsSky->GetBufferSize(),       nullptr, &psSky);
    device->CreateVertexShader(bVsWater->GetBufferPointer(),     bVsWater->GetBufferSize(),     nullptr, &vsWater);
    device->CreatePixelShader( bPsWater->GetBufferPointer(),     bPsWater->GetBufferSize(),     nullptr, &psWater);
    device->CreateVertexShader(bVsFs->GetBufferPointer(),        bVsFs->GetBufferSize(),        nullptr, &vsFs);
    device->CreatePixelShader( bPsAo->GetBufferPointer(),        bPsAo->GetBufferSize(),        nullptr, &psAo);
    device->CreatePixelShader( bPsAoBlur->GetBufferPointer(),    bPsAoBlur->GetBufferSize(),    nullptr, &psAoBlur);
    device->CreatePixelShader( bPsComp->GetBufferPointer(),      bPsComp->GetBufferSize(),      nullptr, &psComp);
    device->CreatePixelShader( bPsTaa->GetBufferPointer(),       bPsTaa->GetBufferSize(),       nullptr, &psTaa);
    device->CreatePixelShader( bPsBloomExt->GetBufferPointer(),  bPsBloomExt->GetBufferSize(),  nullptr, &psBloomExt);
    device->CreatePixelShader( bPsBloomBlur->GetBufferPointer(), bPsBloomBlur->GetBufferSize(), nullptr, &psBloomBlur);
    device->CreatePixelShader( bPsPresent->GetBufferPointer(),   bPsPresent->GetBufferSize(),   nullptr, &psPresent);
    if(FAILED(device->CreatePixelShader(bPsFireflyPresent->GetBufferPointer(),bPsFireflyPresent->GetBufferSize(),nullptr,&psFireflyPresent)))return 45;
    ComPtr<ID3D11PixelShader> psRefSum, psRefOutput, psRefDiff;
    if (cfg.referenceTest)
    {
        auto compileRef=[&](const char *entry,ComPtr<ID3D11PixelShader> &ps){
            ComPtr<ID3DBlob> blob;
            return CompileShader(referenceHLSL.c_str(),"Reference.hlsl",entry,"ps_5_0",blob) &&
                SUCCEEDED(device->CreatePixelShader(blob->GetBufferPointer(),blob->GetBufferSize(),nullptr,&ps));
        };
        if (!compileRef("PSReferenceSum",psRefSum) || !compileRef("PSReferenceOutput",psRefOutput) ||
            !compileRef("PSReferenceDifference",psRefDiff)) return 61;
    }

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

    ComPtr<ID3D11InputLayout> ilFlower;
    if(FAILED(device->CreateInputLayout(ilGrassDesc,6,bVsFlower->GetBufferPointer(),bVsFlower->GetBufferSize(),&ilFlower)))return 48;
#ifdef BENCH_NATIVE_D3D12
    // Keep shader names in the native wrapper so a failed PSO identifies the
    // exact pair, even on installations without the optional debug layer.
#define NAME_SHADER(s) if(s)s->name=#s
    NAME_SHADER(vsTerSh);NAME_SHADER(vsTer);NAME_SHADER(psTer);NAME_SHADER(vsWindow);NAME_SHADER(psWindow);NAME_SHADER(vsFireflyPresent);
    NAME_SHADER(vsBldSh);NAME_SHADER(vsBld);NAME_SHADER(psBld);
    NAME_SHADER(vsTreeSh);NAME_SHADER(psTreeSh);NAME_SHADER(vsTree);NAME_SHADER(psTree);
    NAME_SHADER(vsGrassSh);NAME_SHADER(psGrassSh);NAME_SHADER(vsGrass);NAME_SHADER(psNearGrass);NAME_SHADER(psMidGrass);
    NAME_SHADER(vsFlowerSh);NAME_SHADER(vsFlower);NAME_SHADER(psFlower);
    NAME_SHADER(vsBalloon);NAME_SHADER(psBalloon);
    NAME_SHADER(vsSky);NAME_SHADER(psSky);NAME_SHADER(vsWater);NAME_SHADER(psWater);
    NAME_SHADER(vsFs);NAME_SHADER(psAo);NAME_SHADER(psAoBlur);NAME_SHADER(psComp);
    NAME_SHADER(psTaa);NAME_SHADER(psBloomExt);NAME_SHADER(psBloomBlur);NAME_SHADER(psPresent);NAME_SHADER(psFireflyPresent);
#undef NAME_SHADER
    if(checkMotionPipelines){
        // Use the real compiled landscape shader pairs and actual input
        // layouts on WARP. No NVIDIA runtime, window or scene draw needed.
        auto target=[](DXGI_FORMAT f){auto v=bench12::adopt(new bench12::View);v->format=f;return v;};
        auto color=target(DXGI_FORMAT_R16G16B16A16_FLOAT),ambient=target(DXGI_FORMAT_R16G16B16A16_FLOAT);
        auto motion=target(DXGI_FORMAT_R16G16_FLOAT),depthColor=target(DXGI_FORMAT_R32_FLOAT);
        auto depth=target(DXGI_FORMAT_D32_FLOAT),pq=target(DXGI_FORMAT_R10G10B10A2_UNORM);
        auto depthWrite=bench12::adopt(new bench12::Depth);depthWrite->desc.DepthEnable=TRUE;
        depthWrite->desc.DepthWriteMask=D3D11_DEPTH_WRITE_MASK_ALL;depthWrite->desc.DepthFunc=D3D11_COMPARISON_LESS_EQUAL;
        auto depthRead=bench12::adopt(new bench12::Depth);depthRead->desc=depthWrite->desc;
        depthRead->desc.DepthWriteMask=D3D11_DEPTH_WRITE_MASK_ZERO;
        auto alpha=bench12::adopt(new bench12::Blend);auto& bd=alpha->desc;bd.IndependentBlendEnable=TRUE;
        auto& rt=bd.RenderTarget[0];rt.BlendEnable=TRUE;rt.SrcBlend=D3D11_BLEND_SRC_ALPHA;
        rt.DestBlend=D3D11_BLEND_INV_SRC_ALPHA;rt.BlendOp=D3D11_BLEND_OP_ADD;rt.SrcBlendAlpha=D3D11_BLEND_ONE;
        rt.DestBlendAlpha=D3D11_BLEND_ZERO;rt.BlendOpAlpha=D3D11_BLEND_OP_ADD;
        for(int i=0;i<4;++i)bd.RenderTarget[i].RenderTargetWriteMask=D3D11_COLOR_WRITE_ENABLE_ALL;
        bench12::View* opaque[]={color.Get(),ambient.Get(),motion.Get(),depthColor.Get()};
        bench12::View* sky[]={color.Get(),motion.Get(),depthColor.Get()};
        auto mask=target(DXGI_FORMAT_R16G16_FLOAT);
        bench12::View* lake[]={color.Get(),motion.Get(),depthColor.Get(),mask.Get()};
        bench12::View* out[]={color.Get()},*ao[]={motion.Get()},*hdr[]={pq.Get()};
        auto test=[&](bench12::Shader* vs,bench12::Shader* ps,bench12::Layout* il,UINT count,bench12::View** rtv,bench12::View* dsv,bench12::Depth* ds,bench12::Blend* blend=nullptr){
            if(!vs)throw std::runtime_error("Missing test vertex shader");
            std::fprintf(stderr,"[Motion PSO test] %s / %s\n",vs->name.c_str(),ps?ps->name.c_str():"(none)");
            context->VSSetShader(vs,nullptr,0);context->PSSetShader(ps,nullptr,0);
            context->IASetInputLayout(il);context->OMSetRenderTargets(count,rtv,dsv);
            context->OMSetDepthStencilState(ds,0);context->OMSetBlendState(blend,nullptr,~0u);
            context->pipeline();
        };
        test(vsTerSh.Get(),nullptr,ilTer.Get(),0,nullptr,depth.Get(),depthWrite.Get());
        test(vsBldSh.Get(),nullptr,ilBld.Get(),0,nullptr,depth.Get(),depthWrite.Get());
        test(vsGrassSh.Get(),nullptr,ilGrass.Get(),0,nullptr,depth.Get(),depthWrite.Get());
        test(vsTreeSh.Get(),psTreeSh.Get(),ilTree.Get(),0,nullptr,depth.Get(),depthWrite.Get());
        test(vsFlowerSh.Get(),nullptr,ilFlower.Get(),0,nullptr,depth.Get(),depthWrite.Get());
        test(vsTer.Get(),psTer.Get(),ilTer.Get(),4,opaque,depth.Get(),depthWrite.Get());
        test(vsBld.Get(),psBld.Get(),ilBld.Get(),4,opaque,depth.Get(),depthWrite.Get());
        test(vsTree.Get(),psTree.Get(),ilTree.Get(),4,opaque,depth.Get(),depthWrite.Get());
        test(vsGrass.Get(),psNearGrass.Get(),ilGrass.Get(),4,opaque,depth.Get(),depthWrite.Get());
        test(vsGrass.Get(),psMidGrass.Get(),ilGrass.Get(),4,opaque,depth.Get(),depthWrite.Get());
        test(vsFlower.Get(),psFlower.Get(),ilFlower.Get(),4,opaque,depth.Get(),depthWrite.Get());
        test(vsBalloon.Get(),psBalloon.Get(),nullptr,4,opaque,depth.Get(),depthWrite.Get());
        test(vsSky.Get(),psSky.Get(),nullptr,3,sky,depth.Get(),depthRead.Get());
        test(vsWindow.Get(),psWindow.Get(),ilTer.Get(),1,out,depth.Get(),depthRead.Get(),alpha.Get());
        test(vsWater.Get(),psWater.Get(),ilWater.Get(),4,lake,depth.Get(),depthRead.Get(),alpha.Get());
        test(vsFs.Get(),psAo.Get(),nullptr,1,ao,nullptr,nullptr);
        test(vsFs.Get(),psAoBlur.Get(),nullptr,1,ao,nullptr,nullptr);
        for(auto* ps:{psComp.Get(),psTaa.Get(),psBloomExt.Get(),psBloomBlur.Get()})
            test(vsFs.Get(),ps,nullptr,1,out,nullptr,nullptr);
        test(vsFs.Get(),psPresent.Get(),nullptr,1,hdr,nullptr,nullptr);
        test(vsFireflyPresent.Get(),psFireflyPresent.Get(),ilTer.Get(),1,hdr,nullptr,nullptr);
        context->clearBindings();context->graphics.clear();
        // Exercise the real HDR chart across frame allocator rotation,
        // varying temporal constants and both logical backbuffer targets.
        // Compare actual PQ pixels instead of only compiling the PSO.
        {
            constexpr UINT width=64,height=64;
            D3D11_TEXTURE2D_DESC td={};td.Width=width;td.Height=height;td.MipLevels=td.ArraySize=1;
            td.Format=DXGI_FORMAT_R10G10B10A2_UNORM;td.SampleDesc.Count=1;td.BindFlags=D3D11_BIND_RENDER_TARGET;
            ComPtr<ID3D11Texture2D> buffers[2],readback;ComPtr<ID3D11RenderTargetView> views[2];
            for(int i=0;i<2;++i){
                bench12::check(device->CreateTexture2D(&td,nullptr,&buffers[i]),"chart buffer");
                bench12::check(device->CreateRenderTargetView(buffers[i].Get(),nullptr,&views[i]),"chart RTV");
            }
            td.BindFlags=0;td.Usage=D3D11_USAGE_STAGING;td.CPUAccessFlags=D3D11_CPU_ACCESS_READ;
            bench12::check(device->CreateTexture2D(&td,nullptr,&readback),"chart readback");
            D3D11_BUFFER_DESC cbd={};cbd.ByteWidth=sizeof(FrameCB);cbd.Usage=D3D11_USAGE_DYNAMIC;
            cbd.BindFlags=D3D11_BIND_CONSTANT_BUFFER;cbd.CPUAccessFlags=D3D11_CPU_ACCESS_WRITE;
            ComPtr<ID3D11Buffer> constants;bench12::check(device->CreateBuffer(&cbd,nullptr,&constants),"chart constants");
            ID3D11Buffer* cbs[]={constants.Get()};
            context->VSSetConstantBuffers(0,1,cbs);context->PSSetConstantBuffers(0,1,cbs);
            context->VSSetShader(vsFs.Get(),nullptr,0);context->PSSetShader(psPresent.Get(),nullptr,0);
            context->IASetInputLayout(nullptr);context->OMSetDepthStencilState(nullptr,0);
            context->OMSetBlendState(nullptr,nullptr,~0u);
            D3D11_RASTERIZER_DESC rd={};rd.FillMode=D3D11_FILL_SOLID;rd.CullMode=D3D11_CULL_NONE;rd.DepthClipEnable=TRUE;
            ComPtr<ID3D11RasterizerState> raster;bench12::check(device->CreateRasterizerState(&rd,&raster),"chart raster");
            context->RSSetState(raster.Get());D3D11_VIEWPORT vp={0,0,float(width),float(height),0,1};
            context->RSSetViewports(1,&vp);
            std::vector<uint32_t> expected(width*height);
            for(unsigned frame=0;frame<8;++frame){
                FrameCB c={};c.sunColorNits[3]=2;c.extraParams[3]=1300;c.testParams[0]=1;
                c.camPos[3]=float(frame);c.extraParams[1]=float(frame);
                c.jitterParams[0]=float(frame)*0.0001f;c.horizonNits[3]=float(frame&1);
                D3D11_MAPPED_SUBRESOURCE map={};
                bench12::check(context->Map(constants.Get(),0,D3D11_MAP_WRITE_DISCARD,0,&map),"chart CB map");
                std::memcpy(map.pData,&c,sizeof(c));context->Unmap(constants.Get(),0);
                ID3D11RenderTargetView* target[]={views[frame&1].Get()};
                context->OMSetRenderTargets(1,target,nullptr);context->Draw(3,0);
                context->OMSetRenderTargets(0,nullptr,nullptr);context->CopyResource(readback.Get(),buffers[frame&1].Get());
                bench12::check(context->Map(readback.Get(),0,D3D11_MAP_READ,0,&map),"chart pixel map");
                bool ok=true;
                for(UINT y=0;y<height;++y){
                    auto* row=static_cast<const unsigned char*>(map.pData)+size_t(y)*map.RowPitch;
                    if(frame==0)std::memcpy(expected.data()+y*width,row,width*4);
                    else ok=ok&&std::memcmp(expected.data()+y*width,row,width*4)==0;
                }
                context->Unmap(readback.Get(),0);
                if(!ok)throw std::runtime_error("HDR chart changed with temporal state or buffer index");
            }
            if(std::all_of(expected.begin(),expected.end(),[&](uint32_t x){return x==expected[0];}))
                throw std::runtime_error("HDR chart test rendered a uniform image");
            context->core->idle();context->clearBindings();context->graphics.clear();
            std::printf("[Motion PSO test] HDR reference chart is pixel-identical across 8 frames.\n");
        }
        std::printf("[Motion PSO test] All 20 landscape pipelines passed on WARP.\n");
        return 0;
    }
#endif
    BakedTextures tex=BakeAllTexturesParallel(device.Get());

    std::vector<DrawRange> terrainBlocks;
    std::vector<TerrainVertex> terV,panes;  std::vector<uint32_t> terI;
    std::vector<BoulderVertex> bldV; std::vector<uint32_t> bldI;
    std::vector<TreeVertex> bhV,bfV; std::vector<uint32_t> bhI,bfI;
    std::vector<GrassVertex> ngV,mgV; std::vector<uint32_t> ngI,mgI;
    std::vector<Vec3> watV; std::vector<uint32_t> watI;
    SceneInstances inst;
    UINT duskBalloon=0,duskSky=0,duskLake=0;
    if(cfg.twilight){
        twilight::Mesh mesh{terV,terI};
        mesh.house();
        mesh.pier();
        mesh.shore();
        duskBalloon=UINT(terI.size());
        mesh.aerostat();
        duskSky=UINT(terI.size());
        mesh.panel(-1700,-1270,3200,1970,245,twilight::Sky);
        duskLake=UINT(terI.size());
        mesh.water();
    } else {
        BuildTerrainMesh(terV,terI,panes,terrainBlocks);
        BuildBoulderMesh(bldV,bldI);
        BuildBroadleafTreeMesh(bhV,bhI,true);
        BuildBroadleafTreeMesh(bfV,bfI,false);
        BuildNearGrassClumpMesh(ngV,ngI);
        BuildMidGrassCardMesh(mgV,mgI);
        BuildWaterMesh(watV,watI);
        inst=GenerateSceneInstances(terV, TreeCrownRadius(bhV), TreeCrownRadius(bfV));
        AddAlpineGroves(terV,terI,inst,terrainBlocks);
    }
    const auto nearGrassTiles=BuildVegetationTiles(inst.nearGrass,4.0f,1.25f,1.0f);
    const auto midGrassTiles=BuildVegetationTiles(inst.midGrass,8.0f,1.35f,1.0f);
    const auto farGrassTiles=BuildVegetationTiles(inst.farGrass,12.0f,1.35f,1.0f);
    std::array<std::vector<DrawRange>,3> flowerTiles;
    for(int f=0;f<3;++f)flowerTiles[f]=BuildVegetationTiles(inst.flowers[f],8.0f,0.55f,1.0f,true);
    std::array<ComPtr<ID3D11Buffer>,3> vbFlower,ibFlower,vbFlowerInst;
    std::array<UINT,3> flowerIndexCount={};
    for(int f=0;f<3;++f){
        std::vector<GrassVertex> v;std::vector<uint32_t> idx;
        BuildWildflowerMesh(v,idx,f);flowerIndexCount[f]=static_cast<UINT>(idx.size());
        if(inst.flowers[f].empty())continue;
        vbFlower[f]=CreateImmutableBuffer(device.Get(),D3D11_BIND_VERTEX_BUFFER,v);
        ibFlower[f]=CreateImmutableBuffer(device.Get(),D3D11_BIND_INDEX_BUFFER,idx);
        vbFlowerInst[f]=CreateImmutableBuffer(device.Get(),D3D11_BIND_VERTEX_BUFFER,inst.flowers[f]);
        if(!vbFlower[f]||!ibFlower[f]||!vbFlowerInst[f])return 48;
    }
    std::printf("[BenchmarkHost] Wildflowers: %zu\n",inst.flowers[0].size()+inst.flowers[1].size()+inst.flowers[2].size());

    // Append two small groups over the grass to the camera-right of the
    // chalet. Only submit this tail at night. Keep it out of the TLAS.
    const UINT paneCount=static_cast<UINT>(panes.size());
    for(int k=0;k<(cfg.twilight?14:23);++k) {
        float u=Hash21CPU(k+11.f,7.2f),v=Hash21CPU(8.7f,k+29.f);
        float x=alpine::lodgeX+(k<14 ? 6.1f+2.0f*u : 5.9f+1.9f*u);
        float z=alpine::lodgeZ+(k<14 ? -3.2f+4.0f*v : .9f+3.8f*v);
        float y;
        if(cfg.twilight){
            auto insect=twilight::at(1360+99*u,404+66*v,16.f+1.6f*Hash21CPU(k+8.f,9.f));
            x=insect.x; y=insect.y; z=insect.z;
        }else y=TerrainHeightCPU(x,z)+.61f+1.12f*Hash21CPU(2.7f,k+1.f);
        float seed=Hash21CPU(k+1.f,39.4f);
        for(int corner:{0,1,2,0,2,3}) {
            float dx=(corner==1 || corner==2) ? -1.f : 1.f;
            float dy=corner>=2 ? 1.f : -1.f;
            panes.push_back({{x,y,z},{0,0,-1},{dx,dy},{-2,seed}});
        }
    }
    auto vbPanes=CreateImmutableBuffer(device.Get(),D3D11_BIND_VERTEX_BUFFER,panes);
    if(!vbPanes) return 49;
    auto vbTer  = CreateImmutableBuffer(device.Get(), D3D11_BIND_VERTEX_BUFFER, terV);
    auto ibTer  = CreateImmutableBuffer(device.Get(), D3D11_BIND_INDEX_BUFFER,  terI);
    auto vbBld  = CreateImmutableBuffer(device.Get(), D3D11_BIND_VERTEX_BUFFER, bldV);
    auto ibBld  = CreateImmutableBuffer(device.Get(), D3D11_BIND_INDEX_BUFFER,  bldI);
    auto vbBldI = CreateImmutableBuffer(device.Get(), D3D11_BIND_VERTEX_BUFFER, inst.boulders);
    auto vbBH   = CreateImmutableBuffer(device.Get(), D3D11_BIND_VERTEX_BUFFER, bhV);
    auto ibBH   = CreateImmutableBuffer(device.Get(), D3D11_BIND_INDEX_BUFFER,  bhI);
    auto vbBHI  = CreateImmutableBuffer(device.Get(), D3D11_BIND_VERTEX_BUFFER, inst.broadHero);
    auto vbBF   = CreateImmutableBuffer(device.Get(), D3D11_BIND_VERTEX_BUFFER, bfV);
    auto ibBF   = CreateImmutableBuffer(device.Get(), D3D11_BIND_INDEX_BUFFER,  bfI);
    auto vbBFI  = CreateImmutableBuffer(device.Get(), D3D11_BIND_VERTEX_BUFFER, inst.broadFar);
    // Small streaming buffers are reused with WRITE_DISCARD for each
    // pass. Original immutable instance buffers remain a safe fallback.
    const auto heroSpheres=BuildTreeSpheres(inst.broadHero,MeasureTreeBounds(bhV));
    const auto farSpheres=BuildTreeSpheres(inst.broadFar,MeasureTreeBounds(bfV));
    float rockRadius=0;
    for(const auto& v:bldV)
        rockRadius=std::max(rockRadius,Length({v.pos[0],v.pos[1],v.pos[2]}));
    std::vector<InstanceSphere> rockSpheres;
    for(const auto& b:inst.boulders)
        rockSpheres.push_back({{b.posScale[0],b.posScale[1],b.posScale[2]},rockRadius*b.posScale[3]+.02f});
    static_assert(sizeof(TreeInstance)==sizeof(BoulderInstance));
    auto makeCullBuffer=[&](size_t count) {
        ComPtr<ID3D11Buffer> result;
        if(count)
        {
            D3D11_BUFFER_DESC bd={};
            bd.ByteWidth=static_cast<UINT>(count*sizeof(TreeInstance));
            bd.Usage=D3D11_USAGE_DYNAMIC;bd.BindFlags=D3D11_BIND_VERTEX_BUFFER;
            bd.CPUAccessFlags=D3D11_CPU_ACCESS_WRITE;
            device->CreateBuffer(&bd,nullptr,&result);
        }
        return result;
    };
    auto vbHeroVisible=makeCullBuffer(inst.broadHero.size());
    auto vbFarVisible=makeCullBuffer(inst.broadFar.size());
    auto vbRockVisible=makeCullBuffer(inst.boulders.size());
    std::vector<BoulderInstance> visibleRocks;
    visibleRocks.reserve(inst.boulders.size());
    std::vector<TreeInstance> visibleTrees;
    visibleTrees.reserve(std::max(inst.broadHero.size(),inst.broadFar.size()));
    auto vbNG   = CreateImmutableBuffer(device.Get(), D3D11_BIND_VERTEX_BUFFER, ngV);
    auto ibNG   = CreateImmutableBuffer(device.Get(), D3D11_BIND_INDEX_BUFFER,  ngI);
    auto vbNGI  = CreateImmutableBuffer(device.Get(), D3D11_BIND_VERTEX_BUFFER, inst.nearGrass);
    auto vbMG   = CreateImmutableBuffer(device.Get(), D3D11_BIND_VERTEX_BUFFER, mgV);
    auto ibMG   = CreateImmutableBuffer(device.Get(), D3D11_BIND_INDEX_BUFFER,  mgI);
    auto vbMGI  = CreateImmutableBuffer(device.Get(), D3D11_BIND_VERTEX_BUFFER, inst.midGrass);
    auto vbFGI  = CreateImmutableBuffer(device.Get(), D3D11_BIND_VERTEX_BUFFER, inst.farGrass);
    // The light looks toward -Z in all three presets. Use a separate,
    // sun-first order for the alpha casters so early depth rejects hidden
    // texels. Keep the camera buffers in their original order.
    std::vector<DrawRange> cardShadowTiles;
    ComPtr<ID3D11Buffer> vbCardShadows;
    {
        std::vector<GrassInstance> cards=inst.midGrass;
        cards.insert(cards.end(),inst.farGrass.begin(),inst.farGrass.end());
        cardShadowTiles=BuildVegetationTiles(cards,6.f,1.35f,1.f);
        std::reverse(cards.begin(),cards.end());
        std::reverse(cardShadowTiles.begin(),cardShadowTiles.end());
        for(auto& t:cardShadowTiles) t.first=UINT(cards.size())-t.first-t.count;
        vbCardShadows=CreateImmutableBuffer(device.Get(),D3D11_BIND_VERTEX_BUFFER,cards);
    }
    auto vbWat  = CreateImmutableBuffer(device.Get(), D3D11_BIND_VERTEX_BUFFER, watV);
    auto ibWat  = CreateImmutableBuffer(device.Get(), D3D11_BIND_INDEX_BUFFER,  watI);

#ifdef BENCH_NATIVE_D3D12
    bench12::RayTracingEngine rtEngine;
    if (!cfg.twilight && rtEngine.init(device->core))
    {
        rtEngine.buildSceneAS(
            vbTer.Get(), terV, ibTer.Get(), terI,
            vbBld.Get(), bldV, ibBld.Get(), bldI, inst.boulders,
            vbBH.Get(),  bhV, sizeof(TreeVertex), bhI, inst.broadHero,
            vbBF.Get(),  bfV, sizeof(TreeVertex), bfI, inst.broadFar);
        winState.rtSupported = true;
    }
    else if (winState.rtMode > 0)
    {
        std::fprintf(stderr, "[DXR] --rt requested but DXR 1.1 is unavailable on this adapter; falling back to raster.\n");
        winState.rtMode = 0;
    }
    if (hwnd) UpdateInteractiveTitle(hwnd, winState);
#endif

    // --- 2-Cascade Directional Shadow Maps ---
    const UINT kShadowNear = 4096;
    UINT kShadowFar = 8192;
    ComPtr<ID3D11Texture2D> shTexNear, shTexFar;
    ComPtr<ID3D11DepthStencilView> shDsvNear, shDsvFar;
    ComPtr<ID3D11ShaderResourceView> shSrvNear, shSrvFar;
    auto createShadowMap = [&](UINT sz, ComPtr<ID3D11Texture2D> &t, ComPtr<ID3D11DepthStencilView> &d, ComPtr<ID3D11ShaderResourceView> &s) {
        D3D11_TEXTURE2D_DESC sd = {};
        sd.Width = sz; sd.Height = sz; sd.MipLevels = 1; sd.ArraySize = 1;
        sd.Format = DXGI_FORMAT_R32_TYPELESS; sd.SampleDesc.Count = 1;
        sd.Usage = D3D11_USAGE_DEFAULT; sd.BindFlags = D3D11_BIND_DEPTH_STENCIL | D3D11_BIND_SHADER_RESOURCE;
        if (FAILED(device->CreateTexture2D(&sd, nullptr, t.ReleaseAndGetAddressOf()))) return false;
        D3D11_DEPTH_STENCIL_VIEW_DESC dsvd = {}; dsvd.Format = DXGI_FORMAT_D32_FLOAT; dsvd.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2D;
        if (FAILED(device->CreateDepthStencilView(t.Get(), &dsvd, d.ReleaseAndGetAddressOf()))) return false;
        D3D11_SHADER_RESOURCE_VIEW_DESC srvd = {}; srvd.Format = DXGI_FORMAT_R32_FLOAT; srvd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D; srvd.Texture2D.MipLevels = 1;
        return SUCCEEDED(device->CreateShaderResourceView(t.Get(), &srvd, s.ReleaseAndGetAddressOf()));
    };
    if (!createShadowMap(kShadowNear, shTexNear, shDsvNear, shSrvNear)) return 46;
    if (!cfg.twilight && !createShadowMap(kShadowFar, shTexFar, shDsvFar, shSrvFar))
    {
        shTexFar.Reset(); shDsvFar.Reset(); shSrvFar.Reset();
        kShadowFar = 4096;
        if (!createShadowMap(kShadowFar, shTexFar, shDsvFar, shSrvFar)) return 46;
    }
    std::printf("[BenchmarkHost] Far shadow map: %u x %u\n", kShadowFar, kShadowFar);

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
                ud.Format = DXGI_FORMAT_UNKNOWN; ud.ViewDimension = D3D11_UAV_DIMENSION_BUFFER; ud.Buffer.NumElements = 16u * 1024u * 1024u;
                device->CreateUnorderedAccessView(flushBuf.Get(), &ud, &flushUav);
            }
        }
    }

    // --- Resizeable Render Targets ---
    ComPtr<ID3D11RenderTargetView> bbRtv, directRtv, ambientRtv, aoRtv[2], sceneRtv, taaRtv[2], bloomRtv[2];
    ComPtr<ID3D11Texture2D> directTex, ambientTex, aoTex[2], sceneTex, depthTex, taaTex[2], bloomTex[2];
    ComPtr<ID3D11ShaderResourceView> directSrv, ambientSrv, aoSrv[2], sceneSrv, depthSrv, taaSrv[2], bloomSrv[2];
    ComPtr<ID3D11DepthStencilView> depthDsv, depthDsvRO;

    UINT curW = static_cast<UINT>(cfg.width), curH = static_cast<UINT>(cfg.height);
    UINT displayW=curW,displayH=curH;
#ifdef BENCH_STREAMLINE
    if(useSL){
        streamline.configure(curW,curH);
        if(useSR){
            context->core->textureMipBias=-.35f+std::log2(float(curW)/float(displayW));
            context->core->roots();
        }
    }
#endif
    ComPtr<ID3D11Texture2D> motionTex,slDepthTex;
    ComPtr<ID3D11RenderTargetView> motionRtv,slDepthRtv;
    ComPtr<ID3D11ShaderResourceView> motionSrv,slDepthSrv;
    bool resetTaaHistory = true;

    // Exact interactive pause: store the native swap-chain pixels BEFORE
    // ReShade's Present effects. The texture is independent of the swap chain
    // and is allocated only while an interactive image is frozen.
    ComPtr<ID3D11Texture2D> frozenFrame;
    bool frozenFrameValid = false;
    bool freezeFailed = false;
    // A genuinely new render target/history needs time to accumulate TAA.
    // 40 frames span five full Halton cycles and leave <1% initial weight
    // with the stationary 0.11 TAA blend (before history clipping).
    unsigned freezeTaaWarmup = 0;

    auto createTarget = [&](UINT w, UINT h, DXGI_FORMAT fmt, ComPtr<ID3D11Texture2D> &t, ComPtr<ID3D11RenderTargetView> &r, ComPtr<ID3D11ShaderResourceView> &s, UINT extraBind=0) -> bool {
        D3D11_TEXTURE2D_DESC td = {};
        td.Width = std::max(1u, w); td.Height = std::max(1u, h); td.MipLevels = 1; td.ArraySize = 1;
        td.Format = fmt; td.SampleDesc.Count = 1;
        td.Usage = D3D11_USAGE_DEFAULT; td.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE | extraBind;
        if (FAILED(device->CreateTexture2D(&td, nullptr, &t))) return false;
        if (FAILED(device->CreateRenderTargetView(t.Get(), nullptr, &r))) return false;
        if (FAILED(device->CreateShaderResourceView(t.Get(), nullptr, &s))) return false;
        return true;
    };

    auto createTargets = [&](UINT w, UINT h) -> bool {
        bbRtv.Reset(); directRtv.Reset(); directSrv.Reset(); directTex.Reset();
        ambientRtv.Reset(); ambientSrv.Reset(); ambientTex.Reset();
        sceneRtv.Reset(); sceneSrv.Reset(); sceneTex.Reset();
        depthDsv.Reset(); depthDsvRO.Reset(); depthSrv.Reset(); depthTex.Reset();
        for (int k = 0; k < 2; ++k) {
            aoRtv[k].Reset(); aoSrv[k].Reset(); aoTex[k].Reset();
            taaRtv[k].Reset(); taaSrv[k].Reset(); taaTex[k].Reset();
            bloomRtv[k].Reset(); bloomSrv[k].Reset(); bloomTex[k].Reset();
        }
        ComPtr<ID3D11Texture2D> bb;
#ifndef BENCH_NATIVE_D3D12
        if(cfg.twilightPreview)bb=previewTarget;
        else
#endif
        if (FAILED(swapChain1->GetBuffer(0, BENCH_BUFFER_ARG(bb)))) return false;
        if (FAILED(device->CreateRenderTargetView(bb.Get(), nullptr, &bbRtv))) return false;
        if (!createTarget(w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, directTex,  directRtv,  directSrv))  return false;
        if (!createTarget(w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, ambientTex, ambientRtv, ambientSrv)) return false;
        if (!createTarget(w, h, DXGI_FORMAT_R16G16_FLOAT,       aoTex[0],   aoRtv[0],   aoSrv[0]))   return false;
        if (!createTarget(w, h, DXGI_FORMAT_R16G16_FLOAT,       aoTex[1],   aoRtv[1],   aoSrv[1]))   return false;
        if (!createTarget(w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, sceneTex,   sceneRtv,   sceneSrv))   return false;
        const UINT ow=useSL?displayW:w,oh=useSL?displayH:h;
        const UINT uav=useSR?D3D11_BIND_UNORDERED_ACCESS:0;
        if (!createTarget(ow, oh, DXGI_FORMAT_R16G16B16A16_FLOAT, taaTex[0],taaRtv[0],taaSrv[0],uav))return false;
        if (!createTarget(ow, oh, DXGI_FORMAT_R16G16B16A16_FLOAT, taaTex[1],taaRtv[1],taaSrv[1],uav))return false;
        if (!createTarget(ow/4,oh/4,DXGI_FORMAT_R16G16B16A16_FLOAT,bloomTex[0],bloomRtv[0],bloomSrv[0]))return false;
        if (!createTarget(ow/4,oh/4,DXGI_FORMAT_R16G16B16A16_FLOAT,bloomTex[1],bloomRtv[1],bloomSrv[1]))return false;
        if(useSL){
            motionRtv.Reset();motionSrv.Reset();motionTex.Reset();
            slDepthRtv.Reset();slDepthSrv.Reset();slDepthTex.Reset();
            if(!createTarget(w,h,DXGI_FORMAT_R16G16_FLOAT,motionTex,motionRtv,motionSrv))return false;
            if(!createTarget(w,h,DXGI_FORMAT_R32_FLOAT,slDepthTex,slDepthRtv,slDepthSrv))return false;
        }

        D3D11_TEXTURE2D_DESC dd = {};
        dd.Width = w; dd.Height = h; dd.MipLevels = 1; dd.ArraySize = 1;
        dd.Format = DXGI_FORMAT_R32_TYPELESS; dd.SampleDesc.Count = 1;
        dd.Usage = D3D11_USAGE_DEFAULT; dd.BindFlags = D3D11_BIND_DEPTH_STENCIL | D3D11_BIND_SHADER_RESOURCE;
        if (FAILED(device->CreateTexture2D(&dd, nullptr, &depthTex))) return false;

        D3D11_DEPTH_STENCIL_VIEW_DESC dsvd = {}; dsvd.Format = DXGI_FORMAT_D32_FLOAT; dsvd.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2D;
        if (FAILED(device->CreateDepthStencilView(depthTex.Get(), &dsvd, &depthDsv))) return false;
        dsvd.Flags = D3D11_DSV_READ_ONLY_DEPTH;
        if (FAILED(device->CreateDepthStencilView(depthTex.Get(), &dsvd, &depthDsvRO))) return false;

        D3D11_SHADER_RESOURCE_VIEW_DESC srvd = {}; srvd.Format = DXGI_FORMAT_R32_FLOAT; srvd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D; srvd.Texture2D.MipLevels = 1;
        if (FAILED(device->CreateShaderResourceView(depthTex.Get(), &srvd, &depthSrv))) return false;

        curW = w; curH = h;
#ifdef BENCH_NATIVE_D3D12
        if (rtEngine.supported())
        {
            if (!rtEngine.resize(device.Get(), w, h)) return false;
        }
#endif
        resetTaaHistory = true;
        return true;
    };
    if (!createTargets(curW, curH)) return 6;
    winState.renderWidth=curW;winState.renderHeight=curH;
    winState.outputWidth=useSL?displayW:curW;winState.outputHeight=useSL?displayH:curH;

    // Reference mode uses two FP32 accumulation surfaces and two immutable
    // native-format snapshots. No additional GPU resources in normal mode.
    ComPtr<ID3D11Texture2D> refSumTex[2], refCache[2];
    ComPtr<ID3D11RenderTargetView> refSumRtv[2], refCacheRtv[2];
    ComPtr<ID3D11ShaderResourceView> refSumSrv[2], refCacheSrv[2];
    unsigned refCount=0, refTaaCount=0, refCaptureIndex[2]={};
    constexpr unsigned refTaaFrames=192;
    const unsigned refGrid=static_cast<unsigned>(std::sqrt(float(cfg.ssaaSamples)));
    std::string refDir;
    auto resetReferenceSums = [&]() -> bool
    {
        for (int k=0;k<2;++k)
        {
            if (!refSumTex[k] && !createTarget(curW,curH,DXGI_FORMAT_R32G32B32A32_FLOAT,
                    refSumTex[k],refSumRtv[k],refSumSrv[k])) return false;
            const float zero[4]={}; context->ClearRenderTargetView(refSumRtv[k].Get(),zero);
        }
        return true;
    };
    if (cfg.referenceTest)
    {
        if (!resetReferenceSums()) return 62;
        for (int k=0;k<2;++k)
            if (!createTarget(curW,curH,bbFormat,refCache[k],refCacheRtv[k],refCacheSrv[k])) return 62;
        std::printf("[Reference] %ux%u, %u spatial samples, %u TAA frames. Output created on first K.\n",
            curW,curH,cfg.ssaaSamples,refTaaFrames);
    }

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
        sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_WRAP;
        sd.MipLODBias = -0.35f; sd.MaxLOD = D3D11_FLOAT32_MAX;
        device->CreateSamplerState(&sd, &sampAniso);

        sd = {}; sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
        sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP; sd.MaxLOD = D3D11_FLOAT32_MAX;
        device->CreateSamplerState(&sd, &sampLinear);

        sd = {}; sd.Filter = D3D11_FILTER_COMPARISON_MIN_MAG_LINEAR_MIP_POINT;
        sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_BORDER;
        sd.BorderColor[0] = sd.BorderColor[1] = sd.BorderColor[2] = sd.BorderColor[3] = 1.0f;
        sd.ComparisonFunc = D3D11_COMPARISON_LESS_EQUAL; sd.MaxLOD = D3D11_FLOAT32_MAX;
        device->CreateSamplerState(&sd, &sampShadow);
    }

    ComPtr<ID3D11RasterizerState> rsSolidBack, rsSolidNone, rsShadowNear, rsShadowFar, rsShadowFoliage;
    {
        D3D11_RASTERIZER_DESC rd = {};
        rd.FillMode = D3D11_FILL_SOLID; rd.CullMode = D3D11_CULL_BACK; rd.DepthClipEnable = TRUE;
        device->CreateRasterizerState(&rd, &rsSolidBack);
        rd.CullMode = D3D11_CULL_NONE;
        device->CreateRasterizerState(&rd, &rsSolidNone);
        rd.DepthBias = 22; rd.SlopeScaledDepthBias = 1.25f;
        device->CreateRasterizerState(&rd, &rsShadowNear);
        rd.DepthBias = 24; rd.SlopeScaledDepthBias = 0.85f;
        rd.DepthBiasClamp = 0.00025f;
        device->CreateRasterizerState(&rd, &rsShadowFar);
        // Thin double-sided leaf cards need much less caster bias than rock/terrain.
        rd.DepthBias = 8; rd.SlopeScaledDepthBias = 0.30f;
        rd.DepthBiasClamp = 0.000045f;
        if (FAILED(device->CreateRasterizerState(&rd, &rsShadowFoliage))) return 47;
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
        bd.RenderTarget[0].SrcBlend = D3D11_BLEND_SRC_ALPHA; bd.RenderTarget[0].DestBlend = D3D11_BLEND_INV_SRC_ALPHA;
        bd.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
        bd.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ONE; bd.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_ZERO;
        bd.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
        bd.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
        // Blend only scene colour. The lake mask and optional motion
        // and depth targets are overwritten by the nearest visible water.
        bd.IndependentBlendEnable=TRUE;
        for(int i=1;i<4;++i) bd.RenderTarget[i].RenderTargetWriteMask=D3D11_COLOR_WRITE_ENABLE_ALL;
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
    double animTimeSec = 0.0,prevAnimTimeSec=0.0;
    bool inspectionWasActive=false;
    Mat4 prevViewProjNoJit = {};
#ifdef BENCH_NATIVE_D3D12
    Mat4 prevViewProjJit = {};
    int lastRtMode = -1;
#endif
    int lastLightingMode = winState.lightingMode, lastCameraMode = winState.cameraMode;
    bool lastTwilightBalloon=false;
    bool lastBalloons = winState.enableBalloons;
    bool lastArtifactStress = winState.enableArtifactStress;
    int taaWriteIdx = 0;
    bool lastTaaEnabled = winState.enableTaa;
    bool shadowsValid=false;
    float shadowTime=0.0f;
    int shadowLighting=-1;
    Mat4 shadowView{};

    if (cfg.fpsLimit > 0) timeBeginPeriod(1);

    auto uploadCB = [&](const FrameCB &fcb) {
        D3D11_MAPPED_SUBRESOURCE m = {};
        if (SUCCEEDED(context->Map(cb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m)))
        {
            std::memcpy(m.pData, &fcb, sizeof(FrameCB));
            context->Unmap(cb.Get(), 0);
        }
    };

    ComPtr<ID3D11Texture2D> statsStaging;
    bool statsPending=false;
    ULONGLONG lastStatsTick=0;
    UINT statsWidth=0,statsHeight=0;
    // Separate non-activating tool window: no diagnostic text enters the
    // rendered HDR frame or affects the shader's own APL measurement.
    HWND statsWindow=nullptr;
    wchar_t statsText[512]=L"Waiting for HDR frame...";
    std::wstring lastStatsDisplay;
    constexpr int statsWindowWidth=720,statsWindowHeight=152;
    SceneGpuProfiler gpuProfiler;
    HWND gpuWindow=nullptr;
    wchar_t gpuText[2048]=L"Waiting for GPU timestamps...";
    while (running)
    {
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE))
        {
            if (msg.message == WM_QUIT) { running = false; exitCode = cfg.benchMode ? 10 : 0; break; }
#ifdef BENCH_STREAMLINE
            if(useSL&&(msg.message==WM_SYSCOMMAND||msg.message==WM_NCLBUTTONDOWN)){
                streamline.enableFG(false);
                resetTaaHistory=true;
            }
#endif
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        if (!running) break;
        if(winState.bridgePhaseEpoch && (GetTickCount64()>=winState.bridgePhaseDeadline ||
            IsIconic(hwnd) || (winState.needsResize &&
            (winState.pendingWidth!=winState.outputWidth||winState.pendingHeight!=winState.outputHeight)))){
            // A resized/minimized or expired window must never masquerade
            // as a complete phase-matched workload.
            winState.bridgePhaseEpoch=0;winState.bridgePhaseDeadline=0;
            SetEnvironmentVariableA("X36_BENCH_PHASE",nullptr);
        }
        // The interactive shortcut and bridge restart the same scene clocks
        // and histories without changing the preset, zoom or pause state.
        if (winState.sceneResetPending)
        {
            frameCount = 0;
            animTimeSec = prevAnimTimeSec = 0.0;
            QueryPerformanceCounter(&prevFrameTime);
            taaWriteIdx = 0;
            resetTaaHistory = true;
            shadowsValid = false;
            frozenFrameValid = false;
            freezeFailed = false;
            winState.freezeDirty = true;
            winState.sceneResetPending = false;
        }
#ifdef BENCH_STREAMLINE
        if(useSL&&IsIconic(hwnd)){streamline.enableFG(false);winState.fgActive=false;resetTaaHistory=true;Sleep(20);continue;}
        if(useSL&&winState.fullscreenPending){
            winState.fullscreenPending=false;
            if(winState.fullscreenTarget!=winState.isFullscreen){
                streamline.enableFG(false);
                context->core->idle();
                ToggleBorderlessFullscreen(hwnd,winState);
                RECT client={};GetClientRect(hwnd,&client);
                winState.pendingWidth=UINT(client.right-client.left);
                winState.pendingHeight=UINT(client.bottom-client.top);
                winState.needsResize=true;
                resetTaaHistory=true;
            }
        }
#endif

#ifdef BENCH_NATIVE_D3D12
        // Flip-model swap chains rotate actual resources, unlike D3D11's
        // logical buffer-zero RTV. Refresh the view before rendering each frame.
        {
            ComPtr<ID3D11Texture2D> active;
            if(FAILED(swapChain1->GetBuffer(0,BENCH_BUFFER_ARG(active)))){exitCode=6;break;}
            if(!bbRtv||bbRtv->resource.Get()!=active.Get()){
                bbRtv.Reset();if(FAILED(device->CreateRenderTargetView(active.Get(),nullptr,&bbRtv))){exitCode=6;break;}
            }
        }
#endif
        // J changes the actual rendered scene, not merely the cached display.
        // Never mix samples, TAA history or capture folders across stress states.
        if (cfg.referenceTest && winState.enableArtifactStress != lastArtifactStress)
        {
            lastArtifactStress = winState.enableArtifactStress;
            winState.referenceReady = false;
            winState.referenceCaptureRequested = false;
            winState.enableTaa = false;
            refCount = refTaaCount = 0;
            refCaptureIndex[0] = refCaptureIndex[1] = 0;
            refDir.clear(); // existing captures stay intact; next K starts a new session
            frameCount = 0;
            animTimeSec = 0.0;
            taaWriteIdx = 0;
            resetTaaHistory = true;
            shadowsValid = false;
            context->OMSetRenderTargets(0,nullptr,nullptr);
            ID3D11ShaderResourceView *nullViews[15]={};
            context->PSSetShaderResources(0,15,nullViews);
            if (!resetReferenceSums())
            {
                std::fprintf(stderr,"[Reference] Cannot allocate accumulation surfaces after stress toggle.\n");
                exitCode=62; break;
            }
            UpdateInteractiveTitle(hwnd,winState);
            std::printf("[Reference] Artifact stress %s; regenerating SSAA and TAA.\n",
                lastArtifactStress?"ON":"OFF");
        }

        if (cfg.referenceTest && winState.referenceReady)
        {
            // Frozen quality comparison: Present the selected input afresh
            // each frame so no ReShade effect is accumulated into the cache.
            if (IsIconic(hwnd)) { Sleep(20); continue; }
            ID3D11ShaderResourceView *nullViews[3]={};
            context->PSSetShaderResources(0,3,nullViews);
            context->OMSetRenderTargets(0,nullptr,nullptr);
            if (winState.referenceView==2)
            {
                D3D11_VIEWPORT vp={0,0,float(curW),float(curH),0,1};
                context->RSSetViewports(1,&vp);
                ID3D11RenderTargetView *out[]={bbRtv.Get()};
                context->OMSetRenderTargets(1,out,nullptr);
                context->OMSetBlendState(nullptr,nullptr,0xffffffff);
                context->OMSetDepthStencilState(dsDisabled.Get(),0);
                context->IASetInputLayout(nullptr);
                context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                context->RSSetState(rsSolidNone.Get());
                ID3D11Buffer *constants[]={cb.Get()};
                context->PSSetConstantBuffers(0,1,constants);
                ID3D11ShaderResourceView *inputs[]={refCacheSrv[0].Get(),refCacheSrv[1].Get()};
                context->PSSetShaderResources(0,2,inputs);
                context->VSSetShader(vsFs.Get(),nullptr,0);
                context->PSSetShader(psRefDiff.Get(),nullptr,0);
                context->Draw(3,0);
                context->PSSetShaderResources(0,2,nullViews);
                context->OMSetRenderTargets(0,nullptr,nullptr);
            }
            else
            {
                ComPtr<ID3D11Texture2D> back;
                if (FAILED(swapChain1->GetBuffer(0, BENCH_BUFFER_ARG(back)))) { exitCode=64; break; }
                context->CopyResource(back.Get(),refCache[winState.referenceView].Get());
            }
            std::string capturePath;
            if (winState.referenceCaptureRequested)
            {
                winState.referenceCaptureRequested=false;
                if (winState.referenceView==0 || winState.referenceView==1)
                {
                    if (refDir.empty())
                    {
                        refDir=ReferenceDirectory();
                        auto writeInputs=[&]() -> bool {
                            if (refDir.empty()) return false;
                            if (!SaveReferenceNative(device.Get(),context.Get(),refCache[0].Get(),modeId,refDir+"\\reference.hdrraw") ||
                                !SaveReferenceNative(device.Get(),context.Get(),refCache[1].Get(),modeId,refDir+"\\taa.hdrraw")) return false;
                    FILE *meta=nullptr;
                    const std::string metaPath=refDir+"\\manifest.json";
                    if (fopen_s(&meta,metaPath.c_str(),"wb")!=0 || !meta) return false;
                    const int wrote=std::fprintf(meta,"{\n  \"width\": %u, \"height\": %u, \"mode\": \"%s\",\n  \"peak_nits\": %.9g, \"ssaa_samples\": %u, \"taa_frames\": %u,\n  \"lighting\": \"%s\", \"animation_time\": 0, \"camera\": \"static\", \"ao\": false, \"bloom\": false, \"balloons\": %s,\n  \"artifact_stress\": %s\n}\n",
                        curW,curH,cfg.mode.c_str(),cfg.peakNits,cfg.ssaaSamples,refTaaFrames,
                        winState.lightingMode==1?"daylight":winState.lightingMode==2?"night":"sunset",
                        winState.enableBalloons?"true":"false",winState.enableArtifactStress?"true":"false");
                    const int closed=std::fclose(meta);
                    if (wrote<0 || closed!=0) return false;

                            return true;
                        };
                        if (!writeInputs())
                        {
                            std::fprintf(stderr,"[Reference] Cannot save capture inputs/manifest.\n");
                            if (!refDir.empty()) {
                                DeleteFileA((refDir+"\\reference.hdrraw").c_str());
                                DeleteFileA((refDir+"\\taa.hdrraw").c_str());
                                DeleteFileA((refDir+"\\manifest.json").c_str());
                                RemoveDirectoryA(refDir.c_str());
                            }
                            refDir.clear();
                            continue;
                        }
                    }
                    const int view=winState.referenceView;
                    char name[64]; std::snprintf(name,sizeof(name),"%s_%03u.hdrraw",
                        view==0?"result_reference":"result_taa",++refCaptureIndex[view]);
                    capturePath=refDir+"\\"+name;
                    SetEnvironmentVariableA("SHADER_BENCH_REFERENCE_CAPTURE",capturePath.c_str());
                }
            }
            swapChain1->Present(0,0);
            if (!capturePath.empty())
            {
                SetEnvironmentVariableA("SHADER_BENCH_REFERENCE_CAPTURE",nullptr);
                if (FileExists(capturePath)) std::printf("[Reference] Captured post-ReShade: %s\n",capturePath.c_str());
                else std::fprintf(stderr,"[Reference] Capture not produced. Check add-on loaded, shader compilation, and ReShade.log.\n");
            }
            Sleep(8);
            continue;
        }
        const bool refAccumulating=cfg.referenceTest && refCount<cfg.ssaaSamples;

        if (!cfg.benchMode && winState.titleDirty)
        {
            winState.titleDirty = false;
            if (winState.enableBalloons != lastBalloons) { lastBalloons = winState.enableBalloons; resetTaaHistory = true; }
            if (winState.enableArtifactStress != lastArtifactStress) { lastArtifactStress = winState.enableArtifactStress; resetTaaHistory = true; }
            UpdateInteractiveTitle(hwnd, winState);
            if (winState.lightingMode != lastLightingMode) { lastLightingMode = winState.lightingMode; resetTaaHistory = true; }
            if (winState.cameraMode   != lastCameraMode)   { lastCameraMode   = winState.cameraMode;   resetTaaHistory = true; }
        }

        if (!cfg.benchMode && !cfg.referenceTest && winState.needsResize && !IsIconic(hwnd))
        {
            winState.needsResize = false;
            // WM_SIZE is also sent on restore, even for an unchanged client
            // size. Do not recreate the swap chain, TAA history or frozen
            // image unless the actual render dimensions have changed.
            if (winState.pendingWidth != (useSL?displayW:curW) || winState.pendingHeight != (useSL?displayH:curH))
            {
#ifdef BENCH_STREAMLINE
                if(useSL){streamline.enableFG(false);context->core->idle();}
#endif
                context->OMSetRenderTargets(0, nullptr, nullptr);
                ID3D11ShaderResourceView *nullSrvs[16] = {};
                context->PSSetShaderResources(0, 16, nullSrvs);
                bbRtv.Reset();
                HRESULT hr = swapChain1->ResizeBuffers(0, winState.pendingWidth, winState.pendingHeight, DXGI_FORMAT_UNKNOWN, scFlags);
                if (SUCCEEDED(hr))
                {
                    winState.freezeDirty = true;
                    frozenFrameValid = false;
                    frozenFrame.Reset();
                    if (swapChain3){
                        const HRESULT colorResult=swapChain3->SetColorSpace1(colorSpace);
                        if(cfg.nativeReShade&&FAILED(colorResult))
                            throw std::runtime_error("Native ReShade resize: HDR color space rejected");
                    }
#ifdef BENCH_NATIVE_D3D12
                    if(cfg.nativeReShade)
                        swapChain1->nativeReShade.initialize(context->core->queue.Get(),swapChain3.Get(),colorSpace);
#endif
                    UINT rw=winState.pendingWidth,rh=winState.pendingHeight;
#ifdef BENCH_STREAMLINE
                    if(useSL){
                        displayW=rw;displayH=rh;
                        streamline.resize(displayW,displayH,rw,rh);
                        // No root-signature rebuild: the same DLSS quality
                        // mode uses the original mip bias, and cached PSOs
                        // must retain the root signature they were built for.
                        taaWriteIdx=0;shadowsValid=false;
                        std::printf("[BenchmarkHost] Resized output %ux%u, internal %ux%u.\n",displayW,displayH,rw,rh);
                    }
#endif
                    if (!createTargets(rw,rh))
                    {
                        std::fprintf(stderr, "[BenchmarkHost] Failed to recreate render targets after resize.\n");
                        exitCode = 6;
                        break;
                    }
                    winState.renderWidth=curW;winState.renderHeight=curH;
                    winState.outputWidth=useSL?displayW:curW;winState.outputHeight=useSL?displayH:curH;
                    winState.renderedFrame=false;
                }
                else
                {
                    // A failed resize must not discard the old snapshot or
                    // leave the renderer without a back-buffer RTV.
                    std::fprintf(stderr, "[BenchmarkHost] ResizeBuffers failed (0x%08lX).\n", static_cast<unsigned long>(hr));
                    if(useSL||cfg.nativeReShade){exitCode=6;break;}
                    ComPtr<ID3D11Texture2D> bb;
                    if (FAILED(swapChain1->GetBuffer(0, BENCH_BUFFER_ARG(bb))) ||
                        FAILED(device->CreateRenderTargetView(bb.Get(), nullptr, &bbRtv)))
                    {
                        exitCode = 6;
                        break;
                    }
                }
            }
        }

        // Diagnostics and ReShade setting changes deliberately do not invalidate
        // the cached image. Scene controls and resize create a new snapshot.
        if (!cfg.benchMode && !cfg.referenceTest && (winState.freezeDirty || !winState.paused))
        {
            if(useSL&&winState.freezeDirty)resetTaaHistory=true;
            frozenFrameValid = false;
            freezeFailed = false;
            winState.freezeDirty = false;
            if (!winState.paused) frozenFrame.Reset();
        }

        if (cfg.benchMode && FileExists(cfg.doneFile)) { exitCode = 0; break; }
        if (cfg.timeoutSec > 0 && (GetTickCount64() - startTick) > static_cast<ULONGLONG>(cfg.timeoutSec) * 1000ULL) { exitCode = 11; break; }

        if(sceneSync.Valid())
        {
            LONG requested=sceneSync.Requested();
            if(requested!=sceneEpoch)
            {
                sceneEpoch=requested;
                frameCount=0;
                animTimeSec=0.0;
                taaWriteIdx=0;
                resetTaaHistory=true;
                shadowsValid=false;
                std::printf("[BenchmarkHost] Scene reset for benchmark case %ld\n",sceneEpoch);
            }
            // Publish the index before rendering. The add-on reads it during
            // effect callbacks inside Present, never from wall-clock timing.
            sceneSync.Publish(sceneEpoch,static_cast<LONG>(frameCount));
        }

        // The addon crops the finished image, not the DLSS input. FG must
        // not interpolate between a cropped and an uncropped frame, so
        // suspend it throughout inspection and the first unzoomed present.
        inspection_zoom::View inspectionView;
        const bool inspectionActive=useSL&&!cfg.benchMode&&inspection_zoom::ReadView(inspectionView);
        const bool inspectionSuspendsFG=inspectionActive||inspectionWasActive;
#ifdef BENCH_STREAMLINE
        if(useSL){
            if(inspectionSuspendsFG)streamline.enableFG(false);
            streamline.begin();
        }
#endif
        LARGE_INTEGER curQpc = {};
        QueryPerformanceCounter(&curQpc);
        double realDt = std::min(0.1, std::max(0.0, static_cast<double>(curQpc.QuadPart - prevFrameTime.QuadPart) / qpcFreq.QuadPart));
        prevFrameTime = curQpc;
        if (!winState.paused)
        {
            if (cfg.benchMode || winState.bridgePhaseEpoch) animTimeSec = static_cast<double>(frameCount) * benchDt;
            // Frame zero is the exact starting pose, even if preparing it
            // took time after the reset request.
            else if (frameCount != 0) animTimeSec += cfg.fixedSceneStep ? benchDt : realDt;
        }
#ifdef BENCH_NATIVE_D3D12
        const int activeRtMode = (rtEngine.ready() && !cfg.referenceTest && !winState.patterns) ? winState.rtMode : 0;
        if (activeRtMode != lastRtMode) {
            lastRtMode = activeRtMode;
            resetTaaHistory = true;
        }
#endif
        if (lastTaaEnabled != winState.enableTaa)
        {
            resetTaaHistory = true;
            lastTaaEnabled = winState.enableTaa;
        }

        // A normal pause of an already-rendered scene captures immediately.
        // When a real resize, startup or scene change has reset TAA, wait
        // for history to accumulate before locking the new image.
        if (!cfg.benchMode)
        {
            if (!winState.paused || !winState.enableTaa)
                freezeTaaWarmup = 0;
            else if (resetTaaHistory)
                freezeTaaWarmup = 40;
        }

        Vec3 sunDir, sunCol, zenith, horizon, fogCol;
        if (winState.lightingMode == 1)
        {
            // Daylight: visible right above the central mountain saddle (yaw -4.0 deg, elev 22.0 deg)
            sunDir  = Normalize({ -0.065f, 0.375f, 0.925f });
            sunCol  = { 1120.0f, 1020.0f, 860.0f };
            zenith  = { 68.0f, 148.0f, 340.0f };
            horizon = { 210.0f, 260.0f, 340.0f };
            fogCol  = { 150.0f, 195.0f, 265.0f };
        }
        else if (winState.lightingMode == 2)
        {
            // Night: luminous moon framed in the central mountain pass (yaw -6.0 deg, elev 19.8 deg)
            sunDir  = Normalize({ -0.098f, 0.339f, 0.936f });
            sunCol  = { 120.0f, 155.0f, 235.0f };
            zenith  = { 0.4f, 1.0f, 3.0f };
            horizon = { 2.8f, 5.2f, 10.5f };
            fogCol  = { 2.2f, 3.8f, 7.5f };
        }
        else
        {
            // Sunset (default): dramatic sun visible dead-center between the twin mountain peaks (yaw -5.5 deg, elev 18.8 deg)
            sunDir  = Normalize({ -0.091f, 0.322f, 0.942f });
            sunCol  = { 1150.0f, 575.0f, 195.0f };
            zenith  = { 18.0f, 48.0f, 138.0f };
            horizon = { 310.0f, 145.0f, 58.0f };
            fogCol  = { 145.0f, 85.0f, 54.0f };
        }

        if(cfg.twilight) sunDir=Normalize({-.45f,.055f,1});
        if(cfg.twilightPreview)animTimeSec=1.0; // First sustained burn
        const float zn = 0.35f, zf = 280.0f;
        Vec3 eye, lookAt;
        if(cfg.twilight) twilight::camera(winState.cameraMode,float(animTimeSec),eye,lookAt);
        else ComputeCamera(winState.cameraMode, static_cast<float>(animTimeSec), eye, lookAt);
        float aspect = static_cast<float>(curW) / std::max(1.0f, static_cast<float>(curH));
        Mat4 view = LookAtLH(eye, lookAt, { 0.0f, 1.0f, 0.0f });
        const float cameraFovY=cfg.twilight ? 2.f*std::atan(432.f/twilight::focal) : 1.f;
        Mat4 projNoJit = PerspectiveFovLH(cameraFovY, aspect, zn, zf);
        Mat4 vpNoJit = MulMat(view, projNoJit);

        float jitX = 0.0f, jitY = 0.0f;
        if (refAccumulating)
        {
            // Centered regular subpixel grid, equal weights and no TAA history.
            jitX=((float(refCount%refGrid)+0.5f)/float(refGrid)-0.5f)*(2.0f/float(curW));
            jitY=((float(refCount/refGrid)+0.5f)/float(refGrid)-0.5f)*(2.0f/float(curH));
        }
        else if (winState.enableTaa)
        {
            const float *h = kHalton[(cfg.referenceTest ? refTaaCount : frameCount) & 7u];
            jitX = (h[0] - 0.5f) * (2.0f / static_cast<float>(curW));
            jitY = (h[1] - 0.5f) * (2.0f / static_cast<float>(curH));
        }
        Mat4 projJit = PerspectiveFovLH(cameraFovY, aspect, zn, zf, jitX, jitY);
        Mat4 vpJit = MulMat(view, projJit);
        if (resetTaaHistory) prevViewProjNoJit = vpNoJit;

        Vec3 sunWorld = eye + sunDir * 200.0f;
        float scX = sunWorld.x * vpNoJit.m[0][0] + sunWorld.y * vpNoJit.m[1][0] + sunWorld.z * vpNoJit.m[2][0] + vpNoJit.m[3][0];
        float scY = sunWorld.x * vpNoJit.m[0][1] + sunWorld.y * vpNoJit.m[1][1] + sunWorld.z * vpNoJit.m[2][1] + vpNoJit.m[3][1];
        float scW = sunWorld.x * vpNoJit.m[0][3] + sunWorld.y * vpNoJit.m[1][3] + sunWorld.z * vpNoJit.m[2][3] + vpNoJit.m[3][3];
        float sunU = (scW > 0.1f) ? (scX / scW) * 0.5f + 0.5f : 0.5f;
        float sunV = (scW > 0.1f) ? 0.5f - (scY / scW) * 0.5f : 0.5f;
        float sunScreenVis = (winState.lightingMode == 2) ? 0.0f : SmoothstepF(0.25f, 0.78f, Dot(Normalize(lookAt - eye), sunDir));

        Vec3 c0Center = cfg.twilight ? Vec3{4,3,18} : Vec3{-2,3.5f,-6};
        Mat4 lightVPNear = MulMat(LookAtLH(c0Center + sunDir * 85.0f, c0Center, { 0, 1, 0 }), OrthoLH(46.0f, 46.0f, 10.0f, 170.0f));
        // Cascade 1 covers the full 290m mountain amphitheater (z=-45..225) so distant peaks cast real shadows on all foothills & far trees!
        Vec3 c1Center = { 0.0f, 18.0f, 90.0f };
        Mat4 lightVPFar  = MulMat(LookAtLH(c1Center + sunDir * 220.0f, c1Center, { 0, 1, 0 }), OrthoLH(290.0f, 290.0f, 10.0f, 460.0f));

        FrameCB fcb = {};
        fcb.viewProj          = vpJit;
        fcb.invViewProj       = InvertMat4(vpJit);
        fcb.viewProjNoJit     = vpNoJit;
        fcb.prevViewProjNoJit = prevViewProjNoJit;
        fcb.lightViewProjNear = lightVPNear;
        fcb.lightViewProjFar  = lightVPFar;
        fcb.temporalParams[0]=float(resetTaaHistory?animTimeSec:prevAnimTimeSec);
        // Keep the stationary interactive stress rig's coverage independent
        // of the Halton phase. Preserve raw jitter for reference/benchmark
        // sampling, moving-camera tests, and explicit raw mode.
        // Default to the original single jittered ray every rendered frame.
        // Fixed supersampling would hide the very aliasing/fireflies the rig
        // is meant to expose. Only opt-in interactive inspection uses it.
        fcb.temporalParams[1]=(cfg.stableArtifactStress && winState.enableArtifactStress && winState.cameraMode==1 &&
            winState.enableTaa && !cfg.referenceTest && !cfg.benchMode)?1.0f:0.0f;
        fcb.temporalParams[2]=jitX;
        fcb.temporalParams[3]=jitY;
        fcb.camPos[0] = eye.x; fcb.camPos[1] = eye.y; fcb.camPos[2] = eye.z; fcb.camPos[3] = static_cast<float>(animTimeSec);
        fcb.sunDir[0] = sunDir.x; fcb.sunDir[1] = sunDir.y; fcb.sunDir[2] = sunDir.z; fcb.sunDir[3] = static_cast<float>(winState.lightingMode);
        fcb.sunColorNits[0] = sunCol.x; fcb.sunColorNits[1] = sunCol.y; fcb.sunColorNits[2] = sunCol.z; fcb.sunColorNits[3] = static_cast<float>(modeId);
        fcb.zenithNits[0]   = zenith.x; fcb.zenithNits[1]   = zenith.y; fcb.zenithNits[2]   = zenith.z; fcb.zenithNits[3]   = winState.enableTaa ? 1.0f : 0.0f;
        fcb.horizonNits[0]  = horizon.x; fcb.horizonNits[1] = horizon.y; fcb.horizonNits[2] = horizon.z; fcb.horizonNits[3] = winState.enableBloom ? 1.0f : 0.0f;
        fcb.fogNits[0]      = fogCol.x; fcb.fogNits[1]      = fogCol.y; fcb.fogNits[2]      = fogCol.z; fcb.fogNits[3]      = resetTaaHistory ? 1.0f : 0.0f;
        fcb.screenParams[0] = static_cast<float>(curW); fcb.screenParams[1] = static_cast<float>(curH);
        fcb.screenParams[2] = 1.0f / curW; fcb.screenParams[3] = 1.0f / curH;
        fcb.jitterParams[2] = winState.enableArtifactStress ? 1.0f : 0.0f; // pre-TAA artifact stress rig
        fcb.jitterParams[3] = sunScreenVis;
        fcb.sunScreen[0] = sunU; fcb.sunScreen[1] = sunV; fcb.sunScreen[2] = zn; fcb.sunScreen[3] = zf;
#ifdef BENCH_NATIVE_D3D12
        const bool rtActive = activeRtMode > 0;
        gpuProfiler.SetRtMode(activeRtMode);
#else
        const bool rtActive = false;
#endif
        fcb.extraParams[0] = rtActive ? 2.0f : (winState.enableAo ? 1.0f : 0.0f);
        fcb.extraParams[1] = winState.enableTaa ? static_cast<float>((cfg.referenceTest ? refTaaCount : frameCount) & 63u) : 0.0f;
        fcb.extraParams[2] = 0.0f;
        fcb.extraParams[3] = cfg.peakNits;
        fcb.testParams[0] = winState.patterns ? 1.0f : 0.0f;
        fcb.testParams[2] = cfg.twilight ? 1.0f : 0.0f;
        fcb.testParams[1] = std::memcmp(&vpNoJit,&prevViewProjNoJit,sizeof(Mat4))==0 ? 1.0f : 0.0f;
        if (refAccumulating) fcb.testParams[3]=1.0f/float(cfg.ssaaSamples);
        else if(useSL&&cfg.legacyCloudMotion)fcb.testParams[3]=1.0f;
#ifdef BENCH_STREAMLINE
        if(useSL){
            auto mat=[](const Mat4& m){sl::float4x4 out;for(unsigned i=0;i<4;i++)out[i]=sl::float4(m.m[i][0],m.m[i][1],m.m[i][2],m.m[i][3]);return out;};
            sl::Constants c{};
            c.cameraViewToClip=mat(projNoJit);c.clipToCameraView=mat(InvertMat4(projNoJit));
            const Mat4 clipPrev=MulMat(InvertMat4(vpNoJit),prevViewProjNoJit);
            c.clipToPrevClip=mat(clipPrev);c.prevClipToClip=mat(InvertMat4(clipPrev));
            c.jitterOffset={jitX*curW*.5f,-jitY*curH*.5f};c.mvecScale={1,1};c.cameraPinholeOffset={0,0};
            c.cameraPos={eye.x,eye.y,eye.z};
            c.cameraRight={view.m[0][0],view.m[1][0],view.m[2][0]};
            c.cameraUp={view.m[0][1],view.m[1][1],view.m[2][1]};
            c.cameraFwd={view.m[0][2],view.m[1][2],view.m[2][2]};
            c.cameraNear=zn;c.cameraFar=zf;c.cameraFOV=cameraFovY;c.cameraAspectRatio=aspect;
            c.depthInverted=sl::Boolean::eFalse;c.cameraMotionIncluded=sl::Boolean::eTrue;
            c.motionVectors3D=sl::Boolean::eFalse;c.motionVectorsJittered=sl::Boolean::eFalse;
            c.reset=resetTaaHistory?sl::Boolean::eTrue:sl::Boolean::eFalse;
            streamline.constants(c);
            streamline.marker(sl::PCLMarker::eSimulationEnd);
            streamline.marker(sl::PCLMarker::eRenderSubmitStart);
        }
#endif
        uploadCB(fcb);


        ID3D11Buffer *cbs[1] = { cb.Get() };
        ID3D11SamplerState *samps[3] = { sampAniso.Get(), sampLinear.Get(), sampShadow.Get() };
        ID3D11ShaderResourceView *nullSrvs[16] = {};
        context->VSSetConstantBuffers(0, 1, cbs);
        context->PSSetConstantBuffers(0, 1, cbs);
        context->PSSetSamplers(0, 3, samps);
        context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

        const auto receivers=MakeCullPlanes(vpNoJit,2.f/curW,2.f/curH);
        const DrawVolume cameraVolume{MakeCullPlanes(vpJit)};
        const DrawVolume nearVolume{MakeCullPlanes(lightVPNear),&receivers,sunDir};
        const DrawVolume farVolume{MakeCullPlanes(lightVPFar),&receivers,sunDir,&lightVPNear};
        auto drawInstances=[&](const DrawVolume& volume,const auto& instances,const auto& bounds,
                               auto& visible,ID3D11Buffer* mesh,UINT vertexStride,ID3D11Buffer* indices,
                               UINT indexCount,ID3D11Buffer* original,ID3D11Buffer* filtered) {
            visible.clear();
            for(size_t i=0;i<instances.size();++i)
                if(volume.visible(bounds[i].center,{},bounds[i].radius)) visible.push_back(instances[i]);
            if(visible.empty()) return;
            UINT count=UINT(instances.size());
            ID3D11Buffer *vbs[2]={mesh,original};
            if(filtered && visible.size()!=instances.size()) {
                D3D11_MAPPED_SUBRESOURCE mapped={};
                if(SUCCEEDED(context->Map(filtered,0,D3D11_MAP_WRITE_DISCARD,0,&mapped))) {
                    std::memcpy(mapped.pData,visible.data(),visible.size()*sizeof(instances[0]));
                    context->Unmap(filtered,0);
                    vbs[1]=filtered;
                    count=UINT(visible.size());
                }
            }
            UINT strides[2]={vertexStride,sizeof(instances[0])},offs[2]={0,0};
            context->IASetVertexBuffers(0,2,vbs,strides,offs);
            context->IASetIndexBuffer(indices,DXGI_FORMAT_R32_UINT,0);
            context->DrawIndexedInstanced(indexCount,count,0,0,0);
        };
        auto drawCulledTrees=[&](const DrawVolume& volume) {
            drawInstances(volume,inst.broadHero,heroSpheres,visibleTrees,vbBH.Get(),sizeof(TreeVertex),
                          ibBH.Get(),UINT(bhI.size()),vbBHI.Get(),vbHeroVisible.Get());
            drawInstances(volume,inst.broadFar,farSpheres,visibleTrees,vbBF.Get(),sizeof(TreeVertex),
                          ibBF.Get(),UINT(bfI.size()),vbBFI.Get(),vbFarVisible.Get());
        };
        auto drawRocks=[&](const DrawVolume& volume) {
            context->IASetInputLayout(ilBld.Get());
            context->VSSetShader(volume.receivers?vsBldSh.Get():vsBld.Get(),nullptr,0);
            context->PSSetShader(volume.receivers?nullptr:psBld.Get(),nullptr,0);
            drawInstances(volume,inst.boulders,rockSpheres,visibleRocks,vbBld.Get(),sizeof(BoulderVertex),
                          ibBld.Get(),UINT(bldI.size()),vbBldI.Get(),vbRockVisible.Get());
        };
        auto drawTerrain=[&](const DrawVolume& volume){
            DrawVisibleRanges(context.Get(),terrainBlocks,volume);
        };
        auto drawTiles=[&](UINT indexCount,const std::vector<DrawRange>& tiles,const DrawVolume& volume){
            DrawVisibleRanges(context.Get(),tiles,volume,indexCount);
        };
        auto drawFlowers=[&](bool shadow,const DrawVolume& volume){
            context->IASetInputLayout(ilFlower.Get());
            context->VSSetShader(shadow?vsFlowerSh.Get():vsFlower.Get(),nullptr,0);
            context->PSSetShader(shadow?nullptr:psFlower.Get(),nullptr,0);
            for(int f=0;f<3;++f){
                UINT count=static_cast<UINT>(inst.flowers[f].size());
                if(!count)continue;
                UINT strides[2]={sizeof(GrassVertex),sizeof(GrassInstance)},offs[2]={0,0};
                ID3D11Buffer *buffers[2]={vbFlower[f].Get(),vbFlowerInst[f].Get()};
                context->IASetVertexBuffers(0,2,buffers,strides,offs);
                context->IASetIndexBuffer(ibFlower[f].Get(),DXGI_FORMAT_R32_UINT,0);
                drawTiles(flowerIndexCount[f],flowerTiles[f],volume);
            }
        };

        auto drawGrassShadows=[&](const DrawVolume& volume,bool nearCascade) {
            UINT strides[2]={sizeof(GrassVertex),sizeof(GrassInstance)},offs[2]={0,0};
            context->RSSetState(rsShadowFoliage.Get());
            context->IASetInputLayout(ilGrass.Get());
            context->VSSetShader(vsGrassSh.Get(),nullptr,0);
            if(nearCascade) {
                ID3D11Buffer *blades[2]={vbNG.Get(),vbNGI.Get()};
                context->IASetVertexBuffers(0,2,blades,strides,offs);
                context->IASetIndexBuffer(ibNG.Get(),DXGI_FORMAT_R32_UINT,0);
                context->PSSetShader(nullptr,nullptr,0);
                drawTiles(static_cast<UINT>(ngI.size()),nearGrassTiles,volume);
            }
            ID3D11ShaderResourceView *mask=tex.grassCardAlb.Get();
            context->PSSetShaderResources(10,1,&mask);
            context->PSSetShader(psGrassSh.Get(),nullptr,0);
            context->IASetIndexBuffer(ibMG.Get(),DXGI_FORMAT_R32_UINT,0);
            if(vbCardShadows) {
                ID3D11Buffer *sorted[2]={vbMG.Get(),vbCardShadows.Get()};
                context->IASetVertexBuffers(0,2,sorted,strides,offs);
                drawTiles(UINT(mgI.size()),cardShadowTiles,volume);
                return;
            }
            ID3D11Buffer *cards[2]={vbMG.Get(),vbMGI.Get()};
            context->IASetVertexBuffers(0,2,cards,strides,offs);
            drawTiles(static_cast<UINT>(mgI.size()),midGrassTiles,volume);
            cards[1]=vbFGI.Get();
            context->IASetVertexBuffers(0,2,cards,strides,offs);
            drawTiles(static_cast<UINT>(mgI.size()),farGrassTiles,volume);
        };

        gpuProfiler.SetEnabled(winState.gpuProfile,device.Get());
        auto drawAo=[&](){
                ID3D11RenderTargetView *aoOut0[1] = { aoRtv[0].Get() };
                context->OMSetRenderTargets(1, aoOut0, nullptr);
                ID3D11ShaderResourceView *aoIn0[3] = { nullptr, nullptr, depthSrv.Get() };
                context->PSSetShaderResources(0, 3, aoIn0);
                context->PSSetShader(psAo.Get(), nullptr, 0);
                context->Draw(3, 0);
                context->PSSetShaderResources(0, 3, nullSrvs);

                ID3D11RenderTargetView *aoOut1[1] = { aoRtv[1].Get() };
                context->OMSetRenderTargets(1, aoOut1, nullptr);
                ID3D11ShaderResourceView *aoIn1[3] = { aoSrv[0].Get(), nullptr, depthSrv.Get() };
                context->PSSetShaderResources(0, 3, aoIn1);
                context->PSSetShader(psAoBlur.Get(), nullptr, 0);
                context->Draw(3, 0);
                context->PSSetShaderResources(0, 3, nullSrvs);
        };
        gpuProfiler.Begin(context.Get());
        if(cfg.twilight){
            const float zero[4]={},one[4]={1,1,1,1};
            const UINT solids=winState.enableBalloons?duskSky:duskBalloon;
            UINT stride=sizeof(TerrainVertex),offset=0;
            ID3D11Buffer* vb=vbTer.Get();
            context->IASetInputLayout(ilTer.Get());
            context->IASetVertexBuffers(0,1,&vb,&stride,&offset);
            context->IASetIndexBuffer(ibTer.Get(),DXGI_FORMAT_R32_UINT,0);
            context->OMSetBlendState(nullptr,nullptr,0xffffffff);
            context->OMSetDepthStencilState(dsDefault.Get(),0);
            context->PSSetShaderResources(0,16,nullSrvs);
            // Static low sun. Reuse the caster map while the rig moves.
            if(!shadowsValid || lastTwilightBalloon!=winState.enableBalloons){
                D3D11_VIEWPORT shadowViewport={0,0,float(kShadowNear),float(kShadowNear),0,1};
                context->RSSetViewports(1,&shadowViewport);
                context->RSSetState(rsShadowNear.Get());
                context->OMSetRenderTargets(0,nullptr,shDsvNear.Get());
                context->ClearDepthStencilView(shDsvNear.Get(),D3D11_CLEAR_DEPTH,1.f,0);
                context->VSSetShader(vsTerSh.Get(),nullptr,0);
                context->PSSetShader(nullptr,nullptr,0);
                context->DrawIndexed(solids,0,0);
                shadowsValid=true;
                lastTwilightBalloon=winState.enableBalloons;
            }
            gpuProfiler.EndPass(context.Get(),SceneGpuProfiler::NearShadow);
            gpuProfiler.EndPass(context.Get(),SceneGpuProfiler::FarShadow);
            D3D11_VIEWPORT viewport={0,0,float(curW),float(curH),0,1};
            context->RSSetViewports(1,&viewport);
            context->RSSetState(rsSolidNone.Get());
            ID3D11ShaderResourceView* materials[]={tex.grassAlb.Get(),tex.grassNrm.Get(),
                tex.rockAlb.Get(),tex.rockNrm.Get(),tex.barkAlb.Get(),tex.barkNrm.Get(),
                tex.singleLeafAlb.Get(),tex.singleLeafNrm.Get(),tex.coniferAlb.Get(),tex.coniferNrm.Get(),
                tex.grassCardAlb.Get(),tex.grassCardNrm.Get(),shSrvNear.Get()};
            context->VSSetShader(vsTer.Get(),nullptr,0);
            context->PSSetShader(psTer.Get(),nullptr,0);
            // Mirror world Y before projection. Render the same meshes and
            // lights from below lake level, omitting the water itself.
            FrameCB reflected=fcb;
            for(int j=0;j<4;j++)reflected.viewProj.m[1][j]*=-1.f;
            reflected.camPos[1]=-eye.y;
            uploadCB(reflected);
            ID3D11RenderTargetView* mirror[]={directRtv.Get(),motionRtv.Get(),slDepthRtv.Get()};
            context->OMSetRenderTargets(useSL?3:1,mirror,depthDsv.Get());
            context->ClearRenderTargetView(mirror[0],zero);
            context->ClearDepthStencilView(depthDsv.Get(),D3D11_CLEAR_DEPTH,1.f,0);
            context->PSSetShaderResources(0,13,materials);
            context->DrawIndexed(solids,0,0);
            context->DrawIndexed(duskLake-duskSky,duskSky,0);
            gpuProfiler.EndPass(context.Get(),SceneGpuProfiler::TerrainRock);
            uploadCB(fcb);
            ID3D11RenderTargetView* outputs[]={winState.enableAo?ambientRtv.Get():sceneRtv.Get(),motionRtv.Get(),slDepthRtv.Get()};
            context->OMSetRenderTargets(useSL?3:1,outputs,depthDsv.Get());
            context->ClearRenderTargetView(outputs[0],zero);
            context->ClearDepthStencilView(depthDsv.Get(),D3D11_CLEAR_DEPTH,1.f,0);
            if(useSL){
                context->ClearRenderTargetView(motionRtv.Get(),zero);
                context->ClearRenderTargetView(slDepthRtv.Get(),one);
            }
            if(refAccumulating)context->ClearRenderTargetView(aoRtv[0].Get(),zero);
            context->DrawIndexed(solids,0,0);
            gpuProfiler.EndPass(context.Get(),SceneGpuProfiler::Trees);
            gpuProfiler.EndPass(context.Get(),SceneGpuProfiler::Grass);
            gpuProfiler.EndPass(context.Get(),SceneGpuProfiler::Flowers);
            if(winState.enableAo){
                context->OMSetDepthStencilState(dsDisabled.Get(),0);
                context->IASetInputLayout(nullptr);
                context->VSSetShader(vsFs.Get(),nullptr,0);
                drawAo();
            }
            gpuProfiler.EndPass(context.Get(),SceneGpuProfiler::AO);
            if(winState.enableAo){
                outputs[0]=sceneRtv.Get();
                context->OMSetRenderTargets(1,outputs,nullptr);
                ID3D11ShaderResourceView* aoInputs[]={nullptr,ambientSrv.Get(),nullptr,aoSrv[1].Get()};
                context->PSSetShaderResources(0,4,aoInputs);
                context->PSSetShader(psComp.Get(),nullptr,0);
                context->Draw(3,0);
                context->PSSetShaderResources(0,13,materials);
                context->OMSetDepthStencilState(dsDefault.Get(),0);
                context->OMSetRenderTargets(useSL?3:1,outputs,depthDsv.Get());
                context->IASetInputLayout(ilTer.Get());
                context->VSSetShader(vsTer.Get(),nullptr,0);
                context->PSSetShader(psTer.Get(),nullptr,0);
            }
            gpuProfiler.EndPass(context.Get(),SceneGpuProfiler::Composite);
            context->DrawIndexed(duskLake-duskSky,duskSky,0);
            gpuProfiler.EndPass(context.Get(),SceneGpuProfiler::Sky);
            ID3D11ShaderResourceView* reflection=directSrv.Get();
            context->PSSetShaderResources(15,1,&reflection);
            context->DrawIndexed(UINT(terI.size())-duskLake,duskLake,0);
        } else {
        if(!shadowsValid || shadowTime!=fcb.camPos[3] || shadowLighting!=winState.lightingMode ||
           std::memcmp(&shadowView,&vpNoJit,sizeof(Mat4))!=0)
        {
            // --- PASS 1a: 4096x4096 CASCADE 0 SHADOW MAP (Terrain + Boulders + 1.2M Swaying Grass Blades + Real 3D Leaf Trees!) ---
            context->PSSetShaderResources(0, 15, nullSrvs);
            context->OMSetRenderTargets(0, nullptr, shDsvNear.Get());
            context->ClearDepthStencilView(shDsvNear.Get(), D3D11_CLEAR_DEPTH, 1.0f, 0);
            D3D11_VIEWPORT vpSh0 = { 0.0f, 0.0f, (float)kShadowNear, (float)kShadowNear, 0.0f, 1.0f };
            context->RSSetViewports(1, &vpSh0);
            context->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFF);
            context->OMSetDepthStencilState(dsDefault.Get(), 0);
            context->RSSetState(rsShadowNear.Get());
    
            {
                UINT stride = sizeof(TerrainVertex), off = 0; ID3D11Buffer *vb = vbTer.Get();
                context->IASetInputLayout(ilTer.Get()); context->IASetVertexBuffers(0, 1, &vb, &stride, &off);
                context->IASetIndexBuffer(ibTer.Get(), DXGI_FORMAT_R32_UINT, 0);
                context->VSSetShader(vsTerSh.Get(), nullptr, 0); context->PSSetShader(nullptr, nullptr, 0);
                drawTerrain(nearVolume);
            }
            drawRocks(nearVolume);
            {
                ID3D11ShaderResourceView *shLeaf[1] = { tex.singleLeafAlb.Get() };
                ID3D11ShaderResourceView *shConif[1] = { tex.coniferAlb.Get() };
                context->PSSetShaderResources(6, 1, shLeaf); context->PSSetShaderResources(8, 1, shConif);
                context->RSSetState(rsShadowFoliage.Get());
                context->IASetInputLayout(ilTree.Get());
                context->VSSetShader(vsTreeSh.Get(), nullptr, 0); context->PSSetShader(psTreeSh.Get(), nullptr, 0);
                // Include offscreen casters whose shadows can reach the view.
                drawCulledTrees(nearVolume);
            }
    
            drawFlowers(true,nearVolume);
            drawGrassShadows(nearVolume,true);
            gpuProfiler.EndPass(context.Get(),SceneGpuProfiler::NearShadow);
    
            // --- PASS 1b: 8192x8192 CASCADE 1 SHADOW MAP (4096 fallback) (Full 290m Mountain Range + Valley Outcrops + All Trees) ---
            fcb.extraParams[2] = 1.0f;
            uploadCB(fcb);
            context->OMSetRenderTargets(0, nullptr, shDsvFar.Get());
            context->ClearDepthStencilView(shDsvFar.Get(), D3D11_CLEAR_DEPTH, 1.0f, 0);
            D3D11_VIEWPORT vpSh1 = { 0.0f, 0.0f, (float)kShadowFar, (float)kShadowFar, 0.0f, 1.0f };
            context->RSSetViewports(1, &vpSh1);
            context->RSSetState(rsShadowFar.Get());
    
            {
                UINT stride = sizeof(TerrainVertex), off = 0; ID3D11Buffer *vb = vbTer.Get();
                context->IASetInputLayout(ilTer.Get()); context->IASetVertexBuffers(0, 1, &vb, &stride, &off);
                context->IASetIndexBuffer(ibTer.Get(), DXGI_FORMAT_R32_UINT, 0);
                context->VSSetShader(vsTerSh.Get(), nullptr, 0); context->PSSetShader(nullptr, nullptr, 0);
                drawTerrain(farVolume);
            }
            drawRocks(farVolume);
            {
                ID3D11ShaderResourceView *shLeaf[1] = { tex.singleLeafAlb.Get() };
                ID3D11ShaderResourceView *shConif[1] = { tex.coniferAlb.Get() };
                context->PSSetShaderResources(6, 1, shLeaf); context->PSSetShaderResources(8, 1, shConif);
                context->RSSetState(rsShadowFoliage.Get());
                context->IASetInputLayout(ilTree.Get());
                context->VSSetShader(vsTreeSh.Get(), nullptr, 0); context->PSSetShader(psTreeSh.Get(), nullptr, 0);
                drawCulledTrees(farVolume);
            }
    
            drawFlowers(true,farVolume);
            drawGrassShadows(farVolume,false);
            shadowView=vpNoJit;
            shadowsValid=true;shadowTime=fcb.camPos[3];shadowLighting=winState.lightingMode;
            fcb.extraParams[2]=0.0f;
            uploadCB(fcb);
        }
        else gpuProfiler.EndPass(context.Get(),SceneGpuProfiler::NearShadow);
        gpuProfiler.EndPass(context.Get(),SceneGpuProfiler::FarShadow);
        // Restore main-pass state even when the cached shadow maps were reused.
        context->PSSetShaderResources(0,15,nullSrvs);
        context->OMSetBlendState(nullptr,nullptr,0xFFFFFFFF);
        context->OMSetDepthStencilState(dsDefault.Get(),0);

        // --- PASS 2: Main High-Res Opaque MRT (DirectLit + AmbientLit + Depth) ---
        D3D11_VIEWPORT vpMain = { 0.0f, 0.0f, (float)curW, (float)curH, 0.0f, 1.0f };
        context->RSSetViewports(1, &vpMain);
        ID3D11RenderTargetView *mrt[4] = { directRtv.Get(), ambientRtv.Get(),motionRtv.Get(),slDepthRtv.Get() };
        context->OMSetRenderTargets(useSL?4:2, mrt, depthDsv.Get());
        const float clearZero[4] = { 0, 0, 0, 0 };
        context->ClearRenderTargetView(directRtv.Get(), clearZero);
        context->ClearRenderTargetView(ambientRtv.Get(), clearZero);
        if(useSL){const float one[4]={1,1,1,1};context->ClearRenderTargetView(motionRtv.Get(),clearZero);context->ClearRenderTargetView(slDepthRtv.Get(),one);}
        context->ClearDepthStencilView(depthDsv.Get(), D3D11_CLEAR_DEPTH, 1.0f, 0);

        ID3D11ShaderResourceView *sceneSrvs[14] = {
            tex.grassAlb.Get(), tex.grassNrm.Get(), tex.rockAlb.Get(), tex.rockNrm.Get(),
            tex.barkAlb.Get(), tex.barkNrm.Get(),
            tex.singleLeafAlb.Get(), tex.singleLeafNrm.Get(),
            tex.coniferAlb.Get(), tex.coniferNrm.Get(),
            tex.grassCardAlb.Get(), tex.grassCardNrm.Get(),
            shSrvNear.Get(), shSrvFar.Get()
        };
        context->PSSetShaderResources(0, 14, sceneSrvs);

        context->RSSetState(rsSolidBack.Get());
        {
            UINT stride = sizeof(TerrainVertex), off = 0; ID3D11Buffer *vb = vbTer.Get();
            context->IASetInputLayout(ilTer.Get()); context->IASetVertexBuffers(0, 1, &vb, &stride, &off);
            context->IASetIndexBuffer(ibTer.Get(), DXGI_FORMAT_R32_UINT, 0);
            context->VSSetShader(vsTer.Get(), nullptr, 0); context->PSSetShader(psTer.Get(), nullptr, 0);
            drawTerrain(cameraVolume);
        }
        drawRocks(cameraVolume);
        gpuProfiler.EndPass(context.Get(),SceneGpuProfiler::TerrainRock);
        context->RSSetState(rsSolidNone.Get());
        {
            context->IASetInputLayout(ilTree.Get());
            context->VSSetShader(vsTree.Get(), nullptr, 0); context->PSSetShader(psTree.Get(), nullptr, 0);
            drawCulledTrees(cameraVolume);
        }
        gpuProfiler.EndPass(context.Get(),SceneGpuProfiler::Trees);
        {
            UINT strides[2] = { sizeof(GrassVertex), sizeof(GrassInstance) }, offs[2] = { 0, 0 };
            context->IASetInputLayout(ilGrass.Get()); context->VSSetShader(vsGrass.Get(), nullptr, 0);

            ID3D11Buffer *vbsN[2] = { vbNG.Get(), vbNGI.Get() };
            context->IASetVertexBuffers(0, 2, vbsN, strides, offs);
            context->IASetIndexBuffer(ibNG.Get(), DXGI_FORMAT_R32_UINT, 0);
            context->PSSetShader(psNearGrass.Get(), nullptr, 0);
            drawTiles(static_cast<UINT>(ngI.size()),nearGrassTiles,cameraVolume);

            context->PSSetShader(psMidGrass.Get(), nullptr, 0);
            ID3D11Buffer *vbsM[2] = { vbMG.Get(), vbMGI.Get() };
            context->IASetVertexBuffers(0, 2, vbsM, strides, offs);
            context->IASetIndexBuffer(ibMG.Get(), DXGI_FORMAT_R32_UINT, 0);
            drawTiles(static_cast<UINT>(mgI.size()),midGrassTiles,cameraVolume);

            ID3D11Buffer *vbsF[2] = { vbMG.Get(), vbFGI.Get() };
            context->IASetVertexBuffers(0, 2, vbsF, strides, offs);
            drawTiles(static_cast<UINT>(mgI.size()),farGrassTiles,cameraVolume);
        }

        gpuProfiler.EndPass(context.Get(),SceneGpuProfiler::Grass);
        drawFlowers(false,cameraVolume);
        gpuProfiler.EndPass(context.Get(),SceneGpuProfiler::Flowers);

        if(winState.enableBalloons) {
            context->IASetInputLayout(nullptr);
            context->RSSetState(rsSolidNone.Get());
            context->VSSetShader(vsBalloon.Get(),nullptr,0);
            if(cloudLattice) context->PSSetShaderResources(0,1,cloudLattice.GetAddressOf());
            context->PSSetShader(psBalloon.Get(),nullptr,0);
            context->Draw(3*6,0);
        }

        // --- PASS 2.5a-e: Either DXR 1.1 Async Compute RT (overlapped with Sky) OR Screen-Space GTAO -> Composite -> Sky ---
        context->OMSetDepthStencilState(dsDisabled.Get(), 0);
        context->IASetInputLayout(nullptr);
        context->PSSetShaderResources(0, 16, nullSrvs);
        context->VSSetShader(vsFs.Get(), nullptr, 0);

#ifdef BENCH_NATIVE_D3D12
        if (rtActive)
        {
            bench12::RtCBData rtCb = {};
            std::memcpy(rtCb.invViewProj, &fcb.invViewProj, sizeof(rtCb.invViewProj));
            std::memcpy(rtCb.prevViewProjJit, &prevViewProjJit, sizeof(rtCb.prevViewProjJit));
            std::memcpy(rtCb.camPos, fcb.camPos, sizeof(rtCb.camPos));
            std::memcpy(rtCb.sunDir, fcb.sunDir, sizeof(rtCb.sunDir));
            rtCb.sunColorNits[0] = fcb.sunColorNits[0]; rtCb.sunColorNits[1] = fcb.sunColorNits[1];
            rtCb.sunColorNits[2] = fcb.sunColorNits[2]; rtCb.sunColorNits[3] = 0.0f; // waterY
            rtCb.zenithNits[0]   = fcb.zenithNits[0];   rtCb.zenithNits[1]   = fcb.zenithNits[1];
            rtCb.zenithNits[2]   = fcb.zenithNits[2];   rtCb.zenithNits[3]   = zn;
            rtCb.horizonNits[0]  = fcb.horizonNits[0];  rtCb.horizonNits[1]  = fcb.horizonNits[1];
            rtCb.horizonNits[2]  = fcb.horizonNits[2];  rtCb.horizonNits[3]  = zf;

            context->OMSetRenderTargets(0, nullptr, nullptr);
            gpuProfiler.CloseMarkerBeforeSplit();
            rtEngine.kickAsyncRayTracing(context.Get(), depthTex.Get(), directSrv.Get(), ambientSrv.Get(),
                                         rtCb, winState.rtMode, resetTaaHistory);

            // Render Sky Dome + Volumetric Clouds on Direct Queue CONCURRENTLY with Async Compute DXR!
            ID3D11RenderTargetView *skyOut[3] = { sceneRtv.Get(), motionRtv.Get(), slDepthRtv.Get() };
            context->OMSetRenderTargets(useSL ? 3 : 1, skyOut, depthDsvRO.Get());
            context->OMSetDepthStencilState(dsReadOnly.Get(), 0);
            context->VSSetShader(vsSky.Get(), nullptr, 0);
            if(cloudLattice) context->PSSetShaderResources(0,1,cloudLattice.GetAddressOf());
            context->PSSetShader(psSky.Get(), nullptr, 0);
            context->Draw(3, 0);

            context->OMSetRenderTargets(0, nullptr, nullptr);
            context->OMSetDepthStencilState(dsDisabled.Get(), 0);
            rtEngine.syncBeforeComposite();
            gpuProfiler.EndPass(context.Get(), SceneGpuProfiler::AO);

            // Composite opaque pixels with denoised hardware RT shadows, RTAO, and 1-2 bounce GI (clips sky)
            context->VSSetShader(vsFs.Get(), nullptr, 0);
            ID3D11RenderTargetView *scOut[1] = { sceneRtv.Get() };
            context->OMSetRenderTargets(1, scOut, nullptr);
            ID3D11ShaderResourceView *compIn[5] = {
                directSrv.Get(), ambientSrv.Get(), depthSrv.Get(), nullptr,
                rtEngine.currentLightSrv()
            };
            context->PSSetShaderResources(0, 5, compIn);
            context->PSSetShader(psComp.Get(), nullptr, 0);
            context->Draw(3, 0);
            context->PSSetShaderResources(0, 5, nullSrvs);
            gpuProfiler.EndPass(context.Get(), SceneGpuProfiler::Composite);
            gpuProfiler.EndPass(context.Get(), SceneGpuProfiler::Sky);

            // Re-bind read-only depth state expected by alpine lake water pass
            context->OMSetRenderTargets(useSL ? 3 : 1, skyOut, depthDsvRO.Get());
            context->OMSetDepthStencilState(dsReadOnly.Get(), 0);
        }
        else
#endif
        {
            if(winState.enableAo)
            {
                drawAo();
            }

            gpuProfiler.EndPass(context.Get(),SceneGpuProfiler::AO);
            ID3D11RenderTargetView *scOut[1] = { sceneRtv.Get() };
            context->OMSetRenderTargets(1, scOut, nullptr);
            ID3D11ShaderResourceView *compIn[4] = { directSrv.Get(), ambientSrv.Get(), depthSrv.Get(), winState.enableAo ? aoSrv[1].Get() : nullptr };
            context->PSSetShaderResources(0, 4, compIn);
            context->PSSetShader(psComp.Get(), nullptr, 0);
            context->Draw(3, 0);
            context->PSSetShaderResources(0, 4, nullSrvs);

            gpuProfiler.EndPass(context.Get(),SceneGpuProfiler::Composite);
            // --- PASS 2e: Sky Dome + Volumetric Clouds ---
            ID3D11RenderTargetView *skyOut[3]={sceneRtv.Get(),motionRtv.Get(),slDepthRtv.Get()};
            context->OMSetRenderTargets(useSL?3:1, skyOut, depthDsvRO.Get());
            context->OMSetDepthStencilState(dsReadOnly.Get(), 0);
            context->VSSetShader(vsSky.Get(), nullptr, 0);
            if(cloudLattice) context->PSSetShaderResources(0,1,cloudLattice.GetAddressOf());
            context->PSSetShader(psSky.Get(), nullptr, 0);
            context->Draw(3, 0);

            gpuProfiler.EndPass(context.Get(),SceneGpuProfiler::Sky);
        }
        // --- PASS 2f: Transparent glazing, smoke and depth-aware lake water ---
        context->OMSetBlendState(bsAlpha.Get(), nullptr, 0xFFFFFFFF);
        {
            context->PSSetShaderResources(0, 14, sceneSrvs);
            ID3D11ShaderResourceView *dSrv[1] = { depthSrv.Get() };
            context->PSSetShaderResources(14, 1, dSrv);
#ifdef BENCH_NATIVE_D3D12
            if (rtActive)
            {
                ID3D11ShaderResourceView *wRt[1] = { rtEngine.currentWaterSrv() };
                context->PSSetShaderResources(15, 1, wRt);
            }
#endif
            // Glass and smoke blend without replacing solid depth or motion.
            // Keep the original firefly sampling only for the reference test.
            ID3D11RenderTargetView *windowOut=sceneRtv.Get();
            context->OMSetRenderTargets(1,&windowOut,depthDsvRO.Get());
            context->RSSetState(rsSolidBack.Get());
            UINT paneStride=sizeof(TerrainVertex),paneOffset=0;
            ID3D11Buffer *paneBuffer=vbPanes.Get();
            context->IASetInputLayout(ilTer.Get());
            context->IASetVertexBuffers(0,1,&paneBuffer,&paneStride,&paneOffset);
            context->VSSetShader(vsWindow.Get(),nullptr,0);
            context->PSSetShader(psWindow.Get(),nullptr,0);
            context->Draw(cfg.referenceTest && winState.lightingMode==2 ? static_cast<UINT>(panes.size()) : paneCount,0);
            // The first AO buffer is dead after opaque composition. Reuse
            // it for solar visibility and coverage, including with AO off.
            context->ClearRenderTargetView(aoRtv[0].Get(),clearZero);
            ID3D11RenderTargetView *waterOut[]={sceneRtv.Get(),useSL?motionRtv.Get():aoRtv[0].Get(),
                                               slDepthRtv.Get(),aoRtv[0].Get()};
            context->OMSetRenderTargets(useSL?4:2,waterOut,depthDsvRO.Get());
            context->RSSetState(rsSolidNone.Get());
            UINT stride = sizeof(Vec3), off = 0; ID3D11Buffer *vb = vbWat.Get();
            context->IASetInputLayout(ilWater.Get()); context->IASetVertexBuffers(0, 1, &vb, &stride, &off);
            context->IASetIndexBuffer(ibWat.Get(), DXGI_FORMAT_R32_UINT, 0);
            context->VSSetShader(vsWater.Get(), nullptr, 0); context->PSSetShader(psWater.Get(), nullptr, 0);
            context->DrawIndexed(static_cast<UINT>(watI.size()), 0, 0);
        }

        } // Alpine scene
        gpuProfiler.EndPass(context.Get(),SceneGpuProfiler::Water);
        // --- PASS 3: Catmull-Rom Depth-Reprojected YCoCg TAA ---
        context->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFF);
        context->OMSetDepthStencilState(dsDisabled.Get(), 0);
        context->IASetInputLayout(nullptr);
        context->PSSetShaderResources(0, 16, nullSrvs);
        // All remaining raster passes use the fullscreen triangle. DLSS
        // bypasses the TAA draw, so its vertex shader binding must not be
        // conditional on that draw (the previous VS belongs to lake water).
        context->VSSetShader(vsFs.Get(), nullptr, 0);

        int taaReadIdx = 1 - taaWriteIdx;
#ifdef BENCH_STREAMLINE
        if(useSL){
            context->OMSetRenderTargets(0,nullptr,nullptr);
            auto& core=*context->core;
            motionTex->barrier(D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            slDepthTex->barrier(D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            if(useSR){
                sceneTex->barrier(D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                taaTex[taaWriteIdx]->barrier(D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            }
            streamline.temporal(core.list.Get(),slDepthTex->native.Get(),slDepthTex->state,motionTex->native.Get(),motionTex->state,
                sceneTex->native.Get(),sceneTex->state,taaTex[taaWriteIdx]->native.Get(),taaTex[taaWriteIdx]->state,curW,curH);
            // SL owns temporary compute state; restore our shader-visible heap.
            ID3D12DescriptorHeap* heaps[]={core.current().shaderHeap.Get()};core.list->SetDescriptorHeaps(1,heaps);
            if(useSR){D3D12_RESOURCE_BARRIER u={};u.Type=D3D12_RESOURCE_BARRIER_TYPE_UAV;u.UAV.pResource=taaTex[taaWriteIdx]->native.Get();core.list->ResourceBarrier(1,&u);}
        }
#endif
        if(!useSR){
        ID3D11RenderTargetView *taaOut[1] = { taaRtv[taaWriteIdx].Get() };
        context->OMSetRenderTargets(1, taaOut, nullptr);
        ID3D11ShaderResourceView *taaIn[3] = { sceneSrv.Get(), taaSrv[taaReadIdx].Get(), depthSrv.Get() };
        context->PSSetShaderResources(0, 3, taaIn);
        context->PSSetShader(psTaa.Get(), nullptr, 0);
        context->Draw(3, 0);
        context->PSSetShaderResources(0, 3, nullSrvs);
        }
        if(useSL){fcb.screenParams[0]=float(displayW);fcb.screenParams[1]=float(displayH);fcb.screenParams[2]=1.0f/displayW;fcb.screenParams[3]=1.0f/displayH;uploadCB(fcb);}

        gpuProfiler.EndPass(context.Get(),SceneGpuProfiler::TAA);
        if (refAccumulating)
        {
            const unsigned write=refCount&1u;
            ID3D11RenderTargetView *out[]={refSumRtv[write].Get()};
            context->OMSetRenderTargets(1,out,nullptr);
            ID3D11ShaderResourceView *inputs[]={sceneSrv.Get(),refSumSrv[1u-write].Get(),nullptr,aoSrv[0].Get()};
            context->PSSetShaderResources(0,4,inputs);
            context->PSSetShader(psRefSum.Get(),nullptr,0);
            context->Draw(3,0);
            context->PSSetShaderResources(0,4,nullSrvs);
        }
        const UINT outW=useSL?displayW:curW,outH=useSL?displayH:curH;
        // --- PASS 4: Optional 1/4-Res Separable HDR Bloom + Sun Shafts ---
        if (winState.enableBloom)
        {
            D3D11_VIEWPORT vpBl = { 0.0f, 0.0f, (float)std::max(1u, outW / 4), (float)std::max(1u, outH / 4), 0.0f, 1.0f };
            context->RSSetViewports(1, &vpBl);

            ID3D11RenderTargetView *b0[1] = { bloomRtv[0].Get() };
            ID3D11ShaderResourceView *extIn[3] = { taaSrv[taaWriteIdx].Get(), nullptr, depthSrv.Get() };
            context->OMSetRenderTargets(1, b0, nullptr);
            context->PSSetShaderResources(0, 3, extIn);
            context->VSSetShader(vsFs.Get(), nullptr, 0);
            context->PSSetShader(psBloomExt.Get(), nullptr, 0);
            context->Draw(3, 0);
            context->PSSetShaderResources(0, 3, nullSrvs);

            fcb.jitterParams[0] = 4.0f / static_cast<float>(outW); fcb.jitterParams[1] = 0.0f;
            uploadCB(fcb);
            ID3D11RenderTargetView *b1[1] = { bloomRtv[1].Get() };
            ID3D11ShaderResourceView *b0s[1] = { bloomSrv[0].Get() };
            context->OMSetRenderTargets(1, b1, nullptr);
            context->PSSetShaderResources(0, 1, b0s);
            context->PSSetShader(psBloomBlur.Get(), nullptr, 0);
            context->Draw(3, 0);
            context->PSSetShaderResources(0, 1, nullSrvs);

            fcb.jitterParams[0] = 0.0f; fcb.jitterParams[1] = 4.0f / static_cast<float>(outH);
            uploadCB(fcb);
            ID3D11ShaderResourceView *b1s[1] = { bloomSrv[1].Get() };
            context->OMSetRenderTargets(1, b0, nullptr);
            context->PSSetShaderResources(0, 1, b1s);
            context->Draw(3, 0);
            context->PSSetShaderResources(0, 1, nullSrvs);
        }

        gpuProfiler.EndPass(context.Get(),SceneGpuProfiler::Bloom);
        // --- PASS 5: Final PQ / scRGB / ACES SDR Present ---
        // Explicitly bind this pass too, including when bloom is disabled.
        context->VSSetShader(vsFs.Get(), nullptr, 0);
        D3D11_VIEWPORT vpOutput={0,0,float(outW),float(outH),0,1};
        context->RSSetViewports(1, &vpOutput);
        ID3D11RenderTargetView *bbOut[1] = { bbRtv.Get() };
        context->OMSetRenderTargets(1, bbOut, nullptr);
        ID3D11ShaderResourceView *presIn[4] = { taaSrv[taaWriteIdx].Get(), bloomSrv[0].Get(), nullptr, aoSrv[0].Get() };
        if (refAccumulating) { presIn[0]=refSumSrv[refCount&1u].Get(); presIn[1]=nullptr; }
        context->PSSetShaderResources(0, 4, presIn);
        context->PSSetShader(refAccumulating ? psRefOutput.Get() : psPresent.Get(), nullptr, 0);
        context->Draw(3, 0);
        if(!cfg.referenceTest && !winState.patterns && winState.lightingMode==2 && panes.size()>paneCount){
            // Draw only the 23 tiny sprites after AA and bloom, using the
            // unjittered projection. No scene colour/depth/motion history is
            // modified. Read the same resolved HDR background as PSPresent.
            FrameCB fireflyCB=fcb;
            fireflyCB.viewProj=fcb.viewProjNoJit;
            uploadCB(fireflyCB);
            ID3D11ShaderResourceView* inputs[]={taaSrv[taaWriteIdx].Get(),bloomSrv[0].Get(),depthSrv.Get()};
            context->PSSetShaderResources(0,3,inputs);
            UINT stride=sizeof(TerrainVertex),offset=0;
            ID3D11Buffer* vb=vbPanes.Get();
            context->IASetInputLayout(ilTer.Get());
            context->IASetVertexBuffers(0,1,&vb,&stride,&offset);
            context->RSSetState(rsSolidNone.Get());
            context->VSSetShader(vsFireflyPresent.Get(),nullptr,0);
            context->PSSetShader(psFireflyPresent.Get(),nullptr,0);
            context->Draw(static_cast<UINT>(panes.size())-paneCount,paneCount);
            uploadCB(fcb);
            context->IASetInputLayout(nullptr);
            context->VSSetShader(vsFs.Get(),nullptr,0);
            context->PSSetShader(psPresent.Get(),nullptr,0);
        }
        context->PSSetShaderResources(0, 4, nullSrvs);

        gpuProfiler.EndPass(context.Get(),SceneGpuProfiler::HDR);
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

        gpuProfiler.EndPass(context.Get(),SceneGpuProfiler::L2Flush);
        gpuProfiler.End(context.Get());

#ifndef BENCH_NATIVE_D3D12
        if(cfg.twilightPreview){
            context->OMSetRenderTargets(0,nullptr,nullptr);
            exitCode=SaveTwilightPng(device.Get(),context.Get(),previewTarget.Get())?0:64;
            break;
        }
#endif
        if(cfg.captureNativeFrame){
            context->OMSetRenderTargets(0,nullptr,nullptr);
            ComPtr<ID3D11Texture2D> back;
#ifdef BENCH_NATIVE_D3D12
            const char* path=safeClouds?"native-d3d12-safe.hdrraw":"native-d3d12-legacy.hdrraw";
#else
            const char* path="native-d3d11.hdrraw";
#endif
            const bool ok=SUCCEEDED(swapChain1->GetBuffer(0,BENCH_BUFFER_ARG(back)))&&
                SaveReferenceNative(device.Get(),context.Get(),back.Get(),2,path);
            std::printf("[BenchmarkHost] Native pre-ReShade frame %s: %s\n",ok?"saved":"FAILED",path);
            exitCode=ok?0:64;break;
        }

        if (cfg.referenceTest)
        {
            if (refAccumulating) ++refCount; else ++refTaaCount;
            const bool saveRef=refAccumulating && refCount==cfg.ssaaSamples;
            const bool saveTaa=!refAccumulating && refTaaCount==refTaaFrames;
            if (saveRef || saveTaa)
            {
                const int k=saveRef ? 0 : 1;
                ComPtr<ID3D11Texture2D> back;
                context->OMSetRenderTargets(0,nullptr,nullptr);
                if (FAILED(swapChain1->GetBuffer(0, BENCH_BUFFER_ARG(back)))) { exitCode=64; break; }
                context->CopyResource(refCache[k].Get(),back.Get());
                if (saveRef)
                {
                    winState.enableTaa=true; // existing TAA toggle resets history next frame
                    std::printf("[Reference] SSAA complete; accumulating native TAA.\n");
                }
                else
                {
                    winState.referenceReady=true;
                    UpdateInteractiveTitle(hwnd,winState);
                    std::printf("[Reference] Ready (stress %s). R=reference, T=TAA, U=toggle, D=difference, J=stress, K=capture. No files written yet.\n",
                        winState.enableArtifactStress?"ON":"OFF");
                    for (int k=0;k<2;++k) { refSumSrv[k].Reset(); refSumRtv[k].Reset(); refSumTex[k].Reset(); }
                }
            }
            else if ((refAccumulating?refCount:refTaaCount)%16u==0)
            {
                std::printf("[Reference] %s %u/%u\n",refAccumulating?"SSAA":"TAA",
                    refAccumulating?refCount:refTaaCount,refAccumulating?cfg.ssaaSamples:refTaaFrames);
            }
        }

        // Exact frame freeze for interactive shader A/B comparisons. Keep the
        // normal scene rendering workload (including TAA) running, but replace
        // its final output with the immutable first paused frame. CopyResource
        // preserves the native PQ/scRGB/SDR encoding and precision; never copy
        // from the swap chain after Present, where ReShade has modified it.
        // This is outside the scene GPU profiler and automated benchmarks.
        if (!cfg.benchMode && !cfg.referenceTest && winState.paused && !freezeFailed && freezeTaaWarmup > 0)
            --freezeTaaWarmup;

        if (!cfg.benchMode && !cfg.referenceTest && winState.paused && !freezeFailed && freezeTaaWarmup == 0)
        {
            ComPtr<ID3D11Texture2D> back;
            HRESULT hr = swapChain1->GetBuffer(0, BENCH_BUFFER_ARG(back));
            if (SUCCEEDED(hr) && !frozenFrame)
            {
                D3D11_TEXTURE2D_DESC desc = {};
                back->GetDesc(&desc);
                desc.Usage = D3D11_USAGE_DEFAULT;
                desc.BindFlags = 0;
                desc.CPUAccessFlags = 0;
                desc.MiscFlags = 0;
                hr = device->CreateTexture2D(&desc, nullptr, &frozenFrame);
            }
            if (SUCCEEDED(hr) && frozenFrame)
            {
                context->OMSetRenderTargets(0, nullptr, nullptr);
                if (!frozenFrameValid)
                {
                    context->CopyResource(frozenFrame.Get(), back.Get());
                    frozenFrameValid = true;
                }
                else
                {
                    context->CopyResource(back.Get(), frozenFrame.Get());
                }
            }
            else
            {
                freezeFailed = true;
                std::fprintf(stderr, "[BenchmarkHost] Exact frame freeze failed (0x%08lX); animation remains paused, image is not frozen. Resume/pause or resize to retry.\n",
                             static_cast<unsigned long>(hr));
            }
        }

        // Optional signal statistics: copy before Present (ReShade runs on
        // Present), then try a nonblocking map on subsequent frames.
        // Never allocate/copy/map in automated performance benchmarks.
        if (!cfg.benchMode && modeId!=0 && winState.hdrStats)
        {
            if (!statsWindow)
            {
                statsWindow=CreateWindowExW(WS_EX_TOOLWINDOW|WS_EX_NOACTIVATE|WS_EX_TOPMOST,
                    L"STATIC",statsText,WS_POPUP|WS_BORDER|SS_LEFT,0,0,statsWindowWidth,statsWindowHeight,hwnd,nullptr,hInst,nullptr);
            }
            if(statsPending)
            {
                D3D11_MAPPED_SUBRESOURCE map={};
                HRESULT hr=context->Map(statsStaging.Get(),0,D3D11_MAP_READ,D3D11_MAP_FLAG_DO_NOT_WAIT,&map);
                if(SUCCEEDED(hr))
                {
                    FormatHDRStats(map,statsWidth,statsHeight,modeId,cfg.peakNits,statsText,512);
                    context->Unmap(statsStaging.Get(),0);
                    statsPending=false;
                }
                else if(hr!=DXGI_ERROR_WAS_STILL_DRAWING)statsPending=false;
            }
            ULONGLONG tick=GetTickCount64();
            if(!statsPending && tick-lastStatsTick>=1000)
            {
                lastStatsTick=tick;
                ComPtr<ID3D11Texture2D> back;
                if(SUCCEEDED(swapChain1->GetBuffer(0, BENCH_BUFFER_ARG(back))))
                {
                    if(!statsStaging || statsWidth!=(useSL?displayW:curW) || statsHeight!=(useSL?displayH:curH))
                    {
                        statsStaging.Reset();
                        D3D11_TEXTURE2D_DESC desc={};back->GetDesc(&desc);
                        desc.Usage=D3D11_USAGE_STAGING;desc.BindFlags=0;desc.CPUAccessFlags=D3D11_CPU_ACCESS_READ;desc.MiscFlags=0;
                        if(SUCCEEDED(device->CreateTexture2D(&desc,nullptr,&statsStaging)))
                        {statsWidth=desc.Width;statsHeight=desc.Height;}
                    }
                    if(statsStaging)
                    {
                        context->OMSetRenderTargets(0,nullptr,nullptr);
                        context->CopyResource(statsStaging.Get(),back.Get());
                        statsPending=true;
                    }
                }
            }
            if(statsWindow)
            {
                // Metadata is independent of the asynchronous HDR readback:
                // resolution and FG suspension update even on paused frames.
                const UINT outW=useSL?displayW:curW,outH=useSL?displayH:curH;
                const wchar_t* dlssLabel=L"Off";
                if(useSR){
                    if(cfg.dlss=="dlaa")dlssLabel=L"DLAA";
                    else if(cfg.dlss=="quality")dlssLabel=L"Quality";
                    else if(cfg.dlss=="balanced")dlssLabel=L"Balanced";
                    else if(cfg.dlss=="performance")dlssLabel=L"Performance";
                    else if(cfg.dlss=="ultraperformance")dlssLabel=L"Ultra Performance";
                }
                bool fgActive=false;
#ifdef BENCH_STREAMLINE
                if(useFG)fgActive=streamline.fgActive();
#endif
                wchar_t metadata[256]={};
                if(useFG)
                    std::swprintf(metadata,256,L"Render %ux%u | Output %ux%u | DLSS %ls\nFrame Generation: %ux (%ls)",
                        curW,curH,outW,outH,dlssLabel,cfg.framegen,fgActive?L"active":L"suspended");
                else
                    std::swprintf(metadata,256,L"Render %ux%u | Output %ux%u | DLSS %ls\nFrame Generation: Off",
                        curW,curH,outW,outH,dlssLabel);
                std::wstring display=std::wstring(metadata)+L"\n"+statsText;
                if(display!=lastStatsDisplay){
                    SetWindowTextW(statsWindow,display.c_str());
                    lastStatsDisplay=std::move(display);
                }
                if(GetForegroundWindow()==hwnd && !IsIconic(hwnd))
                {
                    POINT p={12,12};ClientToScreen(hwnd,&p);
                    SetWindowPos(statsWindow,HWND_TOPMOST,p.x,p.y,statsWindowWidth,statsWindowHeight,SWP_NOACTIVATE|SWP_SHOWWINDOW);
                }
                else ShowWindow(statsWindow,SW_HIDE);
            }
        }
        else
        {
            if(statsWindow)ShowWindow(statsWindow,SW_HIDE);
            statsPending=false;statsStaging.Reset();
        }

        if(winState.gpuProfile)
        {
            if(!gpuWindow)
            {
                gpuWindow=CreateWindowExW(WS_EX_TOOLWINDOW|WS_EX_NOACTIVATE|WS_EX_TOPMOST,
                    L"STATIC",gpuText,WS_POPUP|WS_BORDER|SS_LEFT,0,0,480,365,hwnd,nullptr,hInst,nullptr);
            }
            if(gpuProfiler.Format(gpuText,2048)&&gpuWindow)SetWindowTextW(gpuWindow,gpuText);
            if(gpuWindow)
            {
                if(GetForegroundWindow()==hwnd&&!IsIconic(hwnd))
                {
                    // Place below the HDR statistics when both are enabled.
                    POINT p={12,(winState.hdrStats&&modeId!=0)?(statsWindowHeight+20):12};ClientToScreen(hwnd,&p);
                    SetWindowPos(gpuWindow,HWND_TOPMOST,p.x,p.y,480,365,SWP_NOACTIVATE|SWP_SHOWWINDOW);
                }
                else ShowWindow(gpuWindow,SW_HIDE);
            }
        }
        else if(gpuWindow)ShowWindow(gpuWindow,SW_HIDE);

        UINT presentFlags = ((cfg.benchMode||useSL) && allowTearing) ? DXGI_PRESENT_ALLOW_TEARING : 0;
#ifdef BENCH_STREAMLINE
        if(useSL){
            streamline.enableFG(useFG&&!resetTaaHistory&&!winState.paused&&!winState.patterns&&!inspectionSuspendsFG);
            streamline.marker(sl::PCLMarker::eRenderSubmitEnd);
            streamline.marker(sl::PCLMarker::ePresentStart);
        }
#endif
        // In-process host submission index consumed by the leased X36
        // profiler inside ReShade callbacks. No file I/O or GPU readback.
        if(winState.bridgePhaseEpoch){
            char phase[80]={};
            std::snprintf(phase,sizeof(phase),"%u %llu",winState.bridgePhaseEpoch,
                static_cast<unsigned long long>(frameCount));
            SetEnvironmentVariableA("X36_BENCH_PHASE",phase);
        }
        swapChain1->Present(0, presentFlags);
#ifdef BENCH_STREAMLINE
        if(useSL){
            streamline.marker(sl::PCLMarker::ePresentEnd);
            streamline.afterPresent(animTimeSec,winState.paused,inspectionActive);
            winState.fgActive=streamline.fgActive();
        }
#endif
        winState.inspectionActive=inspectionActive;
        winState.renderedFrame=true;

        prevViewProjNoJit = vpNoJit;
        prevAnimTimeSec=animTimeSec;
        inspectionWasActive=inspectionActive;
        resetTaaHistory = false;
        taaWriteIdx = 1 - taaWriteIdx;
#ifdef BENCH_NATIVE_D3D12
        prevViewProjJit = vpJit;
        if (rtActive) rtEngine.endFrame();
#endif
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

#ifdef BENCH_NATIVE_D3D12
#ifdef BENCH_STREAMLINE
    // Stop asynchronous FG presentation before waiting on GPU work or
    // destroying the window. Keep the existing SDK shutdown order.
    if(useSL)streamline.enableFG(false);
#endif
    rtEngine.shutdown();
    context->core->idle();
    swapChain1->nativeReShade.reset();
#ifdef BENCH_STREAMLINE
    if(useSL){streamline.stop();bench12::activeStreamline=nullptr;}
#endif
#endif
    SetEnvironmentVariableA("X36_BENCH_PHASE",nullptr);
    if (cfg.fpsLimit > 0) timeEndPeriod(1);
    if(statsWindow)DestroyWindow(statsWindow);
    if(gpuWindow)DestroyWindow(gpuWindow);
    DestroyWindow(hwnd);
    return exitCode;
}

int main(int argc,char** argv){
    try{return RunBenchmark(argc,argv);}
    catch(const std::exception& e){std::fprintf(stderr,"BenchmarkHost: %s\n",e.what());return 1;}
}
