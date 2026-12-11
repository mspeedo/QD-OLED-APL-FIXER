/*
    Neural Sharpen HDR
    Single-pass, HDR-aware, GPU-optimized standalone neural sharpener (adapted from Barbatos CNN v2.8
    with custom 2D HDR-trained D4-invariant models).

    Credits & License:
    - Original Neural Sharpening 12-channel CNN architecture and pretrained SDR weights (SDR Fast / SDR HQ):
      Barbatos (https://github.com/BarbatosAWLS/Reshade-Shaders), MIT License.
    - Single-pass HDR PQ/scRGB pipeline, 0-pow rational PQ approximations, OLED black-level protection,
      custom 2D HDR-trained D4-invariant CNNs (HDR Fast / HDR HQ), POINT sampling optimization,
      FrameGen-safe motion adaptation, and compile-time specialization: MIT License.

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

    Neural Models (Preprocessor NEURAL_SHARPEN_MODEL — all 9 POINT TEX fetches):
      1 = HDR Fast only (default): Custom 2D HDR-trained D4 9->4->4->1 CNN (56 FMAs, fastest)
      2 = HDR HQ only:             Custom 2D HDR-trained D4 9->8->8->1 CNN (144 FMAs, high-capacity HDR)
      3 = SDR Fast only:           Barbatos SDR-trained D4 9->4->4->1 CNN (56 FMAs, R2=0.974 vs HQ)
      4 = SDR HQ only:             Barbatos SDR-trained exact 9->12->12->1 CNN (264 FMAs)
      0 = All 4 models compiled with live runtime UI switcher

    File layout:
      1. Compile-Time Preprocessor Switches
      2. UI Controls, Samplers & Constants
      3. Color Science & 0-pow Fast PQ Math
      4. Neural Network Models (HDR Fast / HDR HQ / SDR Fast / SDR HQ)
      5. Motion Adaptation Pass, Single-Pass Shader & Technique

    HDR anti-halo protection uses coherent-edge and normalized Sobel energy detection,
    with a perceptual chroma-dependent luminance gate. SDR retains its original classifier.
    Motion textures are isolated by effect filename; motion adaptation is automatically
    disabled when ReShade or the renderer lacks the required support.
*/

#include "ReShade.fxh"


// ============================================================================
// 1. COMPILE-TIME PREPROCESSOR SWITCHES
// ============================================================================

#ifndef BUFFER_COLOR_SPACE
    #define BUFFER_COLOR_SPACE 0
#endif

// 1 = Compile-time HDR Fast only (default - 56 FMAs, smallest binary & lowest register pressure)
// 2 = Compile-time HDR HQ only (144 FMAs, high-capacity 8-channel HDR)
// 3 = Compile-time SDR Fast only (56 FMAs, Barbatos Balanced D4)
// 4 = Compile-time SDR HQ only (264 FMAs, Barbatos Exact 12-channel)
// 0 = All 4 models compiled with live runtime UI switcher
#ifndef NEURAL_SHARPEN_MODEL
    #define NEURAL_SHARPEN_MODEL 1
#endif

#if (NEURAL_SHARPEN_MODEL < 0) || (NEURAL_SHARPEN_MODEL > 4)
    #error Unsupported NEURAL_SHARPEN_MODEL. Use 0, 1, 2, 3 or 4.
#endif

// 0 = Strip debug views at compile time (default)
// 1 = Enable Sharpening Map, Residual Magnitude and Anti-Halo Mask debug views in UI
#ifndef ENABLE_DEBUG_VIEWS
    #define ENABLE_DEBUG_VIEWS 0
#endif

// 0 = Compile ONLY detected BUFFER_COLOR_SPACE when known (1=SDR, 2=scRGB, 3=HDR10 PQ).
//     If BUFFER_COLOR_SPACE is unknown or unsupported (e.g. 0 or HLG), the runtime selector is shown automatically.
// 1 = Always compile all color spaces and expose the runtime Color Space selector.
#ifndef ALLOW_MANUAL_COLOR_SPACE
    #define ALLOW_MANUAL_COLOR_SPACE 0
#endif

#if (BUFFER_COLOR_SPACE < 1) || (BUFFER_COLOR_SPACE > 3) || (ALLOW_MANUAL_COLOR_SPACE != 0)
    #define NSHDR_DYNAMIC_CSPACE 1
#else
    #define NSHDR_DYNAMIC_CSPACE 0
#endif

// 0 = Full FP32 float4 inside CNN (default - faster on D3D11 SM5.0 / NVIDIA Ada)
// 1 = min16float4 / mediump vec4 inside CNN
#ifndef USE_FP16_CNN
    #define USE_FP16_CNN 0
#endif

// 1 = Enable FrameGen-safe wall-clock regional motion adaptation (ReShade 6.0+, D3D11+/Vulkan/GL4.3+).
//     Automatically stripped on older ReShade versions or unsupported renderers.
// 0 = Strip motion compute pass and textures completely at compile time
#ifndef ENABLE_MOTION_ADAPTATION
    #define ENABLE_MOTION_ADAPTATION 1
#endif

#if ENABLE_MOTION_ADAPTATION && defined(__RENDERER__) && defined(__FILE_NAME_HASH__) && \
    (((__RENDERER__ >= 0x0B000) && (__RENDERER__ < 0x10000)) || (__RENDERER__ >= 0x14300)) && \
    (!defined(__RESHADE__) || (__RESHADE__ >= 60000))
    #define NSHDR_MOTION_COMPILED 1
#else
    #define NSHDR_MOTION_COMPILED 0
#endif

// Isolate all owned motion textures by effect filename, as in X36.
#if NSHDR_MOTION_COMPILED
    #define NSHDR_TEXTURE_JOIN_IMPL(name, suffix) name ## suffix
    #define NSHDR_TEXTURE_JOIN(name, suffix) NSHDR_TEXTURE_JOIN_IMPL(name, suffix)
    #define TexMotionPrev NSHDR_TEXTURE_JOIN(NSHDR_TexMotionPrev_, __FILE_NAME_HASH__)
    #define TexMotionClock NSHDR_TEXTURE_JOIN(NSHDR_TexMotionClock_, __FILE_NAME_HASH__)
    #define TexMotionState NSHDR_TEXTURE_JOIN(NSHDR_TexMotionState_, __FILE_NAME_HASH__)
    #define TexMotionMask NSHDR_TEXTURE_JOIN(NSHDR_TexMotionMask_, __FILE_NAME_HASH__)
    #define TexMotionTarget NSHDR_TEXTURE_JOIN(NSHDR_TexMotionTarget_, __FILE_NAME_HASH__)
#endif

// 0 = Strip diagnostic motion OSD completely at compile time (default)
// 1 = Enable compact top-right OSD showing live total intensity, motion boost, and live pan meter
#ifndef ENABLE_MOTION_OSD
    #define ENABLE_MOTION_OSD 0
#endif

#if ENABLE_MOTION_OSD && NSHDR_MOTION_COMPILED
    #define NSHDR_OSD_COMPILED 1
#else
    #define NSHDR_OSD_COMPILED 0
#endif

#if USE_FP16_CNN
    #define NS_F1 min16float
    #define NS_F4 min16float4
#else
    #define NS_F1 float
    #define NS_F4 float4
#endif

#ifndef ENABLE_UI_TOOLTIPS
    #define ENABLE_UI_TOOLTIPS 1
#endif

#if ENABLE_UI_TOOLTIPS
    #define NSHDR_TOOLTIP(text) ui_tooltip = text;
#else
    #define NSHDR_TOOLTIP(text)
#endif


namespace NeuralSharpenHDR
{

// ============================================================================
// 2. UI CONTROLS, SAMPLERS & CONSTANTS
// ============================================================================

#if NSHDR_DYNAMIC_CSPACE
uniform int ColorSpaceMode <
    ui_type = "combo";
    ui_items = "Auto\0SDR (sRGB)\0HDR scRGB (Linear)\0HDR10 (PQ / Rec.2020)\0";
    ui_label = "Color Space";
    NSHDR_TOOLTIP("Auto detects sRGB, scRGB, or HDR10 PQ from ReShade's buffer color space (defaults to SDR if unknown/unsupported; native HLG is not supported). Override manually if needed.")
> = 0;
#endif

#if NEURAL_SHARPEN_MODEL == 0
uniform int ModelSelector <
    ui_type = "combo";
    ui_items = "HDR Fast\0HDR HQ\0SDR Fast\0SDR HQ\0";
    ui_label = "Neural Model";
    NSHDR_TOOLTIP("HDR Fast: 9->4->4->1 (56 FMAs, default). HDR HQ: 9->8->8->1 (144 FMAs). SDR Fast: 9->4->4->1 (56 FMAs). SDR HQ: 9->12->12->1 (264 FMAs). Set NEURAL_SHARPEN_MODEL=1..4 to compile a single model.")
> = 0;
#endif

uniform float Intensity <
    ui_type = "drag";
    ui_min = 0.0;
    ui_max = 2.0;
    ui_step = 0.05;
    ui_label = "Intensity";
    NSHDR_TOOLTIP("Base neural sharpening strength when stationary. Set to 0.0 with Motion Boost > 0 for motion-only sharpening (vertex-culled when still).")
> = 1.0;

uniform float EdgeResponse <
    ui_type = "drag";
    ui_min = -1.0;
    ui_max = 1.0;
    ui_step = 0.05;
    ui_label = "Edge Response";
    NSHDR_TOOLTIP("Controls how sharpening adapts to detected edges. Negative = softer strong edges, 0 = uniform, Positive = stronger edges.")
> = 0.0;

uniform float ArtifactProtection <
    ui_type = "drag";
    ui_min = 0.0;
    ui_max = 1.0;
    ui_step = 0.05;
    ui_label = "Artifact Protection";
    NSHDR_TOOLTIP("Suppresses sharpening on high-contrast aliasing edges and isolated specular fireflies. 1.0 = full protection, 0.0 = off.")
> = 1.0;

uniform bool EnableAntiHalo <
    ui_label = "Enable Anti-Halo";
    NSHDR_TOOLTIP("Suppresses halos on coherent edges. HDR uses perceptual luminance and chroma: protection fades in at PQ 0.36-0.52 for neutral colors and 0.54-0.70 for vivid colors. SDR retains its original edge classifier. Disable to bypass anti-halo protection.")
> = true;

#if NSHDR_MOTION_COMPILED
uniform float MotionBoost <
    ui_category = "Motion Adaptive";
    ui_type = "drag";
    ui_min = 0.0;
    ui_max = 2.0;
    ui_step = 0.05;
    ui_label = "Motion Boost";
    NSHDR_TOOLTIP("Extra sharpening intensity added to moving regions to counteract TAA / FrameGen motion blur while keeping static HUD/background clean. 0.0 = disabled.")
> = 0.50;

uniform float MotionSensitivity <
    ui_category = "Motion Adaptive";
    ui_type = "drag";
    ui_min = 0.25;
    ui_max = 3.0;
    ui_step = 0.05;
    ui_label = "Motion Sensitivity";
    NSHDR_TOOLTIP("How easily moving regions reach full Motion Boost. Higher = triggers on slower motion; lower = requires faster motion.")
> = 1.0;

uniform float MotionDecayMs <
    ui_category = "Motion Adaptive";
    ui_type = "drag";
    ui_min = 40.0;
    ui_max = 400.0;
    ui_step = 10.0;
    ui_label = "Motion Decay (ms)";
    NSHDR_TOOLTIP("Wall-clock decay time after motion stops. Higher values fade back more gradually without sharpness pop.")
> = 140.0;

#if NSHDR_OSD_COMPILED
uniform bool ShowMotionOSD <
    ui_category = "Motion Adaptive";
    ui_label = "Show Motion OSD";
    NSHDR_TOOLTIP("Displays a compact top-right overlay with live peak total intensity, added motion boost, and a real-time peak motion meter.")
> = true;
#endif

// Wall-clock milliseconds (FrameGen-safe; does not rely on frametime which freezes on generated frames).
uniform uint MotionClockMs < source = "timer"; >;
#endif

#if ENABLE_DEBUG_VIEWS
uniform int ViewMode <
    ui_type = "combo";
#if NSHDR_MOTION_COMPILED
    ui_items = "Normal\0Sharpening Map\0Residual Magnitude\0Anti-Halo Mask\0Motion Mask\0";
    NSHDR_TOOLTIP("Normal: Final sharpened output. Sharpening Map: Signed delta around mid-gray. Residual Magnitude: Raw neural response. Anti-Halo Mask: Final spatial and perceptual protection weight. Motion Mask: Live 32x16 regional motion boost heatmap (cyan = low, green = mid, yellow/red = max).")
#else
    ui_items = "Normal\0Sharpening Map\0Residual Magnitude\0Anti-Halo Mask\0";
    NSHDR_TOOLTIP("Normal: Final sharpened output. Sharpening Map: Signed delta around mid-gray. Residual Magnitude: Raw neural response. Anti-Halo Mask: Final spatial and perceptual protection weight; black = none, white = full. Debug white is ~203 nits in HDR.")
#endif
    ui_label = "Debug View";
> = 0;
#endif

#if ENABLE_UI_TOOLTIPS
uniform int _PreprocessorHelp <
    ui_category = "Preprocessor Definitions Help";
    ui_category_closed = true;
    ui_type = "radio";
    ui_label = " ";
    ui_text =
        "NEURAL_SHARPEN_MODEL (default: 1)\n"
        "  1 = HDR Fast (9->4->4->1, 56 FMAs, fastest HDR - default)\n"
        "  2 = HDR HQ   (9->8->8->1, 144 FMAs, high-quality HDR)\n"
        "  3 = SDR Fast (9->4->4->1, 56 FMAs, fastest SDR)\n"
        "  4 = SDR HQ   (9->12->12->1, 264 FMAs, high-quality SDR)\n"
        "  0 = All 4 models compiled with live UI switcher\n"
        "\n"
        "ENABLE_MOTION_ADAPTATION (default: 1)\n"
        "  1 = FrameGen-safe 64x32 regional motion boost (ReShade 6.0+, D3D11+/Vulkan/GL4.3+; otherwise stripped)\n"
        "  0 = Strip motion compute pass and textures completely\n"
        "\n"
        "ENABLE_MOTION_OSD (default: 0)\n"
        "  0 = Stripped at compile time (zero overhead)\n"
        "  1 = Compact top-right diagnostic OSD showing live peak motion boost\n"
        "\n"
        "ENABLE_DEBUG_VIEWS (default: 0)\n"
        "  0 = Stripped at compile time (fastest)\n"
        "  1 = Enables Sharpening Map, Residual Magnitude, Anti-Halo Mask & Motion Mask debug views\n"
        "\n"
        "ALLOW_MANUAL_COLOR_SPACE (default: 0)\n"
        "  0 = Compile-time specialized to detected BUFFER_COLOR_SPACE\n"
        "      (runtime Color Space selector appears if unknown/unsupported)\n"
        "  1 = Always show manual SDR / scRGB / HDR10 PQ selector\n"
        "\n"
        "USE_FP16_CNN (default: 0)\n"
        "  0 = FP32 float4 CNN (recommended / faster on D3D11 SM5.0)\n"
        "  1 = FP16 min16float4 CNN\n"
        "\n"
        "ENABLE_UI_TOOLTIPS (default: 1)\n"
        "  1 = Show tooltips and this preprocessor help section\n"
        "  0 = Strip all UI tooltips and help text";
>;
#endif

// Dedicated POINT sampler for exact 1-texel BackBuffer loads (avoids 2x2 bilinear L1 tag lookup).
sampler sBackBufferPoint
{
    Texture = ReShade::BackBufferTex;
    AddressU = CLAMP;
    AddressV = CLAMP;
    MinFilter = POINT;
    MagFilter = POINT;
    MipFilter = POINT;
};

#if NSHDR_MOTION_COMPILED
// 64x32 R32F previous-frame 4-quadrant luma snapshot (8 KB VRAM; single-channel R32F guarantees D3D11 typed UAV load).
texture TexMotionPrev
{
    Width = 64;
    Height = 32;
    Format = R32F;
};
storage2D<float> StorageMotionPrev
{
    Texture = TexMotionPrev;
};

// 3x1 R32I wall-clock state: [0,0]=initialized flag, [1,0]=last wall-clock ms, [2,0]=executions since last measurement.
texture TexMotionClock
{
    Width = 3;
    Height = 1;
    Format = R32I;
};
storage2D<int> StorageMotionClock
{
    Texture = TexMotionClock;
};

// 4x1 R32F motion state:
// [0,0]=peak smoothed regional motion [0,1] (stepped on every frame including generated frames),
// [1,0]=prev mean luma, [2,0]=unused, [3,0]=estimated ms per presented execution.
texture TexMotionState
{
    Width = 4;
    Height = 1;
    Format = R32F;
};
sampler sMotionState
{
    Texture = TexMotionState;
    AddressU = CLAMP;
    AddressV = CLAMP;
    MinFilter = POINT;
    MagFilter = POINT;
    MipFilter = POINT;
};
storage2D<float> StorageMotionState
{
    Texture = TexMotionState;
};

// 32x16 R32F smoothed regional motion mask [0,1] (2 KB VRAM, L1-resident, hardware LINEAR filter).
texture TexMotionMask
{
    Width = 32;
    Height = 16;
    Format = R32F;
};
sampler sMotionMask
{
    Texture = TexMotionMask;
    AddressU = CLAMP;
    AddressV = CLAMP;
    MinFilter = LINEAR;
    MagFilter = LINEAR;
    MipFilter = POINT;
};
storage2D<float> StorageMotionMask
{
    Texture = TexMotionMask;
};

// 32x16 R32F latest measured regional motion target [0,1] for FrameGen intermediate smoothing (2 KB VRAM).
texture TexMotionTarget
{
    Width = 32;
    Height = 16;
    Format = R32F;
};
storage2D<float> StorageMotionTarget
{
    Texture = TexMotionTarget;
};
#endif

#define MODE_SDR   1
#define MODE_SCRGB 2
#define MODE_PQ    3

// Flat-patch fade thresholds (eliminates DC bias on OLED pure black and flat skies).
static const float FLAT_SKIP_RANGE = 0.00050;
static const float FLAT_INV_SPAN   = 1.0 / (0.00250 - 0.00050);

static const float3 LUMA_709  = float3(0.2126, 0.7152, 0.0722);
static const float3 LUMA_2020 = float3(0.2627, 0.6780, 0.0593);
static const float SCRGB_TO_PQ_LINEAR = 80.0 / 10000.0;


// ============================================================================
// 3. COLOR SCIENCE & 0-POW FAST PQ MATH
// ============================================================================

#if NSHDR_DYNAMIC_CSPACE
int ResolveColorSpaceMode()
{
#if BUFFER_COLOR_SPACE == 3
    int mode = MODE_PQ;
#elif BUFFER_COLOR_SPACE == 2
    int mode = MODE_SCRGB;
#else
    int mode = MODE_SDR;
#endif
    if (ColorSpaceMode != 0)
        mode = ColorSpaceMode;
    return mode;
}
#endif

#if NSHDR_DYNAMIC_CSPACE || (BUFFER_COLOR_SPACE == 2) || ENABLE_DEBUG_VIEWS || NSHDR_OSD_COMPILED
// 0-pow ST.2084 Linear [0, 1] -> PQ [0, 1] rational fit on u = L^0.25 (2 sqrts + 5 FMAs + 1 rcp).
float FastLinearToPQ(float linearVal)
{
    float u = sqrt(sqrt(saturate(linearVal)));
    float num = u * (-0.937040 + u * (60.908867 + u * 3.589653));
    float den = 1.0 + u * (20.243761 + u * 42.309906);
    return saturate(num / den);
}
#endif

#if NSHDR_DYNAMIC_CSPACE || (BUFFER_COLOR_SPACE == 2)
// 0-pow, 0-sqrt ST.2084 PQ [0, 1] -> Linear [0, 1] rational fit via u^4 (5 FMAs + 1 rcp + 2 muls).
float FastPQToLinear(float pq)
{
    float v = saturate(pq);
    float u = max(0.0, (v * (1.811813 + v * (8.965278 + v * 1.185166))) / (1.0 + v * (27.571310 - v * 16.625550)));
    float u2 = u * u;
    return u2 * u2;
}
#endif

#if ENABLE_DEBUG_VIEWS
float3 EncodeDebugGray(float gray, int mode)
{
    float g = saturate(gray);
    float lin = g * g;
    float3 result = g.xxx;

    if (mode == MODE_PQ)
        result = FastLinearToPQ(lin * (203.0 / 10000.0)).xxx;
    else if (mode == MODE_SCRGB)
        result = (lin * (203.0 / 80.0)).xxx;

    return result;
}

#if NSHDR_MOTION_COMPILED
float3 DrawMotionMaskHeatmap(float3 sceneColor, float localMot, int mode)
{
    float m = saturate(localMot);
    if (m <= 0.008)
        return sceneColor;

    // 4-stop heatmap: cyan (low) -> green (mid) -> yellow -> red (max boost).
    float3 c0 = float3(0.00, 0.72, 1.00);
    float3 c1 = float3(0.15, 1.00, 0.25);
    float3 c2 = float3(1.00, 0.90, 0.10);
    float3 c3 = float3(1.00, 0.18, 0.08);

    float3 heat = (m < 0.333) ? lerp(c0, c1, m * 3.0)
                : ((m < 0.667) ? lerp(c1, c2, (m - 0.333) * 3.0)
                : lerp(c2, c3, (m - 0.667) * 3.0));

    float3 encoded = heat;
    if (mode == MODE_PQ)
    {
        float3 lin = heat * heat * (180.0 / 10000.0);
        encoded = float3(FastLinearToPQ(lin.r), FastLinearToPQ(lin.g), FastLinearToPQ(lin.b));
    }
    else if (mode == MODE_SCRGB)
    {
        encoded = (heat * heat) * (180.0 / 80.0);
    }

    float alpha = saturate(m * 1.35) * 0.55;
    return lerp(sceneColor, encoded, alpha);
}
#endif
#endif

float ExtractLuma(float3 c, int mode)
{
#if !NSHDR_DYNAMIC_CSPACE
    #if BUFFER_COLOR_SPACE == 3
        return dot(saturate(c), LUMA_2020);
    #elif BUFFER_COLOR_SPACE == 2
        return FastLinearToPQ(max(dot(c, LUMA_709), 0.0) * SCRGB_TO_PQ_LINEAR);
    #else
        return dot(saturate(c), LUMA_709);
    #endif
#else
    float luma;
    [branch]
    if (mode == MODE_SCRGB)
    {
        luma = FastLinearToPQ(max(dot(c, LUMA_709), 0.0) * SCRGB_TO_PQ_LINEAR);
    }
    else
    {
        float3 lumaW = (mode == MODE_PQ) ? LUMA_2020 : LUMA_709;
        luma = dot(saturate(c), lumaW);
    }
    return luma;
#endif
}


// ============================================================================
// 4. NEURAL NETWORK MODELS (HDR Fast / HDR HQ / SDR Fast / SDR HQ)
// ============================================================================

NS_F4 PReLU4(NS_F4 v, NS_F4 a)
{
    const NS_F4 z = NS_F4(0.0, 0.0, 0.0, 0.0);
    return (v >= z) ? v : (v * a);
}

// ----------------------------------------------------------------------------
// Model 1: HDR Fast (Custom 2D HDR-trained D4 9->4->4->1 | 56 FMAs | default)
// Trained in ST.2084 PQ on 10,916 64x64 linear-HDR tiles (80 Poly Haven HDRIs):
// MAE +19.1%, SSIM=0.9475, flat_max=0.00000, ff=0.00000, parity=1.04e-6
// ----------------------------------------------------------------------------
#if (NEURAL_SHARPEN_MODEL == 0) || (NEURAL_SHARPEN_MODEL == 1)
NS_F1 RunModel_HDR_Fast(
    NS_F1 f0, NS_F1 f1, NS_F1 f2, NS_F1 f3, NS_F1 f4,
    NS_F1 f5, NS_F1 f6, NS_F1 f7, NS_F1 f8)
{
    // Layer 1: 9 D4-invariant features -> 4 (9 float4 FMAs, 1 float4 register)
    NS_F4 L1 = NS_F4(-0.010301339, -0.040906064, -0.000712357, 0.063982598);
    L1 += f0 * NS_F4(-0.057368997, -0.469800442, -0.090089984, 0.139405906);
    L1 += f1 * NS_F4(-3.294997454, 1.936365843, 0.043172859, -3.357214451);
    L1 += f2 * NS_F4(-1.922303915, 1.538952827, 1.354675651, -2.099529743);
    L1 += f3 * NS_F4(-2.677897692, 1.607025027, 1.721893311, -0.681576014);
    L1 += f4 * NS_F4(0.580526888, 0.944480002, 1.072556257, 0.150558069);
    L1 += f5 * NS_F4(-0.778412998, 1.281428695, 1.165456057, 0.843372107);
    L1 += f6 * NS_F4(0.751845956, -0.029736774, 0.859414458, -2.032013416);
    L1 += f7 * NS_F4(-0.812833071, 1.458263159, 0.951420069, 3.205245495);
    L1 += f8 * NS_F4(-2.359085083, -0.338601142, 0.224765837, 4.947263718);
    L1 = PReLU4(L1, NS_F4(-1.209046483, -0.546719849, -0.179252788, -0.478329062));

    // Layer 2: 4 -> 4 (4 float4 FMAs, 1 float4 register)
    NS_F4 L2 = NS_F4(0.022662878, 0.063986875, -0.181786254, -0.045692250);
    L2 += L1.x * NS_F4(1.139981031, -0.212123394, -0.564447761, -1.033549786);
    L2 += L1.y * NS_F4(-0.515334785, -0.643291175, -0.996764004, -0.367121935);
    L2 += L1.z * NS_F4(-1.506982327, -0.567550302, 0.409282655, 0.643486917);
    L2 += L1.w * NS_F4(-0.588584960, -0.869717538, 1.063309431, 1.027972460);
    L2 = PReLU4(L2, NS_F4(-0.000004693, 0.000000000, -0.000035866, 0.000001998));

    // Layer 3: 4 -> 1 (1 float4 mul + sum)
    NS_F4 outAcc = L2 * NS_F4(-0.601517379, 0.000000000, -0.350183696, 0.326832771);
    return (NS_F1)-0.000004762 + (outAcc.x + outAcc.y) + (outAcc.z + outAcc.w);
}
#endif

// ----------------------------------------------------------------------------
// Model 2: HDR HQ (Custom 2D HDR-trained D4 9->8->8->1 | 144 FMAs | OLED-guarded v2)
// Trained in ST.2084 PQ on 10,916 64x64 linear-HDR tiles (80 Poly Haven HDRIs):
// MAE +19.7%, SSIM=0.9476, oled=0.00000, OLED 0<->0.85=(+0.0026/-0.0086), 1px line=(+0.044/-0.005)
// ----------------------------------------------------------------------------
#if (NEURAL_SHARPEN_MODEL == 0) || (NEURAL_SHARPEN_MODEL == 2)
NS_F1 RunModel_HDR_HQ(
    NS_F1 f0, NS_F1 f1, NS_F1 f2, NS_F1 f3, NS_F1 f4,
    NS_F1 f5, NS_F1 f6, NS_F1 f7, NS_F1 f8)
{
    // Layer 1: 9 D4-invariant features -> 8 (18 float4 FMAs, 2 float4 registers)
    NS_F4 L1_0 = NS_F4(0.061927270, 0.020871550, 0.015450375, -0.004878683);
    NS_F4 L1_1 = NS_F4(0.020658465, -0.002504172, 0.080864303, 0.070145182);
    L1_0 += f0 * NS_F4(0.117950849, 0.220322564, 0.213390321, 0.354265213);
    L1_1 += f0 * NS_F4(0.164101779, 0.149242029, 0.337032199, 0.199888840);
    L1_0 += f1 * NS_F4(2.246900320, -1.443007827, 0.422216475, 0.215817317);
    L1_1 += f1 * NS_F4(0.273439497, 1.423166275, 0.294720888, 0.185513020);
    L1_0 += f2 * NS_F4(1.099377990, -0.766338587, -0.384881228, -0.219254419);
    L1_1 += f2 * NS_F4(-0.314641148, 1.181811213, 0.886526525, 0.340442955);
    L1_0 += f3 * NS_F4(1.688408852, -0.793976426, -0.307525754, -0.200815558);
    L1_1 += f3 * NS_F4(0.245162770, 1.031780243, 0.248057216, -0.200212196);
    L1_0 += f4 * NS_F4(1.428531408, -0.297160089, -0.112337954, 0.428495646);
    L1_1 += f4 * NS_F4(-0.408393502, -1.038438797, 0.318513334, -0.178881392);
    L1_0 += f5 * NS_F4(0.396002442, -0.670440972, 0.506610215, 0.686984301);
    L1_1 += f5 * NS_F4(0.091623805, 0.473010033, 1.045086026, -0.804611623);
    L1_0 += f6 * NS_F4(0.957328796, -0.084172830, 0.083062440, 0.146070227);
    L1_1 += f6 * NS_F4(-0.597062707, 0.076351255, -0.267763257, -0.668126523);
    L1_0 += f7 * NS_F4(0.433554530, -0.176132694, 1.487400889, -0.113526881);
    L1_1 += f7 * NS_F4(-0.339331567, -0.264938802, 0.290413350, 0.192636818);
    L1_0 += f8 * NS_F4(0.805946469, 0.095393226, 1.443666220, -0.121816427);
    L1_1 += f8 * NS_F4(0.330509961, -0.162334025, 0.505679131, 1.603127837);
    L1_0 = PReLU4(L1_0, NS_F4(-0.408110678, -1.208729386, -0.125438944, 0.609050393));
    L1_1 = PReLU4(L1_1, NS_F4(-1.282562375, -0.406156003, -0.120073646, -0.496500701));

    // Layer 2: 8 -> 8 (16 float4 FMAs, 2 float4 registers)
    NS_F4 L2_0 = NS_F4(-0.040631756, -0.106794171, -0.040461138, 0.058343049);
    NS_F4 L2_1 = NS_F4(0.052766219, 0.026130663, -0.045342498, 0.013630152);
    L2_0 += L1_0.x * NS_F4(0.366148621, 0.022860192, 0.380556822, -1.264063835);
    L2_1 += L1_0.x * NS_F4(-0.888780057, -0.400894135, 0.212264463, -0.042096458);
    L2_0 += L1_0.y * NS_F4(-0.284403026, -1.055594206, -0.239009008, 0.182493567);
    L2_1 += L1_0.y * NS_F4(0.590360761, 0.398781031, 0.012075374, -0.994867265);
    L2_0 += L1_0.z * NS_F4(0.340927690, -0.768568456, 0.588762045, 0.803608418);
    L2_1 += L1_0.z * NS_F4(0.395472616, -0.576191545, 0.311265260, 0.781230450);
    L2_0 += L1_0.w * NS_F4(0.399677455, -0.733629823, -0.227238804, -0.508734763);
    L2_1 += L1_0.w * NS_F4(0.653433084, -0.791518033, -0.456590235, 0.149525076);
    L2_0 += L1_1.x * NS_F4(-0.292001694, 0.985292852, -0.589118302, 0.479212582);
    L2_1 += L1_1.x * NS_F4(-0.289282173, -0.153876811, 0.313690931, -0.284967393);
    L2_0 += L1_1.y * NS_F4(-0.705921650, 1.511271238, 0.121376395, -0.272067428);
    L2_1 += L1_1.y * NS_F4(-0.591990471, -0.334467381, 0.468876064, 0.178908154);
    L2_0 += L1_1.z * NS_F4(0.166201472, 0.061327461, 0.546675384, 0.188020319);
    L2_1 += L1_1.z * NS_F4(0.336798221, -0.062899776, 0.756376743, -0.154422954);
    L2_0 += L1_1.w * NS_F4(0.173724920, 0.579435706, -0.939870715, 0.236442909);
    L2_1 += L1_1.w * NS_F4(-0.537650526, -0.262128472, -0.435181290, -0.166146249);
    L2_0 = PReLU4(L2_0, NS_F4(-0.072071090, -0.004087156, -0.247459367, -0.088967934));
    L2_1 = PReLU4(L2_1, NS_F4(-0.053504035, -0.305046439, 0.760516226, 0.001767404));

    // Layer 3: 8 -> 1 (2 float4 muls + sum)
    NS_F4 outAcc = L2_0 * NS_F4(-0.090365753, -0.633852005, 0.113057695, 0.171001107);
    outAcc += L2_1 * NS_F4(0.191915110, -0.131783545, -0.064130835, 0.110772520);
    return (NS_F1)-0.006129048 + (outAcc.x + outAcc.y) + (outAcc.z + outAcc.w);
}
#endif

// ----------------------------------------------------------------------------
// Model 3: SDR Fast (Barbatos Balanced D4-distilled 9->4->4->1 | 56 FMAs)
// ----------------------------------------------------------------------------
#if (NEURAL_SHARPEN_MODEL == 0) || (NEURAL_SHARPEN_MODEL == 3)
NS_F1 RunModel_SDR_Fast(
    NS_F1 f0, NS_F1 f1, NS_F1 f2, NS_F1 f3, NS_F1 f4,
    NS_F1 f5, NS_F1 f6, NS_F1 f7, NS_F1 f8)
{
    // Layer 1: 9 D4-invariant features -> 4 (9 float4 FMAs, 1 float4 register)
    NS_F4 L1 = NS_F4(-0.021602197, -0.037732009, -0.031781912, 0.003739639);
    L1 += f0 * NS_F4(0.490581721, 0.470121324, 0.032057382, -0.304590225);
    L1 += f1 * NS_F4(0.515552700, -3.694405079, 4.940162659, -5.152735710);
    L1 += f2 * NS_F4(2.292732239, -0.257025272, -3.482381105, 1.976642013);
    L1 += f3 * NS_F4(0.605435491, 0.066763438, 0.347984612, -0.520679593);
    L1 += f4 * NS_F4(0.388647079, -0.061712220, 0.022914547, 0.111411117);
    L1 += f5 * NS_F4(0.395523220, 0.052985273, 0.120051131, -0.413724184);
    L1 += f6 * NS_F4(0.229209855, -0.176119968, 0.017499449, 0.384687394);
    L1 += f7 * NS_F4(-0.246686488, -0.209233299, -0.273828566, 0.398813099);
    L1 += f8 * NS_F4(0.037717190, 0.020286521, -0.018663839, 0.283268660);
    L1 = PReLU4(L1, NS_F4(-0.576455534, -0.116835482, -0.668418586, -0.363026619));

    // Layer 2: 4 -> 4 (4 float4 FMAs, 1 float4 register)
    NS_F4 L2 = NS_F4(0.528029621, 0.066236846, -0.068031587, 0.424274743);
    L2 += L1.x * NS_F4(-1.067868233, -0.235955998, 0.821404099, -0.244782045);
    L2 += L1.y * NS_F4(0.310634166, -0.758111000, -0.275063127, -0.956197739);
    L2 += L1.z * NS_F4(-0.256804377, -1.819971204, 2.701256275, 0.277401924);
    L2 += L1.w * NS_F4(-0.018259861, 2.818995237, -1.965307236, 0.453616083);
    L2 = PReLU4(L2, NS_F4(0.020508764, -0.887271762, -0.660406947, -0.984633923));

    // Layer 3: 4 -> 1 (1 float4 mul + sum)
    NS_F4 outAcc = L2 * NS_F4(0.488787711, -0.190372065, 0.301346272, -0.362045377);
    return (NS_F1)-0.091703318 + (outAcc.x + outAcc.y) + (outAcc.z + outAcc.w);
}
#endif

// ----------------------------------------------------------------------------
// Model 4: SDR HQ (Barbatos Exact 12-Channel 9->12->12->1 | 264 FMAs)
// ----------------------------------------------------------------------------
#if (NEURAL_SHARPEN_MODEL == 0) || (NEURAL_SHARPEN_MODEL == 4)
NS_F1 RunModel_SDR_HQ(
    NS_F1 p0, NS_F1 p1, NS_F1 p2,
    NS_F1 p3, NS_F1 p4, NS_F1 p5,
    NS_F1 p6, NS_F1 p7, NS_F1 p8)
{
    // Layer 1: 3x3 Conv (1 -> 12 channels)
    NS_F4 L1_0 = NS_F4(0.013958196, -0.034602143, 0.017349342, 0.051420901);
    NS_F4 L1_1 = NS_F4(-0.002181380, 0.005415063, -0.001871437, -0.040856525);
    NS_F4 L1_2 = NS_F4(0.021341776, 0.016098073, -0.027485607, -0.000488010);

    L1_0 += p0 * NS_F4(0.157846898, -0.124734171, -0.127510592, -0.142722160);
    L1_1 += p0 * NS_F4(-0.081266180, -0.035668157, -0.128144190, 0.029555680);
    L1_2 += p0 * NS_F4(0.210917711, -0.152093813, -0.240400285, 0.259769797);
    L1_0 += p1 * NS_F4(-0.018440859, -0.024522314, -0.128880441, -0.146906286);
    L1_1 += p1 * NS_F4(0.013216234, 0.053734783, 0.141454548, 0.003527662);
    L1_2 += p1 * NS_F4(-0.405102581, -0.348911375, -0.129119381, 0.220478624);
    L1_0 += p2 * NS_F4(0.160163894, 0.025609946, -0.154936627, 0.000249316);
    L1_1 += p2 * NS_F4(0.003316377, 0.011136279, 0.057656068, -0.143218592);
    L1_2 += p2 * NS_F4(0.270902693, 0.031090865, -0.147552043, 0.070456423);
    L1_0 += p3 * NS_F4(-0.024166472, -0.277416319, 0.124570601, -0.051763635);
    L1_1 += p3 * NS_F4(-0.063075431, 0.229678214, 0.024368009, 0.056972858);
    L1_2 += p3 * NS_F4(-0.169356808, 0.238923475, -0.007092264, 0.328647912);
    L1_0 += p4 * NS_F4(-0.493815362, 0.346248239, 0.331841409, 0.500756621);
    L1_1 += p4 * NS_F4(-0.000619092, -0.624130189, -0.436149389, 0.508056283);
    L1_2 += p4 * NS_F4(0.077492014, 0.104612425, -0.268455684, -0.233587697);
    L1_0 += p5 * NS_F4(-0.042992529, -0.168081835, -0.129785717, 0.158413351);
    L1_1 += p5 * NS_F4(0.051667836, 0.455829173, 0.141271994, -0.077929094);
    L1_2 += p5 * NS_F4(0.113687925, 0.209046662, -0.484994620, -0.358390838);
    L1_0 += p6 * NS_F4(0.177939489, 0.052703582, -0.057644196, -0.147503659);
    L1_1 += p6 * NS_F4(-0.029891005, -0.118537180, 0.029043604, 0.004845856);
    L1_2 += p6 * NS_F4(0.132930592, -0.184339643, -0.218361959, 0.174553171);
    L1_0 += p7 * NS_F4(-0.058614843, -0.305103749, 0.254780143, -0.034503106);
    L1_1 += p7 * NS_F4(0.153854638, 0.107778028, 0.209778413, -0.009218552);
    L1_2 += p7 * NS_F4(-0.360170394, -0.132584587, 0.632588685, -0.138400137);
    L1_0 += p8 * NS_F4(0.190503091, 0.291831911, -0.109605379, -0.063311636);
    L1_1 += p8 * NS_F4(0.040927604, -0.064029731, 0.092040010, -0.070735231);
    L1_2 += p8 * NS_F4(0.178212926, 0.068329029, -0.240759194, -0.314655423);

    L1_0 = PReLU4(L1_0, NS_F4(-2.387171745, -0.272749335, -2.923240185, -0.953309059));
    L1_1 = PReLU4(L1_1, NS_F4(-2.168637514, 0.855447471, -0.171175957, 0.460944146));
    L1_2 = PReLU4(L1_2, NS_F4(0.312436283, -0.096803114, -0.173512161, -1.026450276));

    // Layer 2: 1x1 Dense (12 -> 12 channels), column-major vector FMAs
    NS_F4 L2_0 = NS_F4(0.031355277, 0.220565408, -0.028643996, -0.000396760);
    NS_F4 L2_1 = NS_F4(0.053762030, 0.191098660, 0.028867338, -0.012472775);
    NS_F4 L2_2 = NS_F4(0.009898989, -0.032807596, 0.000105271, -0.024801077);

    L2_0 += L1_0.x * NS_F4(-0.073890910, -0.354415715, 0.864738226, -0.159830540);
    L2_1 += L1_0.x * NS_F4(0.471214026, -0.918480992, -0.821215689, 0.160448000);
    L2_2 += L1_0.x * NS_F4(-1.269040704, -0.877907932, -1.432761431, -0.141609788);
    L2_0 += L1_0.y * NS_F4(0.442915738, 0.255197883, -0.477833390, 0.038192000);
    L2_1 += L1_0.y * NS_F4(0.549063981, -0.645617664, -0.385795057, 0.688369751);
    L2_2 += L1_0.y * NS_F4(-0.059846044, -0.114583023, -0.421258569, -0.390305877);
    L2_0 += L1_0.z * NS_F4(0.062885523, -0.292075455, -0.162099168, -0.158631608);
    L2_1 += L1_0.z * NS_F4(-0.014970109, -0.418581784, 0.239962846, 0.691993833);
    L2_2 += L1_0.z * NS_F4(0.084006079, 0.211630091, 0.412224859, 0.055484608);
    L2_0 += L1_0.w * NS_F4(-0.237529442, -0.725630701, -0.246071026, 0.733967006);
    L2_1 += L1_0.w * NS_F4(-0.376401037, 0.288688481, 0.137052476, -0.424544305);
    L2_2 += L1_0.w * NS_F4(0.706222057, 0.710830331, 0.558480740, 0.364328563);
    L2_0 += L1_1.x * NS_F4(-0.008712847, 0.136713073, -0.014323278, 0.160120249);
    L2_1 += L1_1.x * NS_F4(0.332775176, 0.145794243, -0.084028967, 0.312038898);
    L2_2 += L1_1.x * NS_F4(0.175326273, 0.375253499, -0.483496517, -0.040529206);
    L2_0 += L1_1.y * NS_F4(2.043683290, 1.056981683, -1.849385142, -1.340586066);
    L2_1 += L1_1.y * NS_F4(-0.024426594, -0.145882696, -1.247046232, 1.263586879);
    L2_2 += L1_1.y * NS_F4(-0.270830810, 0.119935840, -1.311672688, -1.643486500);
    L2_0 += L1_1.z * NS_F4(0.222858787, 0.002627724, -0.047311105, -0.508502781);
    L2_1 += L1_1.z * NS_F4(0.425284505, -0.765440702, -0.231615975, 0.364498079);
    L2_2 += L1_1.z * NS_F4(-0.473862469, -0.175328150, 0.200376466, -0.170545414);
    L2_0 += L1_1.w * NS_F4(-0.048534606, -0.462668061, -0.018056788, 0.158020362);
    L2_1 += L1_1.w * NS_F4(0.222185135, -0.024649546, 0.664888382, 0.522409737);
    L2_2 += L1_1.w * NS_F4(0.326092124, 0.249779537, -0.228427365, -0.095221654);
    L2_0 += L1_2.x * NS_F4(-1.483291268, -0.399437845, 1.759939194, 0.717141092);
    L2_1 += L1_2.x * NS_F4(0.051209208, 0.305358291, 0.262363881, -0.222656667);
    L2_2 += L1_2.x * NS_F4(-0.319517046, -0.355080426, -0.786878586, 0.965228558);
    L2_0 += L1_2.y * NS_F4(-0.006965798, 0.087671049, 0.065428883, -0.080086760);
    L2_1 += L1_2.y * NS_F4(0.561254084, -0.254941225, -2.439566135, -0.202635348);
    L2_2 += L1_2.y * NS_F4(-0.295663029, -0.660095990, 0.552567244, -0.123915620);
    L2_0 += L1_2.z * NS_F4(0.160122022, -0.143500865, -0.316779077, 0.126877829);
    L2_1 += L1_2.z * NS_F4(-0.455035418, -0.346134901, -0.590004444, -0.225798979);
    L2_2 += L1_2.z * NS_F4(-0.056098495, 0.286984503, -0.875478148, 0.122943603);
    L2_0 += L1_2.w * NS_F4(0.114788808, -0.267752349, -0.108699806, -0.354385585);
    L2_1 += L1_2.w * NS_F4(-0.320654094, -0.292018741, -0.150398821, -0.067541674);
    L2_2 += L1_2.w * NS_F4(-0.444056034, 0.303410649, 0.512069345, 0.157081172);

    L2_0 = PReLU4(L2_0, NS_F4(-1.785561442, -0.498042375, -0.242182761, -1.958031893));
    L2_1 = PReLU4(L2_1, NS_F4(-5.690943241, -0.729003668, -0.219683945, -3.025264025));
    L2_2 = PReLU4(L2_2, NS_F4(-2.192382336, -1.276227236, -0.214304626, -2.779862165));

    // Layer 3: Output projection (12 -> 1)
    NS_F4 outAcc = L2_0 * NS_F4(-1.723722577, -1.003309250, 1.881006837, 0.553851724);
    outAcc += L2_1 * NS_F4(-0.404766232, 0.851177633, 0.785482407, -0.269340128);
    outAcc += L2_2 * NS_F4(-0.382485956, 0.502349734, -0.833594918, 1.040693045);
    return (NS_F1)0.041042306 + (outAcc.x + outAcc.y) + (outAcc.z + outAcc.w);
}
#endif


// ============================================================================
// 5. MOTION ADAPTATION PASS, APPLY SHADER & TECHNIQUE
// ============================================================================

#if NSHDR_MOTION_COMPILED
groupshared int   gs_MotionAction; // 0 = disabled, 1 = generated/sub-12ms smooth, 2 = init snapshot, 3 = measure + smooth
groupshared int   gs_MotionMode;
groupshared float gs_MotionDtMs;
groupshared float gs_MotionStepMs;
groupshared float gs_MotionPrevMean;
groupshared float gs_MotionCurrMean;
groupshared float gs_MotionBuf[512];
groupshared float gs_MotionRedA[256];
groupshared float gs_MotionColA[16];

float4 MotionSampleCellLuma4(int gx, int gy, int mode)
{
    float2 cellOrigin = float2(float(gx) * (1.0 / 32.0), float(gy) * (1.0 / 16.0));
    float2 q0 = cellOrigin + float2(0.25 / 32.0, 0.25 / 16.0);
    float2 q1 = cellOrigin + float2(0.75 / 32.0, 0.25 / 16.0);
    float2 q2 = cellOrigin + float2(0.25 / 32.0, 0.75 / 16.0);
    float2 q3 = cellOrigin + float2(0.75 / 32.0, 0.75 / 16.0);

    float3 c0 = tex2Dlod(ReShade::BackBuffer, float4(q0, 0.0, 0.0)).rgb;
    float3 c1 = tex2Dlod(ReShade::BackBuffer, float4(q1, 0.0, 0.0)).rgb;
    float3 c2 = tex2Dlod(ReShade::BackBuffer, float4(q2, 0.0, 0.0)).rgb;
    float3 c3 = tex2Dlod(ReShade::BackBuffer, float4(q3, 0.0, 0.0)).rgb;

    return float4(
        ExtractLuma(c0, mode),
        ExtractLuma(c1, mode),
        ExtractLuma(c2, mode),
        ExtractLuma(c3, mode));
}

float4 MotionSwapPrevCell4(int gx, int gy, float4 currQ)
{
    int bx = gx * 2;
    int by = gy * 2;
    float4 prevQ = float4(
        tex2Dfetch(StorageMotionPrev, int2(bx,     by)),
        tex2Dfetch(StorageMotionPrev, int2(bx + 1, by)),
        tex2Dfetch(StorageMotionPrev, int2(bx,     by + 1)),
        tex2Dfetch(StorageMotionPrev, int2(bx + 1, by + 1)));

    tex2Dstore(StorageMotionPrev, int2(bx,     by),     currQ.x);
    tex2Dstore(StorageMotionPrev, int2(bx + 1, by),     currQ.y);
    tex2Dstore(StorageMotionPrev, int2(bx,     by + 1), currQ.z);
    tex2Dstore(StorageMotionPrev, int2(bx + 1, by + 1), currQ.w);
    return prevQ;
}

float MotionComputeCellRaw(float4 currQ, float4 prevQ, int gx, int gy, float meanCurr, float prevMean, float rateScale)
{
    if (gs_MotionDtMs > 200.0)
        return 0.0;

    float4 dRaw = abs(currQ - prevQ);
    float4 dZm  = abs((currQ - meanCurr) - (prevQ - prevMean));
    float4 d4   = min(dRaw, dZm) * rateScale;

    // Trimmed mean of the 2 middle quadrants: eliminates intra-cell cancellation while rejecting 1-tap aliasing spikes.
    float dMin = min(min(d4.x, d4.y), min(d4.z, d4.w));
    float dMax = max(max(d4.x, d4.y), max(d4.z, d4.w));
    float dMidMean = 0.5 * (d4.x + d4.y + d4.z + d4.w - dMin - dMax);

    // Local contrast from both intra-cell 4-quadrant span (curr & prev) and orthogonal cell neighbors.
    float cMax = max(max(currQ.x, currQ.y), max(currQ.z, currQ.w));
    float cMin = min(min(currQ.x, currQ.y), min(currQ.z, currQ.w));
    float pMax = max(max(prevQ.x, prevQ.y), max(prevQ.z, prevQ.w));
    float pMin = min(min(prevQ.x, prevQ.y), min(prevQ.z, prevQ.w));
    float cSpan = cMax - cMin;
    float pSpan = pMax - pMin;
    float mL = gs_MotionBuf[gy * 32 + max(gx - 1, 0)];
    float mR = gs_MotionBuf[gy * 32 + min(gx + 1, 31)];
    float mU = gs_MotionBuf[max(gy - 1, 0) * 32 + gx];
    float mD = gs_MotionBuf[min(gy + 1, 15) * 32 + gx];
    float nbrContrast = 0.5 * (abs(mR - mL) + abs(mD - mU));
    float localContrast = max(max(cSpan, pSpan), nbrContrast);

    // Gentle contrast normalization + post-saturate near-black gate (suppresses RT/PQ shadow boiling near black).
    float dEff = max(dMidMean - 0.0035, 0.0);
    float normSpd = (dEff * MotionSensitivity) / (0.045 + 0.55 * localContrast);
    float cellPeak = max(cMax, pMax);
    float darkGate = smoothstep(0.04, 0.14, cellPeak);
    return saturate(normSpd * 5.0) * darkGate;
}

float MotionSpatialFilter(int gx, int gy)
{
    float rawCenter = gs_MotionBuf[gy * 32 + gx];
    float sum = 0.0;
    [unroll]
    for (int dy = -1; dy <= 1; ++dy)
    {
        int ny = clamp(gy + dy, 0, 15);
        float wy = (dy == 0) ? 2.0 : 1.0;
        [unroll]
        for (int dx = -1; dx <= 1; ++dx)
        {
            int nx = clamp(gx + dx, 0, 31);
            float wx = (dx == 0) ? 2.0 : 1.0;
            sum += gs_MotionBuf[ny * 32 + nx] * (wx * wy);
        }
    }
    float blurMot = sum * (1.0 / 16.0);
    // Keep static HUD / viewmodels clean even beside moving regions while
    // smoothly feathering moving regions and damping isolated 1-cell noise.
    float localGate = saturate(rawCenter * 2.5 + 0.15);
    return saturate(blurMot * 1.20 * localGate);
}

// Single 1x1x1 threadgroup (256 threads, 2 cells/thread) building a 32x16 coarse regional motion mask
// from 64x32 sub-quadrant samples. Measurement is gated by wall-clock timer (source="timer", >=12 ms)
// so FrameGen generated frames never trigger false zero-motion drops or extra BackBuffer reads, while
// per-cell smoothing steps smoothly on EVERY frame (real + generated).
// All barriers sit unconditionally at top level (zero returns before any barrier -> 100% FXC X3663-safe).
void CS_UpdateMotion(uint3 gtid : SV_GroupThreadID)
{
    uint lane = gtid.y * 16u + gtid.x;
    int idx0 = int(lane);
    int idx1 = int(lane + 256u);
    int gx0 = idx0 & 31;
    int gy0 = idx0 >> 5;
    int gx1 = idx1 & 31;
    int gy1 = idx1 >> 5;

    if (lane == 0u)
    {
        int action = 0;
        float dtMs = 16.666667;
        float stepMs = 8.333333;
        float prevMean = 0.0;

#if NSHDR_DYNAMIC_CSPACE
        gs_MotionMode = ResolveColorSpaceMode();
#elif BUFFER_COLOR_SPACE == 3
        gs_MotionMode = MODE_PQ;
#elif BUFFER_COLOR_SPACE == 2
        gs_MotionMode = MODE_SCRGB;
#else
        gs_MotionMode = MODE_SDR;
#endif

        if (MotionBoost <= 0.0001)
        {
            if (tex2Dfetch(StorageMotionClock, int2(0, 0)) != 0)
            {
                tex2Dstore(StorageMotionClock, int2(0, 0), 0);
                tex2Dstore(StorageMotionClock, int2(2, 0), 0);
                tex2Dstore(StorageMotionState, int2(0, 0), 0.0);
            }
        }
        else
        {
            int initialized = tex2Dfetch(StorageMotionClock, int2(0, 0));
            uint nowMs = MotionClockMs;
            if (initialized == 0)
            {
                tex2Dstore(StorageMotionClock, int2(0, 0), 1);
                tex2Dstore(StorageMotionClock, int2(1, 0), int(nowMs));
                tex2Dstore(StorageMotionClock, int2(2, 0), 0);
                tex2Dstore(StorageMotionState, int2(0, 0), 0.0);
                tex2Dstore(StorageMotionState, int2(3, 0), 8.333333);
                action = 2;
            }
            else
            {
                uint lastMs = uint(tex2Dfetch(StorageMotionClock, int2(1, 0)));
                int execs = tex2Dfetch(StorageMotionClock, int2(2, 0)) + 1;
                uint deltaMs = nowMs - lastMs;

                if (deltaMs >= 12u)
                {
                    tex2Dstore(StorageMotionClock, int2(1, 0), int(nowMs));
                    tex2Dstore(StorageMotionClock, int2(2, 0), 0);
                    dtMs = float(min(deltaMs, 250u));

                    float measuredStep = clamp(dtMs / float(max(execs, 1)), 1.0, 50.0);
                    float prevEst = tex2Dfetch(StorageMotionState, int2(3, 0));
                    stepMs = (prevEst > 0.5) ? lerp(prevEst, measuredStep, 0.25) : measuredStep;
                    tex2Dstore(StorageMotionState, int2(3, 0), stepMs);

                    prevMean = tex2Dfetch(StorageMotionState, int2(1, 0));
                    action = 3;
                }
                else
                {
                    tex2Dstore(StorageMotionClock, int2(2, 0), min(execs, 64));
                    stepMs = clamp(tex2Dfetch(StorageMotionState, int2(3, 0)), 1.0, 50.0);
                    action = 1;
                }
            }
        }

        gs_MotionAction = action;
        gs_MotionDtMs = dtMs;
        gs_MotionStepMs = stepMs;
        gs_MotionPrevMean = prevMean;
    }
    barrier();

    // Stage 1: Action 2 (init) or 3 (measure) samples 64x32 sub-quadrant lumas and swaps with previous snapshot.
    float4 curr0 = float4(0.0, 0.0, 0.0, 0.0);
    float4 curr1 = float4(0.0, 0.0, 0.0, 0.0);
    float4 prev0 = float4(0.0, 0.0, 0.0, 0.0);
    float4 prev1 = float4(0.0, 0.0, 0.0, 0.0);
    float laneMeanSum = 0.0;
    if (gs_MotionAction >= 2)
    {
        curr0 = MotionSampleCellLuma4(gx0, gy0, gs_MotionMode);
        curr1 = MotionSampleCellLuma4(gx1, gy1, gs_MotionMode);
        prev0 = MotionSwapPrevCell4(gx0, gy0, curr0);
        prev1 = MotionSwapPrevCell4(gx1, gy1, curr1);

        float cellMean0 = 0.25 * (curr0.x + curr0.y + curr0.z + curr0.w);
        float cellMean1 = 0.25 * (curr1.x + curr1.y + curr1.z + curr1.w);
        gs_MotionBuf[idx0] = cellMean0;
        gs_MotionBuf[idx1] = cellMean1;
        laneMeanSum = cellMean0 + cellMean1;
    }
    gs_MotionRedA[lane] = laneMeanSum;
    barrier();

    // Stage 2: Reduce current frame mean luma across all 512 cells.
    if (lane < 16u)
    {
        float s = 0.0;
        if (gs_MotionAction >= 2)
        {
            uint baseIdx = lane * 16u;
            [unroll]
            for (uint k = 0u; k < 16u; ++k)
                s += gs_MotionRedA[baseIdx + k];
        }
        gs_MotionColA[lane] = s;
    }
    barrier();

    if ((lane == 0u) && (gs_MotionAction >= 2))
    {
        float total = 0.0;
        [unroll]
        for (uint k = 0u; k < 16u; ++k)
            total += gs_MotionColA[k];
        float meanCurr = total * (1.0 / 512.0);
        gs_MotionCurrMean = meanCurr;
        tex2Dstore(StorageMotionState, int2(1, 0), meanCurr);
    }
    barrier();

    // Stage 3: Action 3 computes per-cell trimmed-mean quadrant diff with local contrast normalization.
    float raw0 = 0.0;
    float raw1 = 0.0;
    if (gs_MotionAction == 3)
    {
        float rateScale = 16.666667 / clamp(gs_MotionDtMs, 12.0, 100.0);
        raw0 = MotionComputeCellRaw(curr0, prev0, gx0, gy0, gs_MotionCurrMean, gs_MotionPrevMean, rateScale);
        raw1 = MotionComputeCellRaw(curr1, prev1, gx1, gy1, gs_MotionCurrMean, gs_MotionPrevMean, rateScale);
    }
    barrier();

    if (gs_MotionAction == 3)
    {
        gs_MotionBuf[idx0] = raw0;
        gs_MotionBuf[idx1] = raw1;
    }
    barrier();

    // Stage 4: Spatial 3x3 HUD-preserving filter + FrameGen-smooth per-cell temporal smoothing.
    float decayMs = max(MotionDecayMs, 20.0);
    float peakLane = 0.0;
    if (gs_MotionAction == 1)
    {
        float p0 = tex2Dfetch(StorageMotionMask, int2(gx0, gy0));
        float p1 = tex2Dfetch(StorageMotionMask, int2(gx1, gy1));
        float t0 = tex2Dfetch(StorageMotionTarget, int2(gx0, gy0));
        float t1 = tex2Dfetch(StorageMotionTarget, int2(gx1, gy1));

        float tau0 = (t0 > p0) ? 30.0 : decayMs;
        float tau1 = (t1 > p1) ? 30.0 : decayMs;
        float s0 = lerp(p0, t0, 1.0 - exp(-gs_MotionStepMs / tau0));
        float s1 = lerp(p1, t1, 1.0 - exp(-gs_MotionStepMs / tau1));

        tex2Dstore(StorageMotionMask, int2(gx0, gy0), s0);
        tex2Dstore(StorageMotionMask, int2(gx1, gy1), s1);
        peakLane = max(s0, s1);
    }
    else if (gs_MotionAction == 2)
    {
        tex2Dstore(StorageMotionMask, int2(gx0, gy0), 0.0);
        tex2Dstore(StorageMotionMask, int2(gx1, gy1), 0.0);
        tex2Dstore(StorageMotionTarget, int2(gx0, gy0), 0.0);
        tex2Dstore(StorageMotionTarget, int2(gx1, gy1), 0.0);
    }
    else if (gs_MotionAction == 3)
    {
        float t0 = MotionSpatialFilter(gx0, gy0);
        float t1 = MotionSpatialFilter(gx1, gy1);

        float p0 = tex2Dfetch(StorageMotionMask, int2(gx0, gy0));
        float p1 = tex2Dfetch(StorageMotionMask, int2(gx1, gy1));
        float tau0 = (t0 > p0) ? 30.0 : decayMs;
        float tau1 = (t1 > p1) ? 30.0 : decayMs;
        float s0 = lerp(p0, t0, 1.0 - exp(-gs_MotionStepMs / tau0));
        float s1 = lerp(p1, t1, 1.0 - exp(-gs_MotionStepMs / tau1));

        tex2Dstore(StorageMotionMask, int2(gx0, gy0), s0);
        tex2Dstore(StorageMotionMask, int2(gx1, gy1), s1);
        tex2Dstore(StorageMotionTarget, int2(gx0, gy0), t0);
        tex2Dstore(StorageMotionTarget, int2(gx1, gy1), t1);
        peakLane = max(s0, s1);
    }
    gs_MotionRedA[lane] = peakLane;
    barrier();

    // Stage 5: Reduce peak active smoothed motion across all 512 cells for VS_Apply culling & MotionOSD.
    if (lane < 16u)
    {
        float maxA = 0.0;
        if ((gs_MotionAction == 1) || (gs_MotionAction == 3))
        {
            uint baseIdx = lane * 16u;
            [unroll]
            for (uint k = 0u; k < 16u; ++k)
                maxA = max(maxA, gs_MotionRedA[baseIdx + k]);
        }
        gs_MotionColA[lane] = maxA;
    }
    barrier();

    if ((lane == 0u) && ((gs_MotionAction == 1) || (gs_MotionAction == 3)))
    {
        float peakS = 0.0;
        [unroll]
        for (uint k = 0u; k < 16u; ++k)
            peakS = max(peakS, gs_MotionColA[k]);
        tex2Dstore(StorageMotionState, int2(0, 0), peakS);
    }
}
#endif

void VS_Apply(
    in uint id : SV_VertexID,
    out float4 position : SV_Position,
    out float2 uv : TEXCOORD0
#if NSHDR_MOTION_COMPILED
    , out nointerpolation float outEffectiveIntensity : TEXCOORD1
#endif
#if NSHDR_DYNAMIC_CSPACE
    , out nointerpolation int outMode : TEXCOORD2
    , out nointerpolation float4 outSuppressParams : TEXCOORD3
#endif
    )
{
#if NSHDR_DYNAMIC_CSPACE
    outMode = ResolveColorSpaceMode();
#endif

    float effectiveIntensity = Intensity;
#if NSHDR_MOTION_COMPILED
    if (MotionBoost > 0.0001)
    {
        float motionFactor = saturate(tex2Dlod(sMotionState, float4(0.125, 0.5, 0.0, 0.0)).r);
        effectiveIntensity += MotionBoost * motionFactor;
    }
    outEffectiveIntensity = effectiveIntensity;
#endif

#if ENABLE_DEBUG_VIEWS
    bool active = (effectiveIntensity > 0.0001) || (ViewMode != 0);
#else
    bool active = (effectiveIntensity > 0.0001);
#endif
    if (!active)
    {
        position = float4(-2.0, -2.0, 0.0, 1.0);
        uv = float2(0.0, 0.0);
#if NSHDR_DYNAMIC_CSPACE
        outSuppressParams = float4(0.0, 0.0, 0.0, 0.0);
#endif
        return;
    }

    uv.x = (id == 2u) ? 2.0 : 0.0;
    uv.y = (id == 1u) ? 2.0 : 0.0;
#if NSHDR_DYNAMIC_CSPACE
    if (outMode == MODE_SDR)
        outSuppressParams = float4(0.25, 4.0, 0.10, 6.0);
    else
        outSuppressParams = float4(0.18, 5.0, 0.075, 8.0);
#endif
    position = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
}

// Monotonic silhouette classifier combining four-cell diagonal coherence,
// normalized Sobel edge energy via the exact parallelogram identity
// (gx^2 + gy^2 = 2 * (sumA^2 + sumB^2), reusing sumA/sumB from agreement),
// and gradient sign agreement (rejects 1-px peaks, ridges, and fine texture).
float AntiHaloEdgeMask(float p0, float p1, float p2, float p3, float p4,
                             float p5, float p6, float p7, float p8, float localRange, bool hdr)
{
    float4 a = float4(p4 - p0, p5 - p1, p7 - p3, p8 - p4);
    float4 b = float4(p1 - p3, p2 - p4, p4 - p6, p5 - p7);

    float aa = dot(a, a);
    float bb = dot(b, b);
    float ab2 = 2.0 * dot(a, b);
    float trace = aa + bb;
    float diff = aa - bb;
    float coherence2 = saturate((diff * diff + ab2 * ab2) / max(trace * trace, 2.5e-13));

    const float4 ones = float4(1.0, 1.0, 1.0, 1.0);
    float sumA = dot(a, ones);
    float sumB = dot(b, ones);
    float agreement = saturate(max(abs(sumA), abs(sumB)) /
                               max(dot(max(abs(a), abs(b)), ones), 5e-7));

    // Keep the original coherence-only classifier for SDR.
    float edgeStrength = coherence2;
    if (hdr)
    {
        float edgeEnergy = (sumA * sumA + sumB * sumB) / max(8.0 * localRange * localRange, 1.25e-13);
        edgeStrength = max(coherence2, edgeEnergy);
    }

    return smoothstep(0.45, 0.85, edgeStrength) *
           smoothstep(0.65, 0.90, agreement) *
           smoothstep(0.008, 0.016, localRange);
}

#if NSHDR_DYNAMIC_CSPACE || (BUFFER_COLOR_SPACE == 2) || (BUFFER_COLOR_SPACE == 3)
// Fast perceptual saturation proxy (0 = neutral gray, higher = vivid chroma).
float PerceptualPQSat(float3 origColor, int mode)
{
    float3 c = (mode == MODE_PQ) ? saturate(origColor) : max(origColor, 0.0);
    float cMax = max(c.r, max(c.g, c.b));
    float cMin = min(c.r, min(c.g, c.b));
    float sat;
#if NSHDR_DYNAMIC_CSPACE
    [branch]
#endif
    if (mode == MODE_PQ)
    {
        sat = (cMax - cMin) / max(cMax, 1e-4);
    }
    else
    {
        float r = (cMax > 1e-6) ? (cMin / cMax) : 1.0;
        sat = 0.72 * (1.0 - sqrt(sqrt(r)));
    }
    return sat;
}
#endif

void PS_Apply(
    float4 vpos : SV_Position,
    float2 uv : TEXCOORD0
#if NSHDR_MOTION_COMPILED
    , nointerpolation float effectiveIntensity : TEXCOORD1
#endif
#if NSHDR_DYNAMIC_CSPACE
    , nointerpolation int mode : TEXCOORD2
    , nointerpolation float4 suppressParams : TEXCOORD3
#endif
    , out float4 outColor : SV_Target)
{
#if !NSHDR_MOTION_COMPILED
    const float effectiveIntensity = Intensity;
#endif
#if !NSHDR_DYNAMIC_CSPACE
    #if BUFFER_COLOR_SPACE == 3
        const int mode = MODE_PQ;
        const float4 suppressParams = float4(0.18, 5.0, 0.075, 8.0);
    #elif BUFFER_COLOR_SPACE == 2
        const int mode = MODE_SCRGB;
        const float4 suppressParams = float4(0.18, 5.0, 0.075, 8.0);
    #else
        const int mode = MODE_SDR;
        const float4 suppressParams = float4(0.25, 4.0, 0.10, 6.0);
    #endif
#endif

    const float px = BUFFER_RCP_WIDTH;
    const float py = BUFFER_RCP_HEIGHT;

    // 9-Tap POINT sampling with pre-reduced coordinates (4 scalar adds instead of 16).
    float xL = uv.x - px;
    float xR = uv.x + px;
    float yT = uv.y - py;
    float yB = uv.y + py;

    float3 origColor = tex2Dlod(sBackBufferPoint, float4(uv, 0.0, 0.0)).rgb;
#if NSHDR_MOTION_COMPILED
    float pixelIntensity = effectiveIntensity;
    [branch]
    if (MotionBoost > 0.0001)
    {
        float localMot = saturate(tex2Dlod(sMotionMask, float4(uv, 0.0, 0.0)).r);
#if ENABLE_DEBUG_VIEWS
        [branch]
        if (ViewMode == 4)
        {
            outColor = float4(DrawMotionMaskHeatmap(origColor, localMot, mode), 1.0);
            return;
        }
#endif
        pixelIntensity = Intensity + MotionBoost * localMot;
        [branch]
        if ((Intensity <= 0.0001) && (localMot <= 0.0001)
#if ENABLE_DEBUG_VIEWS
            && (ViewMode == 0)
#endif
        )
        {
            outColor = float4(origColor, 1.0);
            return;
        }
    }
#if ENABLE_DEBUG_VIEWS
    else
    {
        [branch]
        if (ViewMode == 4)
        {
            outColor = float4(origColor, 1.0);
            return;
        }
    }
#endif
#else
    const float pixelIntensity = effectiveIntensity;
#endif
    float p0, p1, p2, p3, p4, p5, p6, p7, p8;
#if !NSHDR_DYNAMIC_CSPACE
    p4 = ExtractLuma(origColor, mode);
    p0 = ExtractLuma(tex2Dlod(sBackBufferPoint, float4(xL,   yT,   0.0, 0.0)).rgb, mode);
    p1 = ExtractLuma(tex2Dlod(sBackBufferPoint, float4(uv.x, yT,   0.0, 0.0)).rgb, mode);
    p2 = ExtractLuma(tex2Dlod(sBackBufferPoint, float4(xR,   yT,   0.0, 0.0)).rgb, mode);
    p3 = ExtractLuma(tex2Dlod(sBackBufferPoint, float4(xL,   uv.y, 0.0, 0.0)).rgb, mode);
    p5 = ExtractLuma(tex2Dlod(sBackBufferPoint, float4(xR,   uv.y, 0.0, 0.0)).rgb, mode);
    p6 = ExtractLuma(tex2Dlod(sBackBufferPoint, float4(xL,   yB,   0.0, 0.0)).rgb, mode);
    p7 = ExtractLuma(tex2Dlod(sBackBufferPoint, float4(uv.x, yB,   0.0, 0.0)).rgb, mode);
    p8 = ExtractLuma(tex2Dlod(sBackBufferPoint, float4(xR,   yB,   0.0, 0.0)).rgb, mode);
#else
    [branch]
    if (mode == MODE_SCRGB)
    {
        p4 = FastLinearToPQ(max(dot(origColor, LUMA_709), 0.0) * SCRGB_TO_PQ_LINEAR);
        p0 = FastLinearToPQ(max(dot(tex2Dlod(sBackBufferPoint, float4(xL,   yT,   0.0, 0.0)).rgb, LUMA_709), 0.0) * SCRGB_TO_PQ_LINEAR);
        p1 = FastLinearToPQ(max(dot(tex2Dlod(sBackBufferPoint, float4(uv.x, yT,   0.0, 0.0)).rgb, LUMA_709), 0.0) * SCRGB_TO_PQ_LINEAR);
        p2 = FastLinearToPQ(max(dot(tex2Dlod(sBackBufferPoint, float4(xR,   yT,   0.0, 0.0)).rgb, LUMA_709), 0.0) * SCRGB_TO_PQ_LINEAR);
        p3 = FastLinearToPQ(max(dot(tex2Dlod(sBackBufferPoint, float4(xL,   uv.y, 0.0, 0.0)).rgb, LUMA_709), 0.0) * SCRGB_TO_PQ_LINEAR);
        p5 = FastLinearToPQ(max(dot(tex2Dlod(sBackBufferPoint, float4(xR,   uv.y, 0.0, 0.0)).rgb, LUMA_709), 0.0) * SCRGB_TO_PQ_LINEAR);
        p6 = FastLinearToPQ(max(dot(tex2Dlod(sBackBufferPoint, float4(xL,   yB,   0.0, 0.0)).rgb, LUMA_709), 0.0) * SCRGB_TO_PQ_LINEAR);
        p7 = FastLinearToPQ(max(dot(tex2Dlod(sBackBufferPoint, float4(uv.x, yB,   0.0, 0.0)).rgb, LUMA_709), 0.0) * SCRGB_TO_PQ_LINEAR);
        p8 = FastLinearToPQ(max(dot(tex2Dlod(sBackBufferPoint, float4(xR,   yB,   0.0, 0.0)).rgb, LUMA_709), 0.0) * SCRGB_TO_PQ_LINEAR);
    }
    else
    {
        float3 lumaW = (mode == MODE_PQ) ? LUMA_2020 : LUMA_709;
        p4 = dot(saturate(origColor), lumaW);
        p0 = dot(saturate(tex2Dlod(sBackBufferPoint, float4(xL,   yT,   0.0, 0.0)).rgb), lumaW);
        p1 = dot(saturate(tex2Dlod(sBackBufferPoint, float4(uv.x, yT,   0.0, 0.0)).rgb), lumaW);
        p2 = dot(saturate(tex2Dlod(sBackBufferPoint, float4(xR,   yT,   0.0, 0.0)).rgb), lumaW);
        p3 = dot(saturate(tex2Dlod(sBackBufferPoint, float4(xL,   uv.y, 0.0, 0.0)).rgb), lumaW);
        p5 = dot(saturate(tex2Dlod(sBackBufferPoint, float4(xR,   uv.y, 0.0, 0.0)).rgb), lumaW);
        p6 = dot(saturate(tex2Dlod(sBackBufferPoint, float4(xL,   yB,   0.0, 0.0)).rgb), lumaW);
        p7 = dot(saturate(tex2Dlod(sBackBufferPoint, float4(uv.x, yB,   0.0, 0.0)).rgb), lumaW);
        p8 = dot(saturate(tex2Dlod(sBackBufferPoint, float4(xR,   yB,   0.0, 0.0)).rgb), lumaW);
    }
#endif

    float maxCross = max(max(p1, p7), max(p3, p5));
    float minCross = min(min(p1, p7), min(p3, p5));
    float maxDiag  = max(max(p0, p2), max(p6, p8));
    float minDiag  = min(min(p0, p2), min(p6, p8));

    float hi = max(max(maxCross, maxDiag), p4);
    float lo = min(min(minCross, minDiag), p4);
    float range3x3 = hi - lo;
    float flatMask = saturate((range3x3 - FLAT_SKIP_RANGE) * FLAT_INV_SPAN);

    float localContrast  = maxCross - minCross;
    float aliasingSignal = saturate((localContrast - suppressParams.x) * suppressParams.y);

    float spikeIntensity = max(max(0.0, p4 - maxCross), max(0.0, minCross - p4));
    float fireflySignal  = saturate((spikeIntensity - suppressParams.z) * suppressParams.w);

    float suppressionMask = 1.0 - saturate(aliasingSignal + fireflySignal) * ArtifactProtection;

#if NEURAL_SHARPEN_MODEL == 4
    float rawResidual = (float)RunModel_SDR_HQ(
        (NS_F1)p0, (NS_F1)p1, (NS_F1)p2,
        (NS_F1)p3, (NS_F1)p4, (NS_F1)p5,
        (NS_F1)p6, (NS_F1)p7, (NS_F1)p8);
#elif (NEURAL_SHARPEN_MODEL == 1) || (NEURAL_SHARPEN_MODEL == 2) || (NEURAL_SHARPEN_MODEL == 3)
    // Exact D4-invariant 9-tap features reusing maxCross/minCross/maxDiag/minDiag.
    float avgCrossDiff = 0.25 * ((p1 + p7) + (p3 + p5)) - p4;
    float avgDiagDiff  = 0.25 * ((p0 + p8) + (p2 + p6)) - p4;
    float anisoHV      = 0.5  * abs((p1 + p7) - (p3 + p5));
    float anisoDiag    = 0.5  * abs((p0 + p8) - (p2 + p6));

    #if NEURAL_SHARPEN_MODEL == 1
        float rawResidual = (float)RunModel_HDR_Fast(
    #elif NEURAL_SHARPEN_MODEL == 2
        float rawResidual = (float)RunModel_HDR_HQ(
    #else
        float rawResidual = (float)RunModel_SDR_Fast(
    #endif
            (NS_F1)p4,
            (NS_F1)avgCrossDiff,    (NS_F1)avgDiagDiff,
            (NS_F1)(maxCross - p4), (NS_F1)(minCross - p4),
            (NS_F1)(maxDiag  - p4), (NS_F1)(minDiag  - p4),
            (NS_F1)anisoHV,         (NS_F1)anisoDiag);
#elif NEURAL_SHARPEN_MODEL == 0
    float rawResidual = 0.0;
    [branch]
    if (ModelSelector == 3)
    {
        rawResidual = (float)RunModel_SDR_HQ(
            (NS_F1)p0, (NS_F1)p1, (NS_F1)p2,
            (NS_F1)p3, (NS_F1)p4, (NS_F1)p5,
            (NS_F1)p6, (NS_F1)p7, (NS_F1)p8);
    }
    else
    {
        float avgCrossDiff = 0.25 * ((p1 + p7) + (p3 + p5)) - p4;
        float avgDiagDiff  = 0.25 * ((p0 + p8) + (p2 + p6)) - p4;
        float anisoHV      = 0.5  * abs((p1 + p7) - (p3 + p5));
        float anisoDiag    = 0.5  * abs((p0 + p8) - (p2 + p6));

        [branch]
        if (ModelSelector == 0)
        {
            rawResidual = (float)RunModel_HDR_Fast(
                (NS_F1)p4,
                (NS_F1)avgCrossDiff,    (NS_F1)avgDiagDiff,
                (NS_F1)(maxCross - p4), (NS_F1)(minCross - p4),
                (NS_F1)(maxDiag  - p4), (NS_F1)(minDiag  - p4),
                (NS_F1)anisoHV,         (NS_F1)anisoDiag);
        }
        else if (ModelSelector == 1)
        {
            rawResidual = (float)RunModel_HDR_HQ(
                (NS_F1)p4,
                (NS_F1)avgCrossDiff,    (NS_F1)avgDiagDiff,
                (NS_F1)(maxCross - p4), (NS_F1)(minCross - p4),
                (NS_F1)(maxDiag  - p4), (NS_F1)(minDiag  - p4),
                (NS_F1)anisoHV,         (NS_F1)anisoDiag);
        }
        else
        {
            rawResidual = (float)RunModel_SDR_Fast(
                (NS_F1)p4,
                (NS_F1)avgCrossDiff,    (NS_F1)avgDiagDiff,
                (NS_F1)(maxCross - p4), (NS_F1)(minCross - p4),
                (NS_F1)(maxDiag  - p4), (NS_F1)(minDiag  - p4),
                (NS_F1)anisoHV,         (NS_F1)anisoDiag);
        }
    }
#endif

    float normalizedResidual = saturate(abs(rawResidual) * 2.63); // 2.63 ~ 1 / 0.38

#if ENABLE_DEBUG_VIEWS
    [branch]
    if (ViewMode == 2)
    {
        outColor = float4(EncodeDebugGray(normalizedResidual * flatMask, mode), 1.0);
        return;
    }
#endif

    float residual = clamp(rawResidual, -0.5, 0.5) * 0.22;
    residual *= (1.0 + EdgeResponse * normalizedResidual);

    float delta = residual * flatMask * suppressionMask * pixelIntensity;

#if ENABLE_DEBUG_VIEWS
    // Visualize the final spatial mask even when the CNN residual is zero.
    float haloAmount = 0.0;
#endif

    // Uniform toggle keeps the original residual path when disabled.
    [branch]
    if (EnableAntiHalo)
    {
        // HDR: evaluate the cheap chroma-dependent luminance gate before the
        // spatial classifier. Use the brightest sample to protect both shoulders
        // of a silhouette. SDR retains the original ungated classifier.
        [branch]
        if (range3x3 > 0.008 && (mode == MODE_SDR || hi > 0.36) &&
#if ENABLE_DEBUG_VIEWS
            (delta != 0.0 || ViewMode == 3))
#else
            delta != 0.0)
#endif
        {
            float tLum = 1.0;
#if NSHDR_DYNAMIC_CSPACE || (BUFFER_COLOR_SPACE == 2) || (BUFFER_COLOR_SPACE == 3)
#if NSHDR_DYNAMIC_CSPACE
            [branch]
#endif
            if (mode != MODE_SDR)
            {
                float chromaMask = smoothstep(0.10, 0.32, PerceptualPQSat(origColor, mode));
                tLum = saturate((hi - (0.36 + 0.18 * chromaMask)) * 6.25);
            }
#endif

            [branch]
            if (tLum > 0.0)
            {
                float lumGate = tLum * tLum * (3.0 - 2.0 * tLum);
#if !ENABLE_DEBUG_VIEWS
                float haloAmount;
#endif
                haloAmount = AntiHaloEdgeMask(p0, p1, p2, p3, p4, p5, p6, p7, p8, range3x3, mode != MODE_SDR) * lumGate;
                float bounded = clamp(delta, lo - p4, hi - p4);
                delta = lerp(delta, bounded, haloAmount) * (1.0 - haloAmount);
            }
        }
    }

#if ENABLE_DEBUG_VIEWS
    [branch]
    if (ViewMode == 3)
    {
        outColor = float4(EncodeDebugGray(haloAmount, mode), 1.0);
        return;
    }

    [branch]
    if (ViewMode == 1)
    {
        outColor = float4(EncodeDebugGray(0.5 + delta, mode), 1.0);
        return;
    }
#endif

#if !NSHDR_DYNAMIC_CSPACE
    #if BUFFER_COLOR_SPACE == 3
        float3 blackGuard = (delta > 0.0) ? saturate(origColor * 32.0) : float3(1.0, 1.0, 1.0);
        outColor = float4(saturate(origColor + delta * blackGuard), 1.0);
    #elif BUFFER_COLOR_SPACE == 2
        float blackGuard = (delta > 0.0) ? saturate(p4 * 50.0) : 1.0;
        float yOld = FastPQToLinear(p4);
        float yNew = FastPQToLinear(saturate(p4 + delta * blackGuard));
        float ratio = (yOld > 1e-7) ? clamp(yNew / yOld, 0.0, 4.0) : 1.0;
        outColor = float4(origColor * ratio, 1.0);
    #else
        outColor = float4(max(0.0, origColor + delta), 1.0);
    #endif
#else
    [branch]
    if (mode == MODE_PQ)
    {
        float3 blackGuard = (delta > 0.0) ? saturate(origColor * 32.0) : float3(1.0, 1.0, 1.0);
        outColor = float4(saturate(origColor + delta * blackGuard), 1.0);
    }
    else
    {
        [branch]
        if (mode == MODE_SCRGB)
        {
            float blackGuard = (delta > 0.0) ? saturate(p4 * 50.0) : 1.0;
            float yOld = FastPQToLinear(p4);
            float yNew = FastPQToLinear(saturate(p4 + delta * blackGuard));
            float ratio = (yOld > 1e-7) ? clamp(yNew / yOld, 0.0, 4.0) : 1.0;
            outColor = float4(origColor * ratio, 1.0);
        }
        else
        {
            outColor = float4(max(0.0, origColor + delta), 1.0);
        }
    }
#endif
}


#if NSHDR_OSD_COMPILED
// Compact 3x5 bitmap font for diagnostic OSD ("INT X.XX +X.XX").
uint GetOSDCharBits(uint glyphId)
{
    static const uint GLYPHS[15] = {
        31599u, // 0: '0'
        11415u, // 1: '1'
        29671u, // 2: '2'
        29647u, // 3: '3'
        23497u, // 4: '4'
        31183u, // 5: '5'
        31215u, // 6: '6'
        29266u, // 7: '7'
        31727u, // 8: '8'
        31695u, // 9: '9'
        2u,     // 10: '.'
        1488u,  // 11: '+'
        29847u, // 12: 'I'
        24557u, // 13: 'N'
        29842u  // 14: 'T'
    };
    return (glyphId < 15u) ? GLYPHS[glyphId] : 0u;
}

float3 EncodeOSDColor(float3 srgbCol, int mode)
{
    float3 lin = srgbCol * srgbCol; // fast ~gamma 2.0 to linear (0 pow())
    float3 result = srgbCol;
    if (mode == MODE_PQ)
    {
        float3 n = lin * (180.0 / 10000.0);
        result = float3(FastLinearToPQ(n.r), FastLinearToPQ(n.g), FastLinearToPQ(n.b));
    }
    else if (mode == MODE_SCRGB)
    {
        result = lin * (180.0 / 80.0);
    }
    return result;
}

void VS_MotionOSD(
    in uint id : SV_VertexID,
    out float4 position : SV_Position,
    out float2 localPx : TEXCOORD0,
    out nointerpolation float3 outMotionData : TEXCOORD1, // (motionFactor, addedBoost, effectiveIntensity)
    out nointerpolation int outMode : TEXCOORD2)
{
#if NSHDR_DYNAMIC_CSPACE
    outMode = ResolveColorSpaceMode();
#elif BUFFER_COLOR_SPACE == 3
    outMode = MODE_PQ;
#elif BUFFER_COLOR_SPACE == 2
    outMode = MODE_SCRGB;
#else
    outMode = MODE_SDR;
#endif

    if (!ShowMotionOSD)
    {
        position = float4(-2.0, -2.0, 0.0, 1.0);
        localPx = float2(0.0, 0.0);
        outMotionData = float3(0.0, 0.0, 0.0);
        return;
    }

    float motionFactor = (MotionBoost > 0.0001)
        ? saturate(tex2Dlod(sMotionState, float4(0.125, 0.5, 0.0, 0.0)).r)
        : 0.0;
    float addedBoost = MotionBoost * motionFactor;
    outMotionData = float3(motionFactor, addedBoost, Intensity + addedBoost);

    // Tight 188x46 px quad anchored 16 px from top-right corner (avoids EOTF_Boost_X36 top-left OSD).
    const float boxW = 188.0;
    const float boxH = 46.0;
    const float u0 = (BUFFER_WIDTH - 16.0 - boxW) * BUFFER_RCP_WIDTH;
    const float u1 = (BUFFER_WIDTH - 16.0) * BUFFER_RCP_WIDTH;
    const float v0 = 16.0 * BUFFER_RCP_HEIGHT;
    const float v1 = (16.0 + boxH) * BUFFER_RCP_HEIGHT;

    float cx = (id == 1u || id == 3u || id == 4u) ? 1.0 : 0.0;
    float cy = (id == 2u || id == 4u || id == 5u) ? 1.0 : 0.0;

    float2 uv = float2(lerp(u0, u1, cx), lerp(v0, v1, cy));
    localPx = float2(cx * boxW, cy * boxH);
    position = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
}

void PS_MotionOSD(
    float4 vpos : SV_Position,
    float2 localPx : TEXCOORD0,
    nointerpolation float3 motionData : TEXCOORD1,
    nointerpolation int mode : TEXCOORD2,
    out float4 outColor : SV_Target)
{
    uint px = uint(max(localPx.x, 0.0));
    uint py = uint(max(localPx.y, 0.0));

    float motionFactor = motionData.x;
    uint boostCenti = uint(round(clamp(motionData.y, 0.0, 9.99) * 100.0));
    uint totalCenti = uint(round(clamp(motionData.z, 0.0, 9.99) * 100.0));

    // Dark translucent backdrop with subtle 1px border
    float3 srgbCol = float3(0.06, 0.07, 0.09);
    float alpha = 0.80;
    if (px == 0u || px == 187u || py == 0u || py == 45u)
    {
        srgbCol = float3(0.32, 0.38, 0.46);
        alpha = 0.90;
    }

    // Row 1 (y = 8..22, 3x scale = 9x15 px glyphs, 12 px pitch): "INT X.XX +X.XX" (14 cells)
    if (px >= 10u && px < 178u && py >= 8u && py < 23u)
    {
        uint relX = px - 10u;
        uint relY = py - 8u;
        uint cell = relX / 12u;
        uint subX = relX - cell * 12u;
        if (subX < 9u)
        {
            uint col = subX / 3u;
            uint row = relY / 3u;
            uint glyphId = 99u; // space
            bool isBoostText = (cell >= 9u);

            if (cell == 0u) glyphId = 12u; // I
            else if (cell == 1u) glyphId = 13u; // N
            else if (cell == 2u) glyphId = 14u; // T
            else if (cell == 4u) glyphId = totalCenti / 100u;
            else if (cell == 5u) glyphId = 10u; // .
            else if (cell == 6u) glyphId = (totalCenti / 10u) % 10u;
            else if (cell == 7u) glyphId = totalCenti % 10u;
            else if (cell == 9u) glyphId = 11u; // +
            else if (cell == 10u) glyphId = boostCenti / 100u;
            else if (cell == 11u) glyphId = 10u; // .
            else if (cell == 12u) glyphId = (boostCenti / 10u) % 10u;
            else if (cell == 13u) glyphId = boostCenti % 10u;

            uint bits = GetOSDCharBits(glyphId);
            uint bitIdx = 14u - (row * 3u + col);
            if (((bits >> bitIdx) & 1u) != 0u)
            {
                srgbCol = isBoostText
                    ? lerp(float3(0.65, 0.75, 0.85), float3(0.25, 0.95, 0.65), motionFactor)
                    : float3(0.92, 0.95, 0.98);
                alpha = 1.0;
            }
        }
    }

    // Row 2 (y = 28..37, x = 10..177): Live motion meter bar (0% -> 100% of MotionBoost)
    if (px >= 10u && px < 178u && py >= 28u && py < 38u)
    {
        if (px == 10u || px == 177u || py == 28u || py == 37u)
        {
            srgbCol = float3(0.35, 0.42, 0.50);
            alpha = 0.95;
        }
        else
        {
            float barPos = (float(px - 11u) + 0.5) * (1.0 / 166.0);
            if (barPos <= motionFactor)
            {
                srgbCol = lerp(float3(0.18, 0.72, 0.95), float3(0.25, 0.98, 0.58), barPos);
                alpha = 0.96;
            }
            else
            {
                srgbCol = float3(0.13, 0.15, 0.19);
                alpha = 0.85;
            }
        }
    }

    outColor = float4(EncodeOSDColor(srgbCol, mode), alpha);
}
#endif


technique Neural_Sharpen_HDR <
    ui_label = "Neural Sharpen HDR";
>
{
#if NSHDR_MOTION_COMPILED
    pass UpdateMotion
    {
        ComputeShader = CS_UpdateMotion<16, 16, 1>;
        DispatchSizeX = 1;
        DispatchSizeY = 1;
    }
#endif
    pass Apply
    {
        VertexShader = VS_Apply;
        PixelShader  = PS_Apply;
    }
#if NSHDR_OSD_COMPILED
    pass MotionOSD
    {
        VertexShader = VS_MotionOSD;
        PixelShader  = PS_MotionOSD;
        VertexCount  = 6;
        BlendEnable  = true;
        SrcBlend     = SRCALPHA;
        DestBlend    = INVSRCALPHA;
    }
#endif
}

} // namespace NeuralSharpenHDR
