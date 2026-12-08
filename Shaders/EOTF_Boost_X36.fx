/*
    EOTF Boost v10.0 - Gradient Anchored visual reference
    Calibrated for MSI MPG 341CQR QD-OLED X36

    Applies a scene-uniform HDR gain from a measured 1D APL compensation table:

        scene gain = compensation(solved APL) ^ strength

    A rolling full-frame histogram estimates raw APL and three boosted response
    points. A bracketed solver finds display-side APL, then temporal smoothing
    in log-gain (stops) space produces the final gain. PQ highlight roll-off
    removes added boost near the configured target, optional edge-aware
    bilateral highlight detail recovery restores local highlight contrast inside
    the compressed roll-off shoulder, and optional fused HDR Fast neural
    sharpening (9->4->4->1 D4 CNN with FrameGen-safe camera-pan motion boost)
    enhances fine detail before boost with built-in perceptual anti-halo
    protection and zero sharpening work when disabled.

    File layout:
      1. Compile-Time Feature Switches
      2. Monitor Calibration & Measured Data  <-- edit here to port to another panel
      3. UI Controls & Related Tuning Constants
      4. Internal Pipeline Layout & GPU Resources
      5. Color Science, PQ/EOTF, LUT & Roll-Off Math
      6. Optional Debug Graph Simulation & Rendering
      7. Live APL Measurement & Solver Passes (Passes 0 - 4)
      8. OSD Rendering
      9. Highlight Detail Recovery Passes (Pass 5)
     10. HDR Neural Sharpening, Main Output Pass, Optional Graph Passes & Technique (Pass 6)

    Max Raw Nits is tracked only while the OSD is visible.
    Each scheduled measurement advances one rolling phase. Rendering continues every execution.
*/

#include "ReShade.fxh"

// Isolate all owned textures by effect filename, including identical shader copies.
// Keep this alias list in sync with the texture declarations below.
#if !defined(__FILE_NAME_HASH__)
    #error "X36 requires ReShade 6.0 or newer for automatic texture isolation."
#endif
#define X36_TEXTURE_JOIN_IMPL(name, suffix) name ## suffix
#define X36_TEXTURE_JOIN(name, suffix) X36_TEXTURE_JOIN_IMPL(name, suffix)
#define TexAPL X36_TEXTURE_JOIN(X36_TexAPL_, __FILE_NAME_HASH__)
#define TexCandidateBoostParams X36_TEXTURE_JOIN(X36_TexCandidateBoostParams_, __FILE_NAME_HASH__)
#define TexBoostParams X36_TEXTURE_JOIN(X36_TexBoostParams_, __FILE_NAME_HASH__)
#define PQHDRLUTTexture X36_TEXTURE_JOIN(X36_PQHDRLUTTexture_, __FILE_NAME_HASH__)
#define TexAPLInstant X36_TEXTURE_JOIN(X36_TexAPLInstant_, __FILE_NAME_HASH__)
#define TexAPLMeasurementClock X36_TEXTURE_JOIN(X36_TexAPLMeasurementClock_, __FILE_NAME_HASH__)
#define TexAPLPrev X36_TEXTURE_JOIN(X36_TexAPLPrev_, __FILE_NAME_HASH__)
#define TexAPLFastPQNits X36_TEXTURE_JOIN(X36_TexAPLFastPQNits_, __FILE_NAME_HASH__)
#define TexPQFrameNits X36_TEXTURE_JOIN(X36_TexPQFrameNits_, __FILE_NAME_HASH__)
#define TexPQFrameBoost X36_TEXTURE_JOIN(X36_TexPQFrameBoost_, __FILE_NAME_HASH__)
#define TexAPLRowHistCount X36_TEXTURE_JOIN(X36_TexAPLRowHistCount_, __FILE_NAME_HASH__)
#define TexAPLRowHistOffset10 X36_TEXTURE_JOIN(X36_TexAPLRowHistOffset10_, __FILE_NAME_HASH__)
#define TexAPLRowHistMaxNits X36_TEXTURE_JOIN(X36_TexAPLRowHistMaxNits_, __FILE_NAME_HASH__)
#define TexAPLRowMeta X36_TEXTURE_JOIN(X36_TexAPLRowMeta_, __FILE_NAME_HASH__)
#define TexHLPQ_A X36_TEXTURE_JOIN(X36_TexHLPQ_A_, __FILE_NAME_HASH__)
#define TexHLPQ_B X36_TEXTURE_JOIN(X36_TexHLPQ_B_, __FILE_NAME_HASH__)
#define TexHLPQ_Coarse X36_TEXTURE_JOIN(X36_TexHLPQ_Coarse_, __FILE_NAME_HASH__)
#define TexGradCoarseData X36_TEXTURE_JOIN(X36_TexGradCoarseData_, __FILE_NAME_HASH__)
#define TexMGStateA X36_TEXTURE_JOIN(X36_TexMGStateA_, __FILE_NAME_HASH__)
#define TexMGStateB X36_TEXTURE_JOIN(X36_TexMGStateB_, __FILE_NAME_HASH__)
#define TexMGEdgeA X36_TEXTURE_JOIN(X36_TexMGEdgeA_, __FILE_NAME_HASH__)
#define TexMGEdgeB X36_TEXTURE_JOIN(X36_TexMGEdgeB_, __FILE_NAME_HASH__)
#define TexMGLinear X36_TEXTURE_JOIN(X36_TexMGLinear_, __FILE_NAME_HASH__)
#define TexGradData X36_TEXTURE_JOIN(X36_TexGradData_, __FILE_NAME_HASH__)
#define TexGradStateA X36_TEXTURE_JOIN(X36_TexGradStateA_, __FILE_NAME_HASH__)
#define TexGradStateB X36_TEXTURE_JOIN(X36_TexGradStateB_, __FILE_NAME_HASH__)
#define TexGradDualA X36_TEXTURE_JOIN(X36_TexGradDualA_, __FILE_NAME_HASH__)
#define TexGradDualB X36_TEXTURE_JOIN(X36_TexGradDualB_, __FILE_NAME_HASH__)
#define TexNeuralMotionPrev X36_TEXTURE_JOIN(X36_TexNeuralMotionPrev_, __FILE_NAME_HASH__)
#define TexNeuralMotionClock X36_TEXTURE_JOIN(X36_TexNeuralMotionClock_, __FILE_NAME_HASH__)
#define TexNeuralMotionState X36_TEXTURE_JOIN(X36_TexNeuralMotionState_, __FILE_NAME_HASH__)
#define TexGraphParams X36_TEXTURE_JOIN(X36_TexGraphParams_, __FILE_NAME_HASH__)
#define TexGraphProjection X36_TEXTURE_JOIN(X36_TexGraphProjection_, __FILE_NAME_HASH__)
#define TexGraphCurves X36_TEXTURE_JOIN(X36_TexGraphCurves_, __FILE_NAME_HASH__)
#define TexGraphLines X36_TEXTURE_JOIN(X36_TexGraphLines_, __FILE_NAME_HASH__)


// ============================================================================
// 1. COMPILE-TIME FEATURE SWITCHES & PREPROCESSOR OPTIONS
// ============================================================================

#ifndef BUFFER_COLOR_SPACE
    #define BUFFER_COLOR_SPACE 0
#endif

#ifndef PQHDRLUT_ENABLE
    #define PQHDRLUT_ENABLE 0
#endif

#if PQHDRLUT_ENABLE
    #ifndef PQHDRLUT_SIZE
        #define PQHDRLUT_SIZE 65
    #endif
    #ifndef PQHDRLUT_FILE
        #define PQHDRLUT_FILE "PQHDRLUT.cube"
    #endif
#endif

#ifndef PER_APL_BOOST_STRENGTH_ENABLE
    #define PER_APL_BOOST_STRENGTH_ENABLE 0
#endif

#ifndef ENABLE_APL_GRAPH
    #define ENABLE_APL_GRAPH 0
#endif

#ifndef ENABLE_UI_TOOLTIPS
    #define ENABLE_UI_TOOLTIPS 0
#endif

// 0 strips the HDR pipeline at compile time in confirmed SDR (BUFFER_COLOR_SPACE == 1) for minimal runtime cost,
// while keeping the full pipeline compiled for HDR and Unknown (0, e.g. add-on custom render targets).
// 1 keeps the full pipeline compiled in confirmed SDR as well for manual PQ/scRGB override.
#ifndef ALLOW_SDR_MANUAL_OVERRIDE
    #define ALLOW_SDR_MANUAL_OVERRIDE 0
#endif

#if (BUFFER_COLOR_SPACE != 1) || (ALLOW_SDR_MANUAL_OVERRIDE != 0)
    #define HDR_PIPELINE_COMPILED 1
#else
    #define HDR_PIPELINE_COMPILED 0
#endif

// 0 refreshes all rows each frame. N refreshes one of N interleaved row phases.
#ifndef APL_FULLFRAME_ROLLING_PHASES
    #define APL_FULLFRAME_ROLLING_PHASES 6
#endif

// UI tooltips can be removed at compile time.
#if ENABLE_UI_TOOLTIPS
    #define UI_TOOLTIP(text) ui_tooltip = text;
#else
    #define UI_TOOLTIP(text)
#endif


// ============================================================================
// 2. MONITOR CALIBRATION & MEASURED DATA
//    Edit this section to port the shader to a different OLED monitor.
// ============================================================================

// Monitor-specific default UI targets and slider bounds.
#define MONITOR_DEFAULT_REF_WHITE_NITS  1300.0
#define MONITOR_REF_WHITE_SLIDER_MAX    1500.0
#define MONITOR_DEFAULT_ROLLOFF_NITS    1300.0
#define MONITOR_ROLLOFF_SLIDER_MAX      1500.0
#define MONITOR_DEFAULT_FREEZE_APL      50.0
#define MONITOR_DEFAULT_GRAPH_AXIS_NITS 1300.0

// Dense live 1D APL compensation table (REQUIRED when porting to another monitor).
// Values in COMP_APL_1D correspond to APL percentages in COMP_APL_POINTS.
static const int COMP_APL_COUNT = 20;

static const float COMP_APL_POINTS[COMP_APL_COUNT] =
{
    2.000000,
    3.000000,
    4.000000,
    5.000000,
    6.000000,
    7.000000,
    8.000000,
    9.000000,
    10.000000,
    11.000000,
    15.000000,
    20.000000,
    25.000000,
    30.000000,
    35.000000,
    40.000000,
    50.000000,
    60.000000,
    70.000000,
    95.000000
};

static const float COMP_APL_1D[COMP_APL_COUNT] =
{
    1.000000,
    1.000000,
    1.222800,
    1.429226,
    1.654645,
    1.896584,
    2.111334,
    2.346582,
    2.598814,
    2.710108,
    2.911658,
    3.127065,
    3.286341,
    3.429106,
    3.558611,
    3.665642,
    3.855918,
    4.029733,
    4.184151,
    4.530331
};

// Measured APL data used by the optional graph and per-APL controls.
static const int GRAPH_APL_COUNT = 10;
static const int NIT_COUNT = 24;


static const float GRAPH_APL_POINTS[GRAPH_APL_COUNT] =
{
    3.000000, 5.000000, 7.000000, 10.000000, 14.000000, 18.000000, 22.000000, 25.000000, 35.000000, 50.000000
};

static const float NIT_POINTS[NIT_COUNT] =
{
    3.575635, 5.171928, 7.225205, 10.050671, 13.609937, 18.423039, 24.669117, 32.378420, 42.624646, 55.159547, 71.694443, 92.698470, 118.169439, 151.523348, 191.827692, 244.458256, 307.922168, 390.672851, 494.833309, 620.319592, 783.927695, 981.175502, 1238.660348, 1350.000000
};

#if ENABLE_APL_GRAPH
// Measured 2D APL x Nit compensation table and window curves (used only by the optional debug graph).
static const float GRAPH_COMP_TABLE_2D[GRAPH_APL_COUNT * NIT_COUNT] =
{

    1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000,
    1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000,
    1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000,


    1.426002, 1.418319, 1.418362, 1.408464, 1.446689, 1.439896, 1.430032, 1.417518,
    1.426299, 1.433991, 1.438851, 1.438764, 1.444610, 1.457619, 1.461260, 1.451388,
    1.439402, 1.439348, 1.449156, 1.454828, 1.475658, 1.465801, 1.461834, 1.465964,


    1.901008, 1.891043, 1.866986, 1.852415, 1.892284, 1.878469, 1.864525, 1.844185,
    1.871305, 1.866372, 1.897690, 1.864640, 1.867602, 1.873403, 1.906579, 1.916905,
    1.903288, 1.889973, 1.892973, 1.909843, 1.900878, 1.893409, 1.890150, 1.903270,


    2.696380, 2.656127, 2.571548, 2.531986, 2.572484, 2.587114, 2.581274, 2.553721,
    2.578727, 2.589062, 2.576027, 2.594132, 2.565634, 2.567442, 2.589947, 2.602294,
    2.608675, 2.599693, 2.594153, 2.625117, 2.597062, 2.594686, 2.627796, 2.652832,


    3.014935, 2.957599, 2.863537, 2.788778, 2.823049, 2.829380, 2.853258, 2.837809,
    2.827572, 2.835808, 2.841031, 2.833818, 2.847280, 2.824416, 2.807268, 2.818432,
    2.831186, 2.839942, 2.825752, 2.826951, 2.820289, 2.822078, 2.817427, 2.881472,


    3.261780, 3.193873, 3.084611, 2.979779, 3.016971, 3.011393, 3.028951, 3.025158,
    3.010275, 3.016307, 3.016287, 3.005215, 3.010005, 3.005951, 2.977315, 2.976826,
    2.990090, 3.010028, 2.998662, 2.990941, 2.983052, 2.984053, 2.983156, 3.050799,


    3.447681, 3.384312, 3.275227, 3.149785, 3.193180, 3.166548, 3.178603, 3.166691,
    3.149251, 3.159883, 3.163959, 3.164954, 3.146424, 3.145451, 3.112629, 3.112500,
    3.125895, 3.142294, 3.139984, 3.133374, 3.112062, 3.117090, 3.123962, 3.183895,


    3.581481, 3.477656, 3.383956, 3.274945, 3.311163, 3.272880, 3.270689, 3.271470,
    3.238493, 3.255894, 3.252702, 3.255290, 3.245266, 3.237040, 3.207700, 3.208200,
    3.209342, 3.225015, 3.219945, 3.227690, 3.204559, 3.204962, 3.212599, 3.278812,


    3.930382, 3.875004, 3.743497, 3.582293, 3.612637, 3.575576, 3.551885, 3.544735,
    3.527227, 3.523647, 3.522499, 3.513427, 3.497814, 3.499382, 3.462916, 3.449010,
    3.444877, 3.457831, 3.466321, 3.467338, 3.438985, 3.438391, 3.457077, 3.529337,


    4.419177, 4.341897, 4.162438, 3.959669, 3.972455, 3.940871, 3.907002, 3.879731,
    3.879384, 3.844997, 3.833234, 3.805490, 3.812932, 3.811731, 3.775736, 3.739971,
    3.720363, 3.743520, 3.761325, 3.752846, 3.717274, 3.713838, 3.738359, 3.835342,
};


// Measured 2D data used only by graph projection.
static const int FULLFIELD_100_COUNT = 33;

static const float FULLFIELD_100_INPUT_NITS[FULLFIELD_100_COUNT] =
{
    0.000000, 0.014036, 0.059603, 0.157591, 0.322069, 0.595511, 0.992458, 1.592344,
    2.444660, 3.575635, 5.171928, 7.225205, 10.050671, 13.609937, 18.423039, 24.669117,
    32.378420, 42.624646, 55.159547, 71.694443, 92.698470, 118.169439, 151.523348, 191.827692,
    244.458256, 307.922168, 390.672851, 494.833309, 620.319592, 783.927695, 981.175502, 1238.660348,
    1350.000000
};

static const float FULLFIELD_100_MEASURED_NITS[FULLFIELD_100_COUNT] =
{
    0.000000, 0.014648, 0.088214, 0.193289, 0.318997, 0.661295, 0.989292, 1.447618,
    2.236296, 3.376542, 4.920436, 6.930280, 9.705878, 13.055362, 17.754820, 23.893304,
    31.387134, 40.600344, 45.011469, 47.620761, 50.368808, 52.891721, 56.604813, 68.190830,
    82.588125, 98.494626, 118.746210, 143.304828, 172.126608, 209.385482, 251.637523, 297.368081,
    309.321642
};


static const int FULLFIELD_50_COUNT = 33;

static const float FULLFIELD_50_MEASURED_NITS[FULLFIELD_50_COUNT] =
{
    0.000000, 0.015862, 0.091231, 0.191387, 0.312262, 0.671993, 1.005095, 1.466901,
    2.286369, 3.449248, 5.001989, 7.038000, 9.801644, 13.156916, 17.924338, 24.163637,
    31.789419, 41.683506, 53.627316, 69.185620, 84.080554, 92.334532, 96.520524, 101.008793,
    104.432241, 114.183568, 137.227399, 166.211743, 199.071008, 240.682466, 287.937407, 345.551770,
    363.939963
};

static const int FULLFIELD_25_COUNT = 33;

static const float FULLFIELD_25_MEASURED_NITS[FULLFIELD_25_COUNT] =
{
    0.000000, 0.017065, 0.092684, 0.188695, 0.316532, 0.675762, 1.014760, 1.479035,
    2.288388, 3.459781, 4.990658, 7.024088, 9.770902, 13.179701, 17.913331, 24.091540,
    31.696396, 41.565991, 53.429244, 68.944165, 88.666517, 112.012512, 143.437406, 170.146931,
    184.837337, 192.847953, 201.161006, 207.413333, 229.887560, 275.787536, 329.782519, 395.968809,
    415.892980
};

static const int FULLFIELD_15_COUNT = 33;

static const float FULLFIELD_15_MEASURED_NITS[FULLFIELD_15_COUNT] =
{
    0.000000, 0.016253, 0.094834, 0.187706, 0.317148, 0.676951, 1.015021, 1.479980,
    2.287189, 3.448004, 4.994607, 7.041970, 9.784785, 13.150748, 17.905736, 24.049399,
    31.633274, 41.473215, 53.281468, 69.049461, 88.784032, 112.346140, 143.356248, 182.754138,
    234.099656, 278.571999, 300.521740, 315.031157, 328.402913, 344.764374, 366.215873, 440.577317,
    462.133337
};

static const int FULLFIELD_10_COUNT = 33;

static const float FULLFIELD_10_MEASURED_NITS[FULLFIELD_10_COUNT] =
{
    0.000000, 0.015782, 0.096480, 0.189964, 0.315951, 0.677001, 1.013099, 1.478316,
    2.295147, 3.465727, 5.010710, 7.056289, 9.789478, 13.159489, 17.861715, 24.058224,
    31.705232, 41.587231, 53.534239, 69.184716, 88.953048, 112.100670, 143.263472, 182.691020,
    234.475162, 294.818124, 372.854232, 426.292189, 459.043502, 483.394124, 503.668346, 517.617448,
    513.378666
};

#endif


// ============================================================================
// 3. UI CONTROLS & RELATED TUNING CONSTANTS
// ============================================================================

uniform bool EnableEOTFBoost <
    ui_label = "Enable EOTF Boost";
    UI_TOOLTIP("Enables APL-based HDR brightness compensation.")
> = true;

uniform float CompensationFreezeAPLPercent <
    ui_type = "slider";
    ui_min = 0.0; ui_max = 95.0; ui_step = 0.1;
    ui_label = "APL Freeze (%)";
    UI_TOOLTIP("Holds compensation at this solved APL for all higher APL values. 0 disables it.")
> = MONITOR_DEFAULT_FREEZE_APL;

uniform float MaxAPLBoostStrength <
    ui_type = "slider";
    ui_min = 0.0; ui_max = 1.0; ui_step = 0.01;
    ui_label = "Boost Strength";
    UI_TOOLTIP("Scales measured compensation. 1.0 applies the full correction.")
> = 0.5;

// Retain the preset key: legacy numeric Off/On (0/1) maps to Off/Standard.
uniform int EnableHighlightDetailRecovery <
    ui_type = "combo";
    ui_items = "Off\0Standard\0Gradient Anchored 160\0Gradient Optimized\0";
    ui_label = "Highlight Detail Recovery";
    UI_TOOLTIP("Compare Standard, the original 160-iteration gradient reference, and the optimized coarse gradient solver.")
> = 1;

uniform float HighlightFinePositive <
    hidden = true;
    ui_type = "slider";
    ui_min = 0.0; ui_max = 2.0; ui_step = 0.01;
    ui_label = "Fine Positive Recovery";
    UI_TOOLTIP("Brightens fine highlight detail in Enhanced mode. 0.75 matches the Standard fine-band strength.")
> = 0.75;

uniform float HighlightFineNegative <
    hidden = true;
    ui_type = "slider";
    ui_min = 0.0; ui_max = 2.0; ui_step = 0.01;
    ui_label = "Fine Negative Recovery";
    UI_TOOLTIP("Darkens fine highlight detail in Enhanced mode.")
> = 1.25;

uniform float HighlightCoarsePositive <
    hidden = true;
    ui_type = "slider";
    ui_min = 0.0; ui_max = 2.0; ui_step = 0.01;
    ui_label = "Coarse Positive Recovery";
    UI_TOOLTIP("Brightens broader highlight detail in Enhanced mode. Set to 0 to avoid additional coarse brightening.")
> = 0.00;

uniform float HighlightCoarseNegative <
    hidden = true;
    ui_type = "slider";
    ui_min = 0.0; ui_max = 2.0; ui_step = 0.01;
    ui_label = "Coarse Negative Recovery";
    UI_TOOLTIP("Darkens broader highlight detail in Enhanced mode.")
> = 1.00;

uniform bool EnableNeuralSharpen <
    ui_spacing = 2;
    ui_label = "Enable HDR Neural Sharpening";
    UI_TOOLTIP("Applies lightweight 2D HDR-trained neural sharpening")
> = false;

uniform float NeuralSharpenIntensity <
    ui_type = "slider";
    ui_min = 0.0; ui_max = 2.0; ui_step = 0.01;
    ui_label = "Sharpening Intensity";
    UI_TOOLTIP("Base stationary HDR neural sharpening strength. Set to 0.0 with Motion Boost > 0 for pan-only sharpening.")
> = 1.0;

uniform float NeuralSharpenMotionBoost <
    ui_type = "slider";
    ui_min = 0.0; ui_max = 2.0; ui_step = 0.01;
    ui_label = "Sharpening Motion Boost";
    UI_TOOLTIP("Extra HDR neural sharpening added during camera pans to counteract TAA / FrameGen motion blur. Set to 0.0 to disable motion tracking completely.")
> = 0.0;

uniform int HDRSaturationPercent <
    ui_spacing = 2;
    ui_type = "slider";
    ui_label = "HDR Saturation (%)";
    ui_min = 50; ui_max = 150; ui_step = 1;
    UI_TOOLTIP("Preserves signal luminance. 100% keeps the original color. Increases taper near channel limits.")
> = 100;

// Less frequently used settings.
uniform int APLInputMode <
    ui_category = "Advanced";
    ui_category_closed = true;
    ui_type = "combo";
    ui_items = "scRGB Normalized\0PQ Decoded Normalized\0Auto\0";
    ui_label = "APL Input Mode";
    UI_TOOLTIP("Selects scRGB, PQ, or Auto detection from ReShade's buffer color space. Auto bypasses in SDR and Unknown; manual PQ/scRGB stays available in Unknown (set ALLOW_SDR_MANUAL_OVERRIDE=1 to also allow manual override in confirmed SDR).")
> = 2;

uniform float APLReferenceWhiteNits <
    ui_category = "Advanced";
    ui_category_closed = true;
    ui_type = "slider";
    ui_min = 10.0; ui_max = MONITOR_REF_WHITE_SLIDER_MAX; ui_step = 1.0;
    ui_label = "APL Reference White (nits)";
    UI_TOOLTIP("Sets the luminance represented by 100% APL.")
> = MONITOR_DEFAULT_REF_WHITE_NITS;

uniform int APLMeasurementRate <
    ui_category = "Advanced";
    ui_category_closed = true;
    ui_type = "slider";
    ui_min = 0; ui_max = 240; ui_step = 1;
    ui_label = "APL Measurement Rate (Hz)";
    UI_TOOLTIP("Targets this many histogram phase updates per second. 0 updates every execution. Six updates refresh the full histogram by default.")
> = 0;

uniform float BoostRollOff <
    ui_category = "Advanced";
    ui_category_closed = true;
    ui_type = "slider";
    ui_min = 0.0; ui_max = MONITOR_ROLLOFF_SLIDER_MAX; ui_step = 1.0;
    ui_label = "Boost Roll-Off Target (nits)";
    UI_TOOLTIP("Sets the luminance where added boost fades to zero.")
> = MONITOR_DEFAULT_ROLLOFF_NITS;

uniform float BoostRollOffShape <
    ui_category = "Advanced";
    ui_category_closed = true;
    ui_type = "slider";
    ui_min = 0.25; ui_max = 4.0; ui_step = 0.01;
    ui_label = "Boost Roll-Off Shape";
    UI_TOOLTIP("Controls the roll-off knee. Lower values start later; higher values start earlier.")
> = 1.25;

uniform float TransitionSpeed <
    ui_category = "Advanced";
    ui_category_closed = true;
    ui_type = "slider";
    ui_min = 0.0; ui_max = 2.0; ui_step = 0.01;
    ui_label = "Boost Smoothing Time (s)";
    UI_TOOLTIP("Exponential smoothing time constant in log-gain (stops) space on every effect frame. 0 applies the target immediately.")
> = 0.15;

uniform float TransitionFallScale <
    ui_category = "Advanced";
    ui_category_closed = true;
    ui_type = "slider";
    ui_min = 0.1; ui_max = 2.0; ui_step = 0.05;
    ui_label = "Boost Drop Smoothing Scale";
    UI_TOOLTIP("Scales Boost Smoothing Time when boost is decreasing (bright-to-dark). 1.0 = symmetric rise/fall; lower values release boost faster to prevent dark-scene flash.")
> = 0.65;

uniform int EnableColorPreservingBoostMode <
    ui_category = "Advanced";
    ui_category_closed = true;
    ui_type = "combo";
    ui_items = "Disabled\0Preserve Color by Reducing Boost\0";
    ui_label = "Color Protection";
    UI_TOOLTIP("Reduces added boost near channel limits to preserve RGB ratios.")
> = 0;

uniform float SIGNAL_REFERENCE_NITS <
    ui_category = "Advanced";
    ui_category_closed = true;
    ui_type = "slider";
    ui_min = 1.0; ui_max = 200.0; ui_step = 1.0;
    ui_label = "scRGB Signal Reference (nits)";
    UI_TOOLTIP("Sets the nits represented by scRGB value 1.0.")
> = 80.0;

uniform bool ShowOSD <
    ui_category = "Advanced";
    ui_category_closed = true;
    ui_label = "Show APL Stats";
    UI_TOOLTIP("Shows raw APL, solved APL, Max Raw Nits, and input mode. Max tracking runs only while visible.")
> = false;

uniform float OSDBrightness <
    ui_category = "Advanced";
    ui_category_closed = true;
    ui_type = "slider";
    ui_min = 0.01; ui_max = 1.0; ui_step = 0.01;
    ui_label = "OSD Brightness";
    UI_TOOLTIP("Sets OSD and graph brightness.")
> = 0.5;

#if PER_APL_BOOST_STRENGTH_ENABLE
uniform bool EnablePerAPLBoostStrength <
    ui_category = "Advanced";
    ui_category_closed = true;
    ui_label = "Enable Per-APL Boost Strength";
    UI_TOOLTIP("Uses the per-APL strength controls instead of the global strength.")
> = true;

uniform float APLBoostStrength03 <
    ui_category = "Advanced";
    ui_category_closed = true;
    ui_type = "slider";
    ui_min = 0.0; ui_max = 1.0; ui_step = 0.01;
    ui_label = "APL 3% Boost Strength";
    UI_TOOLTIP("Sets boost strength at 3% APL.")
> = 0.4;

uniform float APLBoostStrength05 <
    ui_category = "Advanced";
    ui_category_closed = true;
    ui_type = "slider";
    ui_min = 0.0; ui_max = 1.0; ui_step = 0.01;
    ui_label = "APL 5% Boost Strength";
    UI_TOOLTIP("Sets boost strength at 5% APL.")
> = 0.8;

uniform float APLBoostStrength07 <
    ui_category = "Advanced";
    ui_category_closed = true;
    ui_type = "slider";
    ui_min = 0.0; ui_max = 1.0; ui_step = 0.01;
    ui_label = "APL 7% Boost Strength";
    UI_TOOLTIP("Sets boost strength at 7% APL.")
> = 0.9;

uniform float APLBoostStrength10 <
    ui_category = "Advanced";
    ui_category_closed = true;
    ui_type = "slider";
    ui_min = 0.0; ui_max = 1.0; ui_step = 0.01;
    ui_label = "APL 10% Boost Strength";
    UI_TOOLTIP("Sets boost strength at 10% APL.")
> = 0.8;

uniform float APLBoostStrength14 <
    ui_category = "Advanced";
    ui_category_closed = true;
    ui_type = "slider";
    ui_min = 0.0; ui_max = 1.0; ui_step = 0.01;
    ui_label = "APL 14% Boost Strength";
    UI_TOOLTIP("Sets boost strength at 14% APL.")
> = 0.65;

uniform float APLBoostStrength18 <
    ui_category = "Advanced";
    ui_category_closed = true;
    ui_type = "slider";
    ui_min = 0.0; ui_max = 1.0; ui_step = 0.01;
    ui_label = "APL 18% Boost Strength";
    UI_TOOLTIP("Sets boost strength at 18% APL.")
> = 0.54;

uniform float APLBoostStrength22 <
    ui_category = "Advanced";
    ui_category_closed = true;
    ui_type = "slider";
    ui_min = 0.0; ui_max = 1.0; ui_step = 0.01;
    ui_label = "APL 22% Boost Strength";
    UI_TOOLTIP("Sets boost strength at 22% APL.")
> = 0.5;

uniform float APLBoostStrength25 <
    ui_category = "Advanced";
    ui_category_closed = true;
    ui_type = "slider";
    ui_min = 0.0; ui_max = 1.0; ui_step = 0.01;
    ui_label = "APL 25% Boost Strength";
    UI_TOOLTIP("Sets boost strength at 25% APL.")
> = 0.5;

uniform float APLBoostStrength35 <
    ui_category = "Advanced";
    ui_category_closed = true;
    ui_type = "slider";
    ui_min = 0.0; ui_max = 1.0; ui_step = 0.01;
    ui_label = "APL 35% Boost Strength";
    UI_TOOLTIP("Sets boost strength at 35% APL.")
> = 0.5;

uniform float APLBoostStrength50 <
    ui_category = "Advanced";
    ui_category_closed = true;
    ui_type = "slider";
    ui_min = 0.0; ui_max = 1.0; ui_step = 0.01;
    ui_label = "APL 50% Boost Strength";
    UI_TOOLTIP("Sets boost strength at 50% APL.")
> = 0.5;
#endif

#if PQHDRLUT_ENABLE
uniform bool EnablePQHDRLUT <
    ui_category = "Advanced";
    ui_category_closed = true;
    ui_label = "Enable PQ HDR LUT";
    UI_TOOLTIP("Applies PQHDRLUT.cube after boost, or directly when boost is disabled.")
> = true;

uniform int PQHDRLUTInputColorSpace <
    ui_category = "Advanced";
    ui_category_closed = true;
    ui_type = "combo";
    ui_items = "Auto\0HDR10 PQ / Rec.2020\0scRGB / linear Rec.709\0";
    ui_label = "LUT Input Color Space";
    UI_TOOLTIP("Selects the LUT input color space. Auto uses ReShade's reported buffer color space.")
> = 0;
#endif

#if ENABLE_APL_GRAPH
uniform bool ShowAPLGraph <
    ui_category = "Advanced";
    ui_category_closed = true;
    ui_label = "Show APL EOTF Debug Graph";
    UI_TOOLTIP("Shows identity, measured, remapped, predicted-output, and optional BT.2390 reference curves.")
> = true;

uniform bool GraphShowBT2390Reference <
    ui_category = "Advanced";
    ui_category_closed = true;
    ui_label = "Graph Show BT.2390-Style Reference";
    UI_TOOLTIP("Shows the BT.2390-style reference curve.")
> = false;

uniform bool GraphUseFullFieldWindowProjection <
    ui_category = "Advanced";
    ui_category_closed = true;
    ui_label = "Graph Use Window Projection";
    UI_TOOLTIP("Uses measured window data instead of the fixed-APL graph.")
> = true;

uniform int GraphProjectionWindowSize <
    ui_category = "Advanced";
    ui_category_closed = true;
    ui_type = "combo";
    ui_items = "100% Window\0 50% Window\0 25% Window\0 15% Window\0 10% Window\0";
    ui_label = "Graph Projection Window Size";
    UI_TOOLTIP("Selects the measured window data used by the graph.")
> = 0;

uniform float GraphAPLIndex <
    ui_category = "Advanced";
    ui_category_closed = true;
    ui_type = "slider";
    ui_min = 0.0; ui_max = 50.0; ui_step = 0.01;
    ui_label = "Graph APL (%)";
    UI_TOOLTIP("Sets the raw APL used by the fixed-APL graph.")
> = 50.0;

uniform float GraphInputSignalLimitNits <
    ui_category = "Advanced";
    ui_category_closed = true;
    ui_type = "slider";
    ui_min = 0.0; ui_max = 4000.0; ui_step = 1.0;
    ui_label = "Graph Input Signal Limit (nits)";
    UI_TOOLTIP("Caps the graph input signal. 0 disables the cap.")
> = 0.0;

uniform float GraphAxisMaxNits <
    ui_category = "Advanced";
    ui_category_closed = true;
    ui_type = "slider";
    ui_min = 100.0; ui_max = 10000.0; ui_step = 1.0;
    ui_label = "Graph Axis Max (nits)";
    UI_TOOLTIP("Sets the maximum value shown on both graph axes.")
> = MONITOR_DEFAULT_GRAPH_AXIS_NITS;

uniform float GraphOpacity <
    ui_category = "Advanced";
    ui_category_closed = true;
    ui_type = "slider";
    ui_min = 0.05; ui_max = 1.0; ui_step = 0.01;
    ui_label = "Graph Opacity";
    UI_TOOLTIP("Sets graph opacity.")
> = 0.5;

uniform bool GraphUsePQSpace <
    ui_category = "Advanced";
    ui_category_closed = true;
    ui_label = "Graph PQ-Encoded Axes";
    UI_TOOLTIP("Uses PQ spacing on the graph axes while labels remain in nits.")
> = true;
#endif

uniform uint MeasurementClockMs < source = "timer"; >;

static const int HIGHLIGHT_MODE_NONE = 0;
static const int HIGHLIGHT_MODE_FAST = 1;
static const int HIGHLIGHT_MODE_QUALITY = 4;
static const int HIGHLIGHT_MODE_ANCHORED = 2;
static const int HIGHLIGHT_MODE_GRADIENT = 3;

// Highlight Detail Recovery tuning constants (edit here if needed).
static const float HIGHLIGHT_DETAIL_RECOVERY_FAST = 0.75; // Original single-scale strength
static const float HIGHLIGHT_DETAIL_RADIUS     = 2.0;   // Bilateral stride (0.5 - 4.0)
static const float HIGHLIGHT_DETAIL_EDGE_SIGMA = 0.065; // Bilateral PQ range sigma (0.02 - 0.15)

// HDR neural sharpening motion-adaptation constants.
static const float NEURAL_SHARPEN_MOTION_SENSITIVITY = 1.0;
static const float NEURAL_SHARPEN_MOTION_DECAY_MS    = 140.0;

// Soft-limiter knee fraction for Preserve Color by Reducing Boost (0.0 - 1.0).
static const float COLOR_PRESERVING_BOOST_KNEE = 0.85;


// ============================================================================
// 4. INTERNAL PIPELINE LAYOUT & GPU RESOURCES
// ============================================================================

// Full-frame histogram layout. Each 16x16 group processes one 32x32 pixel tile.
#define APL_FFH_TILE_SIZE             32
#define APL_FFH_THREADS_X             16
#define APL_FFH_THREADS_Y             16
#define APL_FFH_PIXELS_X               2
#define APL_FFH_PIXELS_Y               2
#define APL_FFH_LUMA_BINS              64
#define APL_FFH_COLOR_LUMA_BINS        64
#define APL_FFH_COLOR_RATIO_BINS        4
#define APL_FFH_MAX_BINS              256
#define APL_FFH_BLOCK_W                16
#define APL_FFH_BLOCK_H                16
#define APL_FFH_AUX_X                  APL_FFH_BLOCK_W
#define APL_FFH_REDUCE_THREADS         64


// Packed value: pixel count in the upper bits and summed bin position in the lower bits.
#define APL_FFH_PACK_COUNT_SHIFT       20
#define APL_FFH_PACK_OFFSET_MASK       ((1 << APL_FFH_PACK_COUNT_SHIFT) - 1)
#define APL_FFH_PACK_OFFSET_SCALE      1023
#define APL_FFH_PACK_ONE_COUNT         (1 << APL_FFH_PACK_COUNT_SHIFT)

#define APL_FFH_TILE_COUNT_X ((BUFFER_WIDTH  + APL_FFH_TILE_SIZE - 1) / APL_FFH_TILE_SIZE)
#define APL_FFH_TILE_COUNT_Y ((BUFFER_HEIGHT + APL_FFH_TILE_SIZE - 1) / APL_FFH_TILE_SIZE)


// Persistent 16x16 histogram block for each 32-pixel-high screen row.
#define APL_FFH_ROW_HIST_TEX_W APL_FFH_BLOCK_W
#define APL_FFH_ROW_COUNT_TEX_W (APL_FFH_BLOCK_W + 1)
#define APL_FFH_ROW_TEX_H (APL_FFH_TILE_COUNT_Y * APL_FFH_BLOCK_H)


#if APL_FULLFRAME_ROLLING_PHASES < 0
    #error "APL_FULLFRAME_ROLLING_PHASES must be >= 0"
#endif

#if APL_FULLFRAME_ROLLING_PHASES > APL_FFH_TILE_COUNT_Y
    #error "APL_FULLFRAME_ROLLING_PHASES cannot exceed the number of full-frame tile rows"
#endif

#if APL_FULLFRAME_ROLLING_PHASES > 0
    #define APL_FFH_ROLLING_ROW_SLOTS ((APL_FFH_TILE_COUNT_Y + APL_FULLFRAME_ROLLING_PHASES - 1) / APL_FULLFRAME_ROLLING_PHASES)


    // Metadata stores a runtime signature and the completed row pixel count.
    #define APL_FFH_ROW_META_COUNT_BITS 20
    #define APL_FFH_ROW_META_COUNT_MASK ((1 << APL_FFH_ROW_META_COUNT_BITS) - 1)
    #if (BUFFER_WIDTH * APL_FFH_TILE_SIZE) > APL_FFH_ROW_META_COUNT_MASK
        #error "Rolling full-frame row pixel count exceeds the 20-bit metadata field"
    #endif
#else
    #define APL_FFH_ROLLING_ROW_SLOTS APL_FFH_TILE_COUNT_Y
#endif

#if (APL_FFH_THREADS_X * APL_FFH_PIXELS_X != APL_FFH_TILE_SIZE) || (APL_FFH_THREADS_Y * APL_FFH_PIXELS_Y != APL_FFH_TILE_SIZE)
    #error "Full-frame APL histogram tile/thread dimensions are inconsistent"
#endif
#if (APL_FFH_BLOCK_W * APL_FFH_BLOCK_H != APL_FFH_MAX_BINS)
    #error "Full-frame APL histogram block dimensions do not match maximum bin count"
#endif
#if (APL_FFH_COLOR_LUMA_BINS * APL_FFH_COLOR_RATIO_BINS != APL_FFH_MAX_BINS)
    #error "Color-preserving full-frame APL histogram dimensions are inconsistent"
#endif


// GPU state and histogram resources.
// Latest solved APL (r, g), history valid (b), and smoothed log gain (a).
texture TexAPL
{
    Width = 1;
    Height = 1;
    Format = RGBA32F;
};
sampler SamplerAPL
{
    Texture = TexAPL;
};
storage2D<float4> StorageAPL
{
    Texture = TexAPL;
};


// Three candidate roll-off parameter sets at gMax/3, 2*gMax/3, and gMax.
texture TexCandidateBoostParams
{
    Width = 3;
    Height = 1;
    Format = RGBA32F;
};
sampler SamplerCandidateBoostParams
{
    Texture = TexCandidateBoostParams;
    MinFilter = POINT;
    MagFilter = POINT;
    MipFilter = POINT;
};
storage2D<float4> StorageCandidateBoostParams
{
    Texture = TexCandidateBoostParams;
};


// Final boost parameters: gain, PQ range, knee, and compression span.
texture TexBoostParams
{
    Width = 1;
    Height = 1;
    Format = RGBA32F;
};
sampler SamplerBoostParams
{
    Texture = TexBoostParams;
};
storage2D<float4> StorageBoostParams
{
    Texture = TexBoostParams;
};

#if PQHDRLUT_ENABLE
texture3D PQHDRLUTTexture <
    source = PQHDRLUT_FILE;
>
{
    Width = PQHDRLUT_SIZE;
    Height = PQHDRLUT_SIZE;
    Depth = PQHDRLUT_SIZE;
    Format = RGBA32F;
};

sampler3D PQHDRLUTSampler
{
    Texture = PQHDRLUTTexture;
    AddressU = CLAMP;
    AddressV = CLAMP;
    AddressW = CLAMP;
    MagFilter = LINEAR;
    MinFilter = LINEAR;
    MipFilter = POINT;
};

#endif

texture TexAPLInstant
{
    Width = 1;
    Height = 1;
    Format = RGBA32F;
};
sampler SamplerAPLInstant
{
    Texture = TexAPLInstant;
};
storage2D<float4> StorageAPLInstant
{
    Texture = TexAPLInstant;
};

// Only lane zero of the setup pass writes this clock. Single-channel R32I
// supports typed UAV reads on D3D11.
// Slots 0..2: measurement cadence (lastMs, credit, lastRate).
// Slots 3..4: wall-clock smoothing (lastSmoothMs, deltaMs).
texture TexAPLMeasurementClock
{
    Width = 5;
    Height = 1;
    Format = R32I;
};
sampler2D<int> SamplerAPLMeasurementClock
{
    Texture = TexAPLMeasurementClock;
    MinFilter = POINT;
    MagFilter = POINT;
    MipFilter = POINT;
};
storage2D<int> StorageAPLMeasurementClock
{
    Texture = TexAPLMeasurementClock;
};

texture TexAPLPrev
{
    Width = 1;
    Height = 1;
    Format = RGBA32F;
};
sampler SamplerAPLPrev
{
    Texture = TexAPLPrev;
};
storage2D<float4> StorageAPLPrev
{
    Texture = TexAPLPrev;
};


// Exact 129-node PQ decode table used with linear filtering.
texture TexAPLFastPQNits
{
    Width = 129;
    Height = 1;
    Format = R32F;
};
sampler SamplerAPLFastPQNits
{
    Texture = TexAPLFastPQNits;
    AddressU = CLAMP;
    AddressV = CLAMP;
    MinFilter = LINEAR;
    MagFilter = LINEAR;
    MipFilter = POINT;
};
storage2D<float> StorageAPLFastPQNits
{
    Texture = TexAPLFastPQNits;
};

// Frame-built 1024-entry PQ LUTs (4 KB each: linear nits decode and fused below-knee boosted PQ).
texture TexPQFrameNits
{
    Width = 1024;
    Height = 1;
    Format = R32F;
};
sampler SamplerPQFrameNits
{
    Texture = TexPQFrameNits;
    AddressU = CLAMP;
    AddressV = CLAMP;
    MinFilter = LINEAR;
    MagFilter = LINEAR;
    MipFilter = POINT;
};
storage2D<float> StoragePQFrameNits
{
    Texture = TexPQFrameNits;
};

texture TexPQFrameBoost
{
    Width = 1024;
    Height = 1;
    Format = R32F;
};
sampler SamplerPQFrameBoost
{
    Texture = TexPQFrameBoost;
    AddressU = CLAMP;
    AddressV = CLAMP;
    MinFilter = LINEAR;
    MagFilter = LINEAR;
    MipFilter = POINT;
};
storage2D<float> StoragePQFrameBoost
{
    Texture = TexPQFrameBoost;
};


// Persistent row histograms. The count texture also stores the row maximum.
texture TexAPLRowHistCount
{
    Width = APL_FFH_ROW_COUNT_TEX_W;
    Height = APL_FFH_ROW_TEX_H;
    Format = R32I;
};
sampler2D<int> SamplerAPLRowHistCount
{
    Texture = TexAPLRowHistCount;
    MinFilter = POINT;
    MagFilter = POINT;
    MipFilter = POINT;
};
storage2D<int> StorageAPLRowHistCount
{
    Texture = TexAPLRowHistCount;
};

texture TexAPLRowHistOffset10
{
    Width = APL_FFH_ROW_HIST_TEX_W;
    Height = APL_FFH_ROW_TEX_H;
    Format = R32I;
};
sampler2D<int> SamplerAPLRowHistOffset10
{
    Texture = TexAPLRowHistOffset10;
    MinFilter = POINT;
    MagFilter = POINT;
    MipFilter = POINT;
};
storage2D<int> StorageAPLRowHistOffset10
{
    Texture = TexAPLRowHistOffset10;
};


texture TexAPLRowHistMaxNits
{
    Width = APL_FFH_ROW_HIST_TEX_W;
    Height = APL_FFH_ROW_TEX_H;
    Format = R32I;
};
sampler2D<int> SamplerAPLRowHistMaxNits
{
    Texture = TexAPLRowHistMaxNits;
    MinFilter = POINT;
    MagFilter = POINT;
    MipFilter = POINT;
};
storage2D<int> StorageAPLRowHistMaxNits
{
    Texture = TexAPLRowHistMaxNits;
};

#if APL_FULLFRAME_ROLLING_PHASES > 0


// Rolling-row validity metadata.
texture TexAPLRowMeta
{
    Width = 1;
    Height = APL_FFH_TILE_COUNT_Y;
    Format = R32I;
};
sampler2D<int> SamplerAPLRowMeta
{
    Texture = TexAPLRowMeta;
    MinFilter = POINT;
    MagFilter = POINT;
    MipFilter = POINT;
};
storage2D<int> StorageAPLRowMeta
{
    Texture = TexAPLRowMeta;
};
#endif

// Half-resolution PQ luminance ping-pong textures for edge-aware bilateral
// highlight detail recovery (Extract -> Bilateral H -> Bilateral V -> JBU Main).
#define APL_HL_WIDTH  ((BUFFER_WIDTH  + 1) / 2)
#define APL_HL_HEIGHT ((BUFFER_HEIGHT + 1) / 2)

texture TexHLPQ_A
{
    Width = APL_HL_WIDTH;
    Height = APL_HL_HEIGHT;
    Format = R16F;
};
sampler SamplerHLPQ_A
{
    Texture = TexHLPQ_A;
    AddressU = CLAMP;
    AddressV = CLAMP;
    MinFilter = POINT;
    MagFilter = POINT;
    MipFilter = POINT;
};
storage2D<float> StorageHLPQ_A
{
    Texture = TexHLPQ_A;
};

texture TexHLPQ_B
{
    Width = APL_HL_WIDTH;
    Height = APL_HL_HEIGHT;
    Format = R16F;
};
sampler SamplerHLPQ_B
{
    Texture = TexHLPQ_B;
    AddressU = CLAMP;
    AddressV = CLAMP;
    MinFilter = POINT;
    MagFilter = POINT;
    MipFilter = POINT;
};
storage2D<float> StorageHLPQ_B
{
    Texture = TexHLPQ_B;
};

// Quarter-resolution broader base derived from the existing fine bilateral base.
#define APL_HL_COARSE_WIDTH ((BUFFER_WIDTH + 3) / 4)
#define APL_HL_COARSE_HEIGHT ((BUFFER_HEIGHT + 3) / 4)
texture TexHLPQ_Coarse
{
    Width = APL_HL_COARSE_WIDTH;
    Height = APL_HL_COARSE_HEIGHT;
    Format = R16F;
};
sampler SamplerHLPQ_Coarse
{
    Texture = TexHLPQ_Coarse;
    AddressU = CLAMP;
    AddressV = CLAMP;
    MinFilter = POINT;
    MagFilter = POINT;
    MipFilter = POINT;
};
storage2D<float> StorageHLPQ_Coarse
{
    Texture = TexHLPQ_Coarse;
};


#define GRAD_COARSE_FACTOR 2
#define GRAD_COARSE_WIDTH ((BUFFER_WIDTH+1)/2)
#define GRAD_COARSE_HEIGHT ((BUFFER_HEIGHT+1)/2)
#define MG_QW ((GRAD_COARSE_WIDTH+1)/2)
#define MG_QH ((GRAD_COARSE_HEIGHT+1)/2)
#define MG_BW ((MG_QW+1)/2)
#define MG_BH ((MG_QH+1)/2)
texture TexGradCoarseData { Width=GRAD_COARSE_WIDTH; Height=GRAD_COARSE_HEIGHT; Format=RGBA32F; };
sampler SamplerGradCoarseData { Texture=TexGradCoarseData; MinFilter=POINT; MagFilter=POINT; MipFilter=POINT; };
storage2D<float4> StorageGradCoarseData { Texture=TexGradCoarseData; };
texture TexMGStateA { Width=GRAD_COARSE_WIDTH; Height=GRAD_COARSE_HEIGHT; Format=RGBA32F; };
sampler SamplerMGStateA { Texture=TexMGStateA; MinFilter=POINT; MagFilter=POINT; MipFilter=POINT; AddressU=CLAMP; AddressV=CLAMP; };
storage2D<float4> StorageMGStateA { Texture=TexMGStateA; };
texture TexMGStateB { Width=GRAD_COARSE_WIDTH; Height=GRAD_COARSE_HEIGHT; Format=RGBA32F; };
sampler SamplerMGStateB { Texture=TexMGStateB; MinFilter=POINT; MagFilter=POINT; MipFilter=POINT; AddressU=CLAMP; AddressV=CLAMP; };
storage2D<float4> StorageMGStateB { Texture=TexMGStateB; };
texture TexMGEdgeA { Width=GRAD_COARSE_WIDTH; Height=GRAD_COARSE_HEIGHT; Format=RGBA32F; };
sampler SamplerMGEdgeA { Texture=TexMGEdgeA; MinFilter=POINT; MagFilter=POINT; MipFilter=POINT; AddressU=CLAMP; AddressV=CLAMP; };
storage2D<float4> StorageMGEdgeA { Texture=TexMGEdgeA; };
texture TexMGEdgeB { Width=GRAD_COARSE_WIDTH; Height=GRAD_COARSE_HEIGHT; Format=RGBA32F; };
sampler SamplerMGEdgeB { Texture=TexMGEdgeB; MinFilter=POINT; MagFilter=POINT; MipFilter=POINT; AddressU=CLAMP; AddressV=CLAMP; };
storage2D<float4> StorageMGEdgeB { Texture=TexMGEdgeB; };
texture TexMGLinear { Width=GRAD_COARSE_WIDTH; Height=GRAD_COARSE_HEIGHT; Format=R32F; };
sampler SamplerMGLinear { Texture=TexMGLinear; MinFilter=POINT; MagFilter=POINT; MipFilter=POINT; AddressU=CLAMP; AddressV=CLAMP; };
storage2D<float> StorageMGLinear { Texture=TexMGLinear; };
sampler SamplerMGOutput { Texture=TexMGStateA; MinFilter=LINEAR; MagFilter=LINEAR; MipFilter=POINT; AddressU=CLAMP; AddressV=CLAMP; };

texture TexGradData { Width = BUFFER_WIDTH; Height = BUFFER_HEIGHT; Format = RGBA32F; };
sampler SamplerGradData { Texture = TexGradData; MinFilter = POINT; MagFilter = POINT; MipFilter = POINT; };

texture TexGradStateA { Width = BUFFER_WIDTH; Height = BUFFER_HEIGHT; Format = RGBA32F; };
sampler SamplerGradStateA { Texture = TexGradStateA; MinFilter = POINT; MagFilter = POINT; MipFilter = POINT; };

texture TexGradStateB { Width = BUFFER_WIDTH; Height = BUFFER_HEIGHT; Format = RGBA32F; };
sampler SamplerGradStateB { Texture = TexGradStateB; MinFilter = POINT; MagFilter = POINT; MipFilter = POINT; };

texture TexGradDualA { Width = BUFFER_WIDTH; Height = BUFFER_HEIGHT; Format = RGBA32F; };
sampler SamplerGradDualA { Texture = TexGradDualA; MinFilter = POINT; MagFilter = POINT; MipFilter = POINT; };

texture TexGradDualB { Width = BUFFER_WIDTH; Height = BUFFER_HEIGHT; Format = RGBA32F; };
sampler SamplerGradDualB { Texture = TexGradDualB; MinFilter = POINT; MagFilter = POINT; MipFilter = POINT; };

// Dedicated POINT sampler for exact 1-texel BackBuffer reads (used by Main_Boost & HDR Neural Sharpening).
sampler SamplerBackBufferPoint
{
    Texture = ReShade::BackBufferTex;
    AddressU = CLAMP;
    AddressV = CLAMP;
    MinFilter = POINT;
    MagFilter = POINT;
    MipFilter = POINT;
};

#if HDR_PIPELINE_COMPILED
// 16x16 R32F previous-frame coarse luma snapshot for FrameGen-safe neural sharpen motion boost (1 KB VRAM).
texture TexNeuralMotionPrev
{
    Width = 16;
    Height = 16;
    Format = R32F;
};
storage2D<float> StorageNeuralMotionPrev
{
    Texture = TexNeuralMotionPrev;
};

// 3x1 R32I wall-clock state: [0,0]=initialized flag, [1,0]=last wall-clock ms, [2,0]=executions since last measurement.
texture TexNeuralMotionClock
{
    Width = 3;
    Height = 1;
    Format = R32I;
};
storage2D<int> StorageNeuralMotionClock
{
    Texture = TexNeuralMotionClock;
};

// 4x1 R32F motion state: [0,0]=smoothed motion [0,1], [1,0]=prev mean luma, [2,0]=panTarget, [3,0]=est ms/frame.
texture TexNeuralMotionState
{
    Width = 4;
    Height = 1;
    Format = R32F;
};
sampler SamplerNeuralMotionState
{
    Texture = TexNeuralMotionState;
    AddressU = CLAMP;
    AddressV = CLAMP;
    MinFilter = POINT;
    MagFilter = POINT;
    MipFilter = POINT;
};
storage2D<float> StorageNeuralMotionState
{
    Texture = TexNeuralMotionState;
};
#endif


#if ENABLE_APL_GRAPH


#define GRAPH_CURVE_SAMPLES 64

// Graph curve rows: remapped signal, predicted output, measured output, reference.


#define GCURVE_REMAPPED  0
#define GCURVE_CORRECTED 1
#define GCURVE_MEASURED  2
#define GCURVE_BT2390REF 3

texture TexGraphParams
{
    Width = 1;
    Height = 1;
    Format = RGBA32F;
};
sampler SamplerGraphParams
{
    Texture = TexGraphParams;
};


// Per-sample graph projection: remapped nits, predicted output, solved APL, valid flag.
texture TexGraphProjection
{
    Width  = GRAPH_CURVE_SAMPLES;
    Height = 1;
    Format = RGBA32F;
};
sampler SamplerGraphProjection
{
    Texture   = TexGraphProjection;
    MinFilter = POINT;
    MagFilter = POINT;
    MipFilter = POINT;
};


// Screen-space line segments for the four graph curves.
texture TexGraphCurves
{
    Width  = GRAPH_CURVE_SAMPLES;
    Height = 4;
    Format = RGBA32F;
};
sampler SamplerGraphCurves
{
    Texture   = TexGraphCurves;
    MinFilter = POINT;
    MagFilter = POINT;
    MipFilter = POINT;
};


#define GRAPH_LINE_COUNT 32
// Screen-space grid, tick, and identity-line segments.
texture TexGraphLines
{
    Width  = GRAPH_LINE_COUNT;
    Height = 1;
    Format = RGBA32F;
};
sampler SamplerGraphLines
{
    Texture   = TexGraphLines;
    MinFilter = POINT;
    MagFilter = POINT;
    MipFilter = POINT;
};

#endif



// ============================================================================
// 5. COLOR SCIENCE, PQ / EOTF, LUT & ROLL-OFF MATH
// ============================================================================

float GetLuma709(float3 color)
{
    return dot(color, float3(0.2126, 0.7152, 0.0722));
}

float GetLuma2020(float3 color)
{
    return dot(color, float3(0.2627, 0.6780, 0.0593));
}

// ST.2084 transfer functions.
float3 PQToLinearBT2100(float3 v)
{

    const float m1 = 0.1593017578125;
    const float m2 = 78.84375;
    const float c1 = 0.8359375;
    const float c2 = 18.8515625;
    const float c3 = 18.6875;

    float3 vp = pow(saturate(v), 1.0 / m2);
    float3 num = max(vp - c1, 0.0);
    float3 den = c2 - c3 * vp;
    return pow(num / max(den, 1e-6), 1.0 / m1);
}

float LinearToPQBT2100(float linearValue)
{

    const float m1 = 0.1593017578125;
    const float m2 = 78.84375;
    const float c1 = 0.8359375;
    const float c2 = 18.8515625;
    const float c3 = 18.6875;

    float L = saturate(linearValue);
    float Lm1 = pow(L, m1);
    float num = c1 + c2 * Lm1;
    float den = 1.0 + c3 * Lm1;
    return pow(num / max(den, 1e-6), m2);
}


float3 LinearToPQBT2100(float3 v)
{
    const float m1 = 0.1593017578125;
    const float m2 = 78.84375;
    const float c1 = 0.8359375;
    const float c2 = 18.8515625;
    const float c3 = 18.6875;

    float3 Lm1 = pow(saturate(v), m1);
    float3 num = c1 + c2 * Lm1;
    float3 den = 1.0 + c3 * Lm1;
    return pow(num / max(den, 1e-6), m2);
}


float PQToLinearScalar(float v)
{
    const float m1 = 0.1593017578125;
    const float m2 = 78.84375;
    const float c1 = 0.8359375;
    const float c2 = 18.8515625;
    const float c3 = 18.6875;

    float vp = pow(saturate(v), 1.0 / m2);
    float num = max(vp - c1, 0.0);
    float den = c2 - c3 * vp;
    return pow(num / max(den, 1e-6), 1.0 / m1); // Relative to 10000 nits.
}

float NitsToPQ(float nits)
{
    return LinearToPQBT2100(saturate(nits / 10000.0));
}

float3 PQFrameLUT_ToNits(float3 pq)
{
    float3 u = saturate(pq) * (1023.0 / 1024.0) + (0.5 / 1024.0);
    return float3(
        tex2Dlod(SamplerPQFrameNits, float4(u.r, 0.5, 0.0, 0.0)).r,
        tex2Dlod(SamplerPQFrameNits, float4(u.g, 0.5, 0.0, 0.0)).r,
        tex2Dlod(SamplerPQFrameNits, float4(u.b, 0.5, 0.0, 0.0)).r
    );
}

float3 PQFrameLUT_Boosted(float3 pq)
{
    float3 u = saturate(pq) * (1023.0 / 1024.0) + (0.5 / 1024.0);
    return float3(
        tex2Dlod(SamplerPQFrameBoost, float4(u.r, 0.5, 0.0, 0.0)).r,
        tex2Dlod(SamplerPQFrameBoost, float4(u.g, 0.5, 0.0, 0.0)).r,
        tex2Dlod(SamplerPQFrameBoost, float4(u.b, 0.5, 0.0, 0.0)).r
    );
}

static const int APL_MODE_SCRGB   = 0;
static const int APL_MODE_PQ      = 1;
static const int APL_MODE_SDR     = 2;
static const int APL_MODE_UNKNOWN = 3;

int ResolveDetectedColorSpaceMode()
{
#if BUFFER_COLOR_SPACE == 2
    return APL_MODE_SCRGB;
#elif BUFFER_COLOR_SPACE == 3
    return APL_MODE_PQ;
#elif BUFFER_COLOR_SPACE == 1
    return APL_MODE_SDR;
#else
    return APL_MODE_UNKNOWN;
#endif
}

int ResolveEffectiveAPLInputMode()
{
    return (APLInputMode == 0)
        ? APL_MODE_SCRGB
        : ((APLInputMode == 1) ? APL_MODE_PQ : ResolveDetectedColorSpaceMode());
}

bool IsShaderActiveForInputMode()
{
    return ResolveEffectiveAPLInputMode() < APL_MODE_SDR;
}

bool IsEOTFBoostActive()
{
    return EnableEOTFBoost && IsShaderActiveForInputMode();
}

bool NeedsAPLProcessing()
{
    return IsShaderActiveForInputMode() && (EnableEOTFBoost || ShowOSD);
}

// Optional PQ Rec.2020 calibration LUT.
#if PQHDRLUT_ENABLE


float3 PQHDRLUT_PQ_To_Nits(float3 pq)
{
    return PQToLinearBT2100(max(pq, 0.0)) * 10000.0;
}

float3 PQHDRLUT_Nits_To_PQ(float3 nits)
{
    return LinearToPQBT2100(max(nits, 0.0) / 10000.0);
}


float3 PQHDRLUT_Rec709_To_XYZ(float3 rgb)
{
    return float3(
        dot(rgb, float3(0.4123907993, 0.3575843394, 0.1804807884)),
        dot(rgb, float3(0.2126390059, 0.7151686788, 0.0721923154)),
        dot(rgb, float3(0.0193308187, 0.1191947798, 0.9505321522))
    );
}


float3 PQHDRLUT_XYZ_To_Rec709(float3 xyz)
{
    return float3(
        dot(xyz, float3( 3.2409699419, -1.5373831776, -0.4986107603)),
        dot(xyz, float3(-0.9692436363,  1.8759675015,  0.0415550574)),
        dot(xyz, float3( 0.0556300797, -0.2039769589,  1.0569715142))
    );
}


float3 PQHDRLUT_Rec2020_To_XYZ(float3 rgb)
{
    return float3(
        dot(rgb, float3(0.6369580483, 0.1446169036, 0.1688809752)),
        dot(rgb, float3(0.2627002120, 0.6779980715, 0.0593017165)),
        dot(rgb, float3(0.0000000000, 0.0280726930, 1.0609850577))
    );
}


float3 PQHDRLUT_XYZ_To_Rec2020(float3 xyz)
{
    return float3(
        dot(xyz, float3( 1.7166511880, -0.3556707838, -0.2533662814)),
        dot(xyz, float3(-0.6666843518,  1.6164812366,  0.0157685458)),
        dot(xyz, float3( 0.0176398574, -0.0427706133,  0.9421031212))
    );
}

int PQHDRLUT_Resolve_Input_Mode()
{
    if (PQHDRLUTInputColorSpace == 1)
        return 1;

    if (PQHDRLUTInputColorSpace == 2)
        return 2;

#if BUFFER_COLOR_SPACE == 2

    return 2;
#elif BUFFER_COLOR_SPACE == 3

    return 1;
#else

    return 1;
#endif
}

float3 PQHDRLUT_Buffer_To_PQ2020(float3 color, int mode)
{
    if (mode == 2)
    {


        // Keep signed scRGB components through the gamut conversion.
        float3 rec709_nits = color * 80.0;
        float3 xyz_nits = PQHDRLUT_Rec709_To_XYZ(rec709_nits);
        float3 rec2020_nits = PQHDRLUT_XYZ_To_Rec2020(xyz_nits);
        return PQHDRLUT_Nits_To_PQ(max(rec2020_nits, 0.0));
    }

    return max(color, 0.0);
}

float3 PQHDRLUT_PQ2020_To_Buffer(float3 pq, int mode)
{
    if (mode == 2)
    {
        float3 rec2020_nits = PQHDRLUT_PQ_To_Nits(max(pq, 0.0));
        float3 xyz_nits = PQHDRLUT_Rec2020_To_XYZ(rec2020_nits);
        float3 rec709_nits = PQHDRLUT_XYZ_To_Rec709(xyz_nits);


        // Signed scRGB components can represent colors outside Rec.709.
        return rec709_nits / 80.0;
    }

    return pq;
}

// Map normalized PQ values to texel centers for trilinear sampling.
float3 PQHDRLUT_Sample(float3 pq)
{
    float3 coordinate = saturate(pq);


    coordinate =
        (coordinate * (PQHDRLUT_SIZE - 1.0) + 0.5) /
        PQHDRLUT_SIZE;

    return tex3D(PQHDRLUTSampler, coordinate).rgb;
}


float3 PQHDRLUT_Apply(float3 color)
{
    int inputMode = PQHDRLUT_Resolve_Input_Mode();
    float3 sourcePQ = PQHDRLUT_Buffer_To_PQ2020(color, inputMode);
    float3 calibratedPQ = PQHDRLUT_Sample(sourcePQ);
    return PQHDRLUT_PQ2020_To_Buffer(calibratedPQ, inputMode);
}
#endif


// PQ-space highlight roll-off.
static const float PQ_BLACK = 7.309559025783966e-07;


float ComputeBT2390ShapedKneeStart(float maxLum, float shapeControl)
{
    float standardKneeStart = saturate(1.5 * maxLum - 0.5);


    if (abs(shapeControl - 1.0) <= 1e-4)
        return standardKneeStart;

    float safeShapeControl = max(shapeControl, 1e-4);
    float shapeBias = log2(safeShapeControl);

    if (shapeBias > 0.0)
    {
        float hardT = saturate(shapeBias * 0.5);
        float aggressiveKneeStart = standardKneeStart * 0.15;
        return saturate(lerp(standardKneeStart, aggressiveKneeStart, hardT));
    }

    if (shapeBias < 0.0)
    {
        float softT = saturate(-shapeBias * 0.5);
        float softerKneeStart = standardKneeStart + (maxLum - standardKneeStart) * 0.85;
        return min(lerp(standardKneeStart, softerKneeStart, softT), maxLum - 1e-6);
    }

    return standardKneeStart;
}

#if ENABLE_APL_GRAPH
float ApplyBT2390EETFToPQWithShape(float inputPQ, float sourcePeakNits, float targetPeakNits, float shapeControl)
{
    float safeSourcePeakNits = max(sourcePeakNits, 1e-4);
    float safeTargetPeakNits = max(targetPeakNits, 0.0);

    if (safeTargetPeakNits <= 0.0)
        return PQ_BLACK;

    if (safeTargetPeakNits >= safeSourcePeakNits - 1e-4)
        return saturate(inputPQ);

    float sourceBlackPQ = PQ_BLACK;
    float sourceWhitePQ = max(NitsToPQ(safeSourcePeakNits), sourceBlackPQ + 1e-6);
    float targetWhitePQ = min(NitsToPQ(safeTargetPeakNits), sourceWhitePQ - 1e-6);

    float pqRange = max(sourceWhitePQ - sourceBlackPQ, 1e-6);
    float e1 = saturate((saturate(inputPQ) - sourceBlackPQ) / pqRange);
    float maxLum = saturate((targetWhitePQ - sourceBlackPQ) / pqRange);

    if (maxLum >= 1.0 - 1e-6)
        return saturate(inputPQ);

    float kneeStart = ComputeBT2390ShapedKneeStart(maxLum, shapeControl);
    float e2 = e1;

    if (e1 >= kneeStart)
    {
        float shoulderSpan = max(1.0 - kneeStart, 1e-6);
        float compressionSpan = max(maxLum - kneeStart, 1e-6);
        float u = saturate((e1 - kneeStart) / shoulderSpan);
        float shoulderPower = max(shoulderSpan / compressionSpan, 1.0);

        e2 = kneeStart + compressionSpan * (1.0 - pow(1.0 - u, shoulderPower));
    }


    return saturate(e2 * pqRange + sourceBlackPQ);
}

float ApplyBT2390EETFToNitsWithShape(float inputNits, float sourcePeakNits, float targetPeakNits, float shapeExponent)
{
    float safeInputNits = max(inputNits, 0.0);
    float outputPQ = ApplyBT2390EETFToPQWithShape(NitsToPQ(safeInputNits), sourcePeakNits, targetPeakNits, shapeExponent);
    return max(PQToLinearScalar(outputPQ) * 10000.0, 0.0);
}

float ApplyBT2390EETFToNits(float inputNits, float sourcePeakNits, float targetPeakNits)
{
    return ApplyBT2390EETFToNitsWithShape(inputNits, sourcePeakNits, targetPeakNits, 1.0);
}

float GetDigit(int digit, float2 uv)
{
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0)
        return 0.0;

    int patterns[10] = { 31599, 9362, 29671, 29391, 23497, 31183, 31215, 29257, 31727, 31695 };
    int num = patterns[clamp(digit, 0, 9)];
    int x = int(uv.x * 3.0);
    int y = int((1.0 - uv.y) * 5.0);

    return (num >> (x + y * 3)) & 1;
}
#endif


float Remap01(float x, float a, float b)
{
    return saturate((x - a) / max(b - a, 1e-6));
}

float SegmentLerp(float x, float x0, float y0, float x1, float y1)
{
    return lerp(y0, y1, Remap01(x, x0, x1));
}


int FindCompAPLIndex(float aplPct)
{

    int idx = 0;
    [unroll]
    for (int i = 0; i < COMP_APL_COUNT - 1; ++i)
        idx += int(step(COMP_APL_POINTS[i + 1], aplPct));
    return min(idx, COMP_APL_COUNT - 2);
}

int FindGraphAPLIndex(float aplPct)
{
    int idx = 0;
    [unroll]
    for (int i = 0; i < GRAPH_APL_COUNT - 1; ++i)
        idx += int(step(GRAPH_APL_POINTS[i + 1], aplPct));
    return min(idx, GRAPH_APL_COUNT - 2);
}

float ApplyCompensationFreezeAPL(float aplPct)
{
    float freezeAPL = CompensationFreezeAPLPercent;
    if (freezeAPL > 0.0)
        aplPct = min(aplPct, freezeAPL);

    return aplPct;
}

float LookupMeasuredComp1D(float aplPct)
{
    float lookupAPL = ApplyCompensationFreezeAPL(aplPct);
    float clampedAPL = clamp(lookupAPL, COMP_APL_POINTS[0], COMP_APL_POINTS[COMP_APL_COUNT - 1]);
    int a0 = FindCompAPLIndex(clampedAPL);
    int a1 = min(a0 + 1, COMP_APL_COUNT - 1);

    return SegmentLerp(
        clampedAPL,
        COMP_APL_POINTS[a0], COMP_APL_1D[a0],
        COMP_APL_POINTS[a1], COMP_APL_1D[a1]
    );
}

#if PER_APL_BOOST_STRENGTH_ENABLE
float GetPerAPLBoostStrengthAtIndex(int idx)
{
    if (idx == 0) return APLBoostStrength03;
    if (idx == 1) return APLBoostStrength05;
    if (idx == 2) return APLBoostStrength07;
    if (idx == 3) return APLBoostStrength10;
    if (idx == 4) return APLBoostStrength14;
    if (idx == 5) return APLBoostStrength18;
    if (idx == 6) return APLBoostStrength22;
    if (idx == 7) return APLBoostStrength25;
    if (idx == 8) return APLBoostStrength35;
    return APLBoostStrength50;
}

float LookupPerAPLBoostStrength(float aplPct)
{
    if (!EnablePerAPLBoostStrength)
        return MaxAPLBoostStrength;

    float clampedAPL = clamp(aplPct, GRAPH_APL_POINTS[0], GRAPH_APL_POINTS[GRAPH_APL_COUNT - 1]);
    int a0 = FindGraphAPLIndex(clampedAPL);
    int a1 = min(a0 + 1, GRAPH_APL_COUNT - 1);

    return SegmentLerp(
        clampedAPL,
        GRAPH_APL_POINTS[a0], GetPerAPLBoostStrengthAtIndex(a0),
        GRAPH_APL_POINTS[a1], GetPerAPLBoostStrengthAtIndex(a1)
    );
}
#endif

float ComputeTemporalBlendFactor(float smoothingSeconds, float elapsedMs)
{
    if (smoothingSeconds <= 1e-6)
        return 1.0;

    float dtSeconds = max(elapsedMs, 0.0) * 0.001;
    return saturate(1.0 - exp(-dtSeconds / max(smoothingSeconds, 1e-6)));
}


float ComputeSceneBoostStrength(float currentAPL)
{
#if PER_APL_BOOST_STRENGTH_ENABLE
    float aplPct = saturate(currentAPL) * 100.0;
    float boostStrength = LookupPerAPLBoostStrength(aplPct);
#else
    float boostStrength = MaxAPLBoostStrength;
#endif
    return max(boostStrength, 0.0);
}


float ComputeSceneLogGainFromMeasuredComp(float measuredComp, float currentAPL)
{
    float safeMeasuredComp = max(measuredComp, 1.0);
    return log2(safeMeasuredComp) * ComputeSceneBoostStrength(currentAPL);
}

float ComputeSceneLogGainFromAPL(float currentAPL)
{
    float aplPct = saturate(currentAPL) * 100.0;
    float measuredComp = max(LookupMeasuredComp1D(aplPct), 1.0);
    return ComputeSceneLogGainFromMeasuredComp(measuredComp, currentAPL);
}


// Upper bound for the closed-loop gain search.
float ComputeCandidateMaxLogGain()
{
    float maxComp = max(LookupMeasuredComp1D(COMP_APL_POINTS[COMP_APL_COUNT - 1]), 1.0);
    float maxStrength = MaxAPLBoostStrength;

#if PER_APL_BOOST_STRENGTH_ENABLE
    if (EnablePerAPLBoostStrength)
    {
        maxStrength = 0.0;
        [unroll]
        for (int j = 0; j < GRAPH_APL_COUNT; ++j)
            maxStrength = max(maxStrength, GetPerAPLBoostStrengthAtIndex(j));
    }
#endif

    return max(log2(maxComp) * max(maxStrength, 0.0), 0.0);
}


float ComputeRollOffAnchorBoostedNitsFromSceneLogGain(float sceneLogGain)
{
    float rollOffEndNits = max(BoostRollOff, 0.0);

    if (rollOffEndNits <= 0.0)
        return 0.0;

    float referenceInputNits = max(rollOffEndNits, 1e-4);
    return referenceInputNits * exp2(sceneLogGain);
}


// Build scene-uniform gain and roll-off parameters.
float4 ComputeBoostRolloffParamsFromSceneLogGain(float sceneLogGain)
{
    if (sceneLogGain <= 1e-6)
        return float4(1.0, 0.0, 1.0, 0.0);

    float sceneGain = exp2(sceneLogGain);
    float rollOffEndNits = max(BoostRollOff, 0.0);
    float anchorBoostedNits = ComputeRollOffAnchorBoostedNitsFromSceneLogGain(sceneLogGain);

    if (rollOffEndNits <= 0.0)
        return float4(sceneGain, 0.0, 1.0, 0.0);

    float sourcePeakNits = max(anchorBoostedNits, rollOffEndNits + 1e-4);
    float sourceWhitePQ = max(NitsToPQ(sourcePeakNits), PQ_BLACK + 1e-6);
    float targetWhitePQ = min(NitsToPQ(rollOffEndNits), sourceWhitePQ - 1e-6);

    float pqRange = max(sourceWhitePQ - PQ_BLACK, 1e-6);
    float maxLum = saturate((targetWhitePQ - PQ_BLACK) / pqRange);

    if (maxLum >= 1.0 - 1e-6)
        return float4(sceneGain, 0.0, 1.0, 0.0);

    float kneeStart = ComputeBT2390ShapedKneeStart(maxLum, BoostRollOffShape);
    float compressionSpan = max(maxLum - kneeStart, 1e-6);

    return float4(sceneGain, pqRange, kneeStart, compressionSpan);
}

float4 LoadCandidateBoostParams(int candidateIndex)
{
    int idx = clamp(candidateIndex, 1, 3);
    float u = (float(idx) - 0.5) / 3.0;
    return tex2Dlod(SamplerCandidateBoostParams, float4(u, 0.5, 0.0, 0.0));
}

// Apply roll-off only to added boost; source luminance is preserved.
float ApplyBT2390EETFToNitsWithPrecomputedParams(float inputNits, float4 boostParams)
{
    float safeInputNits = max(inputNits, 0.0);
    float pqRange = boostParams.g;

    if (pqRange <= 0.0)
        return safeInputNits;

    float inputPQ = NitsToPQ(safeInputNits);
    float kneeStart = saturate(boostParams.b);
    float e1 = saturate((inputPQ - PQ_BLACK) / pqRange);


    if (e1 < kneeStart)
        return safeInputNits;

    float shoulderSpan = max(1.0 - kneeStart, 1e-6);
    float compressionSpan = max(boostParams.a, 1e-6);
    float u = saturate((e1 - kneeStart) / shoulderSpan);
    float shoulderPower = max(shoulderSpan / compressionSpan, 1.0);
    float e2 = kneeStart + compressionSpan * (1.0 - pow(1.0 - u, shoulderPower));
    float outputPQ = saturate(e2 * pqRange + PQ_BLACK);

    return max(PQToLinearScalar(outputPQ) * 10000.0, 0.0);
}

float ComputeBoostedLumaNitsFromPrecomputedParams(float inputLumaNits, float4 boostParams)
{

    float safeInputLumaNits = max(inputLumaNits, 0.0);
    float fullyBoostedNits = safeInputLumaNits * max(boostParams.r, 0.0);

    if (boostParams.g <= 0.0)
        return fullyBoostedNits;

    return max(ApplyBT2390EETFToNitsWithPrecomputedParams(fullyBoostedNits, boostParams), safeInputLumaNits);
}

// 4-tap Joint Bilateral Upsample from half-res base PQ layer (halo-free at full-res edges).
float SampleHighlightBasePQ(int2 pixelCoord, float origPQ)
{
    float2 fh = float2(pixelCoord) * 0.5;
    float2 p0 = clamp(floor(fh), 0.0.xx, float2(APL_HL_WIDTH - 1, APL_HL_HEIGHT - 1));
    float2 f = saturate(fh - p0);

    // GatherRed order: .x=(p0.x, p0.y+1), .y=(p0.x+1, p0.y+1), .z=(p0.x+1, p0.y), .w=(p0.x, p0.y).
    float2 gatherUV = (p0 + 1.0) / float2(APL_HL_WIDTH, APL_HL_HEIGHT);
    float4 s = tex2DgatherR(SamplerHLPQ_A, gatherUV);

    float sigmaR = max(HIGHLIGHT_DETAIL_EDGE_SIGMA, 0.005);
    float inv2R2Log2 = 0.72134752 / (sigmaR * sigmaR);
    float4 d = s - origPQ.xxxx;
    float4 bw = float4(
        (1.0 - f.x) * f.y,
        f.x * f.y,
        f.x * (1.0 - f.y),
        (1.0 - f.x) * (1.0 - f.y)
    );
    float4 w = bw * exp2(-(d * d) * inv2R2Log2);
    float sumW = dot(w, 1.0.xxxx);
    return (sumW > 1e-6) ? (dot(s, w) / sumW) : origPQ;
}

// Joint upsampling of the coarse base, guided by the already reconstructed
// fine base rather than the original pixel's fine texture.
float SampleHighlightCoarsePQ(int2 pixelCoord, float finePQ)
{
    float2 q = float2(pixelCoord) * 0.25;
    float2 p0 = clamp(floor(q), 0.0.xx, float2(APL_HL_COARSE_WIDTH - 1, APL_HL_COARSE_HEIGHT - 1));
    float2 f = saturate(q - p0);
    float2 uv = (p0 + 1.0) / float2(APL_HL_COARSE_WIDTH, APL_HL_COARSE_HEIGHT);
    float4 samples = tex2DgatherR(SamplerHLPQ_Coarse, uv);
    float4 d = samples - finePQ.xxxx;
    float sigma = max(0.5 * HIGHLIGHT_DETAIL_EDGE_SIGMA, 0.005);
    float4 bilinear = float4((1.0 - f.x) * f.y, f.x * f.y,
        f.x * (1.0 - f.y), (1.0 - f.x) * (1.0 - f.y));
    float4 weights = bilinear * exp2(-(d * d) * (0.72134752 / (sigma * sigma)));
    float sumW = dot(weights, 1.0.xxxx);
    return sumW > 1e-6 ? dot(samples, weights) / sumW : finePQ;
}

// Same four directional pairs as the validated peak-selective guard.
// Gather all pair extrema before arithmetic, and skip the expensive path
// when no sampled neighbor can activate the near-peak gate.
float2 HighlightEdgeSamples(int2 p, int2 off)
{
    int2 maxP = int2(APL_HL_WIDTH - 1, APL_HL_HEIGHT - 1);
    return float2(
        tex2Dfetch(SamplerHLPQ_A, clamp(p - off, int2(0, 0), maxP)).r,
        tex2Dfetch(SamplerHLPQ_A, clamp(p + off, int2(0, 0), maxP)).r);
}

float HighlightNegativeRecoverySupport(int2 pixelCoord, float basePQ, float peakPQ)
{
    int2 p = pixelCoord / 2;
    float2 h4 = HighlightEdgeSamples(p, int2(4, 0));
    float2 v4 = HighlightEdgeSamples(p, int2(0, 4));
    float2 h12 = HighlightEdgeSamples(p, int2(12, 0));
    float2 v12 = HighlightEdgeSamples(p, int2(0, 12));
    float4 a = float4(h4.x, v4.x, h12.x, v12.x);
    float4 b = float4(h4.y, v4.y, h12.y, v12.y);
    float4 hi = max(a, b);
    float sigma = max(0.5 * HIGHLIGHT_DETAIL_EDGE_SIGMA, 0.005);
    float threshold = peakPQ - sigma;
    [branch]
    if (max(max(hi.x, hi.y), max(hi.z, hi.w)) <= threshold)
        return 1.0;
    float4 da = a - basePQ;
    float4 db = b - basePQ;
    float4 bright = max(max(da, db), 0.0);
    float4 dark = max(-min(da, db), 0.0);
    float4 total = abs(da) + abs(db);
    float4 oneSided = abs(da - db) / max(total, 1e-6);
    float4 dominance = saturate((bright - dark) / max(bright, 1e-6));
    float4 significant = smoothstep(0.1 * sigma, 0.5 * sigma, bright);
    float4 nearPeak = smoothstep(threshold, peakPQ, hi);
    float4 confidence = saturate(oneSided * dominance * significant * nearPeak);
    float guard = max(max(confidence.x, confidence.y), max(confidence.z, confidence.w));
    float support = 1.0 - guard;
    return support * support;
}

bool IsHighlightDetailActive(float4 boostParams)
{
    return IsEOTFBoostActive()
        && (EnableHighlightDetailRecovery == HIGHLIGHT_MODE_FAST ||
            EnableHighlightDetailRecovery == HIGHLIGHT_MODE_QUALITY)
        && ((EnableHighlightDetailRecovery == HIGHLIGHT_MODE_QUALITY ?
             max(max(HighlightFinePositive, HighlightFineNegative),
                 max(HighlightCoarsePositive, HighlightCoarseNegative)) : HIGHLIGHT_DETAIL_RECOVERY_FAST) > 1e-4)
        && (BoostRollOff > 0.0)
        && (boostParams.r > 1.000001)
        && (boostParams.g > 0.0);
}


// Two-scale derivative-based recovery with original luminance bounds.
float ComputeBoostedLumaNitsWithHighlightDetail(float inputLumaNits, float sharpenDeltaPQ, float4 boostParams, float boostedKneeNits, int2 pixelCoord, float4 rolloffMeta)
{
    float safeInputLumaNits = max(inputLumaNits, 0.0);
    float fullyBoostedNits = safeInputLumaNits * max(boostParams.r, 0.0);
    float pqRange = boostParams.g;

    if (pqRange <= 0.0 || fullyBoostedNits <= boostedKneeNits)
        return fullyBoostedNits;

    float fullyBoostedPQ = NitsToPQ(fullyBoostedNits);
    float kneeStart = rolloffMeta.x;
    float e1 = saturate((fullyBoostedPQ - PQ_BLACK) / pqRange);

    if (e1 < kneeStart)
        return fullyBoostedNits;

    float shoulderSpan = rolloffMeta.y;
    float compressionSpan = rolloffMeta.z;
    float u = saturate((e1 - kneeStart) / shoulderSpan);
    float shoulderPower = rolloffMeta.w;
    float oneMinusU = max(1.0 - u, 0.0);

    // Exact analytical derivative de2/de1 = (1 - u)^(shoulderPower - 1),
    // and (1 - u)^shoulderPower = (1 - u) * slope.
    float slope = pow(oneMinusU, max(shoulderPower - 1.0, 0.0));
    float e2 = kneeStart + compressionSpan * (1.0 - oneMinusU * slope);
    float rolledOffPQ = saturate(e2 * pqRange + PQ_BLACK);

    if (EnableHighlightDetailRecovery == HIGHLIGHT_MODE_ANCHORED && boostParams.r > 1.000001 && BoostRollOff > 0.0)
        return max(PQToLinearScalar(tex2Dfetch(SamplerGradStateA, pixelCoord).r) * 10000.0, safeInputLumaNits);

    if (EnableHighlightDetailRecovery == HIGHLIGHT_MODE_GRADIENT && boostParams.r > 1.000001 && BoostRollOff > 0.0)
    {
        float orig=NitsToPQ(safeInputLumaNits);
        if(rolledOffPQ<=orig) return safeInputLumaNits;
        float kneePQ=kneeStart*pqRange+PQ_BLACK;
        float peakPQ=saturate((kneeStart+compressionSpan)*pqRange+PQ_BLACK);
        float lo=min(max(orig,kneePQ),rolledOffPQ);
        float hi=max(max(orig,peakPQ),rolledOffPQ);
        float2 uv=(float2(pixelCoord)+0.5)/(2.0*float2(GRAD_COARSE_WIDTH,GRAD_COARSE_HEIGHT));
        float d=tex2Dlod(SamplerMGOutput,float4(uv,0.0,0.0)).g;
        float x=clamp(orig+d,lo,hi);
        return max(PQToLinearScalar(x)*10000.0,safeInputLumaNits);
    }

    if (!IsHighlightDetailActive(boostParams))
        return max(PQToLinearScalar(rolledOffPQ) * 10000.0, safeInputLumaNits);

    float origPQ = NitsToPQ(safeInputLumaNits);
    if (rolledOffPQ <= origPQ)
        return safeInputLumaNits;

    // Screen-wide mode: Fast retains the original recovery path verbatim.
    [branch]
    if (EnableHighlightDetailRecovery == HIGHLIGHT_MODE_FAST)
    {
        float compression = saturate(1.0 - slope);
        if (compression > 1e-4)
        {
            float guidePQ = saturate(origPQ - sharpenDeltaPQ);
            float basePQ = SampleHighlightBasePQ(pixelCoord, guidePQ);
            float detailPQ = clamp(guidePQ - basePQ, -0.06, 0.06);
    
            float rollOffCeilingPQ = saturate((kneeStart + compressionSpan) * pqRange + PQ_BLACK);
            float ceilingPQ = max(origPQ, rollOffCeilingPQ);
            rolledOffPQ = clamp(rolledOffPQ + HIGHLIGHT_DETAIL_RECOVERY_FAST * compression * detailPQ, origPQ, ceilingPQ);
        }
    
        return max(PQToLinearScalar(rolledOffPQ) * 10000.0, safeInputLumaNits);
    }

    // Quality: the validated two-scale recovery and peak-selective guard.
    float peakPQ = saturate((kneeStart + compressionSpan) * pqRange + PQ_BLACK);
    float ceilingPQ = max(origPQ, peakPQ);
    float guidePQ = saturate(origPQ - sharpenDeltaPQ);
    float basePQ = saturate(SampleHighlightBasePQ(pixelCoord, guidePQ));
    float detailPQ = guidePQ - basePQ;

    float coarsePQ = basePQ;
    if (max(HighlightCoarsePositive, HighlightCoarseNegative) > 1e-4)
        coarsePQ = saturate(SampleHighlightCoarsePQ(pixelCoord, basePQ));
    float coarseDetailPQ = basePQ - coarsePQ;

    // Fine and coarse bands telescope: (guide - fine) + (fine - coarse).
    // No double counting, and a flat fine band can still contain coarse detail.
    if (abs(detailPQ) <= 1e-5 && abs(coarseDetailPQ) <= 1e-5)
        return max(PQToLinearScalar(rolledOffPQ) * 10000.0, safeInputLumaNits);

    // Reuse the roll-off derivative already calculated for this pixel.
    // Approximate the lost contrast in each spatial band independently.
    float compression = saturate(1.0 - slope);
    float sigma = max(0.5 * HIGHLIGHT_DETAIL_EDGE_SIGMA, 0.005);
    float coarseEdgeWeight = exp2(-(detailPQ * detailPQ) * (0.72134752 / (sigma * sigma)));
    float fine = clamp(detailPQ, -0.06, 0.06);
    float coarse = clamp(coarseDetailPQ, -0.06, 0.06);
    float fineCorrection = fine * (fine >= 0.0 ? HighlightFinePositive : HighlightFineNegative);
    float coarseCorrection = coarse * (coarse >= 0.0 ? HighlightCoarsePositive : HighlightCoarseNegative);
    float correction = compression * (fineCorrection + coarseEdgeWeight * coarseCorrection);
    // Preserve the original recovery envelope and the original luminance floor.
    correction = clamp(correction, -0.06, 0.06);
    // Only the combined negative correction can create a dark halo.
    // The existing guard acts on negative net recovery; positive recovery is independently tunable.
    [branch]
    if (correction < -1e-5)
        correction *= HighlightNegativeRecoverySupport(pixelCoord, basePQ, peakPQ);
    float reconstructedPQ = clamp(rolledOffPQ + correction, origPQ, ceilingPQ);

    // Preserve the original Quality knee floor independently of the experimental gains.
    // This bounds recovery when a local base straddles the knee.
    float kneePQ = kneeStart * pqRange + PQ_BLACK;
    reconstructedPQ = max(reconstructedPQ, kneePQ);

    return max(PQToLinearScalar(reconstructedPQ) * 10000.0, safeInputLumaNits);
}

float Max3(float3 v)
{
    return max(max(v.r, v.g), v.b);
}

// Compute channel headroom for ratio-preserving boost.
float ComputeMaxHuePreservingScale(float3 rgb, float channelLimit)
{
    float maxChannel = Max3(rgb);

    if (maxChannel <= 1e-6)
        return 1.0;

    return max(channelLimit / maxChannel, 0.0);
}

float SoftLimitBoostScale(float desiredScale, float maxScale, float kneeFraction)
{
    // The limiter only removes added gain.
    float safeDesired = max(desiredScale, 1.0);
    float safeMax = max(maxScale, 1.0);

    if (safeDesired <= 1.0 || safeMax <= 1.0 + 1e-6)
        return 1.0;

    float kneeStart = lerp(1.0, safeMax, saturate(kneeFraction));

    if (safeDesired <= kneeStart)
        return safeDesired;

    float span = max(safeMax - kneeStart, 1e-6);
    float x = (safeDesired - kneeStart) / span;

    return min(kneeStart + span * (x / (1.0 + x)), safeMax);
}

// C(t) = neutral + t * (RGB - neutral). D is X + 15Y + 3Z, normalized
// to one on unit white. Along this line the u'v' radius multiplier is
// s = t*r / (1 + t*(r-1)), where r = D(pixel) / D(neutral).
float HDRSaturationRayScale(float3 rec2020, float neutral, float channelLimit)
{
    if (neutral <= 0.0)
        return 1.0;

    float requested = float(HDRSaturationPercent) * 0.01;
    if (requested == 0.0)
        return 0.0;

    const float3 dWeights = float3(0.23819074, 0.54110764, 0.22070162);
    float ratio = dot(rec2020, dWeights) / neutral;
    if (ratio <= 0.0)
        return 1.0;

    if (requested > 1.0)
    {
        float low = min(rec2020.r, min(rec2020.g, rec2020.b));
        float high = Max3(rec2020);
        if (low <= 0.0 || high >= channelLimit || neutral >= channelLimit)
            return 1.0;

        // Inverse distance to the first intersection with the RGB cube.
        // This stays bounded even when the color is nearly gray.
        float invBoundary = max((neutral - low) / neutral,
                                (high - neutral) / (channelLimit - neutral));
        float roomNumerator = 1.0 - invBoundary;
        float roomDenominator = invBoundary + (ratio - 1.0);
        float extra = requested - 1.0;

        // u'v' headroom is roomNumerator / roomDenominator. Compare before
        // dividing so near-neutral pixels never require a huge boundary scale.
        if (extra * roomDenominator > 0.75 * roomNumerator)
        {
            float room = roomNumerator / roomDenominator;
            float knee = 0.75 * room;
            float tail = 0.25 * room;
            float beyond = extra - knee;
            requested = 1.0 + knee + tail * (beyond / (tail + beyond));
        }
    }

    return requested / (requested + (1.0 - requested) * ratio);
}

float HDRSaturationLimitNits()
{
    return (BoostRollOff > 0.0) ? clamp(BoostRollOff, 1.0, 10000.0) : 10000.0;
}

float3 HDRSaturationRec709ToRec2020(float3 color)
{
    // D65 Rec.709 -> D65 Rec.2020. Centering on green maps equal RGB exactly
    // and keeps signed scRGB values until after the primaries conversion.
    return color.ggg + (color.r - color.g) * float3(0.62740390, 0.06909729, 0.01639144)
                     + (color.b - color.g) * float3(0.04331307, 0.01136232, 0.89559525);
}

float3 HDRSaturationLinearRGB(float3 color, bool isPQLinear)
{
    if (color.r == color.g && color.g == color.b)
        return color;

    float3 rec2020 = isPQLinear ? color : HDRSaturationRec709ToRec2020(color);
    float neutral = isPQLinear ? GetLuma2020(color) : GetLuma709(color);
    float limit = HDRSaturationLimitNits();
    if (!isPQLinear)
        limit /= SIGNAL_REFERENCE_NITS;

    float rayScale = HDRSaturationRayScale(rec2020, neutral, limit);
    if (rayScale == 1.0)
        return color;

    // A D65-neutral ray has the same affine parameter in both linear RGB
    // spaces, so the signed scRGB path needs no inverse matrix.
    return neutral.xxx + rayScale * (color - neutral.xxx);
}

float3 HDRSaturationBuffer(float3 color)
{
    if (HDRSaturationPercent == 100)
        return color;

    if (ResolveEffectiveAPLInputMode() != APL_MODE_PQ)
        return HDRSaturationLinearRGB(color, false);

    float3 nits = PQFrameLUT_ToNits(color);
    float3 adjusted = HDRSaturationLinearRGB(nits, true);
    if (all(adjusted == nits))
        return color;

    return LinearToPQBT2100(adjusted / 10000.0);
}

float3 ApplyBoostAndHDRSaturation(float3 color, float sharpenDeltaPQ, float4 boostParams, float boostedKneeNits, float sourceKneePQ, int2 pixelCoord, float4 rolloffMeta)
{
    float3 result = color;

    if (boostParams.r <= 1.000001 && boostParams.g <= 0.0)
    {
        result = HDRSaturationBuffer(color);
    }
    else if (ResolveEffectiveAPLInputMode() == APL_MODE_PQ)
    {
        float3 satColor = saturate(color);
        if (HDRSaturationPercent == 100 && (EnableColorPreservingBoostMode == 0) && (boostParams.g <= 0.0 || Max3(satColor) <= sourceKneePQ))
        {
            result = PQFrameLUT_Boosted(satColor);
        }
        else
        {
            float3 linearColorNits = PQFrameLUT_ToNits(satColor);
            float originalLumaNits = max(GetLuma2020(linearColorNits), 0.0);

            if (originalLumaNits <= 1e-6)
            {
                result = HDRSaturationBuffer(color);
            }
            else
            {
                float boostedLumaNits = ComputeBoostedLumaNitsWithHighlightDetail(originalLumaNits, sharpenDeltaPQ, boostParams, boostedKneeNits, pixelCoord, rolloffMeta);
                float colorScale = boostedLumaNits / originalLumaNits;

                if ((EnableColorPreservingBoostMode != 0))
                {
                    float outputChannelLimitNits = (BoostRollOff > 0.0) ? clamp(BoostRollOff, 1.0, 10000.0) : 10000.0;
                    float maxHuePreservingScale = ComputeMaxHuePreservingScale(linearColorNits, outputChannelLimitNits);
                    colorScale = SoftLimitBoostScale(colorScale, maxHuePreservingScale, COLOR_PRESERVING_BOOST_KNEE);
                }

                float3 boostedColorNits = linearColorNits * colorScale;

                // Clamp boosted PQ luminance to [0, 10000] nits before adjusting chroma.
                if (HDRSaturationPercent != 100)
                    boostedColorNits = HDRSaturationLinearRGB(clamp(boostedColorNits, 0.0, 10000.0), true);

                result = LinearToPQBT2100(saturate(max(boostedColorNits, 0.0) / 10000.0));
            }
        }
    }
    else
    {
        float3 linearColor = color;
        float originalLumaNits = max(GetLuma709(linearColor) * SIGNAL_REFERENCE_NITS, 0.0);

        if (originalLumaNits <= 1e-6)
        {
            result = HDRSaturationBuffer(color);
        }
        else
        {
            float boostedLumaNits = ComputeBoostedLumaNitsWithHighlightDetail(originalLumaNits, sharpenDeltaPQ, boostParams, boostedKneeNits, pixelCoord, rolloffMeta);
            float colorScale = boostedLumaNits / originalLumaNits;

            if ((EnableColorPreservingBoostMode != 0))
            {
                float outputChannelLimit = ((BoostRollOff > 0.0) ? clamp(BoostRollOff, 1.0, 10000.0) : 10000.0) / max(SIGNAL_REFERENCE_NITS, 1.0);
                // Preserve signed scRGB through conversion before checking Rec.2020 channel headroom.
                float3 rec2020Color = HDRSaturationRec709ToRec2020(linearColor);
                float maxHuePreservingScale = ComputeMaxHuePreservingScale(rec2020Color, outputChannelLimit);
                colorScale = SoftLimitBoostScale(colorScale, maxHuePreservingScale, COLOR_PRESERVING_BOOST_KNEE);
            }

            result = HDRSaturationBuffer(linearColor * colorScale);
        }
    }

    return result;
}


// Scalar response used by live APL analysis and graph simulation.
float ComputePostBoostNitsForSample(float lumaNits, float maxChannelNits, float4 boostParams)
{
    if (lumaNits <= 1e-6)
        return 0.0;

    float boostedLumaNits = ComputeBoostedLumaNitsFromPrecomputedParams(lumaNits, boostParams);

    if ((EnableColorPreservingBoostMode != 0) && maxChannelNits > 1e-6)
    {

        float outputChannelLimitNits = (BoostRollOff > 0.0) ? clamp(BoostRollOff, 1.0, 10000.0) : 10000.0;
        float maxHuePreservingScale = max(outputChannelLimitNits / maxChannelNits, 0.0);
        float colorScale = SoftLimitBoostScale(boostedLumaNits / lumaNits, maxHuePreservingScale, COLOR_PRESERVING_BOOST_KNEE);
        boostedLumaNits = lumaNits * colorScale;
    }

    return boostedLumaNits;
}


float ComputePostBoostMetricForSample(float lumaNits, float maxChannelNits, float4 boostParams)
{
    return saturate(
        ComputePostBoostNitsForSample(lumaNits, maxChannelNits, boostParams) /
        max(APLReferenceWhiteNits, 1.0)
    );
}


// Interpolate APL response at four log-gain nodes.
float EvaluateDisplayAPLResponseFromLogNodes(float4 logA, float logGain, float gainToNodeScale)
{
    float t = clamp(logGain * gainToNodeScale, 0.0, 3.0);
    float logEst;

    if (t <= 1.0)
        logEst = lerp(logA.x, logA.y, t);
    else if (t <= 2.0)
        logEst = lerp(logA.y, logA.z, t - 1.0);
    else
        logEst = lerp(logA.z, logA.w, t - 2.0);

    return saturate(exp2(logEst));
}


// Solve gain = compensation(APL response) with ten bisection steps.
float SolveClosedLoopDisplayAPLFromResponseNodes(float rawAPL, float3 responseNodes, float gMax)
{
    float safeRawAPL = saturate(rawAPL);

    if (safeRawAPL <= 1e-6)
        return 0.0;

    if (gMax <= 1e-6)
        return safeRawAPL;


    float4 logA = log2(max(float4(safeRawAPL, responseNodes), 1e-6));
    float gainToNodeScale = 3.0 / gMax;

    float lo = 0.0;
    float hi = gMax;

    float aplLo = safeRawAPL;           // A(0)
    float fLo = clamp(ComputeSceneLogGainFromAPL(aplLo), 0.0, gMax);


    if (fLo <= 1e-6)
        return aplLo;

    float aplHi = saturate(responseNodes.z); // A(gMax)
    float fHi = clamp(ComputeSceneLogGainFromAPL(aplHi), 0.0, gMax) - gMax;

    if (fHi >= -1e-6)
        return aplHi;


    [loop]
    for (int i = 0; i < 10; ++i)
    {
        float mid = 0.5 * (lo + hi);
        float aplMid = EvaluateDisplayAPLResponseFromLogNodes(logA, mid, gainToNodeScale);
        float fMid = clamp(ComputeSceneLogGainFromAPL(aplMid), 0.0, gMax) - mid;

        if (fMid > 0.0)
            lo = mid;
        else
            hi = mid;
    }

    float solvedGain = 0.5 * (lo + hi);
    return EvaluateDisplayAPLResponseFromLogNodes(logA, solvedGain, gainToNodeScale);
}


float SolveUniformSceneDisplayAPL(float rawAPL)
{
    float safeRawAPL = saturate(rawAPL);

    if (safeRawAPL <= 1e-6 || !EnableEOTFBoost)
        return safeRawAPL;

    float gMax = ComputeCandidateMaxLogGain();

    if (gMax <= 1e-6)
        return safeRawAPL;

    float representativeNits = safeRawAPL * max(APLReferenceWhiteNits, 1.0);
    float3 responseNodes;

    [unroll]
    for (int k = 1; k <= 3; ++k)
    {
        responseNodes[k - 1] = ComputePostBoostMetricForSample(
            representativeNits,
            representativeNits,
            LoadCandidateBoostParams(k)
        );
    }

    return SolveClosedLoopDisplayAPLFromResponseNodes(safeRawAPL, responseNodes, gMax);
}


// ============================================================================
// 6. OPTIONAL DEBUG GRAPH SIMULATION & RENDERING
// ============================================================================

#if ENABLE_APL_GRAPH
static const int GRAPH_WINDOW_MODE_50  = 1;
static const int GRAPH_WINDOW_MODE_25  = 2;
static const int GRAPH_WINDOW_MODE_15  = 3;
static const int GRAPH_WINDOW_MODE_10  = 4;

int FindFullFieldWindowInputIndex(float inputNits)
{
    [loop]
    for (int i = 0; i < FULLFIELD_100_COUNT - 1; ++i)
    {
        if (inputNits < FULLFIELD_100_INPUT_NITS[i + 1])
            return i;
    }

    return FULLFIELD_100_COUNT - 2;
}

int GetFullFieldWindowCountByMode(int mode)
{
    switch (mode)
    {
        case GRAPH_WINDOW_MODE_10: return FULLFIELD_10_COUNT;
        case GRAPH_WINDOW_MODE_15: return FULLFIELD_15_COUNT;
        case GRAPH_WINDOW_MODE_25: return FULLFIELD_25_COUNT;
        case GRAPH_WINDOW_MODE_50: return FULLFIELD_50_COUNT;
        default:                   return FULLFIELD_100_COUNT;
    }
}

float GetFullFieldWindowScaleByMode(int mode)
{
    switch (mode)
    {
        case GRAPH_WINDOW_MODE_10: return 0.10;
        case GRAPH_WINDOW_MODE_15: return 0.15;
        case GRAPH_WINDOW_MODE_25: return 0.25;
        case GRAPH_WINDOW_MODE_50: return 0.50;
        default:                   return 1.00;
    }
}

float GetFullFieldMeasuredNitsByModeAndIndex(int mode, int idx)
{
    switch (mode)
    {
        case GRAPH_WINDOW_MODE_10: return FULLFIELD_10_MEASURED_NITS[idx];
        case GRAPH_WINDOW_MODE_15: return FULLFIELD_15_MEASURED_NITS[idx];
        case GRAPH_WINDOW_MODE_25: return FULLFIELD_25_MEASURED_NITS[idx];
        case GRAPH_WINDOW_MODE_50: return FULLFIELD_50_MEASURED_NITS[idx];
        default:                   return FULLFIELD_100_MEASURED_NITS[idx];
    }
}

float SampleMeasuredOutputNitsFullFieldByMode(int mode, float targetNits)
{
    float clampedNits = clamp(targetNits, FULLFIELD_100_INPUT_NITS[0], FULLFIELD_100_INPUT_NITS[FULLFIELD_100_COUNT - 1]);
    int i0 = FindFullFieldWindowInputIndex(clampedNits);
    int i1 = min(i0 + 1, GetFullFieldWindowCountByMode(mode) - 1);

    return SegmentLerp(
        clampedNits,
        FULLFIELD_100_INPUT_NITS[i0], GetFullFieldMeasuredNitsByModeAndIndex(mode, i0),
        FULLFIELD_100_INPUT_NITS[i1], GetFullFieldMeasuredNitsByModeAndIndex(mode, i1)
    );
}

float GetFullFieldMeasuredMaxInputNitsByMode(int mode)
{
    return FULLFIELD_100_INPUT_NITS[GetFullFieldWindowCountByMode(mode) - 1];
}

float GetFullFieldMeasuredMaxOutputNitsByMode(int mode)
{
    int count = GetFullFieldWindowCountByMode(mode);
    float maxMeasuredNits = 0.0;

    [loop]
    for (int i = 0; i < count; ++i)
        maxMeasuredNits = max(maxMeasuredNits, GetFullFieldMeasuredNitsByModeAndIndex(mode, i));

    return maxMeasuredNits;
}


// Simulate a grayscale window on black with the live solver.
float4 ComputeFullFieldLiveProjectionByMode(int mode, float inputNits)
{
    float safeInputNits = max(inputNits, 0.0);
    float windowFraction = saturate(GetFullFieldWindowScaleByMode(mode));
    float referenceWhite = max(APLReferenceWhiteNits, 1.0);


    float rawWindowMetric = saturate(safeInputNits / referenceWhite);
    float rawAPL = saturate(windowFraction * rawWindowMetric);
    float displayAPL = rawAPL;
    float remappedSignalNits = safeInputNits;

    if (EnableEOTFBoost && rawAPL > 1e-6)
    {
        float gMax = ComputeCandidateMaxLogGain();

        if (gMax > 1e-6)
        {
            float3 responseNodes = rawAPL.xxx;

            [unroll]
            for (int k = 1; k <= 3; ++k)
            {
                float4 candidateParams = LoadCandidateBoostParams(k);
                float brightPixelMetric = ComputePostBoostMetricForSample(
                    safeInputNits,
                    safeInputNits,
                    candidateParams
                );


                responseNodes[k - 1] = saturate(windowFraction * brightPixelMetric);
            }

            displayAPL = SolveClosedLoopDisplayAPLFromResponseNodes(rawAPL, responseNodes, gMax);
        }

        float sceneLogGain = ComputeSceneLogGainFromAPL(displayAPL);
        float4 liveBoostParams = ComputeBoostRolloffParamsFromSceneLogGain(sceneLogGain);
        remappedSignalNits = ComputePostBoostNitsForSample(
            safeInputNits,
            safeInputNits,
            liveBoostParams
        );
    }

    float predictedMeasuredOutputNits = SampleMeasuredOutputNitsFullFieldByMode(mode, remappedSignalNits);
    return float4(remappedSignalNits, predictedMeasuredOutputNits, displayAPL, 1.0);
}

float GraphTableComp2D(int aplIdx, int nitIdx)
{
    return GRAPH_COMP_TABLE_2D[aplIdx * NIT_COUNT + nitIdx];
}

float GetGraphMeasuredMaxInputNits()
{
    return NIT_POINTS[NIT_COUNT - 1];
}

int FindNitIndex(float inputNits)
{
    [loop]
    for (int i = 0; i < NIT_COUNT - 1; ++i)
    {
        if (inputNits < NIT_POINTS[i + 1])
            return i;
    }

    return NIT_COUNT - 2;
}

float LookupGraphCompForAPLRow2D(int aplIdx, float inputNits)
{
    float clampedNits = clamp(inputNits, NIT_POINTS[0], NIT_POINTS[NIT_COUNT - 1]);
    int n0 = FindNitIndex(clampedNits);
    int n1 = min(n0 + 1, NIT_COUNT - 1);

    return SegmentLerp(
        clampedNits,
        NIT_POINTS[n0], GraphTableComp2D(aplIdx, n0),
        NIT_POINTS[n1], GraphTableComp2D(aplIdx, n1)
    );
}

float LookupMeasuredComp2DGraph(float aplPct, float inputNits)
{
    float clampedAPL = clamp(aplPct, GRAPH_APL_POINTS[0], GRAPH_APL_POINTS[GRAPH_APL_COUNT - 1]);
    int a0 = FindGraphAPLIndex(clampedAPL);
    int a1 = min(a0 + 1, GRAPH_APL_COUNT - 1);

    return SegmentLerp(
        clampedAPL,
        GRAPH_APL_POINTS[a0], LookupGraphCompForAPLRow2D(a0, inputNits),
        GRAPH_APL_POINTS[a1], LookupGraphCompForAPLRow2D(a1, inputNits)
    );
}

float SampleRealMeasuredOutputNitsForAPL(float aplPct, float targetNits)
{
    float comp = max(LookupMeasuredComp2DGraph(aplPct, targetNits), 1e-6);
    return targetNits / comp;
}

float GetAPLMaxMeasuredNits(float aplPct)
{
    float maxMeasured = 0.0;

    [loop]
    for (int i = 0; i < NIT_COUNT; ++i)
    {
        float targetNits = NIT_POINTS[i];
        maxMeasured = max(maxMeasured, SampleRealMeasuredOutputNitsForAPL(aplPct, targetNits));
    }

    return maxMeasured;
}

float SampleCorrectedOutputNitsForAPL(float aplPct, float boostedTargetNits, float maxMeasuredNits)
{
    float comp = max(LookupMeasuredComp2DGraph(aplPct, boostedTargetNits), 1e-6);
    return min(boostedTargetNits / comp, maxMeasuredNits);
}


float ApplyGraphInputSignalLimitNits(float inputNits)
{
    float safeInputNits = max(inputNits, 0.0);

    if (GraphInputSignalLimitNits > 0.0)
        return min(safeInputNits, GraphInputSignalLimitNits);

    return safeInputNits;
}

float ComputeGraphCurveMeasuredRawOutputNits(bool useFullFieldWindowProjection, int fullFieldWindowMode, float graphRawAPLPercent, float inputNits)
{
    float limitedInputNits = ApplyGraphInputSignalLimitNits(inputNits);

    if (useFullFieldWindowProjection)
        return SampleMeasuredOutputNitsFullFieldByMode(fullFieldWindowMode, limitedInputNits);

    return SampleRealMeasuredOutputNitsForAPL(graphRawAPLPercent, limitedInputNits);
}

float ComputeBT2390ReferenceOutputNits(float inputNits, float sourcePeakNits, float targetPeakNits)
{
    return ApplyBT2390EETFToNits(inputNits, sourcePeakNits, targetPeakNits);
}

float GraphAxisCoordinateWithPQMax(float nits, float axisMaxNits, float axisMaxPQ)
{
    float safeNits = max(nits, 0.0);
    float safeAxisMaxNits = max(axisMaxNits, 1.0);

    if (GraphUsePQSpace)
        return NitsToPQ(safeNits) / max(axisMaxPQ, 1e-6);

    return safeNits / safeAxisMaxNits;
}

float GraphTickValueFromFractionWithPQMax(float frac, float axisMaxNits, float axisMaxPQ)
{
    float safeAxisMaxNits = max(axisMaxNits, 1e-6);
    float safeFrac = saturate(frac);

    if (!GraphUsePQSpace)
        return safeAxisMaxNits * safeFrac;

    float tickPQ = axisMaxPQ * safeFrac;
    return max(PQToLinearScalar(tickPQ) * 10000.0, 0.0);
}

float GraphSampleNitsFromFraction(float frac, float axisMaxNits, float axisMaxPQ)
{
    return GraphTickValueFromFractionWithPQMax(frac, axisMaxNits, axisMaxPQ);
}

float2 ToGraphPointWithPQMax(float2 graphPos, float2 graphSize, float axisMaxNits, float axisMaxPQ, float xNits, float yNits)
{
    float nx = saturate(GraphAxisCoordinateWithPQMax(xNits, axisMaxNits, axisMaxPQ));
    float ny = GraphAxisCoordinateWithPQMax(yNits, axisMaxNits, axisMaxPQ);
    return graphPos + float2(nx * graphSize.x, (1.0 - ny) * graphSize.y);
}

float DistanceToSegment(float2 p, float2 a, float2 b, out float h)
{
    float2 pa = p - a;
    float2 ba = b - a;
    float denom = max(dot(ba, ba), 1e-6);
    h = saturate(dot(pa, ba) / denom);
    return length(pa - ba * h);
}

float DrawGraphLine(float2 p, float2 a, float2 b, float thickness)
{
    float pad = thickness * 2.2;
    float2 bbMin = min(a, b) - pad.xx;
    float2 bbMax = max(a, b) + pad.xx;

    if (p.x < bbMin.x || p.x > bbMax.x || p.y < bbMin.y || p.y > bbMax.y)
        return 0.0;

    float h;
    float d = DistanceToSegment(p, a, b, h);
    return 1.0 - smoothstep(thickness, thickness * 1.8, d);
}

float DrawGraphDashedLine(float2 p, float2 a, float2 b, float thickness, float dashCount)
{
    float pad = thickness * 2.2;
    float2 bbMin = min(a, b) - pad.xx;
    float2 bbMax = max(a, b) + pad.xx;

    if (p.x < bbMin.x || p.x > bbMax.x || p.y < bbMin.y || p.y > bbMax.y)
        return 0.0;

    float h;
    float d = DistanceToSegment(p, a, b, h);
    float lineMask = 1.0 - smoothstep(thickness, thickness * 1.8, d);
    float dashMask = step(frac(h * dashCount), 0.55);
    return lineMask * dashMask;
}

float DrawGraphRect(float2 p, float2 minP, float2 maxP, float thickness)
{
    float inside = step(minP.x, p.x) * step(minP.y, p.y) * step(p.x, maxP.x) * step(p.y, maxP.y);
    float left   = 1.0 - smoothstep(thickness, thickness * 1.8, abs(p.x - minP.x));
    float right  = 1.0 - smoothstep(thickness, thickness * 1.8, abs(p.x - maxP.x));
    float top    = 1.0 - smoothstep(thickness, thickness * 1.8, abs(p.y - minP.y));
    float bottom = 1.0 - smoothstep(thickness, thickness * 1.8, abs(p.y - maxP.y));
    return inside * saturate(left + right + top + bottom);
}

int CountDigitsInt(int value)
{
    int v = max(value, 0);

    if (v >= 10000) return 5;
    if (v >= 1000) return 4;
    if (v >= 100) return 3;
    if (v >= 10) return 2;
    return 1;
}

float DrawDigitAt(float2 texcoord, float2 topRight, float scale, float aspect, int digit)
{
    float2 uv = texcoord;
    uv.x *= aspect;

    float2 anchor = topRight;
    anchor.x *= aspect;

    uv -= anchor;
    uv.x = -uv.x;

    return GetDigit(digit, uv / scale);
}

float DrawNumberRightAligned(float2 texcoord, float2 topRight, float scale, float aspect, int value)
{
    uint v = uint(max(value, 0));
    int digits = CountDigitsInt(int(v));
    float stepX = (scale * 0.82) / max(aspect, 1e-6);
    float mask = 0.0;

    mask += DrawDigitAt(texcoord, topRight, scale, aspect, int(v % 10u));

    if (digits >= 2)
        mask += DrawDigitAt(texcoord, topRight - float2(stepX, 0.0), scale, aspect, int((v / 10u) % 10u));

    if (digits >= 3)
        mask += DrawDigitAt(texcoord, topRight - float2(stepX * 2.0, 0.0), scale, aspect, int((v / 100u) % 10u));

    if (digits >= 4)
        mask += DrawDigitAt(texcoord, topRight - float2(stepX * 3.0, 0.0), scale, aspect, int((v / 1000u) % 10u));

    if (digits >= 5)
        mask += DrawDigitAt(texcoord, topRight - float2(stepX * 4.0, 0.0), scale, aspect, int((v / 10000u) % 10u));

    return saturate(mask);
}

float DrawNumberCentered(float2 texcoord, float2 centerTop, float scale, float aspect, int value)
{
    int digits = CountDigitsInt(value);
    float stepX = (scale * 0.82) / max(aspect, 1e-6);
    float totalWidth = stepX * float(max(digits - 1, 0));
    float2 topRight = centerTop + float2(totalWidth * 0.5, 0.0);
    return DrawNumberRightAligned(texcoord, topRight, scale, aspect, value);
}

float3 DrawAPLGraphOverlay(float2 texcoord, float3 sceneColor)
{
    float aspect = ReShade::ScreenSize.x / ReShade::ScreenSize.y;
    float2 p = texcoord;
    p.x *= aspect;


    float2 graphPos = float2(0.055 * aspect, 0.48);
    float2 graphSize = float2(0.43 * aspect, 0.44);
    float2 graphMin = graphPos;
    float2 graphMax = graphPos + graphSize;

    float thickness = 0.00105;
    float curveThickness = thickness * 0.95;
    float refThickness = thickness * 0.90;
    float gridThickness = 0.00050;
    float tickThickness = 0.00075;
    float labelScale = 0.014;
    float digitStepScaled = labelScale * 0.82;
    float margin = thickness * 5.0;

    float graphAxisMaxNits = clamp(GraphAxisMaxNits, 1.0, 10000.0);
    bool useFullFieldWindowProjection = GraphUseFullFieldWindowProjection;
    int fullFieldWindowMode = GraphProjectionWindowSize;
    float4 graphParams = tex2Dlod(SamplerGraphParams, float4(0.5, 0.5, 0.0, 0.0));
    float graphMaxMeasuredNits = useFullFieldWindowProjection
        ? GetFullFieldMeasuredMaxOutputNitsByMode(fullFieldWindowMode)
        : graphParams.g;
    float graphAxisMaxPQ = GraphUsePQSpace ? max(graphParams.b, 1e-6) : 0.0;

    float graphXMin = graphMin.x - margin;
    float graphXMax = graphMax.x + margin;

    float xLabelMinX = graphMin.x - labelScale * 2.0;
    float xLabelMaxX = graphMax.x + labelScale * 2.0;
    float xLabelMinY = graphMax.y - margin;
    float xLabelMaxY = graphMax.y + 0.010 + labelScale * 1.25;

    int maxAxisLabelDigits = CountDigitsInt((int)round(graphAxisMaxNits));
    float yLabelAnchorX = graphPos.x - graphSize.x * 0.035;
    float yLabelMinX = yLabelAnchorX - digitStepScaled * (float(maxAxisLabelDigits) + 0.25) - labelScale * 0.35;
    float yLabelMaxX = graphPos.x + margin;
    float yLabelMinY = graphMin.y - labelScale * 0.6;
    float yLabelMaxY = graphMax.y + labelScale * 0.6;

    if (p.x < min(yLabelMinX, xLabelMinX) || p.x > max(graphXMax, xLabelMaxX))
        return sceneColor;

    bool inGraphX = (p.x >= graphXMin && p.x <= graphXMax);

    bool inGraphCore = inGraphX && (p.y >= graphMin.y - margin) && (p.y <= graphMax.y + margin);
    bool inXLabelRegion = (p.x >= xLabelMinX) && (p.x <= xLabelMaxX) && (p.y >= xLabelMinY) && (p.y <= xLabelMaxY);
    bool inYLabelRegion = (p.x >= yLabelMinX) && (p.x <= yLabelMaxX) && (p.y >= yLabelMinY) && (p.y <= yLabelMaxY);

    if (!inGraphCore && !inXLabelRegion && !inYLabelRegion)
        return sceneColor;

    float inside = step(graphMin.x, p.x) * step(graphMin.y, p.y) * step(p.x, graphMax.x) * step(p.y, graphMax.y);

    float frameMask = 0.0;
    float gridMask = 0.0;
    float tickMask = 0.0;
    float labelMask = 0.0;
    float refMask = 0.0;
    float idealPQRefMask = 0.0;
    float measuredMask = 0.0;
    float remappedMask = 0.0;
    float correctedMask = 0.0;

    if (inGraphCore)
    {
        frameMask = DrawGraphRect(p, graphMin, graphMax, thickness);


        [loop]
        for (int i = 0; i < 9; i++)
        {
            float uV = (float(i)     + 0.5) / float(GRAPH_LINE_COUNT);
            float uH = (float(i + 9) + 0.5) / float(GRAPH_LINE_COUNT);
            float4 segV = tex2Dlod(SamplerGraphLines, float4(uV, 0.5, 0.0, 0.0));
            float4 segH = tex2Dlod(SamplerGraphLines, float4(uH, 0.5, 0.0, 0.0));
            gridMask += DrawGraphLine(p, segV.xy, segV.zw, gridThickness) * 0.32;
            gridMask += DrawGraphLine(p, segH.xy, segH.zw, gridThickness) * 0.32;
        }


        [loop]
        for (int i = 0; i < 6; i++)
        {
            float uX = (float(i + 18) + 0.5) / float(GRAPH_LINE_COUNT);
            float uY = (float(i + 24) + 0.5) / float(GRAPH_LINE_COUNT);
            float4 segX = tex2Dlod(SamplerGraphLines, float4(uX, 0.5, 0.0, 0.0));
            float4 segY = tex2Dlod(SamplerGraphLines, float4(uY, 0.5, 0.0, 0.0));
            tickMask += DrawGraphLine(p, segX.xy, segX.zw, tickThickness);
            tickMask += DrawGraphLine(p, segY.xy, segY.zw, tickThickness);
        }


        {
            float uRef = (30.0 + 0.5) / float(GRAPH_LINE_COUNT);
            float4 segRef = tex2Dlod(SamplerGraphLines, float4(uRef, 0.5, 0.0, 0.0));
            refMask = DrawGraphDashedLine(p, segRef.xy, segRef.zw, refThickness, 22.0);
        }

    }

    if (inXLabelRegion || inYLabelRegion)
    {
        [loop]
        for (int i = 0; i < 6; i++)
        {


            float uX = (float(i + 18) + 0.5) / float(GRAPH_LINE_COUNT);
            float uY = (float(i + 24) + 0.5) / float(GRAPH_LINE_COUNT);
            float4 segX = tex2Dlod(SamplerGraphLines, float4(uX, 0.5, 0.0, 0.0));
            float4 segY = tex2Dlod(SamplerGraphLines, float4(uY, 0.5, 0.0, 0.0));
            float2 xTick = segX.zw;
            float2 yTick = segY.xy;


            float tickValue = GraphTickValueFromFractionWithPQMax(float(i) / 5.0, graphAxisMaxNits, graphAxisMaxPQ);
            int tickLabel = (int)round(tickValue);

            if (inXLabelRegion)
            {
                float2 xLabelCenter = float2(xTick.x / max(aspect, 1e-6), graphMax.y + 0.010);
                labelMask += DrawNumberCentered(texcoord, xLabelCenter, labelScale, aspect, tickLabel);
            }

            if (inYLabelRegion)
            {
                float2 yLabelTopRight = float2(yLabelAnchorX / max(aspect, 1e-6), yTick.y - labelScale * 0.52);
                labelMask += DrawNumberRightAligned(texcoord, yLabelTopRight, labelScale, aspect, tickLabel);
            }
        }
    }

    if (inGraphCore)
    {


        float curveX = saturate((p.x - graphMin.x) / max(graphSize.x, 1e-6));
        int centerSegment = clamp(
            int(floor(curveX * float(GRAPH_CURVE_SAMPLES - 1))),
            0,
            GRAPH_CURVE_SAMPLES - 2
        );

        [unroll]
        for (int neighbor = 0; neighbor < 5; ++neighbor)
        {
            int s = clamp(centerSegment + neighbor - 2, 0, GRAPH_CURVE_SAMPLES - 2);
            float u = (float(s) + 0.5) / float(GRAPH_CURVE_SAMPLES);

            float4 remappedSeg = tex2Dlod(SamplerGraphCurves, float4(u, 0.125, 0.0, 0.0));
            if (remappedSeg.x >= 0.0)
                remappedMask = max(remappedMask, DrawGraphLine(p, remappedSeg.xy, remappedSeg.zw, curveThickness * 0.95));

            float4 correctedSeg = tex2Dlod(SamplerGraphCurves, float4(u, 0.375, 0.0, 0.0));
            if (correctedSeg.x >= 0.0)
                correctedMask = max(correctedMask, DrawGraphLine(p, correctedSeg.xy, correctedSeg.zw, curveThickness));

            float4 measuredSeg = tex2Dlod(SamplerGraphCurves, float4(u, 0.625, 0.0, 0.0));
            if (measuredSeg.x >= 0.0)
                measuredMask = max(measuredMask, DrawGraphLine(p, measuredSeg.xy, measuredSeg.zw, curveThickness));

            if (GraphShowBT2390Reference && graphMaxMeasuredNits > 0.0)
            {
                float4 referenceSeg = tex2Dlod(SamplerGraphCurves, float4(u, 0.875, 0.0, 0.0));
                if (referenceSeg.x >= 0.0)
                    idealPQRefMask = max(
                        idealPQRefMask,
                        DrawGraphDashedLine(p, referenceSeg.xy, referenceSeg.zw, refThickness * 0.95, 18.0)
                    );
            }
        }
    }

    float bgMask = inside * 0.12;
    float3 graphColor = sceneColor;
    graphColor = lerp(graphColor, float3(0.0, 0.0, 0.0), bgMask * saturate(GraphOpacity * 0.95));
    graphColor = lerp(graphColor, float3(0.58, 0.58, 0.58) * OSDBrightness * 1.25, saturate(gridMask) * GraphOpacity);
    graphColor = lerp(graphColor, float3(0.90, 0.90, 0.90) * OSDBrightness * 1.45, saturate(tickMask) * GraphOpacity);
    graphColor = lerp(graphColor, float3(1.0, 1.0, 1.0) * OSDBrightness * 1.8, saturate(frameMask) * GraphOpacity);
    graphColor = lerp(graphColor, float3(0.85, 0.85, 0.85) * OSDBrightness * 1.7, saturate(labelMask) * saturate(GraphOpacity + 0.05));
    float measuredMaskSat = saturate(measuredMask);
    float correctedMaskSat = saturate(correctedMask);

    float3 measuredCurveColor = float3(0.62, 0.82, 1.00);
    float3 correctedCurveColor = float3(0.62, 0.62, 0.62);

    graphColor = lerp(graphColor, float3(0.40, 0.65, 1.00) * OSDBrightness * 2.0, saturate(refMask) * GraphOpacity);
    graphColor = lerp(graphColor, float3(1.00, 0.35, 0.92) * OSDBrightness * 2.0, saturate(idealPQRefMask) * saturate(GraphOpacity + 0.02));
    graphColor = lerp(graphColor, measuredCurveColor * OSDBrightness * 1.95, measuredMaskSat * saturate(GraphOpacity * 0.95));
    graphColor = lerp(graphColor, float3(0.30, 0.88, 0.42) * OSDBrightness * 1.55, saturate(remappedMask) * saturate(GraphOpacity + 0.06));
    graphColor = lerp(graphColor, correctedCurveColor * OSDBrightness * 1.85, correctedMaskSat * saturate(GraphOpacity + 0.20));

    return saturate(graphColor);
}

#endif


// ============================================================================
// 7. LIVE APL MEASUREMENT & SOLVER PASSES (PASSES 0 - 4)
// ============================================================================

// Bilinear lookup in the 129-node PQ decode table.
float APL_FastPQCodeToNits(float pqCode)
{


    float u = (saturate(pqCode) * 128.0 + 0.5) * (1.0 / 129.0);
    return tex2Dlod(SamplerAPLFastPQNits, float4(u, 0.5, 0.0, 0.0)).r;
}

float3 APL_FastPQToNits(float3 pq)
{
    return float3(
        APL_FastPQCodeToNits(pq.r),
        APL_FastPQCodeToNits(pq.g),
        APL_FastPQCodeToNits(pq.b));
}

int APL_QuantizeNitsQ4(float nits)
{
    return clamp((int)floor(max(nits, 0.0) * 4.0 + 0.5), 0, 40000);
}

int APL_QuantizeMaxNits2(float nits)
{


    return clamp((int)floor(max(nits, 0.0) * 0.5 + 0.5), 0, 5000);
}

int APL_ActiveHistogramBins()
{
    return (IsEOTFBoostActive() && (EnableColorPreservingBoostMode != 0)) ? APL_FFH_MAX_BINS : APL_FFH_LUMA_BINS;
}

int APL_HistogramLumaBin64(int lumaQ4)
{
    if (lumaQ4 <= 0) return 0;
    int exponent = firstbithigh(lumaQ4);
    int subBin = (exponent >= 2) ? ((lumaQ4 >> (exponent - 2)) & 3) : 0;
    return min(exponent * 4 + subBin, APL_FFH_LUMA_BINS - 1);
}

int APL_HistogramColorRatioBin(int lumaQ4, int maxQ4)
{
    int safeLumaQ4 = max(lumaQ4, 1);
    int ratioBin = 0;
    ratioBin += (maxQ4 >= safeLumaQ4 * 2) ? 1 : 0;
    ratioBin += (maxQ4 >= safeLumaQ4 * 4) ? 1 : 0;
    ratioBin += (maxQ4 >= safeLumaQ4 * 8) ? 1 : 0;
    return min(ratioBin, APL_FFH_COLOR_RATIO_BINS - 1);
}

void APL_HistogramLumaBinBoundsQ4(int lumaBin, out int lowerQ4, out int upperQ4)
{
    lowerQ4 = 0;
    upperQ4 = 0;

    int exponent = lumaBin >> 2;
    int subBin = lumaBin & 3;

    if (exponent < 2)
    {
        lowerQ4 = (exponent == 0) ? 0 : (1 << exponent);
        upperQ4 = (1 << (exponent + 1)) - 1;
    }
    else
    {
        int stepQ4 = 1 << (exponent - 2);
        lowerQ4 = (1 << exponent) + subBin * stepQ4;
        upperQ4 = lowerQ4 + stepQ4 - 1;
    }

    upperQ4 = min(upperQ4, 40000);
    lowerQ4 = min(lowerQ4, upperQ4);
}

int APL_EncodeWithinBinOffset10(int lumaQ4, int lumaBin)
{
    int lowerQ4 = 0;
    int upperQ4 = 0;
    APL_HistogramLumaBinBoundsQ4(lumaBin, lowerQ4, upperQ4);

    uint rangeQ4 = uint(upperQ4 - lowerQ4);
    if (rangeQ4 == 0u)
        return 0;

    uint positionQ4 = uint(clamp(lumaQ4, lowerQ4, upperQ4) - lowerQ4);
    uint numerator = positionQ4 * uint(APL_FFH_PACK_OFFSET_SCALE);
    uint offset10 = (numerator + (rangeQ4 >> 1)) / rangeQ4;
    return int(min(offset10, uint(APL_FFH_PACK_OFFSET_SCALE)));
}

float APL_ReconstructMeanLumaQ4(int binIndex, bool colorHistogram, float pixelCount, float offsetSum10)
{
    int lumaBin = colorHistogram ? int(uint(binIndex) / uint(APL_FFH_COLOR_RATIO_BINS)) : binIndex;
    int lowerQ4 = 0;
    int upperQ4 = 0;
    APL_HistogramLumaBinBoundsQ4(lumaBin, lowerQ4, upperQ4);
    float rangeQ4 = float(upperQ4 - lowerQ4);

    if (pixelCount <= 0.0 || rangeQ4 <= 0.0)
        return float(lowerQ4);

    float meanOffset10 = offsetSum10 / pixelCount;
    return float(lowerQ4) + rangeQ4 * (meanOffset10 / float(APL_FFH_PACK_OFFSET_SCALE));
}

int2 APL_HistogramBlockCoord(int binIndex)
{
    return int2(binIndex & 15, binIndex >> 4);
}

int2 APL_RowHistogramCoord(int rowIndex, int binIndex)
{
    int2 binCoord = APL_HistogramBlockCoord(binIndex);
    return int2(binCoord.x, rowIndex * APL_FFH_BLOCK_H + binCoord.y);
}

int2 APL_RowExactMaxLumaCoord(int rowIndex)
{
    return int2(APL_FFH_AUX_X, rowIndex * APL_FFH_BLOCK_H);
}

int2 APL_GlobalExactMaxLumaCoord()
{
    return int2(APL_FFH_AUX_X, 0);
}

int APL_DecodeStoredRollingPhase(float storedPhase)
{
#if APL_FULLFRAME_ROLLING_PHASES > 0
    return clamp(int(floor(storedPhase + 0.5)), 0, APL_FULLFRAME_ROLLING_PHASES - 1);
#else
    return 0;
#endif
}

int APL_GetNextRollingPhase(int currentPhase)
{
#if APL_FULLFRAME_ROLLING_PHASES > 0
    int nextPhase = currentPhase + 1;
    return (nextPhase < APL_FULLFRAME_ROLLING_PHASES) ? nextPhase : 0;
#else
    return 0;
#endif
}

int APL_GetPhysicalRowFromDispatchSlot(int dispatchRowSlot, int rollingPhase)
{
#if APL_FULLFRAME_ROLLING_PHASES > 0
    return rollingPhase + dispatchRowSlot * APL_FULLFRAME_ROLLING_PHASES;
#else
    return dispatchRowSlot;
#endif
}

int APL_GetExpectedRowPixelCount(int rowIndex)
{
    int rowStartY = rowIndex * APL_FFH_TILE_SIZE;
    int rowHeight = clamp(BUFFER_HEIGHT - rowStartY, 0, APL_FFH_TILE_SIZE);
    return BUFFER_WIDTH * rowHeight;
}

int APL_GetExpectedTilePixelCount(int tileX, int rowIndex)
{
    int tileStartX = tileX * APL_FFH_TILE_SIZE;
    int tileStartY = rowIndex * APL_FFH_TILE_SIZE;
    int tileWidth = clamp(BUFFER_WIDTH - tileStartX, 0, APL_FFH_TILE_SIZE);
    int tileHeight = clamp(BUFFER_HEIGHT - tileStartY, 0, APL_FFH_TILE_SIZE);
    return tileWidth * tileHeight;
}

// Signature prevents rows built with different runtime settings from mixing.
int APL_GetRollingHistogramSignature(bool colorHistogram)
{


    int signalRef = clamp(int(SIGNAL_REFERENCE_NITS + 0.5), 1, 200);
    return clamp(ResolveEffectiveAPLInputMode(), 0, 1) + (colorHistogram ? 2 : 0) + signalRef * 4;
}

void APL_DecodePackedFullFrameSample(
    int2 pixel,
    bool needsMaxHistogram,
    out int binIndex,
    out int packedContribution,
    out int maxNits2,
    out int lumaQ4,
    out int valid)
{
    binIndex = 0;
    packedContribution = 0;
    maxNits2 = 0;
    lumaQ4 = 0;
    valid = 0;

    if (pixel.x < 0 || pixel.y < 0 || pixel.x >= BUFFER_WIDTH || pixel.y >= BUFFER_HEIGHT)
        return;

    float3 color = tex2Dfetch(ReShade::BackBuffer, pixel).rgb;
    float sceneNits = 0.0;
    float maxChannelNits = 0.0;

    if (ResolveEffectiveAPLInputMode() == APL_MODE_PQ)
    {
        float3 channelNits = APL_FastPQToNits(color);
        sceneNits = max(GetLuma2020(channelNits), 0.0);
        if (needsMaxHistogram)
            maxChannelNits = max(max(channelNits.r, channelNits.g), channelNits.b);
    }
    else
    {
        sceneNits = max(GetLuma709(color) * SIGNAL_REFERENCE_NITS, 0.0);
        if (needsMaxHistogram)
        {
            float3 rec2020Color = HDRSaturationRec709ToRec2020(color);
            maxChannelNits = max(Max3(rec2020Color), 0.0) * SIGNAL_REFERENCE_NITS;
        }
    }

    lumaQ4 = APL_QuantizeNitsQ4(sceneNits);
    int maxQ4 = needsMaxHistogram ? APL_QuantizeNitsQ4(maxChannelNits) : 0;
    int lumaBin = APL_HistogramLumaBin64(lumaQ4);
    binIndex = needsMaxHistogram
        ? lumaBin * APL_FFH_COLOR_RATIO_BINS + APL_HistogramColorRatioBin(lumaQ4, maxQ4)
        : lumaBin;

    int offset10 = APL_EncodeWithinBinOffset10(lumaQ4, lumaBin);
    packedContribution = APL_FFH_PACK_ONE_COUNT + offset10;
    maxNits2 = needsMaxHistogram ? APL_QuantizeMaxNits2(maxChannelNits) : 0;
    valid = 1;
}

groupshared int APL_SetupRollingPhase;
groupshared int APL_TilePackedCountLuma[APL_FFH_MAX_BINS];
groupshared int APL_TileMaxNits[APL_FFH_MAX_BINS];
groupshared int APL_TileExactMaxLumaQ4;


void APL_AtomicAddMergedTileSample(int binIndex, int packedContribution, int maxNits2, int valid, bool needsMaxHistogram)
{
    if (valid == 0)
        return;

    atomicAdd(APL_TilePackedCountLuma[binIndex], packedContribution);
    if (needsMaxHistogram)
        atomicAdd(APL_TileMaxNits[binIndex], maxNits2);
}


// Integer credit keeps fractional intervals at rates such as 60 Hz on a
// 200 FPS stream. Allow 1 ms of clock quantization and carry that error forward.
bool APL_MeasurementDue(bool hasPrevious)
{
    int rate = max(APLMeasurementRate, 0);
    uint lastMs = uint(tex2Dfetch(StorageAPLMeasurementClock, int2(0, 0)));
    int lastRate = tex2Dfetch(StorageAPLMeasurementClock, int2(2, 0));
    uint deltaMs = MeasurementClockMs - lastMs;
    int credit = 0;
    if (hasPrevious && rate > 0)
    {
        if (rate == lastRate)
        {
            // One second or more always crosses a deadline. Drop missed ticks.
            int total = int(min(deltaMs, 1000u)) * rate
                      + tex2Dfetch(StorageAPLMeasurementClock, int2(1, 0));
            if (deltaMs == 0u || total < 1000 - rate)
                return false;
            credit = (total < 2000) ? total - 1000 : 0;
        }
    }
    tex2Dstore(StorageAPLMeasurementClock, int2(0, 0), int(MeasurementClockMs));
    tex2Dstore(StorageAPLMeasurementClock, int2(1, 0), credit);
    tex2Dstore(StorageAPLMeasurementClock, int2(2, 0), rate);
    return true;
}

void APL_UpdateSmoothClock(bool hasPrevious)
{
    uint nowMs = MeasurementClockMs;
    if (!hasPrevious)
    {
        tex2Dstore(StorageAPLMeasurementClock, int2(3, 0), int(nowMs));
        tex2Dstore(StorageAPLMeasurementClock, int2(4, 0), 0);
        return;
    }

    uint lastSmoothMs = uint(tex2Dfetch(StorageAPLMeasurementClock, int2(3, 0)));
    uint deltaMs = min(nowMs - lastSmoothMs, 1000u);
    tex2Dstore(StorageAPLMeasurementClock, int2(3, 0), int(nowMs));
    tex2Dstore(StorageAPLMeasurementClock, int2(4, 0), int(deltaMs));
}

[shader("compute")]
// Pass 1: build frame constants, copy APL history, and clear updated rows.
void CS_SetupAndClearAPLFullFrameRowHistograms(uint3 threadID : SV_GroupThreadID)
{
    bool aplActive = NeedsAPLProcessing();
    bool boostActive = IsEOTFBoostActive();
    int localIndex = int(threadID.x);
    int activeBins = APL_ActiveHistogramBins();
    bool needsMaxHistogram = boostActive && (EnableColorPreservingBoostMode != 0);
    bool trackExactMax = aplActive && ShowOSD;


    if (localIndex == 0)
    {
        float4 previousAPL = aplActive
            ? tex2Dlod(SamplerAPL, float4(0.5, 0.5, 0.0, 0.0))
            : 0.0.xxxx;
        float storedPhase = aplActive
            ? tex2Dlod(SamplerAPLInstant, float4(0.5, 0.5, 0.0, 0.0)).b
            : 0.0;
        APL_SetupRollingPhase = APL_DecodeStoredRollingPhase(storedPhase);

        APL_UpdateSmoothClock(aplActive && (previousAPL.b > 0.0));

        // A negative phase tells subsequent passes to reuse the completed measurement.
        if (aplActive)
        {
            if (!APL_MeasurementDue(previousAPL.b > 0.0))
                APL_SetupRollingPhase = -1;
        }
        tex2Dstore(StorageAPLPrev, int2(0, 0),
            float4(previousAPL.r, float(APL_SetupRollingPhase), previousAPL.b, previousAPL.a));
    }
    barrier();
    if (APL_SetupRollingPhase < 0)
        return;

    if (localIndex < 3)
    {
        float4 candidateParams = float4(1.0, 0.0, 1.0, 0.0);
        if (boostActive)
        {
            float gMax = ComputeCandidateMaxLogGain();
            float candidateLogGain = gMax * (float(localIndex + 1) / 3.0);
            candidateParams = ComputeBoostRolloffParamsFromSceneLogGain(candidateLogGain);
        }
        tex2Dstore(StorageCandidateBoostParams, int2(localIndex, 0), candidateParams);
    }


    if (aplActive && (ResolveEffectiveAPLInputMode() == APL_MODE_PQ) && localIndex < 129)
    {
        float pqCode = float(localIndex) * (1.0 / 128.0);
        tex2Dstore(StorageAPLFastPQNits, int2(localIndex, 0), PQToLinearScalar(pqCode) * 10000.0);
    }

#if APL_FULLFRAME_ROLLING_PHASES > 0
    int rowSlots = APL_FFH_ROLLING_ROW_SLOTS;
    int totalEntries = rowSlots * activeBins;
    int signature = APL_GetRollingHistogramSignature(needsMaxHistogram);
#else
    int rowSlots = APL_FFH_TILE_COUNT_Y;
    int totalEntries = rowSlots * activeBins;
#endif


    if (aplActive && !trackExactMax)
    {
        [loop]
        for (int rowIndex = localIndex; rowIndex < APL_FFH_TILE_COUNT_Y; rowIndex += 256)
            tex2Dstore(StorageAPLRowHistCount, APL_RowExactMaxLumaCoord(rowIndex), 0);
    }

    if (aplActive)
    {
        [loop]
        for (int entry = localIndex; entry < totalEntries; entry += 256)
        {
            int rowSlot = int(uint(entry) / uint(activeBins));
            int binIndex = entry - rowSlot * activeBins;
            int rowIndex = APL_GetPhysicalRowFromDispatchSlot(rowSlot, APL_SetupRollingPhase);
            if (rowIndex < APL_FFH_TILE_COUNT_Y)
            {
                int2 coord = APL_RowHistogramCoord(rowIndex, binIndex);
                tex2Dstore(StorageAPLRowHistCount, coord, 0);
                tex2Dstore(StorageAPLRowHistOffset10, coord, 0);
                if (needsMaxHistogram)
                    tex2Dstore(StorageAPLRowHistMaxNits, coord, 0);
                if (binIndex == 0)
                {
                    if (trackExactMax)
                        tex2Dstore(StorageAPLRowHistCount, APL_RowExactMaxLumaCoord(rowIndex), 0);
#if APL_FULLFRAME_ROLLING_PHASES > 0
                    tex2Dstore(StorageAPLRowMeta, int2(0, rowIndex), signature << APL_FFH_ROW_META_COUNT_BITS);
#endif
                }
            }
        }
    }
}

[shader("compute")]
// Pass 2: decode source pixels and accumulate row histograms.
void CS_BuildAPLFullFrameRowHistogram(uint3 groupID : SV_GroupID, uint3 threadID : SV_GroupThreadID)
{

    bool aplActive = NeedsAPLProcessing();
    if (!aplActive)
        return;

    uint localIndex = threadID.y * APL_FFH_THREADS_X + threadID.x;
    int activeBins = APL_ActiveHistogramBins();
    bool needsMaxHistogram = IsEOTFBoostActive() && (EnableColorPreservingBoostMode != 0);
    bool trackExactMax = aplActive && ShowOSD;

    int rollingPhase = int(tex2Dfetch(SamplerAPLPrev, int2(0, 0)).g);
    if (rollingPhase < 0)
        return;

    if (localIndex < activeBins)
    {
        APL_TilePackedCountLuma[localIndex] = 0;
        APL_TileMaxNits[localIndex] = 0;
    }
    if (trackExactMax && localIndex == 0)
        APL_TileExactMaxLumaQ4 = 0;
    barrier();

    int physicalRow = APL_GetPhysicalRowFromDispatchSlot(int(groupID.y), rollingPhase);
    bool validPhysicalRow = physicalRow < APL_FFH_TILE_COUNT_Y;
    bool decodeThisGroup = aplActive && validPhysicalRow;

    if (decodeThisGroup)
    {
        int2 pixelBase = int2(int(groupID.x) * APL_FFH_TILE_SIZE, physicalRow * APL_FFH_TILE_SIZE) + int2(threadID.xy) * 2;

        int b0, p0, m0, l0, v0;
        int b1, p1, m1, l1, v1;
        int b2, p2, m2, l2, v2;
        int b3, p3, m3, l3, v3;
        APL_DecodePackedFullFrameSample(pixelBase + int2(0, 0), needsMaxHistogram, b0, p0, m0, l0, v0);
        APL_DecodePackedFullFrameSample(pixelBase + int2(1, 0), needsMaxHistogram, b1, p1, m1, l1, v1);
        APL_DecodePackedFullFrameSample(pixelBase + int2(0, 1), needsMaxHistogram, b2, p2, m2, l2, v2);
        APL_DecodePackedFullFrameSample(pixelBase + int2(1, 1), needsMaxHistogram, b3, p3, m3, l3, v3);

        if (trackExactMax)
            atomicMax(APL_TileExactMaxLumaQ4, max(max(l0, l1), max(l2, l3)));


        if (v1 != 0 && v0 != 0 && b1 == b0) { p0 += p1; m0 += m1; v1 = 0; }
        if (v2 != 0 && v0 != 0 && b2 == b0) { p0 += p2; m0 += m2; v2 = 0; }
        if (v2 != 0 && v1 != 0 && b2 == b1) { p1 += p2; m1 += m2; v2 = 0; }
        if (v3 != 0 && v0 != 0 && b3 == b0) { p0 += p3; m0 += m3; v3 = 0; }
        if (v3 != 0 && v1 != 0 && b3 == b1) { p1 += p3; m1 += m3; v3 = 0; }
        if (v3 != 0 && v2 != 0 && b3 == b2) { p2 += p3; m2 += m3; v3 = 0; }

        APL_AtomicAddMergedTileSample(b0, p0, m0, v0, needsMaxHistogram);
        APL_AtomicAddMergedTileSample(b1, p1, m1, v1, needsMaxHistogram);
        APL_AtomicAddMergedTileSample(b2, p2, m2, v2, needsMaxHistogram);
        APL_AtomicAddMergedTileSample(b3, p3, m3, v3, needsMaxHistogram);
    }
    barrier();

    if (trackExactMax && decodeThisGroup && localIndex == 0)
        atomicMax(StorageAPLRowHistCount, APL_RowExactMaxLumaCoord(physicalRow), APL_TileExactMaxLumaQ4);

    if (decodeThisGroup && localIndex < activeBins)
    {
        int packedValue = APL_TilePackedCountLuma[localIndex];
        int count = packedValue >> APL_FFH_PACK_COUNT_SHIFT;
        if (count > 0)
        {
            int offsetSum10 = packedValue & APL_FFH_PACK_OFFSET_MASK;
            int2 rowCoord = APL_RowHistogramCoord(physicalRow, int(localIndex));
            atomicAdd(StorageAPLRowHistCount, rowCoord, count);
            atomicAdd(StorageAPLRowHistOffset10, rowCoord, offsetSum10);
            if (needsMaxHistogram)
                atomicAdd(StorageAPLRowHistMaxNits, rowCoord, APL_TileMaxNits[localIndex]);
        }
    }

#if APL_FULLFRAME_ROLLING_PHASES > 0


    if (decodeThisGroup && localIndex == 0)
    {
        int tilePixelCount = APL_GetExpectedTilePixelCount(int(groupID.x), physicalRow);
        if (tilePixelCount > 0)
            atomicAdd(StorageAPLRowMeta, int2(0, physicalRow), tilePixelCount);
    }
#endif
}

groupshared uint APL_RowInclude[APL_FFH_TILE_COUNT_Y];
groupshared int APL_StripeCount[APL_FFH_MAX_BINS];
groupshared float APL_StripeOffset10[APL_FFH_MAX_BINS];
groupshared float4 APL_EvalWeightedMetrics[APL_FFH_MAX_BINS];
groupshared float APL_EvalPixelCount[APL_FFH_MAX_BINS];
groupshared float APL_FrameLutGain;

#define APL_REDUCE_EVAL_STAGE(S) \
    if (localIndex < S) { \
        APL_EvalWeightedMetrics[localIndex] += APL_EvalWeightedMetrics[localIndex + S]; \
        APL_EvalPixelCount[localIndex] += APL_EvalPixelCount[localIndex + S]; \
    } \
    barrier();

float UpdateSmoothedLogGain(float targetAPL, float previousLogGain, bool hasHistory)
{
    float targetLogGain = ComputeSceneLogGainFromAPL(targetAPL);
    float smoothedLogGain = targetLogGain;
    if (hasHistory && TransitionSpeed > 0.0)
    {
        // Smooth directly in perceptual log-gain (stops) space using wall-clock
        // timer deltas so brightness transitions stay uniform across the APL
        // curve and unaffected by Frame Gen frametime reporting.
        float tau = (targetLogGain < previousLogGain)
            ? TransitionSpeed * max(TransitionFallScale, 0.0)
            : TransitionSpeed;
        float dtMs = min(max(float(tex2Dfetch(SamplerAPLMeasurementClock, int2(4, 0))), 0.0), 100.0);
        float alpha = ComputeTemporalBlendFactor(tau, dtMs);
        smoothedLogGain = lerp(previousLogGain, targetLogGain, alpha);

        // Snap within 1e-5 stops (~0.0007% luminance) so dark scenes cleanly
        // reach exact 0.0 and take the main-pass fast bypass.
        if (abs(targetLogGain - smoothedLogGain) < 1e-5)
            smoothedLogGain = targetLogGain;
    }

    float4 finalParams = ComputeBoostRolloffParamsFromSceneLogGain(smoothedLogGain);
    tex2Dstore(StorageAPL, int2(0, 0), float4(targetAPL, targetAPL, 1.0, smoothedLogGain));
    tex2Dstore(StorageBoostParams, int2(0, 0), finalParams);
    return finalParams.r;
}

#if HDR_PIPELINE_COMPILED
// 0-pow ST.2084 Linear [0, 1] -> PQ [0, 1] rational fit on u = L^0.25 (used only in scRGB mode).
float NeuralFastLinearToPQ(float linearVal)
{
    float u = sqrt(sqrt(saturate(linearVal)));
    float num = u * (-0.937040 + u * (60.908867 + u * 3.589653));
    float den = 1.0 + u * (20.243761 + u * 42.309906);
    return saturate(num / den);
}

groupshared int   gs_NSMotionAction;
groupshared int   gs_NSMotionMode;
groupshared float gs_NSMotionDtMs;
groupshared float gs_NSMotionStepMs;
groupshared float gs_NSMotionPrevMean;
groupshared float gs_NSMotionCurrMean;
groupshared float gs_NSMotionCurr[256];
groupshared float gs_NSMotionDiff[256];
groupshared float gs_NSMotionMove[256];
groupshared float gs_NSMotionColSum[16];
groupshared float gs_NSMotionColDiff[16];
groupshared float gs_NSMotionColMove[16];

// Single 256-thread group measuring camera-pan motion for HDR Neural Sharpening,
// executed in parallel on groupID.x == 1 alongside the APL solver group.
void RunNeuralSharpenMotionGroup(uint lane)
{
    uint2 gtid = uint2(lane & 15u, lane >> 4u);

    if (lane == 0u)
    {
        int action = 0;
        float dtMs = 16.666667;
        float stepMs = 8.333333;
        float prevMean = 0.0;
        int inputMode = ResolveEffectiveAPLInputMode();
        bool active = EnableNeuralSharpen && (NeuralSharpenMotionBoost > 0.0001) && (inputMode < APL_MODE_SDR);
        gs_NSMotionMode = inputMode;

        if (!active)
        {
            if (tex2Dfetch(StorageNeuralMotionClock, int2(0, 0)) != 0)
            {
                tex2Dstore(StorageNeuralMotionClock, int2(0, 0), 0);
                tex2Dstore(StorageNeuralMotionClock, int2(2, 0), 0);
                tex2Dstore(StorageNeuralMotionState, int2(0, 0), 0.0);
                tex2Dstore(StorageNeuralMotionState, int2(2, 0), 0.0);
            }
        }
        else
        {
            int initialized = tex2Dfetch(StorageNeuralMotionClock, int2(0, 0));
            uint nowMs = MeasurementClockMs;
            if (initialized == 0)
            {
                tex2Dstore(StorageNeuralMotionClock, int2(0, 0), 1);
                tex2Dstore(StorageNeuralMotionClock, int2(1, 0), int(nowMs));
                tex2Dstore(StorageNeuralMotionClock, int2(2, 0), 0);
                tex2Dstore(StorageNeuralMotionState, int2(0, 0), 0.0);
                tex2Dstore(StorageNeuralMotionState, int2(2, 0), 0.0);
                tex2Dstore(StorageNeuralMotionState, int2(3, 0), 8.333333);
                action = 2;
            }
            else
            {
                uint lastMs = uint(tex2Dfetch(StorageNeuralMotionClock, int2(1, 0)));
                int execs = tex2Dfetch(StorageNeuralMotionClock, int2(2, 0)) + 1;
                uint deltaMs = nowMs - lastMs;

                if (deltaMs >= 12u)
                {
                    tex2Dstore(StorageNeuralMotionClock, int2(1, 0), int(nowMs));
                    tex2Dstore(StorageNeuralMotionClock, int2(2, 0), 0);
                    dtMs = float(min(deltaMs, 250u));

                    float measuredStep = clamp(dtMs / float(max(execs, 1)), 1.0, 50.0);
                    float prevEst = tex2Dfetch(StorageNeuralMotionState, int2(3, 0));
                    stepMs = (prevEst > 0.5) ? lerp(prevEst, measuredStep, 0.25) : measuredStep;
                    tex2Dstore(StorageNeuralMotionState, int2(3, 0), stepMs);

                    prevMean = tex2Dfetch(StorageNeuralMotionState, int2(1, 0));
                    action = 3;
                }
                else
                {
                    tex2Dstore(StorageNeuralMotionClock, int2(2, 0), min(execs, 64));
                    float prevSmooth = tex2Dfetch(StorageNeuralMotionState, int2(0, 0));
                    float target     = tex2Dfetch(StorageNeuralMotionState, int2(2, 0));
                    float estStep    = clamp(tex2Dfetch(StorageNeuralMotionState, int2(3, 0)), 1.0, 50.0);
                    float tauMs      = (target > prevSmooth) ? 30.0 : NEURAL_SHARPEN_MOTION_DECAY_MS;
                    float alpha      = 1.0 - exp(-estStep / tauMs);
                    tex2Dstore(StorageNeuralMotionState, int2(0, 0), lerp(prevSmooth, target, alpha));
                }
            }
        }

        gs_NSMotionAction = action;
        gs_NSMotionDtMs = dtMs;
        gs_NSMotionStepMs = stepMs;
        gs_NSMotionPrevMean = prevMean;
    }
    barrier();

    float curr = 0.0;
    float prev = 0.0;
    if (gs_NSMotionAction != 0)
    {
        float2 gridUV = float2(0.10, 0.10) + (float2(gtid) + 0.5) * (0.80 / 16.0);
        float3 sampleRGB = tex2Dlod(ReShade::BackBuffer, float4(gridUV, 0.0, 0.0)).rgb;
        if (gs_NSMotionMode == APL_MODE_PQ)
            curr = GetLuma2020(saturate(sampleRGB));
        else
            curr = NeuralFastLinearToPQ(max(GetLuma709(sampleRGB), 0.0) * (max(SIGNAL_REFERENCE_NITS, 1.0) * 0.0001));
        prev = tex2Dfetch(StorageNeuralMotionPrev, int2(gtid));
        tex2Dstore(StorageNeuralMotionPrev, int2(gtid), curr);
    }
    gs_NSMotionCurr[lane] = curr;
    barrier();

    if (lane < 16u)
    {
        float s = 0.0;
        if (gs_NSMotionAction != 0)
        {
            uint baseIdx = lane * 16u;
            [unroll]
            for (uint k = 0u; k < 16u; ++k)
                s += gs_NSMotionCurr[baseIdx + k];
        }
        gs_NSMotionColSum[lane] = s;
    }
    barrier();

    if (lane == 0u)
    {
        float meanCurr = 0.0;
        if (gs_NSMotionAction != 0)
        {
            float total = 0.0;
            [unroll]
            for (uint k = 0u; k < 16u; ++k)
                total += gs_NSMotionColSum[k];
            meanCurr = total * (1.0 / 256.0);
            if (gs_NSMotionAction == 2)
                tex2Dstore(StorageNeuralMotionState, int2(1, 0), meanCurr);
        }
        gs_NSMotionCurrMean = meanCurr;
    }
    barrier();

    float diffVal = 0.0;
    float moveVal = 0.0;
    if (gs_NSMotionAction == 3)
    {
        float rateScale = 16.666667 / clamp(gs_NSMotionDtMs, 12.0, 100.0);
        float rawDiff = abs(curr - prev);
        float zmDiff  = abs((curr - gs_NSMotionCurrMean) - (prev - gs_NSMotionPrevMean));
        float d = min(rawDiff, zmDiff) * rateScale;
        diffVal = min(d, 0.25);
        moveVal = (d > 0.008) ? 1.0 : 0.0;
    }
    gs_NSMotionDiff[lane] = diffVal;
    gs_NSMotionMove[lane] = moveVal;
    barrier();

    if (lane < 16u)
    {
        float sd = 0.0;
        float sm = 0.0;
        if (gs_NSMotionAction == 3)
        {
            uint baseIdx = lane * 16u;
            [unroll]
            for (uint k = 0u; k < 16u; ++k)
            {
                sd += gs_NSMotionDiff[baseIdx + k];
                sm += gs_NSMotionMove[baseIdx + k];
            }
        }
        gs_NSMotionColDiff[lane] = sd;
        gs_NSMotionColMove[lane] = sm;
    }
    barrier();

    if ((lane == 0u) && (gs_NSMotionAction == 3))
    {
        float sumDiff = 0.0;
        float sumMove = 0.0;
        [unroll]
        for (uint k = 0u; k < 16u; ++k)
        {
            sumDiff += gs_NSMotionColDiff[k];
            sumMove += gs_NSMotionColMove[k];
        }

        float meanDiff = sumDiff * (1.0 / 256.0);
        float coverage = sumMove * (1.0 / 256.0);

        float coverageGate = saturate((coverage - 0.25) * (1.0 / 0.35));
        float magSignal    = saturate((meanDiff * NEURAL_SHARPEN_MOTION_SENSITIVITY - 0.006) * (1.0 / 0.030));
        float panTarget    = (gs_NSMotionDtMs > 200.0) ? 0.0 : (coverageGate * magSignal);

        float prevSmooth = tex2Dfetch(StorageNeuralMotionState, int2(0, 0));
        float tauMs      = (panTarget > prevSmooth) ? 30.0 : NEURAL_SHARPEN_MOTION_DECAY_MS;
        float alpha      = 1.0 - exp(-gs_NSMotionStepMs / tauMs);
        float newSmooth  = lerp(prevSmooth, panTarget, alpha);

        tex2Dstore(StorageNeuralMotionState, int2(0, 0), newSmooth);
        tex2Dstore(StorageNeuralMotionState, int2(1, 0), gs_NSMotionCurrMean);
        tex2Dstore(StorageNeuralMotionState, int2(2, 0), panTarget);
    }
}
#endif

[shader("compute")]
// Pass 3: group 0 reduces persistent row histograms, solves APL, and builds the PQ frame LUT;
// group 1 runs neural sharpen camera-pan motion estimation in parallel on a second SM.
void CS_EvaluateSolveAndSmoothAPLFullFrameHistogram(uint3 groupID : SV_GroupID, uint3 threadID : SV_GroupThreadID)
{
#if HDR_PIPELINE_COMPILED
    if (groupID.x != 0u)
    {
        RunNeuralSharpenMotionGroup(threadID.x);
        return;
    }
#endif
    bool aplActive = NeedsAPLProcessing();
    int localIndex = int(threadID.x);
    if (!aplActive)
    {
        if (localIndex == 0)
        {
            tex2Dstore(StorageAPLInstant, int2(0, 0), 0.0.xxxx);
            tex2Dstore(StorageAPL, int2(0, 0), 0.0.xxxx);
            tex2Dstore(StorageBoostParams, int2(0, 0), float4(1.0, 0.0, 1.0, 0.0));
        }
        if (IsShaderActiveForInputMode() && (ResolveEffectiveAPLInputMode() == APL_MODE_PQ) && (HDRSaturationPercent != 100))
        {
            [unroll]
            for (int k = 0; k < 4; ++k)
            {
                int idx = localIndex + k * 256;
                float pqCode = float(idx) * (1.0 / 1023.0);
                float nits = PQToLinearScalar(pqCode) * 10000.0;
                tex2Dstore(StoragePQFrameNits, int2(idx, 0), nits);
            }
        }
        return;
    }

    bool boostActive = IsEOTFBoostActive();
    bool colorHistogram = boostActive && (EnableColorPreservingBoostMode != 0);
    int activeBins = colorHistogram ? APL_FFH_MAX_BINS : APL_FFH_LUMA_BINS;

    float4 prevData = tex2Dfetch(SamplerAPLPrev, int2(0, 0));
    bool runHistogram = (prevData.g >= 0.0);

    if (runHistogram)
    {
#if APL_FULLFRAME_ROLLING_PHASES > 0
        int expectedSignature = APL_GetRollingHistogramSignature(colorHistogram);
        [loop]
        for (int rowIndex = localIndex; rowIndex < APL_FFH_TILE_COUNT_Y; rowIndex += 256)
        {
            int rowMeta = tex2Dfetch(SamplerAPLRowMeta, int2(0, rowIndex));
            int rowCount = rowMeta & APL_FFH_ROW_META_COUNT_MASK;
            int rowSignature = rowMeta >> APL_FFH_ROW_META_COUNT_BITS;
            APL_RowInclude[rowIndex] = ((rowCount == APL_GetExpectedRowPixelCount(rowIndex)) && (rowSignature == expectedSignature)) ? 1u : 0u;
        }
#else
        [loop]
        for (int rowIndex = localIndex; rowIndex < APL_FFH_TILE_COUNT_Y; rowIndex += 256)
            APL_RowInclude[rowIndex] = 1u;
#endif
    }
    barrier();

    int pixelCountI = 0;
    float offsetSum10 = 0.0;
    float maxSumNits = 0.0;

    if (runHistogram)
    {
        if (!colorHistogram)
        {
            // 64 active bins: stripe rows across 4 threads per bin and batch 4 rows per iteration
            // with unconditional paired Count+Offset10 loads to overlap L2 latency without c > 0 stalls.
            int bin = localIndex & (APL_FFH_LUMA_BINS - 1);
            int stripe = localIndex >> 6;
            int binX = bin & 15;
            int binY = bin >> 4;
            [loop]
            for (int rowBase = stripe; rowBase < APL_FFH_TILE_COUNT_Y; rowBase += 16)
            {
                int r0 = rowBase;
                int r1 = rowBase + 4;
                int r2 = rowBase + 8;
                int r3 = rowBase + 12;
                // ReShade FX logical AND does not short-circuit. Clamp every
                // shared-memory index, while rejecting out-of-range rows as before.
                bool v0 = (r0 < APL_FFH_TILE_COUNT_Y) && (APL_RowInclude[min(r0, APL_FFH_TILE_COUNT_Y - 1)] != 0u);
                bool v1 = (r1 < APL_FFH_TILE_COUNT_Y) && (APL_RowInclude[min(r1, APL_FFH_TILE_COUNT_Y - 1)] != 0u);
                bool v2 = (r2 < APL_FFH_TILE_COUNT_Y) && (APL_RowInclude[min(r2, APL_FFH_TILE_COUNT_Y - 1)] != 0u);
                bool v3 = (r3 < APL_FFH_TILE_COUNT_Y) && (APL_RowInclude[min(r3, APL_FFH_TILE_COUNT_Y - 1)] != 0u);

                if (v0 && v1 && v2 && v3)
                {
                    int2 c0 = int2(binX, r0 * APL_FFH_BLOCK_H + binY);
                    int2 c1 = int2(binX, r1 * APL_FFH_BLOCK_H + binY);
                    int2 c2 = int2(binX, r2 * APL_FFH_BLOCK_H + binY);
                    int2 c3 = int2(binX, r3 * APL_FFH_BLOCK_H + binY);
                    int n0 = tex2Dfetch(SamplerAPLRowHistCount, c0);
                    int o0 = tex2Dfetch(SamplerAPLRowHistOffset10, c0);
                    int n1 = tex2Dfetch(SamplerAPLRowHistCount, c1);
                    int o1 = tex2Dfetch(SamplerAPLRowHistOffset10, c1);
                    int n2 = tex2Dfetch(SamplerAPLRowHistCount, c2);
                    int o2 = tex2Dfetch(SamplerAPLRowHistOffset10, c2);
                    int n3 = tex2Dfetch(SamplerAPLRowHistCount, c3);
                    int o3 = tex2Dfetch(SamplerAPLRowHistOffset10, c3);
                    pixelCountI += (n0 + n1) + (n2 + n3);
                    offsetSum10 += (float(o0) + float(o1)) + (float(o2) + float(o3));
                }
                else
                {
                    if (v0)
                    {
                        int2 c0 = int2(binX, r0 * APL_FFH_BLOCK_H + binY);
                        pixelCountI += tex2Dfetch(SamplerAPLRowHistCount, c0);
                        offsetSum10 += float(tex2Dfetch(SamplerAPLRowHistOffset10, c0));
                    }
                    if (v1)
                    {
                        int2 c1 = int2(binX, r1 * APL_FFH_BLOCK_H + binY);
                        pixelCountI += tex2Dfetch(SamplerAPLRowHistCount, c1);
                        offsetSum10 += float(tex2Dfetch(SamplerAPLRowHistOffset10, c1));
                    }
                    if (v2)
                    {
                        int2 c2 = int2(binX, r2 * APL_FFH_BLOCK_H + binY);
                        pixelCountI += tex2Dfetch(SamplerAPLRowHistCount, c2);
                        offsetSum10 += float(tex2Dfetch(SamplerAPLRowHistOffset10, c2));
                    }
                    if (v3)
                    {
                        int2 c3 = int2(binX, r3 * APL_FFH_BLOCK_H + binY);
                        pixelCountI += tex2Dfetch(SamplerAPLRowHistCount, c3);
                        offsetSum10 += float(tex2Dfetch(SamplerAPLRowHistOffset10, c3));
                    }
                }
            }
            APL_StripeCount[localIndex] = pixelCountI;
            APL_StripeOffset10[localIndex] = offsetSum10;
        }
        else
        {
            // 256 active bins: each thread reduces one bin across all valid rows.
            int binX = localIndex & 15;
            int binY = localIndex >> 4;
            [loop]
            for (int rowIndex = 0; rowIndex < APL_FFH_TILE_COUNT_Y; ++rowIndex)
            {
                if (APL_RowInclude[rowIndex] != 0u)
                {
                    int2 sourceCoord = int2(binX, rowIndex * APL_FFH_BLOCK_H + binY);
                    pixelCountI += tex2Dfetch(SamplerAPLRowHistCount, sourceCoord);
                    offsetSum10 += float(tex2Dfetch(SamplerAPLRowHistOffset10, sourceCoord));
                    maxSumNits += float(tex2Dfetch(SamplerAPLRowHistMaxNits, sourceCoord));
                }
            }
        }
    }
    barrier();

    float4 weighted = 0.0.xxxx;
    float pixelCount = 0.0;

    if (runHistogram && localIndex < activeBins)
    {
        if (!colorHistogram)
        {
            pixelCountI = APL_StripeCount[localIndex]
                        + APL_StripeCount[localIndex + 64]
                        + APL_StripeCount[localIndex + 128]
                        + APL_StripeCount[localIndex + 192];
            offsetSum10 = APL_StripeOffset10[localIndex]
                        + APL_StripeOffset10[localIndex + 64]
                        + APL_StripeOffset10[localIndex + 128]
                        + APL_StripeOffset10[localIndex + 192];
        }
        if (pixelCountI > 0)
        {
            pixelCount = float(pixelCountI);
            float meanLumaQ4 = APL_ReconstructMeanLumaQ4(localIndex, colorHistogram, pixelCount, offsetSum10);
            float sceneNits = max(meanLumaQ4 * 0.25, 0.0);
            float rawMetric = saturate(sceneNits / max(APLReferenceWhiteNits, 1.0));
            float3 candidateMetrics = rawMetric.xxx;

            if (boostActive)
            {
                float maxChannelNits = 0.0;
                if (colorHistogram)
                    maxChannelNits = max((maxSumNits / pixelCount) * 2.0, sceneNits);
                candidateMetrics.x = ComputePostBoostMetricForSample(sceneNits, maxChannelNits, LoadCandidateBoostParams(1));
                candidateMetrics.y = ComputePostBoostMetricForSample(sceneNits, maxChannelNits, LoadCandidateBoostParams(2));
                candidateMetrics.z = ComputePostBoostMetricForSample(sceneNits, maxChannelNits, LoadCandidateBoostParams(3));
            }

            weighted = float4(rawMetric, candidateMetrics) * pixelCount;
        }
    }

    APL_EvalWeightedMetrics[localIndex] = weighted;
    APL_EvalPixelCount[localIndex] = pixelCount;
    barrier();

    APL_REDUCE_EVAL_STAGE(128)
    APL_REDUCE_EVAL_STAGE(64)
    APL_REDUCE_EVAL_STAGE(32)
    APL_REDUCE_EVAL_STAGE(16)
    APL_REDUCE_EVAL_STAGE(8)
    APL_REDUCE_EVAL_STAGE(4)
    APL_REDUCE_EVAL_STAGE(2)
    APL_REDUCE_EVAL_STAGE(1)

    if (localIndex == 0)
    {
        float frameGain = 1.0;

        if (!runHistogram)
        {
            if (boostActive)
            {
                frameGain = UpdateSmoothedLogGain(prevData.r, prevData.a, prevData.b > 0.0);
            }
            else
            {
                tex2Dstore(StorageAPL, int2(0, 0), float4(prevData.r, prevData.r, 1.0, 0.0));
                tex2Dstore(StorageBoostParams, int2(0, 0), float4(1.0, 0.0, 1.0, 0.0));
            }
        }
        else
        {
            float rawAPL = 0.0;
            float3 responseNodes = 0.0.xxx;
            float exactRollingMaxNits = 0.0;
            float totalPixelCount = APL_EvalPixelCount[0];

            if (totalPixelCount > 0.0)
            {
                float4 averages = APL_EvalWeightedMetrics[0] / totalPixelCount;
                rawAPL = saturate(averages.r);
                responseNodes = saturate(averages.gba);
                if (ShowOSD)
                {
                    int exactMaxLumaQ4 = 0;
                    [loop]
                    for (int rowIndex = 0; rowIndex < APL_FFH_TILE_COUNT_Y; ++rowIndex)
                    {
                        if (APL_RowInclude[rowIndex] != 0u)
                            exactMaxLumaQ4 = max(exactMaxLumaQ4, tex2Dfetch(SamplerAPLRowHistCount, APL_RowExactMaxLumaCoord(rowIndex)));
                    }
                    exactRollingMaxNits = float(exactMaxLumaQ4) * 0.25;
                }
            }

            int currentRollingPhase = APL_DecodeStoredRollingPhase(prevData.g);
            int nextRollingPhase = APL_GetNextRollingPhase(currentRollingPhase);

            tex2Dstore(
                StorageAPLInstant,
                int2(0, 0),
                float4(rawAPL, exactRollingMaxNits, float(nextRollingPhase), (totalPixelCount > 0.0) ? 1.0 : 0.0)
            );

            if (boostActive)
            {
                float gMax = ComputeCandidateMaxLogGain();
                float currentDisplayAPL = SolveClosedLoopDisplayAPLFromResponseNodes(rawAPL, responseNodes, gMax);
                frameGain = UpdateSmoothedLogGain(currentDisplayAPL, prevData.a, prevData.b > 0.0);
            }
            else
            {
                tex2Dstore(StorageAPL, int2(0, 0), float4(rawAPL, rawAPL, 1.0, 0.0));
                tex2Dstore(StorageBoostParams, int2(0, 0), float4(1.0, 0.0, 1.0, 0.0));
            }
        }

        APL_FrameLutGain = frameGain;
    }
    barrier();

    if (ResolveEffectiveAPLInputMode() == APL_MODE_PQ)
    {
        float frameGain = max(APL_FrameLutGain, 0.0);
        bool buildFusedBoost = (frameGain > 1.000001) && (HDRSaturationPercent == 100) && (EnableColorPreservingBoostMode == 0);
        [unroll]
        for (int k = 0; k < 4; ++k)
        {
            int idx = localIndex + k * 256;
            float pqCode = float(idx) * (1.0 / 1023.0);
            float nits = PQToLinearScalar(pqCode) * 10000.0;
            float boostedPQ = buildFusedBoost
                ? LinearToPQBT2100(saturate((nits * frameGain) / 10000.0))
                : pqCode;
            tex2Dstore(StoragePQFrameNits, int2(idx, 0), nits);
            tex2Dstore(StoragePQFrameBoost, int2(idx, 0), boostedPQ);
        }
    }
}

#undef APL_REDUCE_EVAL_STAGE


// ============================================================================
// 8. OSD RENDERING (4x16 MONOSPACE GRID)
// ============================================================================

#define OSD_G_DOT 10
#define OSD_G_PCT 11
#define OSD_G_SP  12
#define OSD_G_A   13
#define OSD_G_B   14
#define OSD_G_C   15
#define OSD_G_D   16
#define OSD_G_E   17
#define OSD_G_G   18
#define OSD_G_I   19
#define OSD_G_K   20
#define OSD_G_L   21
#define OSD_G_M   22
#define OSD_G_N   23
#define OSD_G_O   24
#define OSD_G_P   25
#define OSD_G_Q   26
#define OSD_G_R   27
#define OSD_G_S   28
#define OSD_G_T   29
#define OSD_G_U   30
#define OSD_G_W   31

// 3x5 bitpacked glyphs (bit = x + y * 3, x=0..2 left-to-right, y=0..4 bottom-to-top).
// Indices 0..9 match digits '0'..'9'; 10..31 match symbols and letters above.
static const uint OSD_GLYPHS[32] =
{
    31599u,  9362u, 31183u, 31143u, 23524u, 29671u, 29679u, 31012u, 31727u, 31719u,
        2u,  6284u,     0u,
    11245u, 15083u, 25166u, 15211u, 29391u, 25454u, 29847u, 23277u,  4687u, 24557u,
    24573u, 31599u, 15049u, 31612u, 15085u, 29671u, 29842u, 23407u, 23421u
};

// Fixed 8-column row labels (rows 0..3).
static const int OSD_LABELS[32] =
{
    OSD_G_R, OSD_G_A, OSD_G_W, OSD_G_SP, OSD_G_A, OSD_G_P, OSD_G_L, OSD_G_SP,
    OSD_G_O, OSD_G_U, OSD_G_T, OSD_G_SP, OSD_G_A, OSD_G_P, OSD_G_L, OSD_G_SP,
    OSD_G_R, OSD_G_A, OSD_G_W, OSD_G_SP, OSD_G_N, OSD_G_I, OSD_G_T, OSD_G_S,
    OSD_G_A, OSD_G_P, OSD_G_L, OSD_G_SP, OSD_G_M, OSD_G_O, OSD_G_D, OSD_G_E
};

// Right-aligned 5-column mode strings indexed by APL_MODE_* (0=SCRGB, 1=PQ, 2=SDR, 3=UNK).
static const int OSD_MODES[20] =
{
    OSD_G_S,  OSD_G_C,  OSD_G_R,  OSD_G_G, OSD_G_B,
    OSD_G_SP, OSD_G_SP, OSD_G_SP, OSD_G_P, OSD_G_Q,
    OSD_G_SP, OSD_G_SP, OSD_G_S,  OSD_G_D, OSD_G_R,
    OSD_G_SP, OSD_G_SP, OSD_G_U,  OSD_G_N, OSD_G_K
};

static const uint OSD_POW10[5] = { 10000u, 1000u, 100u, 10u, 1u };

int OSD_FormatPercentCell(uint pctX100, int col)
{
    int ch = OSD_G_SP;
    uint integerPart = pctX100 / 100u;
    uint fracPart = pctX100 % 100u;

    if (col == 9)       ch = (integerPart >= 100u) ? int((integerPart / 100u) % 10u) : OSD_G_SP;
    else if (col == 10) ch = (integerPart >= 10u)  ? int((integerPart / 10u) % 10u)  : OSD_G_SP;
    else if (col == 11) ch = int(integerPart % 10u);
    else if (col == 12) ch = OSD_G_DOT;
    else if (col == 13) ch = int((fracPart / 10u) % 10u);
    else if (col == 14) ch = int(fracPart % 10u);
    else if (col == 15) ch = OSD_G_PCT;

    return ch;
}

int OSD_FormatUint5Cell(uint value, int col)
{
    int ch = OSD_G_SP;
    if (col >= 11 && col <= 15)
    {
        int idx = col - 11;
        uint divisor = OSD_POW10[idx];
        if (idx == 4 || value >= divisor)
            ch = int((value / divisor) % 10u);
    }
    return ch;
}

int OSD_GetCellChar(int row, int col, float rawInputAPL, float outputAPL, float maxSceneNits, int inputMode)
{
    int ch = OSD_G_SP;

    if (col < 8)
    {
        ch = OSD_LABELS[row * 8 + col];
    }
    else if (row == 0 && col >= 9)
    {
        uint rawPctX100 = uint(clamp(int(floor(saturate(rawInputAPL) * 10000.0 + 0.5)), 0, 10000));
        ch = OSD_FormatPercentCell(rawPctX100, col);
    }
    else if (row == 1 && col >= 9)
    {
        uint outPctX100 = uint(clamp(int(floor(saturate(outputAPL) * 10000.0 + 0.5)), 0, 10000));
        ch = OSD_FormatPercentCell(outPctX100, col);
    }
    else if (row == 2 && col >= 11)
    {
        uint nitDisplay = uint(clamp(int(floor(max(maxSceneNits, 0.0) + 0.5)), 0, 99999));
        ch = OSD_FormatUint5Cell(nitDisplay, col);
    }
    else if (row == 3 && col >= 11)
    {
        int modeIdx = clamp(inputMode, 0, 3);
        ch = OSD_MODES[modeIdx * 5 + (col - 11)];
    }

    return ch;
}

// Returns premultiplied RGBA (rgb = premultiplied overlay color, a = coverage/darken alpha)
// so both HDR DrawStatsOverlay and SDR hardware-blended PS_SDR_OSD produce identical output.
float4 ComputeStatsOverlayBlend(float2 texcoord, float rawInputAPL, float outputAPL, float maxSceneNits, int inputMode)
{
    float4 result = 0.0.xxxx;

    float aspect = ReShade::ScreenSize.x / ReShade::ScreenSize.y;
    float invAspect = 1.0 / max(aspect, 1e-6);

    float glyphH = 0.022;
    float glyphW = glyphH * 0.72 * invAspect;
    float cellStepX = glyphW * 1.28;
    float cellStepY = glyphH * 1.32;

    float totalW = cellStepX * 15.0 + glyphW;
    float totalH = cellStepY * 3.0 + glyphH;

    float right = 1.0 - 0.016;
    float left = right - totalW;
    float top = 0.034;
    float bottom = top + totalH;

    float padX = glyphW * 0.65;
    float padY = glyphH * 0.28;

    if (texcoord.x >= left - padX && texcoord.x <= right + padX && texcoord.y >= top - padY && texcoord.y <= bottom + padY)
    {
        float bgAlpha = 0.18 * OSDBrightness;
        result = float4(0.0.xxx, bgAlpha);

        float2 local = texcoord - float2(left, top);
        int row = int(floor(local.y / cellStepY));
        int col = int(floor(local.x / cellStepX));
        float2 cellUV = float2(
            (local.x - float(col) * cellStepX) / glyphW,
            (local.y - float(row) * cellStepY) / glyphH
        );

        if (row >= 0 && row < 4 && col >= 0 && col < 16 &&
            cellUV.x >= 0.0 && cellUV.x < 1.0 && cellUV.y >= 0.0 && cellUV.y < 1.0)
        {
            int ch = OSD_GetCellChar(row, col, rawInputAPL, outputAPL, maxSceneNits, inputMode);
            int gx = clamp(int(cellUV.x * 3.0), 0, 2);
            int gy = clamp(int((1.0 - cellUV.y) * 5.0), 0, 4);
            float glyphMask = float((OSD_GLYPHS[ch] >> uint(gx + gy * 3)) & 1u);

            float3 rowColor = (row == 0) ? float3(0.30, 1.00, 0.30)
                            : ((row == 1) ? float3(1.00, 0.90, 0.18)
                            : ((row == 2) ? float3(0.60, 0.85, 1.00)
                            : ((inputMode >= APL_MODE_SDR) ? float3(1.00, 0.45, 0.35) : float3(0.85, 0.85, 0.85))));
            rowColor *= OSDBrightness;

            result = float4(rowColor * glyphMask, lerp(bgAlpha, 1.0, glyphMask));
        }
    }

    return result;
}

float3 DrawStatsOverlay(float2 texcoord, float3 sceneColor, float rawInputAPL, float outputAPL, float maxSceneNits, int inputMode)
{
    float4 overlay = ComputeStatsOverlayBlend(texcoord, rawInputAPL, outputAPL, maxSceneNits, inputMode);
    return sceneColor * (1.0 - overlay.a) + overlay.rgb;
}


// ============================================================================
// 9. HIGHLIGHT DETAIL RECOVERY PASSES (PASS 5)
// ============================================================================

// Pass 5: half-resolution fused PQ extract + separable groupshared bilateral filter for highlight detail recovery.
#define APL_HL_HALO 24

float ComputeHighlightDetailSourceKneePQ(float4 boostParams)
{
    float boostedKneePQ = saturate(boostParams.b) * boostParams.g + PQ_BLACK;
    float sourceKneeNits = (PQToLinearScalar(boostedKneePQ) * 10000.0) / max(boostParams.r, 1.0);
    return NitsToPQ(sourceKneeNits);
}

float HL_ExtractPQAt(int hx, int hy, bool isPQ)
{
    int2 pHalf = clamp(int2(hx, hy), int2(0, 0), int2(APL_HL_WIDTH - 1, APL_HL_HEIGHT - 1));
    int2 pFull = min(pHalf * 2, int2(BUFFER_WIDTH - 1, BUFFER_HEIGHT - 1));
    float3 color = tex2Dfetch(ReShade::BackBuffer, pFull).rgb;
    float sceneNits = isPQ
        ? max(GetLuma2020(PQFrameLUT_ToNits(color)), 0.0)
        : max(GetLuma709(color) * SIGNAL_REFERENCE_NITS, 0.0);
    return NitsToPQ(sceneNits);
}

groupshared float HL_TileRow[128 + APL_HL_HALO * 2];
groupshared float HL_SourceKneePQ_H;

[shader("compute")]
void CS_HL_ExtractAndBilateralH(uint3 groupID : SV_GroupID, uint3 threadID : SV_GroupThreadID)
{
    if (!IsEOTFBoostActive() || EnableHighlightDetailRecovery == HIGHLIGHT_MODE_NONE || BoostRollOff <= 0.0)
        return;

    float4 boostParams = tex2Dfetch(SamplerBoostParams, int2(0, 0));
    if (!IsHighlightDetailActive(boostParams))
        return;

    int lx = int(threadID.x);
    int groupBaseX = int(groupID.x) * 128;
    int groupBaseY = int(groupID.y) * 4;
    int hx = groupBaseX + lx;

    bool isPQ = (ResolveEffectiveAPLInputMode() == APL_MODE_PQ);
    float sigmaR = max(HIGHLIGHT_DETAIL_EDGE_SIGMA, 0.005);
    float stepHalf = max(HIGHLIGHT_DETAIL_RADIUS, 0.5) * 0.85;
    int maxOff = min(max(1, int(round(7.0 * stepHalf))), APL_HL_HALO);
    const float inv2S2Log2 = 0.05888551; // 0.5 * log2(e) / (3.5 * 3.5)
    float inv2R2Log2 = 0.72134752 / (sigmaR * sigmaR);
    int sIdx = APL_HL_HALO + lx;

    if (lx == 0)
        HL_SourceKneePQ_H = ComputeHighlightDetailSourceKneePQ(boostParams);
    barrier();

    float hThresh = HL_SourceKneePQ_H - 3.0 * sigmaR;

    [loop]
    for (int rowOffset = 0; rowOffset < 4; ++rowOffset)
    {
        int hy = groupBaseY + rowOffset;

        float centerPQ = 0.0;
        if (hy < APL_HL_HEIGHT)
        {
            centerPQ = HL_ExtractPQAt(hx, hy, isPQ);
            HL_TileRow[sIdx] = centerPQ;
        }
        // Load both halos alongside the center: no per-row atomic or intermediate barriers.
        if (hy < APL_HL_HEIGHT && lx < maxOff)
        {
            HL_TileRow[APL_HL_HALO - 1 - lx] = HL_ExtractPQAt(groupBaseX - 1 - lx, hy, isPQ);
            HL_TileRow[APL_HL_HALO + 128 + lx] = HL_ExtractPQAt(groupBaseX + 128 + lx, hy, isPQ);
        }
        barrier();

        if (hy < APL_HL_HEIGHT && hx < APL_HL_WIDTH)
        {
            float outPQ = centerPQ;
            if (centerPQ >= hThresh)
            {
                float sumVal = centerPQ;
                float sumW = 1.0;
                [unroll]
                for (int k = 1; k <= 7; ++k)
                {
                    int off = min(max(1, int(round(float(k) * stepHalf))), APL_HL_HALO);
                    float spatialTerm = float(k * k) * inv2S2Log2;

                    float sPos = HL_TileRow[sIdx + off];
                    float dPos = sPos - centerPQ;
                    float wPos = exp2(-spatialTerm - (dPos * dPos) * inv2R2Log2);
                    sumVal += sPos * wPos;
                    sumW += wPos;

                    float sNeg = HL_TileRow[sIdx - off];
                    float dNeg = sNeg - centerPQ;
                    float wNeg = exp2(-spatialTerm - (dNeg * dNeg) * inv2R2Log2);
                    sumVal += sNeg * wNeg;
                    sumW += wNeg;
                }
                outPQ = sumVal / sumW;
            }

            tex2Dstore(StorageHLPQ_B, int2(hx, hy), outPQ);
        }
        // Finish shared row reads before any lane overwrites the next row.
        barrier();
    }
}

groupshared uint HL_TileCol[3072];
groupshared uint HL_TileHasBright;
groupshared float HL_SourceKneePQ_V;

// Quality mode computes the same fine vertical filter over independent
// overlapping tiles. The original R16F horizontal samples are losslessly
// packed two per uint; the quantized fine lattice uses a second packed
// region. No additional pass; 32-wide Quality tiles reduce halo overlap.
#define HL_Q_TILE_X 32
#define HL_Q_TILE_Y (64 + 32 + 2 * APL_HL_HALO)
#define HL_Q_FINE_X 32
#define HL_Q_FINE_Y 48
#define HL_Q_FINE_BASE (HL_Q_TILE_X * HL_Q_TILE_Y / 2)

float HL_QualityH(int col, int row, bool usePacked)
{
    if (!usePacked)
        return asfloat(HL_TileCol[row * 16 + col]);
    uint word = HL_TileCol[(row >> 1) * HL_Q_TILE_X + col];
    return f16tof32((word >> ((row & 1) * 16)) & 0xFFFFu);
}

float HL_QualityFine(int col, int row, float vThresh, float stepHalf, float invRange, bool usePacked)
{
    float centerPQ = HL_QualityH(col, row, usePacked);
    if (centerPQ < vThresh)
        return centerPQ;
    float sumVal = centerPQ;
    float sumW = 1.0;
    [unroll]
    for (int k = 1; k <= 7; ++k)
    {
        int off = min(max(1, int(round(float(k) * stepHalf))), APL_HL_HALO);
        float spatialTerm = float(k * k) * 0.05888551;
        float sPos = HL_QualityH(col, row + off, usePacked);
        float dPos = sPos - centerPQ;
        float wPos = exp2(-spatialTerm - (dPos * dPos) * invRange);
        sumVal += sPos * wPos;
        sumW += wPos;
        float sNeg = HL_QualityH(col, row - off, usePacked);
        float dNeg = sNeg - centerPQ;
        float wNeg = exp2(-spatialTerm - (dNeg * dNeg) * invRange);
        sumVal += sNeg * wNeg;
        sumW += wNeg;
    }
    return sumVal / sumW;
}

uint HL_QualityLattice(int i, int2 origin, int qHalo, float vThresh, float stepHalf, float invRange)
{
    if (i >= HL_Q_FINE_X * HL_Q_FINE_Y)
        return 0u;
    int x = i % HL_Q_FINE_X;
    int y = i / HL_Q_FINE_X;
    int2 p = origin + int2(x * 2 - 16, y * 2 - 16);
    if (any(p < int2(0, 0)) || p.x >= APL_HL_WIDTH || p.y >= APL_HL_HEIGHT)
        return 0u;
    return f32tof16(HL_QualityFine(x, y * 2 + qHalo, vThresh, stepHalf, invRange, true));
}

void HL_QualityCoarsePair(int i, int2 p, int2 off, float centerPQ, float spatialWeight,
    float invRange, inout float sum, inout float sumW)
{
    int2 maxP = int2(APL_HL_WIDTH - 1, APL_HL_HEIGHT - 1);
    int2 a = p - off;
    int2 b = p + off;
    if (any(a < int2(0, 0)) || any(b > maxP) ||
        any(b < int2(0, 0)) || any(a > maxP))
        return;
    int delta = off.x / 2 + (off.y / 2) * HL_Q_FINE_X;
    int ix = i - delta;
    int iy = i + delta;
    float x = f16tof32((HL_TileCol[HL_Q_FINE_BASE + (ix >> 1)] >> ((ix & 1) * 16)) & 0xFFFFu);
    float y = f16tof32((HL_TileCol[HL_Q_FINE_BASE + (iy >> 1)] >> ((iy & 1) * 16)) & 0xFFFFu);
    float d = max(abs(x - centerPQ), abs(y - centerPQ));
    float w = spatialWeight * exp2(-d * d * invRange);
    sum += (x + y) * w;
    sumW += 2.0 * w;
}

void HL_FusedQualityV(uint3 groupID, uint3 threadID, float4 boostParams)
{
    int lane = int(threadID.y) * 16 + int(threadID.x);
    if (lane == 0)
        HL_SourceKneePQ_V = ComputeHighlightDetailSourceKneePQ(boostParams);
    barrier();
    float vThresh = HL_SourceKneePQ_V - 0.015;
    float sigmaR = max(HIGHLIGHT_DETAIL_EDGE_SIGMA, 0.005);
    float stepHalf = max(HIGHLIGHT_DETAIL_RADIUS, 0.5) * 0.85;
    float invRange = 0.72134752 / (sigmaR * sigmaR);
    float sigma = max(0.5 * HIGHLIGHT_DETAIL_EDGE_SIGMA, 0.005);
    float coarseInvRange = 0.72134752 / (sigma * sigma);
    // Round the actual vertical tap radius up to eight rows so each
    // cooperative load is full. Retain the maximum shared allocation and
    // fixed lattice offset, including for user-edited filter radii.
    int maxOff = min(max(1, int(round(7.0 * stepHalf))), APL_HL_HALO);
    int qHalo = (maxOff + 7) & ~7;
    int packedRows = (96 + 2 * qHalo) / 2;
    int2 maxP = int2(APL_HL_WIDTH - 1, APL_HL_HEIGHT - 1);
    // Pair adjacent original 16x128 groups into two 32x64 regions.
    // The odd final group, when present, owns the remaining narrow column.
    int gx = int(groupID.x);
    int groupCountX = (APL_HL_WIDTH + 15) / 16;
    bool tail = ((groupCountX & 1) != 0 && gx == groupCountX - 1);
    int baseX = (gx >> 1) * 32;
    int baseY = int(groupID.y) * 128 + (tail ? 0 : (gx & 1) * 64);
    [loop]
    for (int segment = 0; segment < (tail ? 2 : 1); ++segment)
    {
        int2 origin = int2(baseX, baseY + segment * 64);

        // Odd columns are not needed by any coarse pair. Filter them
        // independently in an unpacked shared tile, then recycle storage.
        [loop]
        for (int j = 0; j < (64 + 2 * qHalo) / 16; ++j)
        {
            int idx = lane + j * 256;
            int col = idx % 16;
            int row = idx / 16;
            int2 pos = origin + int2(col * 2 + 1, row - qHalo);
            HL_TileCol[idx] = asuint(tex2Dfetch(SamplerHLPQ_B, clamp(pos, int2(0, 0), maxP)).r);
        }
        barrier();
        int cx = lane % 16;
        int cy = lane / 16;
        [loop]
        for (int r = 0; r < 4; ++r)
        {
            int y = cy + r * 16;
            int2 pos = origin + int2(cx * 2 + 1, y);
            if (pos.x < APL_HL_WIDTH && pos.y < APL_HL_HEIGHT)
                tex2Dstore(StorageHLPQ_A, pos, HL_QualityFine(cx, y + qHalo, vThresh, stepHalf, invRange, false));
        }
        barrier();

        // All remaining fine/coarse work uses only even columns.
        [loop]
        for (int j = 0; j < (HL_Q_TILE_X * packedRows) / 256; ++j)
        {
            int idx = lane + j * 256;
            int col = idx % HL_Q_TILE_X;
            int row = (idx / HL_Q_TILE_X) * 2;
            int2 pos = origin + int2(col * 2 - 16, row - 16 - qHalo);
            float a = tex2Dfetch(SamplerHLPQ_B, clamp(pos, int2(0, 0), maxP)).r;
            float b = tex2Dfetch(SamplerHLPQ_B, clamp(pos + int2(0, 1), int2(0, 0), maxP)).r;
            HL_TileCol[idx] = f32tof16(a) | (f32tof16(b) << 16);
        }
        barrier();
        // Even columns on odd rows are the remaining independent fine outputs.
        [loop]
        for (int r = 0; r < 2; ++r)
        {
            int y = (cy + r * 16) * 2 + 1;
            int2 pos = origin + int2(cx * 2, y);
            if (pos.x < APL_HL_WIDTH && pos.y < APL_HL_HEIGHT)
                tex2Dstore(StorageHLPQ_A, pos, HL_QualityFine(cx + 8, y + 16 + qHalo, vThresh, stepHalf, invRange, true));
        }

        // Every even/even sample is evaluated once, including coarse halos.
        [loop]
        for (int word = lane; word < HL_Q_FINE_X * HL_Q_FINE_Y / 2; word += 256)
        {
            uint a = HL_QualityLattice(word * 2, origin, qHalo, vThresh, stepHalf, invRange);
            uint b = HL_QualityLattice(word * 2 + 1, origin, qHalo, vThresh, stepHalf, invRange);
            HL_TileCol[HL_Q_FINE_BASE + word] = a | (b << 16);
        }
        barrier();
        [loop]
        for (int r = 0; r < 2; ++r)
        {
            int y = cy + r * 16;
            int2 p = origin + int2(cx * 2, y * 2);
            if (p.x < APL_HL_WIDTH && p.y < APL_HL_HEIGHT)
            {
                int i = (y + 8) * HL_Q_FINE_X + cx + 8;
                float centerPQ = f16tof32((HL_TileCol[HL_Q_FINE_BASE + (i >> 1)] >> ((i & 1) * 16)) & 0xFFFFu);
                tex2Dstore(StorageHLPQ_A, p, centerPQ);
                float sum = centerPQ;
                float sumW = 1.0;
                HL_QualityCoarsePair(i, p, int2(8, 0), centerPQ, 0.7, coarseInvRange, sum, sumW);
                HL_QualityCoarsePair(i, p, int2(0, 8), centerPQ, 0.7, coarseInvRange, sum, sumW);
                HL_QualityCoarsePair(i, p, int2(6, 6), centerPQ, 0.7, coarseInvRange, sum, sumW);
                HL_QualityCoarsePair(i, p, int2(6, -6), centerPQ, 0.7, coarseInvRange, sum, sumW);
                HL_QualityCoarsePair(i, p, int2(16, 0), centerPQ, 0.3, coarseInvRange, sum, sumW);
                HL_QualityCoarsePair(i, p, int2(0, 16), centerPQ, 0.3, coarseInvRange, sum, sumW);
                HL_QualityCoarsePair(i, p, int2(12, 12), centerPQ, 0.3, coarseInvRange, sum, sumW);
                HL_QualityCoarsePair(i, p, int2(12, -12), centerPQ, 0.3, coarseInvRange, sum, sumW);
                tex2Dstore(StorageHLPQ_Coarse, p / 2, sum / sumW);
            }
        }
        barrier();
    }
}

[shader("compute")]
void CS_HL_BilateralV(uint3 groupID : SV_GroupID, uint3 threadID : SV_GroupThreadID)
{
    if (!IsEOTFBoostActive() || EnableHighlightDetailRecovery == HIGHLIGHT_MODE_NONE || BoostRollOff <= 0.0)
        return;

    float4 boostParams = tex2Dfetch(SamplerBoostParams, int2(0, 0));
    if (!IsHighlightDetailActive(boostParams))
        return;

    [branch]
    if (EnableHighlightDetailRecovery == HIGHLIGHT_MODE_QUALITY &&
        max(HighlightCoarsePositive, HighlightCoarseNegative) > 1e-4)
    {
        HL_FusedQualityV(groupID, threadID, boostParams);
        return;
    }

    int tx = int(threadID.x);
    int ty = int(threadID.y);
    int groupBaseX = int(groupID.x) * 16;
    int groupBaseY = int(groupID.y) * 128;
    int hx = groupBaseX + tx;
    int clampedX = min(hx, APL_HL_WIDTH - 1);

    float sigmaR = max(HIGHLIGHT_DETAIL_EDGE_SIGMA, 0.005);
    float stepHalf = max(HIGHLIGHT_DETAIL_RADIUS, 0.5) * 0.85;
    int maxOff = min(max(1, int(round(7.0 * stepHalf))), APL_HL_HALO);

    if (tx == 0 && ty == 0)
    {
        HL_TileHasBright = 0u;
        HL_SourceKneePQ_V = ComputeHighlightDetailSourceKneePQ(boostParams);
    }
    barrier();

    float vThresh = HL_SourceKneePQ_V - 0.015;
    bool hasBright = false;

    [unroll]
    for (int r = 0; r < 8; ++r)
    {
        int ly = ty + r * 16;
        int hy = groupBaseY + ly;
        float v = tex2Dfetch(SamplerHLPQ_B, int2(clampedX, min(hy, APL_HL_HEIGHT - 1))).r;
        HL_TileCol[(APL_HL_HALO + ly) * 16 + tx] = asuint(v);
        if (hx < APL_HL_WIDTH && hy < APL_HL_HEIGHT && v >= vThresh)
            hasBright = true;
    }
    if (hasBright)
        atomicOr(HL_TileHasBright, 1u);
    barrier();

    if (HL_TileHasBright != 0u)
    {
        for (int h = ty; h < maxOff; h += 16)
        {
            int hyTop = max(groupBaseY - 1 - h, 0);
            int hyBot = min(groupBaseY + 128 + h, APL_HL_HEIGHT - 1);
            HL_TileCol[(APL_HL_HALO - 1 - h) * 16 + tx] = asuint(tex2Dfetch(SamplerHLPQ_B, int2(clampedX, hyTop)).r);
            HL_TileCol[(APL_HL_HALO + 128 + h) * 16 + tx] = asuint(tex2Dfetch(SamplerHLPQ_B, int2(clampedX, hyBot)).r);
        }
    }
    barrier();

    if (hx >= APL_HL_WIDTH)
        return;

    const float inv2S2Log2 = 0.05888551; // 0.5 * log2(e) / (3.5 * 3.5)
    float inv2R2Log2 = 0.72134752 / (sigmaR * sigmaR);

    [unroll]
    for (int r = 0; r < 8; ++r)
    {
        int ly = ty + r * 16;
        int hy = groupBaseY + ly;
        if (hy < APL_HL_HEIGHT)
        {
            int sy = APL_HL_HALO + ly;
            float centerPQ = asfloat(HL_TileCol[sy * 16 + tx]);
            float outPQ = centerPQ;

            if (centerPQ >= vThresh)
            {
                float sumVal = centerPQ;
                float sumW = 1.0;
                [unroll]
                for (int k = 1; k <= 7; ++k)
                {
                    int off = min(max(1, int(round(float(k) * stepHalf))), APL_HL_HALO);
                    float spatialTerm = float(k * k) * inv2S2Log2;

                    float sPos = asfloat(HL_TileCol[(sy + off) * 16 + tx]);
                    float dPos = sPos - centerPQ;
                    float wPos = exp2(-spatialTerm - (dPos * dPos) * inv2R2Log2);
                    sumVal += sPos * wPos;
                    sumW += wPos;

                    float sNeg = asfloat(HL_TileCol[(sy - off) * 16 + tx]);
                    float dNeg = sNeg - centerPQ;
                    float wNeg = exp2(-spatialTerm - (dNeg * dNeg) * inv2R2Log2);
                    sumVal += sNeg * wNeg;
                    sumW += wNeg;
                }
                outPQ = sumVal / sumW;
            }

            tex2Dstore(StorageHLPQ_A, int2(hx, hy), outPQ);
        }
    }
}




// ============================================================================
// 10. MAIN OUTPUT PASS, OPTIONAL GRAPH PASSES & TECHNIQUE
// ============================================================================

#if HDR_PIPELINE_COMPILED
// Lightweight 2D HDR-trained D4-invariant neural sharpener (HDR Fast: 9->4->4->1, 56 FMAs).
// Runs fused inside PS_MainPass under a screen-wide uniform [branch] (zero overhead when disabled).
float4 NeuralPReLU4(float4 v, float4 a)
{
    return (v >= 0.0.xxxx) ? v : (v * a);
}

// 0-pow, 0-sqrt ST.2084 PQ [0, 1] -> Linear [0, 1] rational fit via u^4 (used only in scRGB mode).
float NeuralFastPQToLinear(float pq)
{
    float v = saturate(pq);
    float u = max(0.0, (v * (1.811813 + v * (8.965278 + v * 1.185166))) / (1.0 + v * (27.571310 - v * 16.625550)));
    float u2 = u * u;
    return u2 * u2;
}

float RunNeuralSharpenHDRFast(
    float f0, float f1, float f2, float f3, float f4,
    float f5, float f6, float f7, float f8)
{
    // Layer 1: 9 D4-invariant features -> 4 (9 float4 FMAs, 1 float4 register)
    float4 L1 = float4(-0.010301339, -0.040906064, -0.000712357, 0.063982598);
    L1 += f0 * float4(-0.057368997, -0.469800442, -0.090089984, 0.139405906);
    L1 += f1 * float4(-3.294997454, 1.936365843, 0.043172859, -3.357214451);
    L1 += f2 * float4(-1.922303915, 1.538952827, 1.354675651, -2.099529743);
    L1 += f3 * float4(-2.677897692, 1.607025027, 1.721893311, -0.681576014);
    L1 += f4 * float4(0.580526888, 0.944480002, 1.072556257, 0.150558069);
    L1 += f5 * float4(-0.778412998, 1.281428695, 1.165456057, 0.843372107);
    L1 += f6 * float4(0.751845956, -0.029736774, 0.859414458, -2.032013416);
    L1 += f7 * float4(-0.812833071, 1.458263159, 0.951420069, 3.205245495);
    L1 += f8 * float4(-2.359085083, -0.338601142, 0.224765837, 4.947263718);
    L1 = NeuralPReLU4(L1, float4(-1.209046483, -0.546719849, -0.179252788, -0.478329062));

    // Layer 2: 4 -> 4 (4 float4 FMAs, 1 float4 register)
    float4 L2 = float4(0.022662878, 0.063986875, -0.181786254, -0.045692250);
    L2 += L1.x * float4(1.139981031, -0.212123394, -0.564447761, -1.033549786);
    L2 += L1.y * float4(-0.515334785, -0.643291175, -0.996764004, -0.367121935);
    L2 += L1.z * float4(-1.506982327, -0.567550302, 0.409282655, 0.643486917);
    L2 += L1.w * float4(-0.588584960, -0.869717538, 1.063309431, 1.027972460);
    L2 = NeuralPReLU4(L2, float4(-0.000004693, 0.000000000, -0.000035866, 0.000001998));

    // Layer 3: 4 -> 1 (1 float4 mul + sum)
    float4 outAcc = L2 * float4(-0.601517379, 0.000000000, -0.350183696, 0.326832771);
    return -0.000004762 + (outAcc.x + outAcc.y) + (outAcc.z + outAcc.w);
}

// Monotonic silhouette classifier combining four-cell diagonal coherence,
// normalized Sobel edge energy via the exact parallelogram identity
// (gx^2 + gy^2 = 2 * (sumA^2 + sumB^2), reusing sumA/sumB from agreement),
// and gradient sign agreement (rejects 1-px peaks, ridges, and fine texture).
float NeuralAntiHaloEdgeMask(float p0, float p1, float p2, float p3, float p4,
                             float p5, float p6, float p7, float p8, float localRange)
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

    float edgeEnergy = (sumA * sumA + sumB * sumB) / max(8.0 * localRange * localRange, 1.25e-13);

    return smoothstep(0.45, 0.85, max(coherence2, edgeEnergy)) *
           smoothstep(0.65, 0.90, agreement) *
           smoothstep(0.008, 0.016, localRange);
}

// Fast perceptual saturation proxy (0 = neutral gray, higher = vivid chroma).
// Zero matrix multiplies, zero pow() calls, zero extra texture fetches.
float NeuralPerceptualPQSat(float3 origColor, int inputMode)
{
    float3 c = (inputMode == APL_MODE_PQ) ? saturate(origColor) : max(origColor, 0.0.xxx);
    float cMax = max(c.r, max(c.g, c.b));
    float cMin = min(c.r, min(c.g, c.b));
    if (inputMode == APL_MODE_PQ)
        return (cMax - cMin) / max(cMax, 1e-4);

    float r = (cMax > 1e-6) ? (cMin / cMax) : 1.0;
    return 0.72 * (1.0 - sqrt(sqrt(r)));
}

float3 ApplyNeuralSharpenHDRFast(float3 origColor, float2 uv, int inputMode, float sharpenIntensity, out float appliedDeltaPQ)
{
    const float px = BUFFER_RCP_WIDTH;
    const float py = BUFFER_RCP_HEIGHT;
    float xL = uv.x - px;
    float xR = uv.x + px;
    float yT = uv.y - py;
    float yB = uv.y + py;

    float p0, p1, p2, p3, p4, p5, p6, p7, p8;
    [branch]
    if (inputMode == APL_MODE_PQ)
    {
        p4 = GetLuma2020(saturate(origColor));
        p0 = GetLuma2020(saturate(tex2Dlod(SamplerBackBufferPoint, float4(xL,   yT,   0.0, 0.0)).rgb));
        p1 = GetLuma2020(saturate(tex2Dlod(SamplerBackBufferPoint, float4(uv.x, yT,   0.0, 0.0)).rgb));
        p2 = GetLuma2020(saturate(tex2Dlod(SamplerBackBufferPoint, float4(xR,   yT,   0.0, 0.0)).rgb));
        p3 = GetLuma2020(saturate(tex2Dlod(SamplerBackBufferPoint, float4(xL,   uv.y, 0.0, 0.0)).rgb));
        p5 = GetLuma2020(saturate(tex2Dlod(SamplerBackBufferPoint, float4(xR,   uv.y, 0.0, 0.0)).rgb));
        p6 = GetLuma2020(saturate(tex2Dlod(SamplerBackBufferPoint, float4(xL,   yB,   0.0, 0.0)).rgb));
        p7 = GetLuma2020(saturate(tex2Dlod(SamplerBackBufferPoint, float4(uv.x, yB,   0.0, 0.0)).rgb));
        p8 = GetLuma2020(saturate(tex2Dlod(SamplerBackBufferPoint, float4(xR,   yB,   0.0, 0.0)).rgb));
    }
    else
    {
        float scrgbScale = max(SIGNAL_REFERENCE_NITS, 1.0) * 0.0001;
        p4 = NeuralFastLinearToPQ(max(GetLuma709(origColor), 0.0) * scrgbScale);
        p0 = NeuralFastLinearToPQ(max(GetLuma709(tex2Dlod(SamplerBackBufferPoint, float4(xL,   yT,   0.0, 0.0)).rgb), 0.0) * scrgbScale);
        p1 = NeuralFastLinearToPQ(max(GetLuma709(tex2Dlod(SamplerBackBufferPoint, float4(uv.x, yT,   0.0, 0.0)).rgb), 0.0) * scrgbScale);
        p2 = NeuralFastLinearToPQ(max(GetLuma709(tex2Dlod(SamplerBackBufferPoint, float4(xR,   yT,   0.0, 0.0)).rgb), 0.0) * scrgbScale);
        p3 = NeuralFastLinearToPQ(max(GetLuma709(tex2Dlod(SamplerBackBufferPoint, float4(xL,   uv.y, 0.0, 0.0)).rgb), 0.0) * scrgbScale);
        p5 = NeuralFastLinearToPQ(max(GetLuma709(tex2Dlod(SamplerBackBufferPoint, float4(xR,   uv.y, 0.0, 0.0)).rgb), 0.0) * scrgbScale);
        p6 = NeuralFastLinearToPQ(max(GetLuma709(tex2Dlod(SamplerBackBufferPoint, float4(xL,   yB,   0.0, 0.0)).rgb), 0.0) * scrgbScale);
        p7 = NeuralFastLinearToPQ(max(GetLuma709(tex2Dlod(SamplerBackBufferPoint, float4(uv.x, yB,   0.0, 0.0)).rgb), 0.0) * scrgbScale);
        p8 = NeuralFastLinearToPQ(max(GetLuma709(tex2Dlod(SamplerBackBufferPoint, float4(xR,   yB,   0.0, 0.0)).rgb), 0.0) * scrgbScale);
    }

    float maxCross = max(max(p1, p7), max(p3, p5));
    float minCross = min(min(p1, p7), min(p3, p5));
    float maxDiag  = max(max(p0, p2), max(p6, p8));
    float minDiag  = min(min(p0, p2), min(p6, p8));

    // Flat-patch OLED black/sky fade + HDR high-contrast aliasing & 1-px firefly protection.
    float hi = max(max(maxCross, maxDiag), p4);
    float lo = min(min(minCross, minDiag), p4);
    float range3x3 = hi - lo;
    float flatMask = saturate((range3x3 - 0.00050) * (1.0 / (0.00250 - 0.00050)));

    float aliasingSignal  = saturate(((maxCross - minCross) - 0.18) * 5.0);
    float spikeIntensity  = max(max(0.0, p4 - maxCross), max(0.0, minCross - p4));
    float fireflySignal   = saturate((spikeIntensity - 0.075) * 8.0);
    float suppressionMask = 1.0 - saturate(aliasingSignal + fireflySignal);

    // Exact D4-invariant 9-tap features reusing maxCross/minCross/maxDiag/minDiag.
    float avgCrossDiff = 0.25 * ((p1 + p7) + (p3 + p5)) - p4;
    float avgDiagDiff  = 0.25 * ((p0 + p8) + (p2 + p6)) - p4;
    float anisoHV      = 0.5  * abs((p1 + p7) - (p3 + p5));
    float anisoDiag    = 0.5  * abs((p0 + p8) - (p2 + p6));

    float rawResidual = RunNeuralSharpenHDRFast(
        p4,
        avgCrossDiff,    avgDiagDiff,
        maxCross - p4,   minCross - p4,
        maxDiag  - p4,   minDiag  - p4,
        anisoHV,         anisoDiag);

    float delta = clamp(rawResidual, -0.5, 0.5) * 0.22 * flatMask * suppressionMask * sharpenIntensity;

    // Perceptual anti-halo protection:
    // Evaluates the cheap chroma-masked luminance gate FIRST so vivid mid-bright
    // pixels skip NeuralAntiHaloEdgeMask completely (0.36-0.52 PQ for grays/skies,
    // 0.54-0.70 PQ for vivid colors; constant 0.16 span -> division-free * 6.25).
    [branch]
    if (hi > 0.36 && range3x3 > 0.008 && delta != 0.0)
    {
        float chromaMask = smoothstep(0.10, 0.32, NeuralPerceptualPQSat(origColor, inputMode));
        float tLum = saturate((hi - (0.36 + 0.18 * chromaMask)) * 6.25);
        if (tLum > 0.0)
        {
            float lumGate = tLum * tLum * (3.0 - 2.0 * tLum);
            float haloVis = NeuralAntiHaloEdgeMask(p0, p1, p2, p3, p4, p5, p6, p7, p8, range3x3) * lumGate;
            float bounded = clamp(delta, lo - p4, hi - p4);
            delta = lerp(delta, bounded, haloVis) * (1.0 - haloVis);
        }
    }

    [branch]
    if (inputMode == APL_MODE_PQ)
    {
        float3 blackGuard = (delta > 0.0) ? saturate(origColor * 32.0) : 1.0.xxx;
        appliedDeltaPQ = (delta > 0.0) ? (delta * saturate(p4 * 32.0)) : delta;
        return saturate(origColor + delta * blackGuard);
    }
    else
    {
        float blackGuard = (delta > 0.0) ? saturate(p4 * 50.0) : 1.0;
        appliedDeltaPQ = delta * blackGuard;
        float yOld = NeuralFastPQToLinear(p4);
        float yNew = NeuralFastPQToLinear(saturate(p4 + appliedDeltaPQ));
        float ratio = (yOld > 1e-7) ? clamp(yNew / yOld, 0.0, 4.0) : 1.0;
        return origColor * ratio;
    }
}
#endif

// Cull the fullscreen triangle off-screen when boost, sharpening, OSD, saturation, LUT, and graph are all inactive.
// Also hoists per-frame APL, boost parameters, linear roll-off knee, and motion-boosted sharpening intensity out of PS_MainPass.
void VS_MainPass(
    in uint id : SV_VertexID,
    out float4 position : SV_Position,
    out float2 texcoord : TEXCOORD0,
    out float4 outBoostParams : TEXCOORD1,
    out float4 outMainMeta : TEXCOORD2,
    out nointerpolation float outSharpenIntensity : TEXCOORD3,
    out nointerpolation float4 outRolloffMeta : TEXCOORD4)
{
    bool shaderActive = IsShaderActiveForInputMode();
    bool boostActive = EnableEOTFBoost && shaderActive;

    float4 aplData = 0.0.xxxx;
    float4 boostParams = float4(1.0, 0.0, 1.0, 0.0);
    float boostedKneeNits = 0.0;
    float sourceKneePQ = 1.0;

    if (boostActive)
    {
        aplData = tex2Dlod(SamplerAPL, float4(0.5, 0.5, 0.0, 0.0));
        if (aplData.a > 1e-6)
        {
            boostParams = tex2Dlod(SamplerBoostParams, float4(0.5, 0.5, 0.0, 0.0));
            if (boostParams.g > 0.0)
            {
                float kneePQ = saturate(saturate(boostParams.b) * boostParams.g + PQ_BLACK);
                boostedKneeNits = PQToLinearScalar(kneePQ) * 10000.0;
                sourceKneePQ = NitsToPQ(boostedKneeNits / max(boostParams.r, 1.0));
            }
        }
    }

    float effectiveSharpenIntensity = 0.0;
#if HDR_PIPELINE_COMPILED
    if (shaderActive && EnableNeuralSharpen && !(boostActive && (EnableHighlightDetailRecovery == HIGHLIGHT_MODE_GRADIENT || EnableHighlightDetailRecovery == HIGHLIGHT_MODE_ANCHORED)))
    {
        effectiveSharpenIntensity = NeuralSharpenIntensity;
        if (NeuralSharpenMotionBoost > 0.0001)
        {
            float motionFactor = saturate(tex2Dlod(SamplerNeuralMotionState, float4(0.125, 0.5, 0.0, 0.0)).r);
            effectiveSharpenIntensity += NeuralSharpenMotionBoost * motionFactor;
        }
    }
#endif

    bool needsMainPass = ShowOSD;
    if (shaderActive)
    {
        needsMainPass = needsMainPass
            || (boostActive && aplData.a > 1e-6)
            || (effectiveSharpenIntensity > 0.0001)
            || (HDRSaturationPercent != 100);
#if PQHDRLUT_ENABLE
        needsMainPass = needsMainPass || EnablePQHDRLUT;
#endif
#if ENABLE_APL_GRAPH
        needsMainPass = needsMainPass || ShowAPLGraph;
#endif
    }

    outBoostParams = boostParams;
    outMainMeta = float4(aplData.g, aplData.a, boostedKneeNits, sourceKneePQ);
    outSharpenIntensity = effectiveSharpenIntensity;
    float kneeStart = saturate(boostParams.b);
    float shoulderSpan = max(1.0 - kneeStart, 1e-6);
    float compressionSpan = max(boostParams.a, 1e-6);
    float shoulderPower = max(shoulderSpan / compressionSpan, 1.0);
    outRolloffMeta = float4(kneeStart, shoulderSpan, compressionSpan, shoulderPower);

    if (!needsMainPass)
    {
        texcoord = 0.0.xx;
        position = float4(-2.0, -2.0, 0.0, 1.0);
        return;
    }

    texcoord.x = (id == 2) ? 2.0 : 0.0;
    texcoord.y = (id == 1) ? 2.0 : 0.0;
    position = float4(texcoord * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
}

// Pass 6: apply optional HDR neural sharpening, boost, highlight detail recovery, and saturation, calibrate, then draw OSD/graph.
float4 PS_MainPass(
    float4 vpos : SV_Position,
    float2 texcoord : TEXCOORD0,
    float4 boostParams : TEXCOORD1,
    float4 mainMeta : TEXCOORD2,
    nointerpolation float sharpenIntensity : TEXCOORD3,
    nointerpolation float4 rolloffMeta : TEXCOORD4) : SV_Target
{
    float3 color = tex2Dlod(SamplerBackBufferPoint, float4(texcoord, 0.0, 0.0)).rgb;
    int inputMode = ResolveEffectiveAPLInputMode();
    bool shaderActive = (inputMode < APL_MODE_SDR);
    bool boostActive = EnableEOTFBoost && shaderActive;
    float sharpenDeltaPQ = 0.0;
    float3 finalColor = color;

    if (shaderActive)
    {
#if HDR_PIPELINE_COMPILED
        [branch]
        if (sharpenIntensity > 0.0001)
            color = ApplyNeuralSharpenHDRFast(color, texcoord, inputMode, sharpenIntensity, sharpenDeltaPQ);
#endif

        if (boostActive && mainMeta.y > 1e-6)
        {
            int2 pixelCoord = clamp(int2(vpos.xy), int2(0, 0), int2(BUFFER_WIDTH - 1, BUFFER_HEIGHT - 1));
            finalColor = ApplyBoostAndHDRSaturation(color, sharpenDeltaPQ, boostParams, mainMeta.z, mainMeta.w, pixelCoord, rolloffMeta);
        }
        else
        {
            finalColor = HDRSaturationBuffer(color);
        }

#if PQHDRLUT_ENABLE
        if (EnablePQHDRLUT)
            finalColor = PQHDRLUT_Apply(finalColor);
#endif
    }

    if (ShowOSD)
    {
        float rawInputAPL = 0.0;
        float outputAPL = 0.0;
        float currentMaxSceneNits = 0.0;
        if (shaderActive)
        {
            float4 instantData = tex2Dlod(SamplerAPLInstant, float4(0.5, 0.5, 0.0, 0.0));
            rawInputAPL = saturate(instantData.r);
            outputAPL = boostActive ? saturate(mainMeta.x) : rawInputAPL;
            currentMaxSceneNits = max(instantData.g, 0.0);
        }
        finalColor = DrawStatsOverlay(
            texcoord,
            finalColor,
            rawInputAPL,
            outputAPL,
            currentMaxSceneNits,
            inputMode
        );
    }

#if ENABLE_APL_GRAPH


    if (shaderActive && ShowAPLGraph)
        finalColor = DrawAPLGraphOverlay(texcoord, finalColor);
#endif

    return float4(finalColor, 1.0);
}

#if ENABLE_APL_GRAPH


// Solve one fixed operating point for the standard APL graph.
float ComputeAPLGraphLiveOperatingPoint(float rawAPLPercent)
{
    return SolveUniformSceneDisplayAPL(saturate(rawAPLPercent * 0.01));
}

float4 PS_CalcGraphParams(float4 vpos : SV_Position, float2 texcoord : TexCoord) : SV_Target
{
    if (!IsShaderActiveForInputMode() || !ShowAPLGraph)
        return 0.0.xxxx;

    float graphAxisMaxNits = clamp(GraphAxisMaxNits, 1.0, 10000.0);
    float graphAxisMaxPQ = GraphUsePQSpace ? max(NitsToPQ(graphAxisMaxNits), 1e-6) : 0.0;

    if (GraphUseFullFieldWindowProjection)
    {
        return float4(0.0, 0.0, graphAxisMaxPQ, 0.0);
    }

    float graphRawAPLPercent = clamp(GraphAPLIndex, 0.0, 100.0);
    float graphClosedLoopAPL = ComputeAPLGraphLiveOperatingPoint(graphRawAPLPercent);
    float graphClosedLoopAPLPercent = graphClosedLoopAPL * 100.0;
    float maxMeasuredNits = GetAPLMaxMeasuredNits(graphClosedLoopAPLPercent);


    return float4(graphClosedLoopAPLPercent, maxMeasuredNits, graphAxisMaxPQ, 0.0);
}


float4 ComputeAPLGraphLiveProjection(float displayAPL, float maxMeasuredNits, float inputNits)
{
    float safeInputNits = max(inputNits, 0.0);
    float remappedSignalNits = safeInputNits;

    if (EnableEOTFBoost && displayAPL > 1e-6)
    {
        float sceneLogGain = ComputeSceneLogGainFromAPL(displayAPL);
        float4 liveBoostParams = ComputeBoostRolloffParamsFromSceneLogGain(sceneLogGain);
        remappedSignalNits = ComputePostBoostNitsForSample(
            safeInputNits,
            safeInputNits,
            liveBoostParams
        );
    }

    float displayAPLPercent = displayAPL * 100.0;
    float predictedMeasuredOutputNits = SampleCorrectedOutputNitsForAPL(
        displayAPLPercent,
        remappedSignalNits,
        maxMeasuredNits
    );

    return float4(remappedSignalNits, predictedMeasuredOutputNits, displayAPL, 1.0);
}


// Graph pass: compute live-equivalent projection at each x sample.
float4 PS_CalcGraphProjection(float4 vpos : SV_Position, float2 texcoord : TexCoord) : SV_Target
{
    if (!IsShaderActiveForInputMode() || !ShowAPLGraph)
        return 0.0.xxxx;

    int sampleIndex = min(int(vpos.x), GRAPH_CURVE_SAMPLES - 1);
    float t = float(sampleIndex) / float(GRAPH_CURVE_SAMPLES - 1);

    float graphAxisMaxNits = clamp(GraphAxisMaxNits, 1.0, 10000.0);
    float4 graphParams = tex2Dlod(SamplerGraphParams, float4(0.5, 0.5, 0.0, 0.0));
    float graphAxisMaxPQ = GraphUsePQSpace ? max(graphParams.b, 1e-6) : 0.0;
    float inputNits = GraphSampleNitsFromFraction(t, graphAxisMaxNits, graphAxisMaxPQ);
    float limitedInputNits = ApplyGraphInputSignalLimitNits(inputNits);

    if (GraphUseFullFieldWindowProjection)
        return ComputeFullFieldLiveProjectionByMode(GraphProjectionWindowSize, limitedInputNits);

    float graphClosedLoopAPL = saturate(graphParams.r * 0.01);
    float graphMaxMeasuredNits = max(graphParams.g, 0.0);
    return ComputeAPLGraphLiveProjection(graphClosedLoopAPL, graphMaxMeasuredNits, limitedInputNits);
}


// Graph pass: build grid, tick, and identity-line segments.
float4 PS_CalcGraphLines(float4 vpos : SV_Position, float2 texcoord : TexCoord) : SV_Target
{
    if (!IsShaderActiveForInputMode() || !ShowAPLGraph)
        return float4(-1.0, -1.0, -1.0, -1.0);

    int idx = int(vpos.x);

    float aspect       = ReShade::ScreenSize.x / ReShade::ScreenSize.y;
    float2 graphPos    = float2(0.055 * aspect, 0.48);
    float2 graphSize   = float2(0.43  * aspect, 0.44);
    float  tickLen     = graphSize.y * 0.018;

    float graphAxisMaxNits = clamp(GraphAxisMaxNits, 1.0, 10000.0);
    float4 graphParams     = tex2Dlod(SamplerGraphParams, float4(0.5, 0.5, 0.0, 0.0));
    float  graphAxisMaxPQ  = GraphUsePQSpace ? max(graphParams.b, 1e-6) : 0.0;

    float2 a = 0.0, b = 0.0;

    if (idx < 9) // Vertical grid lines.
    {
        int i = idx + 1;
        float tickValue = GraphTickValueFromFractionWithPQMax(float(i) / 10.0, graphAxisMaxNits, graphAxisMaxPQ);
        a = ToGraphPointWithPQMax(graphPos, graphSize, graphAxisMaxNits, graphAxisMaxPQ, tickValue, 0.0);
        b = ToGraphPointWithPQMax(graphPos, graphSize, graphAxisMaxNits, graphAxisMaxPQ, tickValue, graphAxisMaxNits);
    }
    else if (idx < 18) // Horizontal grid lines.
    {
        int i = idx - 9 + 1;
        float tickValue = GraphTickValueFromFractionWithPQMax(float(i) / 10.0, graphAxisMaxNits, graphAxisMaxPQ);
        a = ToGraphPointWithPQMax(graphPos, graphSize, graphAxisMaxNits, graphAxisMaxPQ, 0.0,           tickValue);
        b = ToGraphPointWithPQMax(graphPos, graphSize, graphAxisMaxNits, graphAxisMaxPQ, graphAxisMaxNits, tickValue);
    }
    else if (idx < 24) // X-axis ticks.
    {
        int i = idx - 18;
        float tickValue = GraphTickValueFromFractionWithPQMax(float(i) / 5.0, graphAxisMaxNits, graphAxisMaxPQ);
        float2 xTick = ToGraphPointWithPQMax(graphPos, graphSize, graphAxisMaxNits, graphAxisMaxPQ, tickValue, 0.0);
        a = xTick + float2(0.0, -tickLen);
        b = xTick;
    }
    else if (idx < 30) // Y-axis ticks.
    {
        int i = idx - 24;
        float tickValue = GraphTickValueFromFractionWithPQMax(float(i) / 5.0, graphAxisMaxNits, graphAxisMaxPQ);
        float2 yTick = ToGraphPointWithPQMax(graphPos, graphSize, graphAxisMaxNits, graphAxisMaxPQ, 0.0, tickValue);
        a = yTick;
        b = yTick + float2(tickLen, 0.0);
    }
    else if (idx == 30) // Identity line.
    {
        a = ToGraphPointWithPQMax(graphPos, graphSize, graphAxisMaxNits, graphAxisMaxPQ, 0.0,             0.0);
        b = ToGraphPointWithPQMax(graphPos, graphSize, graphAxisMaxNits, graphAxisMaxPQ, graphAxisMaxNits, graphAxisMaxNits);
    }
    else
    {
        return float4(-1.0, -1.0, -1.0, -1.0);
    }

    return float4(a, b);
}


// Graph pass: build screen-space curve segments.
float4 PS_CalcGraphCurves(float4 vpos : SV_Position, float2 texcoord : TexCoord) : SV_Target
{
    static const float4 SENTINEL = float4(-1.0, -1.0, -1.0, -1.0);

    if (!IsShaderActiveForInputMode() || !ShowAPLGraph)
        return SENTINEL;

    int s   = int(vpos.x);
    int row = int(vpos.y);


    if (s >= GRAPH_CURVE_SAMPLES - 1)
        return SENTINEL;


    float aspect       = ReShade::ScreenSize.x / ReShade::ScreenSize.y;
    float2 graphPos    = float2(0.055 * aspect, 0.48);
    float2 graphSize   = float2(0.43  * aspect, 0.44);
    float graphAxisMaxNits = clamp(GraphAxisMaxNits, 1.0, 10000.0);

    float4 graphParams               = tex2Dlod(SamplerGraphParams, float4(0.5, 0.5, 0.0, 0.0));
    float  graphAxisMaxPQ            = GraphUsePQSpace ? max(graphParams.b, 1e-6) : 0.0;
    float  graphRawAPLPercent        = clamp(GraphAPLIndex, 0.0, 100.0);

    bool useFF = GraphUseFullFieldWindowProjection;
    int fullFieldWindowMode = GraphProjectionWindowSize;


    float t0 = float(s)     / float(GRAPH_CURVE_SAMPLES - 1);
    float t1 = float(s + 1) / float(GRAPH_CURVE_SAMPLES - 1);
    float x0 = GraphSampleNitsFromFraction(t0, graphAxisMaxNits, graphAxisMaxPQ);
    float x1 = GraphSampleNitsFromFraction(t1, graphAxisMaxNits, graphAxisMaxPQ);

    float graphMaxMeasuredNits = useFF
        ? GetFullFieldMeasuredMaxOutputNitsByMode(fullFieldWindowMode)
        : graphParams.g;

    float4 result = SENTINEL;


    static const float invGraphSamples = 1.0 / float(GRAPH_CURVE_SAMPLES);
    float4 graphProjection0 = 0.0.xxxx;
    float4 graphProjection1 = 0.0.xxxx;

    if (row <= GCURVE_CORRECTED)
    {
        graphProjection0 = tex2Dlod(
            SamplerGraphProjection,
            float4((float(s) + 0.5) * invGraphSamples, 0.5, 0.0, 0.0)
        );
        graphProjection1 = tex2Dlod(
            SamplerGraphProjection,
            float4((float(s + 1) + 0.5) * invGraphSamples, 0.5, 0.0, 0.0)
        );
    }

    if (row == GCURVE_REMAPPED)
    {

        float y0 = graphProjection0.r;
        float y1 = graphProjection1.r;

        if (graphProjection0.a > 0.0 && graphProjection1.a > 0.0)
        {
            float2 a = ToGraphPointWithPQMax(graphPos, graphSize, graphAxisMaxNits, graphAxisMaxPQ, x0, y0);
            float2 b = ToGraphPointWithPQMax(graphPos, graphSize, graphAxisMaxNits, graphAxisMaxPQ, x1, y1);
            result = float4(a, b);
        }
    }
    else if (row == GCURVE_CORRECTED)
    {

        float y0;
        float y1;

        y0 = graphProjection0.g;
        y1 = graphProjection1.g;

        if (graphProjection0.a > 0.0 && graphProjection1.a > 0.0)
        {
            float2 a = ToGraphPointWithPQMax(graphPos, graphSize, graphAxisMaxNits, graphAxisMaxPQ, x0, y0);
            float2 b = ToGraphPointWithPQMax(graphPos, graphSize, graphAxisMaxNits, graphAxisMaxPQ, x1, y1);
            result = float4(a, b);
        }
    }
    else if (row == GCURVE_MEASURED)
    {

        float measuredMaxInputNits = useFF
            ? GetFullFieldMeasuredMaxInputNitsByMode(fullFieldWindowMode)
            : GetGraphMeasuredMaxInputNits();

        if (x0 < measuredMaxInputNits)
        {
            float mx1 = min(x1, measuredMaxInputNits);
            float y0   = ComputeGraphCurveMeasuredRawOutputNits(useFF, fullFieldWindowMode, graphRawAPLPercent, x0);
            float y1   = ComputeGraphCurveMeasuredRawOutputNits(useFF, fullFieldWindowMode, graphRawAPLPercent, mx1);
            float2 a   = ToGraphPointWithPQMax(graphPos, graphSize, graphAxisMaxNits, graphAxisMaxPQ, x0,  y0);
            float2 b   = ToGraphPointWithPQMax(graphPos, graphSize, graphAxisMaxNits, graphAxisMaxPQ, mx1, y1);
            result = float4(a, b);
        }
    }
    else
    {


        float idealReferencePeakNits = max(graphMaxMeasuredNits, 0.0);
        if (GraphShowBT2390Reference && idealReferencePeakNits > 0.0)
        {
            float lx0 = ApplyGraphInputSignalLimitNits(x0);
            float lx1 = ApplyGraphInputSignalLimitNits(x1);
            float y0  = ComputeBT2390ReferenceOutputNits(lx0, graphAxisMaxNits, idealReferencePeakNits);
            float y1  = ComputeBT2390ReferenceOutputNits(lx1, graphAxisMaxNits, idealReferencePeakNits);
            float2 a  = ToGraphPointWithPQMax(graphPos, graphSize, graphAxisMaxNits, graphAxisMaxPQ, x0, y0);
            float2 b  = ToGraphPointWithPQMax(graphPos, graphSize, graphAxisMaxNits, graphAxisMaxPQ, x1, y1);
            result = float4(a, b);
        }
    }
    return result;
}

#endif

#if !HDR_PIPELINE_COMPILED
// Lightweight SDR-only pass: strips HDR compute/bilateral passes, culls off-screen
// when the OSD is hidden, and hardware-blends the SDR OSD when visible.
void VS_SDR_OSD(in uint id : SV_VertexID, out float4 position : SV_Position, out float2 texcoord : TEXCOORD0)
{
    if (!ShowOSD)
    {
        texcoord = 0.0.xx;
        position = float4(-2.0, -2.0, 0.0, 1.0);
        return;
    }

    texcoord.x = (id == 2) ? 2.0 : 0.0;
    texcoord.y = (id == 1) ? 2.0 : 0.0;
    position = float4(texcoord * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
}

float4 PS_SDR_OSD(float4 vpos : SV_Position, float2 texcoord : TEXCOORD0) : SV_Target
{
    float4 overlay = ComputeStatsOverlayBlend(texcoord, 0.0, 0.0, 0.0, APL_MODE_SDR);
    if (overlay.a <= 0.0)
        discard;
    return overlay;
}
#endif



#if HDR_PIPELINE_COMPILED
// Half-resolution exact block means, global ADMM with compact multigrid linear step.
bool GradEnabled()
{
    return IsEOTFBoostActive() && EnableHighlightDetailRecovery==HIGHLIGHT_MODE_GRADIENT && BoostRollOff>0.0;
}
float4 GradSampleData(int2 p,float4 bp)
{
    float3 color = tex2Dfetch(SamplerBackBufferPoint,p).rgb;
    float y = ResolveEffectiveAPLInputMode() == APL_MODE_PQ
        ? max(GetLuma2020(PQFrameLUT_ToNits(saturate(color))),0.0)
        : max(GetLuma709(color)*SIGNAL_REFERENCE_NITS,0.0);
    float source = NitsToPQ(y);
    float knee = saturate(bp.b);
    float rangePQ = bp.g;
    float span = max(1.0-knee,1e-6);
    float comp = max(bp.a,1e-6);
    float power = max(span/comp,1.0);
    float boosted = NitsToPQ(y * max(bp.r,0.0));
    float kneePQ = knee*rangePQ+PQ_BLACK;
    float peakPQ = saturate((knee+comp)*rangePQ+PQ_BLACK);
    float u = saturate(((boosted-PQ_BLACK)/max(rangePQ,1e-6)-knee)/span);
    float rolled = saturate((knee+comp*(1.0-pow(max(1.0-u,0.0),power)))*rangePQ+PQ_BLACK);
    bool shoulder = bp.r>1.000001 && rangePQ>0.0 && boosted>kneePQ;
    float baseline = shoulder ? max(rolled,source) : boosted;
    bool active = shoulder && rolled>source;
    float lo = active ? min(max(source,kneePQ),baseline) : baseline;
    float hi = active ? max(max(source,peakPQ),baseline) : baseline;

    return float4(source,baseline,lo,hi);
}
bool GradCoarseInside(int2 p)
{
    return all(p>=int2(0,0)) && all(p<int2(GRAD_COARSE_WIDTH,GRAD_COARSE_HEIGHT));
}

groupshared float4 GradExtractTile[256];
[shader("compute")]
void CS_GradCoarseExtract(uint3 gid:SV_GroupID,uint3 tid:SV_GroupThreadID)
{
    if(!GradEnabled()) return;
    int2 p=int2(gid.xy)*16+int2(tid.xy);
    float4 bp=tex2Dfetch(SamplerBoostParams,int2(0,0));
    int2 m=int2(BUFFER_WIDTH-1,BUFFER_HEIGHT-1);
    float4 v=GradSampleData(min(p,m),bp);
    uint lane=tid.y*16+tid.x;
    GradExtractTile[lane]=v;
    barrier();
    if((tid.x%2)==0 && (tid.y%2)==0)
    {
        int2 cp=int2(gid.xy)*8+int2(tid.xy)/2;
        if(GradCoarseInside(cp))
            tex2Dstore(StorageGradCoarseData,cp,(GradExtractTile[lane]+GradExtractTile[lane+1]+GradExtractTile[lane+16]+GradExtractTile[lane+17])*0.25);
    }
}
// ADMM state: (linear iterate d, bounded split v, box scaled dual q, unused).
// Edge state: (horizontal/vertical split z, horizontal/vertical scaled dual u).
// A/B ping-pong is mandatory; the linear iterate is written to separate R32F.
static const int2 MGSizeF=int2(GRAD_COARSE_WIDTH,GRAD_COARSE_HEIGHT);
static const int2 MGSizeQ=int2(MG_QW,MG_QH);
static const int2 MGSizeB=int2(MG_BW,MG_BH);
static const float MGMass=0.16;

int2 MGClamp(int2 p,int2 dims)
{
    return clamp(p,int2(0,0),dims-1);
}
bool MGInside(int2 p,int2 dims)
{
    return all(p>=int2(0,0)) && all(p<dims);
}
float MGDegree(int2 p,int2 dims)
{
    return (p.x>0?1.0:0.0)+(p.x<dims.x-1?1.0:0.0)
         +(p.y>0?1.0:0.0)+(p.y<dims.y-1?1.0:0.0);
}
float MGDiag(int2 p,int2 dims,float k)
{
    return MGMass+k*MGDegree(p,dims);
}
float4 MGData(int2 p)
{
    return tex2Dfetch(SamplerGradCoarseData,MGClamp(p,MGSizeF));
}
float MGBaselineOffset(int2 p)
{
    float4 v=MGData(p);return v.g-v.r;
}
[shader("compute")]
void CS_MGInit(uint3 gid:SV_GroupID,uint3 tid:SV_GroupThreadID)
{
    if(!GradEnabled()) return;
    int2 p=int2(gid.xy)*16+int2(tid.xy);
    if(!MGInside(p,MGSizeF)) return;
    float d=MGBaselineOffset(p);
    float2 z=float2(MGBaselineOffset(p+int2(1,0))-d,MGBaselineOffset(p+int2(0,1))-d);
    tex2Dstore(StorageMGStateA,p,float4(d,d,0.0,0.0));
    tex2Dstore(StorageMGEdgeA,p,float4(z,0.0,0.0));
}
float4 MGReadState(int2 p,bool useB)
{
    p=MGClamp(p,MGSizeF);
    return useB?tex2Dfetch(SamplerMGStateB,p):tex2Dfetch(SamplerMGStateA,p);
}
float4 MGReadEdge(int2 p,bool useB)
{
    return useB?tex2Dfetch(SamplerMGEdgeB,p):tex2Dfetch(SamplerMGEdgeA,p);
}
float MGRhs(int2 p,bool useB,float4 state)
{
    float4 e=MGReadEdge(p,useB);
    float rhs=0.08*MGBaselineOffset(p)+0.08*(state.g-state.b)-e.r-e.g+e.b+e.a;
    if(p.x>0) { float4 v=MGReadEdge(p-int2(1,0),useB); rhs+=v.r-v.b; }
    if(p.y>0) { float4 v=MGReadEdge(p-int2(0,1),useB); rhs+=v.g-v.a; }
    return rhs;
}

// 16x16 output core, 16-cell halo, 48/24/12 grids. Independent groups
// implement one whole compact V-cycle. 24,768 bytes shared memory.
// Each restriction uses edge-padded exact means. All Neumann boundaries
// use the real grid limits, not the workgroup tile limits.
groupshared float MGFR[2304];
groupshared float MGFX[2304];
groupshared float MGQR[576];
groupshared float MGQX[576];
groupshared float MGBR[144];
groupshared float MGBX[144];
groupshared float MGBY[144];

int MGIndex(int2 p,int2 origin,int2 dims,int side)
{
    int2 q=clamp(MGClamp(p,dims)-origin,int2(0,0),int2(side-1,side-1));
    return q.y*side+q.x;
}
float MGFValue(int2 p,int2 origin) { return MGFX[MGIndex(p,origin,MGSizeF,48)]; }
float MGQValue(int2 p,int2 origin) { return MGQX[MGIndex(p,origin,MGSizeQ,24)]; }
float MGBValue(int2 p,int2 origin) { return MGBX[MGIndex(p,origin,MGSizeB,12)]; }
float MGFResidual(int2 p,int2 origin)
{
    p=MGClamp(p,MGSizeF);
    int i=MGIndex(p,origin,MGSizeF,48);float x=MGFX[i];
    float sum=MGFValue(p-int2(1,0),origin)+MGFValue(p+int2(1,0),origin)
             +MGFValue(p-int2(0,1),origin)+MGFValue(p+int2(0,1),origin);
    return MGFR[i]-MGMass*x-(4.0*x-sum);
}
float MGQResidual(int2 p,int2 origin)
{
    p=MGClamp(p,MGSizeQ);
    int i=MGIndex(p,origin,MGSizeQ,24);float x=MGQX[i];
    float sum=MGQValue(p-int2(1,0),origin)+MGQValue(p+int2(1,0),origin)
             +MGQValue(p-int2(0,1),origin)+MGQValue(p+int2(0,1),origin);
    return MGQR[i]-MGMass*x-0.25*(4.0*x-sum);
}
float MGBResidual(int2 p,int2 origin)
{
    p=MGClamp(p,MGSizeB);
    int i=MGIndex(p,origin,MGSizeB,12);float x=MGBX[i];
    float sum=MGBValue(p-int2(1,0),origin)+MGBValue(p+int2(1,0),origin)
             +MGBValue(p-int2(0,1),origin)+MGBValue(p+int2(0,1),origin);
    return MGBR[i]-MGMass*x-0.0625*(4.0*x-sum);
}
float MGProlongB(int2 p,int2 origin)
{
    float2 t=(float2(p)+0.5)*0.5-0.5;
    int2 a=int2(floor(t));float2 f=frac(t);
    float v00=MGBY[MGIndex(a,origin,MGSizeB,12)];
    float v10=MGBY[MGIndex(a+int2(1,0),origin,MGSizeB,12)];
    float v01=MGBY[MGIndex(a+int2(0,1),origin,MGSizeB,12)];
    float v11=MGBY[MGIndex(a+int2(1,1),origin,MGSizeB,12)];
    return lerp(lerp(v00,v10,f.x),lerp(v01,v11,f.x),f.y);
}
float MGProlongQ(int2 p,int2 origin)
{
    float2 t=(float2(p)+0.5)*0.5-0.5;
    int2 a=int2(floor(t));float2 f=frac(t);
    float v00=MGQR[MGIndex(a,origin,MGSizeQ,24)];
    float v10=MGQR[MGIndex(a+int2(1,0),origin,MGSizeQ,24)];
    float v01=MGQR[MGIndex(a+int2(0,1),origin,MGSizeQ,24)];
    float v11=MGQR[MGIndex(a+int2(1,1),origin,MGSizeQ,24)];
    return lerp(lerp(v00,v10,f.x),lerp(v01,v11,f.x),f.y);
}
void MGLinearTile(uint3 gid,uint3 tid,bool useB)
{
    if(!GradEnabled()) return;
    int2 of=int2(gid.xy)*16-16;
    int2 oq=of/2,ob=of/4;
    uint lane=tid.y*16+tid.x;
    // Fine pre-smooth from global state. RHS and iterate both exact.
    for(uint i=lane;i<2304;i+=256)
    {
        int2 p=MGClamp(of+int2(int(i%48),int(i/48)),MGSizeF);
        float4 state=MGReadState(p,useB);
        float rhs=MGRhs(p,useB,state);
        float x=state.r;
        float sum=MGReadState(p-int2(1,0),useB).r+MGReadState(p+int2(1,0),useB).r
                 +MGReadState(p-int2(0,1),useB).r+MGReadState(p+int2(0,1),useB).r;
        MGFR[i]=rhs;
        MGFX[i]=x+0.8*(rhs-MGMass*x-(4.0*x-sum))/MGDiag(p,MGSizeF,1.0);
    }
    barrier();
    // Restrict residual to quarter grid, one pre-smooth from zero.
    for(uint i=lane;i<576;i+=256)
    {
        int2 p=MGClamp(oq+int2(int(i%24),int(i/24)),MGSizeQ);
        int2 t=2*p;
        float rhs=0.25*(MGFResidual(t,of)+MGFResidual(t+int2(1,0),of)
                       +MGFResidual(t+int2(0,1),of)+MGFResidual(t+int2(1,1),of));
        MGQR[i]=rhs;
        MGQX[i]=0.8*rhs/MGDiag(p,MGSizeQ,0.25);
    }
    barrier();
    // Restrict to eighth grid and perform two bottom Jacobi updates.
    for(uint i=lane;i<144;i+=256)
    {
        int2 p=MGClamp(ob+int2(int(i%12),int(i/12)),MGSizeB);
        int2 t=2*p;
        float rhs=0.25*(MGQResidual(t,oq)+MGQResidual(t+int2(1,0),oq)
                       +MGQResidual(t+int2(0,1),oq)+MGQResidual(t+int2(1,1),oq));
        MGBR[i]=rhs;
        MGBX[i]=0.8*rhs/MGDiag(p,MGSizeB,0.0625);
    }
    barrier();
    for(uint i=lane;i<144;i+=256)
    {
        int2 p=MGClamp(ob+int2(int(i%12),int(i/12)),MGSizeB);
        MGBY[i]=MGBX[i]+0.8*MGBResidual(p,ob)/MGDiag(p,MGSizeB,0.0625);
    }
    barrier();
    // Quarter correction, then post-smooth. Reuse RHS storage only
    // for valid grid cells; RHS reads are strictly own-cell.
    for(uint i=lane;i<576;i+=256)
    {
        int2 p=oq+int2(int(i%24),int(i/24));
        if(MGInside(p,MGSizeQ)) MGQX[i]+=MGProlongB(p,ob);
    }
    barrier();
    for(uint i=lane;i<576;i+=256)
    {
        int2 p=oq+int2(int(i%24),int(i/24));
        if(MGInside(p,MGSizeQ))
            MGQR[i]=MGQX[i]+0.8*MGQResidual(p,oq)/MGDiag(p,MGSizeQ,0.25);
    }
    barrier();
    for(uint i=lane;i<2304;i+=256)
    {
        int2 p=of+int2(int(i%48),int(i/48));
        if(MGInside(p,MGSizeF)) MGFX[i]+=MGProlongQ(p,oq);
    }
    barrier();
    // Fine post-smooth, output only the independent 16x16 core.
    int2 p=int2(gid.xy)*16+int2(tid.xy);
    if(MGInside(p,MGSizeF))
    {
        int i=int(tid.y+16)*48+int(tid.x+16);
        float x=MGFX[i]+0.8*MGFResidual(p,of)/MGDiag(p,MGSizeF,1.0);
        tex2Dstore(StorageMGLinear,p,x);
    }
}
[shader("compute")]
void CS_MGLinearA(uint3 gid:SV_GroupID,uint3 tid:SV_GroupThreadID) { MGLinearTile(gid,tid,false); }
[shader("compute")]
void CS_MGLinearB(uint3 gid:SV_GroupID,uint3 tid:SV_GroupThreadID) { MGLinearTile(gid,tid,true); }

float2 MGEdgeUpdate(int2 p,int2 n,float d,float4 data,float z,float u)
{
    if(!MGInside(n,MGSizeF)) return 0.0.xx;
    float2 next=MGData(n).rg-data.rg;
    float mn=min(min(next.x,next.y),0.0)-next.x;
    float mx=max(max(next.x,next.y),0.0)-next.x;
    float dn=tex2Dfetch(SamplerMGLinear,n).r;
    float v=1.6*(dn-d)-0.6*z;
    float zn=clamp((v+u)/2.25,mn,mx);
    return float2(zn,u+v-zn);
}

[shader("compute")]
void CS_MGUpdateAB(uint3 gid:SV_GroupID,uint3 tid:SV_GroupThreadID)
{
    if(!GradEnabled()) return;
    int2 p=int2(gid.xy)*16+int2(tid.xy);
    if(!MGInside(p,MGSizeF)) return;
    float4 state=tex2Dfetch(SamplerMGStateA,p);
    float4 edge=tex2Dfetch(SamplerMGEdgeA,p);
    float4 data=MGData(p);
    float d=tex2Dfetch(SamplerMGLinear,p).r;
    float2 ex=MGEdgeUpdate(p,p+int2(1,0),d,data,edge.r,edge.b);
    float2 ey=MGEdgeUpdate(p,p+int2(0,1),d,data,edge.g,edge.a);
    float v=1.6*d-0.6*state.g;
    float vn=clamp(v+state.b,data.b-data.r,data.a-data.r);
    tex2Dstore(StorageMGStateB,p,float4(d,vn,state.b+v-vn,0.0));
    tex2Dstore(StorageMGEdgeB,p,float4(ex.x,ey.x,ex.y,ey.y));
}

[shader("compute")]
void CS_MGUpdateBA(uint3 gid:SV_GroupID,uint3 tid:SV_GroupThreadID)
{
    if(!GradEnabled()) return;
    int2 p=int2(gid.xy)*16+int2(tid.xy);
    if(!MGInside(p,MGSizeF)) return;
    float4 state=tex2Dfetch(SamplerMGStateB,p);
    float4 edge=tex2Dfetch(SamplerMGEdgeB,p);
    float4 data=MGData(p);
    float d=tex2Dfetch(SamplerMGLinear,p).r;
    float2 ex=MGEdgeUpdate(p,p+int2(1,0),d,data,edge.r,edge.b);
    float2 ey=MGEdgeUpdate(p,p+int2(0,1),d,data,edge.g,edge.a);
    float v=1.6*d-0.6*state.g;
    float vn=clamp(v+state.b,data.b-data.r,data.a-data.r);
    tex2Dstore(StorageMGStateA,p,float4(d,vn,state.b+v-vn,0.0));
    tex2Dstore(StorageMGEdgeA,p,float4(ex.x,ey.x,ex.y,ey.y));
}
#endif

#if HDR_PIPELINE_COMPILED
// Full-frame float32 primal-dual reference. 160 iterations, two passes each.
// Every frame starts from the actual current X36 boost baseline. No temporal reuse.
bool GradAnchoredEnabled()
{
    return IsEOTFBoostActive() && EnableHighlightDetailRecovery == HIGHLIGHT_MODE_ANCHORED
        && BoostRollOff > 0.0;
}
void VS_Gradient(in uint id : SV_VertexID, out float4 pos : SV_Position, out float2 uv : TEXCOORD0)
{
    uv = float2(id == 2 ? 2.0 : 0.0, id == 1 ? 2.0 : 0.0);
    pos = GradAnchoredEnabled() ? float4(uv * float2(2.0,-2.0) + float2(-1.0,1.0),0.0,1.0)
                        : float4(-2.0,-2.0,0.0,1.0);
}
void PS_GradInit(float4 pos : SV_Position, float2 uv : TEXCOORD0,
                out float4 data : SV_Target0, out float4 state : SV_Target1, out float4 dual : SV_Target2)
{
    int2 p = int2(pos.xy);
    float3 color = tex2Dfetch(SamplerBackBufferPoint,p).rgb;
    float y = ResolveEffectiveAPLInputMode() == APL_MODE_PQ
        ? max(GetLuma2020(PQFrameLUT_ToNits(saturate(color))),0.0)
        : max(GetLuma709(color)*SIGNAL_REFERENCE_NITS,0.0);
    float4 bp = tex2Dfetch(SamplerBoostParams,int2(0,0));
    float source = NitsToPQ(y);
    float knee = saturate(bp.b);
    float rangePQ = bp.g;
    float span = max(1.0-knee,1e-6);
    float comp = max(bp.a,1e-6);
    float power = max(span/comp,1.0);
    float boosted = NitsToPQ(y * max(bp.r,0.0));
    float kneePQ = knee*rangePQ+PQ_BLACK;
    float peakPQ = saturate((knee+comp)*rangePQ+PQ_BLACK);
    float u = saturate(((boosted-PQ_BLACK)/max(rangePQ,1e-6)-knee)/span);
    float rolled = saturate((knee+comp*(1.0-pow(max(1.0-u,0.0),power)))*rangePQ+PQ_BLACK);
    bool shoulder = bp.r>1.000001 && rangePQ>0.0 && boosted>kneePQ;
    float baseline = shoulder ? max(rolled,source) : boosted;
    bool active = shoulder && rolled>source;
    float lo = active ? min(max(source,kneePQ),baseline) : baseline;
    float hi = active ? max(max(source,peakPQ),baseline) : baseline;
    data = float4(source,baseline,lo,hi);
    state = float4(baseline,baseline,0.0,0.0);
    dual = 0.0.xxxx;
}
int2 GradOffset(int i)
{
    if(i==0) return int2(0,1);
    if(i==1) return int2(1,0);
    if(i==2) return int2(0,4);
    return int2(4,0);
}
bool GradInside(int2 p)
{
    return all(p >= int2(0,0)) && all(p < int2(BUFFER_WIDTH,BUFFER_HEIGHT));
}
float4 GradDualStepAB(int2 p)
{
    float4 old = tex2Dfetch(SamplerGradDualA,p);
    float xc = tex2Dfetch(SamplerGradStateA,p).g;
    float2 center = tex2Dfetch(SamplerGradData,p).rg;
    float4 result = 0.0.xxxx;
    [unroll] for(int i=0;i<4;i++)
    {
        int2 n = p+GradOffset(i);
        if(GradInside(n))
        {
            float2 next = tex2Dfetch(SamplerGradData,n).rg;
            float2 d = next-center;
            float xn = tex2Dfetch(SamplerGradStateA,n).g;
            float q = old[i]+0.24*(xn-xc);
            float w = i<2 ? 1.0 : 0.25;
            float prox = clamp((q+w*d.x)/(0.24+w),min(min(d.x,d.y),0.0),max(max(d.x,d.y),0.0));
            result[i] = q-0.24*prox;
        }
    }
    return result;
}
float4 GradDualStepBA(int2 p)
{
    float4 old = tex2Dfetch(SamplerGradDualB,p);
    float xc = tex2Dfetch(SamplerGradStateB,p).g;
    float2 center = tex2Dfetch(SamplerGradData,p).rg;
    float4 result = 0.0.xxxx;
    [unroll] for(int i=0;i<4;i++)
    {
        int2 n = p+GradOffset(i);
        if(GradInside(n))
        {
            float2 next = tex2Dfetch(SamplerGradData,n).rg;
            float2 d = next-center;
            float xn = tex2Dfetch(SamplerGradStateB,n).g;
            float q = old[i]+0.24*(xn-xc);
            float w = i<2 ? 1.0 : 0.25;
            float prox = clamp((q+w*d.x)/(0.24+w),min(min(d.x,d.y),0.0),max(max(d.x,d.y),0.0));
            result[i] = q-0.24*prox;
        }
    }
    return result;
}
float4 GradPrimalStepAB(int2 p)
{
    float4 data = tex2Dfetch(SamplerGradData,p);
    float x = tex2Dfetch(SamplerGradStateA,p).r;
    float4 outDual = tex2Dfetch(SamplerGradDualB,p);
    float adj = -dot(outDual,1.0.xxxx);
    [unroll] for(int i=0;i<4;i++)
    {
        int2 n = p-GradOffset(i);
        if(GradInside(n))
        {
            float4 incoming = tex2Dfetch(SamplerGradDualB,n);
            adj += incoming[i];
        }
    }
    float xn = clamp((x-0.24*adj+0.24*0.08*data.g)/(1.0+0.24*0.08),data.b,data.a);
    return float4(xn,2.0*xn-x,0.0,0.0);
}
float4 GradPrimalStepBA(int2 p)
{
    float4 data = tex2Dfetch(SamplerGradData,p);
    float x = tex2Dfetch(SamplerGradStateB,p).r;
    float4 outDual = tex2Dfetch(SamplerGradDualA,p);
    float adj = -dot(outDual,1.0.xxxx);
    [unroll] for(int i=0;i<4;i++)
    {
        int2 n = p-GradOffset(i);
        if(GradInside(n))
        {
            float4 incoming = tex2Dfetch(SamplerGradDualA,n);
            adj += incoming[i];
        }
    }
    float xn = clamp((x-0.24*adj+0.24*0.08*data.g)/(1.0+0.24*0.08),data.b,data.a);
    return float4(xn,2.0*xn-x,0.0,0.0);
}
float4 PS_GradDualAB(float4 pos : SV_Position,float2 uv : TEXCOORD0) : SV_Target { return GradDualStepAB(int2(pos.xy)); }
float4 PS_GradDualBA(float4 pos : SV_Position,float2 uv : TEXCOORD0) : SV_Target { return GradDualStepBA(int2(pos.xy)); }
float4 PS_GradPrimalAB(float4 pos : SV_Position,float2 uv : TEXCOORD0) : SV_Target { return GradPrimalStepAB(int2(pos.xy)); }
float4 PS_GradPrimalBA(float4 pos : SV_Position,float2 uv : TEXCOORD0) : SV_Target { return GradPrimalStepBA(int2(pos.xy)); }
#endif

// Technique order preserves the required histogram synchronization boundaries.
technique EOTF_Boost_1D_APL_LUT
{
#if HDR_PIPELINE_COMPILED

    pass APL_FrameSetup_And_RowHistogramClear
    {
        ComputeShader = CS_SetupAndClearAPLFullFrameRowHistograms<256, 1, 1>;
        DispatchSizeX = 1;
        DispatchSizeY = 1;
        DispatchSizeZ = 1;
        GenerateMipMaps = false;
    }


    pass APL_FullFrame_RowHistogramBuild
    {
        ComputeShader = CS_BuildAPLFullFrameRowHistogram<16, 16, 1>;
        DispatchSizeX = APL_FFH_TILE_COUNT_X;
        DispatchSizeY = APL_FFH_ROLLING_ROW_SLOTS;
        DispatchSizeZ = 1;
        GenerateMipMaps = false;
    }


    pass APL_Response_Solve_Smooth_And_Boost_Params
    {
        ComputeShader = CS_EvaluateSolveAndSmoothAPLFullFrameHistogram<256, 1, 1>;
        DispatchSizeX = 2;
        DispatchSizeY = 1;
        DispatchSizeZ = 1;
        GenerateMipMaps = false;
    }

#if ENABLE_APL_GRAPH


    pass Graph_Params
    {
        VertexShader = PostProcessVS;
        PixelShader = PS_CalcGraphParams;
        RenderTarget = TexGraphParams;
    }

    pass Graph_Projection
    {
        VertexShader = PostProcessVS;
        PixelShader = PS_CalcGraphProjection;
        RenderTarget = TexGraphProjection;
    }

    pass Graph_Lines
    {
        VertexShader = PostProcessVS;
        PixelShader = PS_CalcGraphLines;
        RenderTarget = TexGraphLines;
    }

    pass Graph_Curves
    {
        VertexShader = PostProcessVS;
        PixelShader = PS_CalcGraphCurves;
        RenderTarget = TexGraphCurves;
    }
#endif

    pass HL_Extract_And_Bilateral_H
    {
        ComputeShader = CS_HL_ExtractAndBilateralH<128, 1, 1>;
        DispatchSizeX = (APL_HL_WIDTH + 127) / 128;
        DispatchSizeY = (APL_HL_HEIGHT + 3) / 4;
        DispatchSizeZ = 1;
        GenerateMipMaps = false;
    }

    pass HL_Bilateral_V
    {
        ComputeShader = CS_HL_BilateralV<16, 16, 1>;
        DispatchSizeX = (APL_HL_WIDTH + 15) / 16;
        DispatchSizeY = (APL_HL_HEIGHT + 127) / 128;
        DispatchSizeZ = 1;
        GenerateMipMaps = false;
    }


    pass Gradient_Init { VertexShader = VS_Gradient; PixelShader = PS_GradInit; RenderTarget0 = TexGradData; RenderTarget1 = TexGradStateA; RenderTarget2 = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Dual_0 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_0 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_1 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_1 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_2 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_2 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_3 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_3 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_4 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_4 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_5 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_5 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_6 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_6 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_7 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_7 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_8 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_8 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_9 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_9 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_10 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_10 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_11 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_11 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_12 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_12 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_13 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_13 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_14 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_14 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_15 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_15 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_16 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_16 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_17 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_17 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_18 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_18 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_19 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_19 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_20 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_20 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_21 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_21 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_22 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_22 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_23 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_23 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_24 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_24 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_25 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_25 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_26 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_26 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_27 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_27 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_28 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_28 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_29 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_29 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_30 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_30 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_31 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_31 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_32 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_32 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_33 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_33 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_34 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_34 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_35 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_35 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_36 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_36 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_37 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_37 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_38 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_38 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_39 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_39 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_40 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_40 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_41 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_41 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_42 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_42 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_43 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_43 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_44 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_44 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_45 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_45 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_46 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_46 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_47 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_47 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_48 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_48 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_49 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_49 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_50 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_50 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_51 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_51 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_52 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_52 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_53 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_53 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_54 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_54 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_55 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_55 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_56 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_56 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_57 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_57 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_58 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_58 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_59 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_59 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_60 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_60 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_61 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_61 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_62 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_62 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_63 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_63 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_64 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_64 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_65 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_65 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_66 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_66 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_67 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_67 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_68 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_68 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_69 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_69 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_70 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_70 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_71 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_71 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_72 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_72 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_73 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_73 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_74 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_74 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_75 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_75 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_76 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_76 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_77 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_77 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_78 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_78 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_79 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_79 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_80 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_80 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_81 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_81 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_82 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_82 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_83 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_83 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_84 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_84 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_85 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_85 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_86 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_86 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_87 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_87 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_88 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_88 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_89 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_89 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_90 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_90 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_91 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_91 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_92 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_92 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_93 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_93 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_94 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_94 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_95 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_95 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_96 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_96 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_97 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_97 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_98 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_98 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_99 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_99 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_100 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_100 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_101 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_101 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_102 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_102 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_103 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_103 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_104 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_104 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_105 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_105 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_106 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_106 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_107 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_107 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_108 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_108 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_109 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_109 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_110 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_110 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_111 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_111 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_112 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_112 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_113 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_113 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_114 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_114 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_115 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_115 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_116 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_116 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_117 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_117 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_118 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_118 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_119 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_119 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_120 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_120 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_121 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_121 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_122 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_122 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_123 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_123 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_124 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_124 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_125 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_125 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_126 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_126 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_127 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_127 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_128 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_128 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_129 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_129 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_130 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_130 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_131 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_131 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_132 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_132 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_133 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_133 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_134 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_134 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_135 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_135 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_136 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_136 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_137 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_137 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_138 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_138 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_139 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_139 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_140 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_140 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_141 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_141 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_142 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_142 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_143 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_143 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_144 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_144 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_145 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_145 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_146 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_146 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_147 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_147 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_148 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_148 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_149 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_149 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_150 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_150 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_151 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_151 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_152 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_152 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_153 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_153 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_154 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_154 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_155 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_155 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_156 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_156 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_157 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_157 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_Dual_158 { VertexShader = VS_Gradient; PixelShader = PS_GradDualAB; RenderTarget = TexGradDualB; ClearRenderTargets = false; }
    pass Gradient_Primal_158 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalAB; RenderTarget = TexGradStateB; ClearRenderTargets = false; }
    pass Gradient_Dual_159 { VertexShader = VS_Gradient; PixelShader = PS_GradDualBA; RenderTarget = TexGradDualA; ClearRenderTargets = false; }
    pass Gradient_Primal_159 { VertexShader = VS_Gradient; PixelShader = PS_GradPrimalBA; RenderTarget = TexGradStateA; ClearRenderTargets = false; }
    pass Gradient_CoarseExtract { ComputeShader=CS_GradCoarseExtract<16,16,1>; DispatchSizeX=(BUFFER_WIDTH+15)/16; DispatchSizeY=(BUFFER_HEIGHT+15)/16; DispatchSizeZ=1; GenerateMipMaps=false; }
    pass Gradient_GlobalInit { ComputeShader=CS_MGInit<16,16,1>; DispatchSizeX=(GRAD_COARSE_WIDTH+15)/16; DispatchSizeY=(GRAD_COARSE_HEIGHT+15)/16; DispatchSizeZ=1; GenerateMipMaps=false; }
    pass Gradient_GlobalLinear_0 { ComputeShader=CS_MGLinearA<16,16,1>; DispatchSizeX=(GRAD_COARSE_WIDTH+15)/16; DispatchSizeY=(GRAD_COARSE_HEIGHT+15)/16; DispatchSizeZ=1; GenerateMipMaps=false; }
    pass Gradient_GlobalUpdate_0 { ComputeShader=CS_MGUpdateAB<16,16,1>; DispatchSizeX=(GRAD_COARSE_WIDTH+15)/16; DispatchSizeY=(GRAD_COARSE_HEIGHT+15)/16; DispatchSizeZ=1; GenerateMipMaps=false; }
    pass Gradient_GlobalLinear_1 { ComputeShader=CS_MGLinearB<16,16,1>; DispatchSizeX=(GRAD_COARSE_WIDTH+15)/16; DispatchSizeY=(GRAD_COARSE_HEIGHT+15)/16; DispatchSizeZ=1; GenerateMipMaps=false; }
    pass Gradient_GlobalUpdate_1 { ComputeShader=CS_MGUpdateBA<16,16,1>; DispatchSizeX=(GRAD_COARSE_WIDTH+15)/16; DispatchSizeY=(GRAD_COARSE_HEIGHT+15)/16; DispatchSizeZ=1; GenerateMipMaps=false; }
    pass Gradient_GlobalLinear_2 { ComputeShader=CS_MGLinearA<16,16,1>; DispatchSizeX=(GRAD_COARSE_WIDTH+15)/16; DispatchSizeY=(GRAD_COARSE_HEIGHT+15)/16; DispatchSizeZ=1; GenerateMipMaps=false; }
    pass Gradient_GlobalUpdate_2 { ComputeShader=CS_MGUpdateAB<16,16,1>; DispatchSizeX=(GRAD_COARSE_WIDTH+15)/16; DispatchSizeY=(GRAD_COARSE_HEIGHT+15)/16; DispatchSizeZ=1; GenerateMipMaps=false; }
    pass Gradient_GlobalLinear_3 { ComputeShader=CS_MGLinearB<16,16,1>; DispatchSizeX=(GRAD_COARSE_WIDTH+15)/16; DispatchSizeY=(GRAD_COARSE_HEIGHT+15)/16; DispatchSizeZ=1; GenerateMipMaps=false; }
    pass Gradient_GlobalUpdate_3 { ComputeShader=CS_MGUpdateBA<16,16,1>; DispatchSizeX=(GRAD_COARSE_WIDTH+15)/16; DispatchSizeY=(GRAD_COARSE_HEIGHT+15)/16; DispatchSizeZ=1; GenerateMipMaps=false; }
    pass Gradient_GlobalLinear_4 { ComputeShader=CS_MGLinearA<16,16,1>; DispatchSizeX=(GRAD_COARSE_WIDTH+15)/16; DispatchSizeY=(GRAD_COARSE_HEIGHT+15)/16; DispatchSizeZ=1; GenerateMipMaps=false; }
    pass Gradient_GlobalUpdate_4 { ComputeShader=CS_MGUpdateAB<16,16,1>; DispatchSizeX=(GRAD_COARSE_WIDTH+15)/16; DispatchSizeY=(GRAD_COARSE_HEIGHT+15)/16; DispatchSizeZ=1; GenerateMipMaps=false; }
    pass Gradient_GlobalLinear_5 { ComputeShader=CS_MGLinearB<16,16,1>; DispatchSizeX=(GRAD_COARSE_WIDTH+15)/16; DispatchSizeY=(GRAD_COARSE_HEIGHT+15)/16; DispatchSizeZ=1; GenerateMipMaps=false; }
    pass Gradient_GlobalUpdate_5 { ComputeShader=CS_MGUpdateBA<16,16,1>; DispatchSizeX=(GRAD_COARSE_WIDTH+15)/16; DispatchSizeY=(GRAD_COARSE_HEIGHT+15)/16; DispatchSizeZ=1; GenerateMipMaps=false; }
    pass Gradient_GlobalLinear_6 { ComputeShader=CS_MGLinearA<16,16,1>; DispatchSizeX=(GRAD_COARSE_WIDTH+15)/16; DispatchSizeY=(GRAD_COARSE_HEIGHT+15)/16; DispatchSizeZ=1; GenerateMipMaps=false; }
    pass Gradient_GlobalUpdate_6 { ComputeShader=CS_MGUpdateAB<16,16,1>; DispatchSizeX=(GRAD_COARSE_WIDTH+15)/16; DispatchSizeY=(GRAD_COARSE_HEIGHT+15)/16; DispatchSizeZ=1; GenerateMipMaps=false; }
    pass Gradient_GlobalLinear_7 { ComputeShader=CS_MGLinearB<16,16,1>; DispatchSizeX=(GRAD_COARSE_WIDTH+15)/16; DispatchSizeY=(GRAD_COARSE_HEIGHT+15)/16; DispatchSizeZ=1; GenerateMipMaps=false; }
    pass Gradient_GlobalUpdate_7 { ComputeShader=CS_MGUpdateBA<16,16,1>; DispatchSizeX=(GRAD_COARSE_WIDTH+15)/16; DispatchSizeY=(GRAD_COARSE_HEIGHT+15)/16; DispatchSizeZ=1; GenerateMipMaps=false; }
    pass Gradient_GlobalLinear_8 { ComputeShader=CS_MGLinearA<16,16,1>; DispatchSizeX=(GRAD_COARSE_WIDTH+15)/16; DispatchSizeY=(GRAD_COARSE_HEIGHT+15)/16; DispatchSizeZ=1; GenerateMipMaps=false; }
    pass Gradient_GlobalUpdate_8 { ComputeShader=CS_MGUpdateAB<16,16,1>; DispatchSizeX=(GRAD_COARSE_WIDTH+15)/16; DispatchSizeY=(GRAD_COARSE_HEIGHT+15)/16; DispatchSizeZ=1; GenerateMipMaps=false; }
    pass Gradient_GlobalLinear_9 { ComputeShader=CS_MGLinearB<16,16,1>; DispatchSizeX=(GRAD_COARSE_WIDTH+15)/16; DispatchSizeY=(GRAD_COARSE_HEIGHT+15)/16; DispatchSizeZ=1; GenerateMipMaps=false; }
    pass Gradient_GlobalUpdate_9 { ComputeShader=CS_MGUpdateBA<16,16,1>; DispatchSizeX=(GRAD_COARSE_WIDTH+15)/16; DispatchSizeY=(GRAD_COARSE_HEIGHT+15)/16; DispatchSizeZ=1; GenerateMipMaps=false; }
    pass Gradient_GlobalLinear_10 { ComputeShader=CS_MGLinearA<16,16,1>; DispatchSizeX=(GRAD_COARSE_WIDTH+15)/16; DispatchSizeY=(GRAD_COARSE_HEIGHT+15)/16; DispatchSizeZ=1; GenerateMipMaps=false; }
    pass Gradient_GlobalUpdate_10 { ComputeShader=CS_MGUpdateAB<16,16,1>; DispatchSizeX=(GRAD_COARSE_WIDTH+15)/16; DispatchSizeY=(GRAD_COARSE_HEIGHT+15)/16; DispatchSizeZ=1; GenerateMipMaps=false; }
    pass Gradient_GlobalLinear_11 { ComputeShader=CS_MGLinearB<16,16,1>; DispatchSizeX=(GRAD_COARSE_WIDTH+15)/16; DispatchSizeY=(GRAD_COARSE_HEIGHT+15)/16; DispatchSizeZ=1; GenerateMipMaps=false; }
    pass Gradient_GlobalUpdate_11 { ComputeShader=CS_MGUpdateBA<16,16,1>; DispatchSizeX=(GRAD_COARSE_WIDTH+15)/16; DispatchSizeY=(GRAD_COARSE_HEIGHT+15)/16; DispatchSizeZ=1; GenerateMipMaps=false; }
    pass Gradient_GlobalLinear_12 { ComputeShader=CS_MGLinearA<16,16,1>; DispatchSizeX=(GRAD_COARSE_WIDTH+15)/16; DispatchSizeY=(GRAD_COARSE_HEIGHT+15)/16; DispatchSizeZ=1; GenerateMipMaps=false; }
    pass Gradient_GlobalUpdate_12 { ComputeShader=CS_MGUpdateAB<16,16,1>; DispatchSizeX=(GRAD_COARSE_WIDTH+15)/16; DispatchSizeY=(GRAD_COARSE_HEIGHT+15)/16; DispatchSizeZ=1; GenerateMipMaps=false; }
    pass Gradient_GlobalLinear_13 { ComputeShader=CS_MGLinearB<16,16,1>; DispatchSizeX=(GRAD_COARSE_WIDTH+15)/16; DispatchSizeY=(GRAD_COARSE_HEIGHT+15)/16; DispatchSizeZ=1; GenerateMipMaps=false; }
    pass Gradient_GlobalUpdate_13 { ComputeShader=CS_MGUpdateBA<16,16,1>; DispatchSizeX=(GRAD_COARSE_WIDTH+15)/16; DispatchSizeY=(GRAD_COARSE_HEIGHT+15)/16; DispatchSizeZ=1; GenerateMipMaps=false; }
    pass Gradient_GlobalLinear_14 { ComputeShader=CS_MGLinearA<16,16,1>; DispatchSizeX=(GRAD_COARSE_WIDTH+15)/16; DispatchSizeY=(GRAD_COARSE_HEIGHT+15)/16; DispatchSizeZ=1; GenerateMipMaps=false; }
    pass Gradient_GlobalUpdate_14 { ComputeShader=CS_MGUpdateAB<16,16,1>; DispatchSizeX=(GRAD_COARSE_WIDTH+15)/16; DispatchSizeY=(GRAD_COARSE_HEIGHT+15)/16; DispatchSizeZ=1; GenerateMipMaps=false; }
    pass Gradient_GlobalLinear_15 { ComputeShader=CS_MGLinearB<16,16,1>; DispatchSizeX=(GRAD_COARSE_WIDTH+15)/16; DispatchSizeY=(GRAD_COARSE_HEIGHT+15)/16; DispatchSizeZ=1; GenerateMipMaps=false; }
    pass Gradient_GlobalUpdate_15 { ComputeShader=CS_MGUpdateBA<16,16,1>; DispatchSizeX=(GRAD_COARSE_WIDTH+15)/16; DispatchSizeY=(GRAD_COARSE_HEIGHT+15)/16; DispatchSizeZ=1; GenerateMipMaps=false; }

    pass Main_Boost
    {
        VertexShader = VS_MainPass;
        PixelShader = PS_MainPass;
    }
#else
    pass SDR_OSD_Bypass
    {
        VertexShader = VS_SDR_OSD;
        PixelShader = PS_SDR_OSD;
        BlendEnable = true;
        SrcBlend = ONE;
        DestBlend = INVSRCALPHA;
        SrcBlendAlpha = ZERO;
        DestBlendAlpha = ONE;
    }
#endif
}
