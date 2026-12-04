#!/usr/bin/env python3
"""
Automated Mathematical HDR Human Visual System (HVS) Sharpening Validation Benchmark.

Evaluates any HDR sharpening algorithm across 16 calibrated 2D BT.2020 PQ HDR scenes
and intensities I in {0.0, 0.5, 1.0, 1.5, 2.0}, measuring:
  - Optical MTF / TAA / DLSS / motion-pan deblurring & 0/45-deg isotropy
  - Barten (1999) + ColorVideoVDP (2024) multi-scale perceptual halo visibility
  - Backlit palm canopy linear-nit overshoot & energy conservation
  - Bright-on-dark emissive clarity (Cyberpunk vivid & white-core HDR neons + CIE glare)
  - Smooth shading ramp / Mach-band / cartoon-outline bias (dark forest, skin, sky)
  - Dark forest shadow denoiser grit post-EOTF-Boost (mesopic Barten JND gain)
  - 10-bit sky banding safety, OLED pure-black floor, ITU-R BT.2124 Delta-E ITP chroma
  - 1-px firefly & crisp HUD/text ringing safety, and high-intensity scaling stability

Pure Python 3 stdlib — zero external dependencies. Runs in ~5-10 seconds.

Usage:
    python3 tools/hvs_sharpen_bench/run_benchmark.py
    python3 tools/hvs_sharpen_bench/run_benchmark.py --models main_fast9 perceptual_fast9 hq10_pruned amd_cas_pq
    python3 tools/hvs_sharpen_bench/run_benchmark.py --json report.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from typing import Any

from hvs_model import (
    apply_eotf_boost_sim,
    barten_csf,
    blur2d,
    clamp,
    compute_sqri_jnd,
    delta_e_itp,
    hvs_vdp_compare,
    jnd_per_pq_step,
    luma2020_pq,
    nits_to_pq,
    pq_to_nits,
    sat,
)
from sharpeners import ImgRGB, SHARPENERS, SharpenerFn


# ---------------------------------------------------------------------------
# Linear-Light HDR Scene Construction & Optical Blur Helpers
# ---------------------------------------------------------------------------

def _make_rgb_pq(r_nits: float, g_nits: float, b_nits: float) -> tuple[float, float, float]:
    return (nits_to_pq(max(r_nits, 0.0)), nits_to_pq(max(g_nits, 0.0)), nits_to_pq(max(b_nits, 0.0)))


def _blur_rgb_linear(img_pq: ImgRGB, sigma: float) -> ImgRGB:
    """Apply physically accurate optical Gaussian blur in linear HDR light, then re-encode PQ."""
    H, W = len(img_pq), len(img_pq[0])
    r = [[pq_to_nits(img_pq[y][x][0]) for x in range(W)] for y in range(H)]
    g = [[pq_to_nits(img_pq[y][x][1]) for x in range(W)] for y in range(H)]
    b = [[pq_to_nits(img_pq[y][x][2]) for x in range(W)] for y in range(H)]
    rb, gb, bb = blur2d(r, sigma), blur2d(g, sigma), blur2d(b, sigma)
    return [[(nits_to_pq(rb[y][x]), nits_to_pq(gb[y][x]), nits_to_pq(bb[y][x])) for x in range(W)] for y in range(H)]


def _motion_blur_rgb_linear(img_pq: ImgRGB, half_len: int = 2) -> ImgRGB:
    """Apply 1D horizontal linear-light camera-pan motion blur (width = 2*half_len + 1)."""
    H, W = len(img_pq), len(img_pq[0])
    w_norm = 1.0 / (2 * half_len + 1)
    out: ImgRGB = [[(0.0, 0.0, 0.0)] * W for _ in range(H)]
    for y in range(H):
        rl = [pq_to_nits(img_pq[y][x][0]) for x in range(W)]
        gl = [pq_to_nits(img_pq[y][x][1]) for x in range(W)]
        bl = [pq_to_nits(img_pq[y][x][2]) for x in range(W)]
        for x in range(W):
            sr = sg = sb = 0.0
            for dx in range(-half_len, half_len + 1):
                xx = max(0, min(W - 1, x + dx))
                sr += rl[xx]
                sg += gl[xx]
                sb += bl[xx]
            out[y][x] = (nits_to_pq(sr * w_norm), nits_to_pq(sg * w_norm), nits_to_pq(sb * w_norm))
    return out


def _luma_mae(a: ImgRGB, b: ImgRGB, margin: int = 4) -> float:
    H, W = len(a), len(a[0])
    s = 0.0
    n = 0
    for y in range(margin, H - margin):
        for x in range(margin, W - margin):
            s += abs(luma2020_pq(a[y][x]) - luma2020_pq(b[y][x]))
            n += 1
    return s / max(n, 1)


def _luma_grad_energy(img: ImgRGB, margin: int = 4) -> float:
    """L2 RMS spatial gradient energy (avoids L1 telescoping invariance on monotonic edges)."""
    H, W = len(img), len(img[0])
    s = 0.0
    n = 0
    for y in range(margin, H - margin):
        for x in range(margin, W - margin):
            c = luma2020_pq(img[y][x])
            gx = luma2020_pq(img[y][x + 1]) - c
            gy = luma2020_pq(img[y + 1][x]) - c
            s += 0.5 * (gx * gx + gy * gy)
            n += 1
    return math.sqrt(s / max(n, 1))


# ---------------------------------------------------------------------------
# Calibrated 2D HDR Test Scene Generators (36x36 for fast, thorough evaluation)
# ---------------------------------------------------------------------------

def build_scenes() -> dict[str, Any]:
    N = 36
    rng = random.Random(2026)

    # 1. TAA Multi-Frequency Midtone Texture (30-120 nits, blurred sigma=0.95)
    gt_taa: ImgRGB = [[(0.0, 0.0, 0.0)] * N for _ in range(N)]
    for y in range(N):
        for x in range(N):
            # Multi-frequency isotropic texture (0.14..0.38 cyc/px)
            w1 = math.sin(2.0 * math.pi * (0.16 * x + 0.07 * y))
            w2 = math.cos(2.0 * math.pi * (0.28 * y - 0.14 * x))
            w3 = math.sin(2.0 * math.pi * (0.36 * x + 0.31 * y))
            L = 65.0 * math.exp(0.32 * w1 + 0.24 * w2 + 0.18 * w3)
            gt_taa[y][x] = _make_rgb_pq(L * 1.05, L * 0.98, L * 0.92)
    in_taa = _blur_rgb_linear(gt_taa, 0.95)

    # 2. DLSS Fine Micro-Detail across 3 luminance bands (dark 3 nits, mid 65 nits, bright 260 nits)
    gt_micro: ImgRGB = [[(0.0, 0.0, 0.0)] * N for _ in range(N)]
    for y in range(N):
        base_nits = 3.0 if y < N // 3 else (65.0 if y < (2 * N) // 3 else 260.0)
        for x in range(N):
            # Subtle realistic micro-detail (~+/-0.018 PQ)
            m = 0.018 * (math.sin(1.9 * x + 0.7 * y) * math.cos(1.7 * y - 0.5 * x))
            pq = clamp(nits_to_pq(base_nits) + m, 0.05, 0.90)
            gt_micro[y][x] = (pq, pq, pq)
    in_micro = _blur_rgb_linear(gt_micro, 0.85)

    # 3. Camera-Pan Horizontal Motion Smear (5-tap horizontal motion blur on vertical structures)
    gt_motion: ImgRGB = [[(0.0, 0.0, 0.0)] * N for _ in range(N)]
    for y in range(N):
        for x in range(N):
            # Textured vertical bars / architectural details (25-110 nits)
            base = 35.0 + 60.0 * (1.0 if ((x // 4) % 2 == 0) else 0.0)
            tex = 1.0 + 0.18 * math.sin(1.4 * x) * math.cos(1.1 * y)
            L = base * tex
            gt_motion[y][x] = _make_rgb_pq(L * 1.02, L, L * 0.95)
    in_motion = _motion_blur_rgb_linear(gt_motion, half_len=2)

    # 4. Isotropy: 0-deg vertical edge vs 45-deg diagonal edge (30 <-> 100 nits, blurred)
    gt_iso0: ImgRGB = [[_make_rgb_pq(30.0, 30.0, 30.0) if x < N // 2 else _make_rgb_pq(100.0, 100.0, 100.0) for x in range(N)] for y in range(N)]
    gt_iso45: ImgRGB = [[_make_rgb_pq(30.0, 30.0, 30.0) if (x + y) < N else _make_rgb_pq(100.0, 100.0, 100.0) for x in range(N)] for y in range(N)]
    in_iso0 = _blur_rgb_linear(gt_iso0, 0.95)
    in_iso45 = _blur_rgb_linear(gt_iso45, 0.95)

    # 5. Dark Object on Bright Clear/Overcast Sky (roof/tower 12 nits vs pale blue sky 220 nits)
    gt_sky: ImgRGB = [[(0.0, 0.0, 0.0)] * N for _ in range(N)]
    sky_c = _make_rgb_pq(195.0, 222.0, 265.0)
    roof_c = _make_rgb_pq(12.0, 13.0, 14.0)
    for y in range(N):
        for x in range(N):
            # Angled roofline + vertical chimney silhouette
            in_roof = (y > N // 2 + (x - N // 2) * 0.35) or (11 <= x <= 16 and y > 8)
            gt_sky[y][x] = roof_c if in_roof else sky_c
    in_sky = _blur_rgb_linear(gt_sky, 0.80)

    # 6. Thin 1.5-px Dark Wire / Branch on Bright 250-nit Overcast Sky
    gt_wire: ImgRGB = [[(0.0, 0.0, 0.0)] * N for _ in range(N)]
    overcast_c = _make_rgb_pq(250.0, 252.0, 255.0)
    wire_c = _make_rgb_pq(10.0, 10.0, 10.0)
    for y in range(N):
        for x in range(N):
            dist = abs((y - 18.0) - 0.3 * (x - 18.0))
            gt_wire[y][x] = wire_c if dist < 0.85 else overcast_c
    in_wire = _blur_rgb_linear(gt_wire, 0.75)

    # 7. Backlit Palm Canopy (dark fronds 5 nits against bright 244-nit sky, blurred)
    gt_palm: ImgRGB = [[(0.0, 0.0, 0.0)] * N for _ in range(N)]
    palm_sky = _make_rgb_pq(235.0, 244.0, 260.0)
    frond_c = _make_rgb_pq(4.5, 6.2, 3.8)
    for y in range(N):
        for x in range(N):
            is_frond = (
                abs((x - 18) - 0.65 * (y - 18)) < 1.25
                or abs((x - 18) + 0.75 * (y - 18)) < 1.25
                or (y > 14 and ((x + y) % 5 == 0))
                or (x > 16 and ((2 * x - y) % 6 == 0))
            )
            gt_palm[y][x] = frond_c if is_frond else palm_sky
    in_palm = _blur_rgb_linear(gt_palm, 0.90)

    # 8. Cyberpunk Vivid HDR Neons on Dark Night Street (cyan/magenta/red 400-1100 nits on 1.5-nit night)
    gt_neon_v: ImgRGB = [[(0.0, 0.0, 0.0)] * N for _ in range(N)]
    night_bg = _make_rgb_pq(1.2, 1.4, 2.0)
    cyan_neon = _make_rgb_pq(35.0, 520.0, 780.0)
    mag_neon = _make_rgb_pq(720.0, 28.0, 480.0)
    for y in range(N):
        for x in range(N):
            # Vertical cyan tube (width 2) + horizontal magenta sign bar (height 4) + letter stroke
            if 9 <= x <= 10 and 6 <= y <= 29:
                gt_neon_v[y][x] = cyan_neon
            elif 18 <= x <= 28 and 11 <= y <= 15:
                gt_neon_v[y][x] = mag_neon
            elif 20 <= x <= 26 and 21 <= y <= 22:
                gt_neon_v[y][x] = cyan_neon
            else:
                gt_neon_v[y][x] = night_bg
    # Realistic slight TAA blur + subtle optical bloom halo around neons
    in_neon_v = _blur_rgb_linear(gt_neon_v, 0.95)

    # 9. Cyberpunk White-Core Bloomed HDR Neon Tubes on Dark Night (core 600 nits, bloom 45 nits, night 1.5 nits)
    gt_neon_w: ImgRGB = [[(0.0, 0.0, 0.0)] * N for _ in range(N)]
    white_core = _make_rgb_pq(600.0, 620.0, 650.0)
    for y in range(N):
        for x in range(N):
            d_tube = min(abs(x - 12.0), abs(y - 22.0))
            if d_tube <= 0.9:
                gt_neon_w[y][x] = white_core
            else:
                bloom = 1.5 + 55.0 * math.exp(-0.22 * d_tube * d_tube)
                gt_neon_w[y][x] = _make_rgb_pq(bloom * 0.9, bloom * 1.0, bloom * 1.15)
    in_neon_w = _blur_rgb_linear(gt_neon_w, 0.90)

    # 10. Dark Forest Shading Ramps (smooth cylindrical tree bark / foliage shading 0.5-10 nits, PQ 0.12-0.30)
    # Ground truth IS already smooth — sharpening must NOT crush ramps or create Mach bands!
    in_forest_ramp: ImgRGB = [[(0.0, 0.0, 0.0)] * N for _ in range(N)]
    for y in range(N):
        for x in range(N):
            # Smooth linear ramp in top half, curved cylindrical shading in bottom half
            if y < N // 2:
                t = x / float(N - 1)
                pq = 0.12 + 0.18 * t
            else:
                # Smooth cosine cylinder (2 cylinders across width)
                pq = 0.14 + 0.15 * (0.5 + 0.5 * math.cos(2.0 * math.pi * (x / 18.0)))
            in_forest_ramp[y][x] = (pq * 0.95, pq * 1.02, pq * 0.90)

    # 11. Smooth Skin & Bright Sky Gradients (portrait midtone 30-130 nits + bright sky 150-400 nits)
    in_skin_sky: ImgRGB = [[(0.0, 0.0, 0.0)] * N for _ in range(N)]
    for y in range(N):
        for x in range(N):
            t = x / float(N - 1)
            if y < N // 2:
                # Smooth warm skin shading (PQ 0.36..0.52)
                base = 0.36 + 0.16 * (0.5 - 0.5 * math.cos(math.pi * t))
                in_skin_sky[y][x] = (base * 1.06, base * 0.97, base * 0.89)
            else:
                # Smooth bright sky gradient (PQ 0.52..0.68)
                base = 0.52 + 0.16 * t
                in_skin_sky[y][x] = (base * 0.96, base * 1.00, base * 1.04)

    # 12. Dark Forest Shadow Noise (RT/TAA denoiser grain +/-0.010 PQ on 1.5-6 nit dark forest!)
    clean_dark: ImgRGB = [[(0.0, 0.0, 0.0)] * N for _ in range(N)]
    noisy_dark: ImgRGB = [[(0.0, 0.0, 0.0)] * N for _ in range(N)]
    for y in range(N):
        for x in range(N):
            base_pq = 0.17 + 0.06 * (0.5 + 0.5 * math.sin(0.25 * x) * math.cos(0.22 * y))
            clean_dark[y][x] = (base_pq * 0.92, base_pq * 1.03, base_pq * 0.88)
            noise = rng.gauss(0.0, 0.008)
            noisy_dark[y][x] = (
                sat(base_pq * 0.92 + noise),
                sat(base_pq * 1.03 + noise),
                sat(base_pq * 0.88 + noise),
            )

    # 13. 10-bit Sky & Fog Banding (pure 1-LSB and 2-LSB PQ steps at 0.15, 0.45, 0.65 PQ)
    in_banding: ImgRGB = [[(0.0, 0.0, 0.0)] * N for _ in range(N)]
    lsb = 1.0 / 1023.0
    for y in range(N):
        if y < N // 3:
            base, step_sz = 0.15, lsb
        elif y < (2 * N) // 3:
            base, step_sz = 0.45, 2.0 * lsb
        else:
            base, step_sz = 0.65, 2.0 * lsb
        for x in range(N):
            val = base + (x // 5) * step_sz
            in_banding[y][x] = (val, val, val)

    # 14. OLED Pure-Black Floor & Vivid Color Patches (for Delta-E ITP chroma & pure-black leak)
    in_oled_chroma: ImgRGB = [[(0.0, 0.0, 0.0)] * N for _ in range(N)]
    swatches = [
        (0.0, 0.0, 0.0),          # pure OLED black
        (0.62, 0.0, 0.0),         # pure saturated red (G=B=0 OLED subpixels!)
        (0.0, 0.58, 0.64),        # pure cyan (R=0!)
        (0.65, 0.14, 0.55),       # cyberpunk magenta
        (0.52, 0.42, 0.35),       # warm skin tone
        (0.20, 0.32, 0.16),       # forest green
    ]
    for y in range(N):
        for x in range(N):
            idx = (y // 12) * 2 + (x // 18)
            base_c = swatches[min(idx, len(swatches) - 1)]
            # Add small texture ripple on non-black swatches so sharpeners actually fire
            if idx == 0:
                in_oled_chroma[y][x] = base_c
            else:
                rip = 0.015 * math.sin(1.8 * x) * math.cos(1.8 * y)
                in_oled_chroma[y][x] = tuple(sat(ch + rip) if ch > 0.0 else 0.0 for ch in base_c)  # type: ignore[assignment]

    # 15. 1-px Fireflies & Crisp 1-px/2-px HUD Text
    in_ff_hud: ImgRGB = [[(0.32, 0.32, 0.32)] * N for _ in range(N)]
    # Bright & dark 1-px specular fireflies in top half
    in_ff_hud[8][10] = (0.58, 0.58, 0.58)
    in_ff_hud[8][22] = (0.72, 0.72, 0.72)
    in_ff_hud[13][16] = (0.10, 0.10, 0.10)
    # Crisp 1-px & 2-px HUD white strokes on dark HUD plate (bottom half)
    for y in range(18, N):
        for x in range(N):
            in_ff_hud[y][x] = (0.06, 0.06, 0.06)
    for y in range(21, 31):
        in_ff_hud[y][10] = (0.75, 0.75, 0.75)  # 1-px vertical stroke
        in_ff_hud[y][18] = (0.75, 0.75, 0.75)  # 2-px stroke
        in_ff_hud[y][19] = (0.75, 0.75, 0.75)
    for x in range(10, 15):
        in_ff_hud[21][x] = (0.75, 0.75, 0.75)
        in_ff_hud[26][x] = (0.75, 0.75, 0.75)

    # 17. Thin 1-px Bright & Dark Lines (hair/grass/neon filament — distinct from isolated 1-px dot firefly!)
    gt_lines: ImgRGB = [[_make_rgb_pq(15.0, 16.0, 18.0)] * N for _ in range(N)]
    bright_line = _make_rgb_pq(180.0, 210.0, 240.0)
    dark_line = _make_rgb_pq(1.5, 1.6, 1.8)
    mid_bg = _make_rgb_pq(60.0, 62.0, 60.0)
    for y in range(N):
        for x in range(N):
            if y >= N // 2:
                gt_lines[y][x] = mid_bg
            if y < N // 2 and (x == 10 or abs(x - y - 10) < 0.75):
                gt_lines[y][x] = bright_line
            elif y >= N // 2 and (x == 10 or x == 24):
                gt_lines[y][x] = dark_line
    in_lines = _blur_rgb_linear(gt_lines, 0.75)

    # 18. High-Contrast Blurred Cyberpunk Neon Boundary (1.0 nit wall -> 850 nit neon, dPQ ~= 0.58)
    gt_hc_neon: ImgRGB = [[_make_rgb_pq(1.0, 1.1, 1.5)] * N for _ in range(N)]
    hc_pink = _make_rgb_pq(850.0, 45.0, 520.0)
    for y in range(N):
        for x in range(N):
            if 12 <= x <= 24 and 8 <= y <= 28:
                gt_hc_neon[y][x] = hc_pink
    in_hc_neon = _blur_rgb_linear(gt_hc_neon, 1.05)

    # 19. Mixed Scene: Textured Dark Tree Trunk Next to Bright 240-nit Sky (must preserve bark detail without sky halo)
    gt_mixed: ImgRGB = [[(0.0, 0.0, 0.0)] * N for _ in range(N)]
    for y in range(N):
        for x in range(N):
            if x < N // 2:
                # Textured tree bark (8..22 nits) right up to sky boundary
                bark = 14.0 * math.exp(0.28 * math.sin(1.6 * x + 0.4 * y) * math.cos(1.3 * y))
                gt_mixed[y][x] = _make_rgb_pq(bark * 1.1, bark * 0.95, bark * 0.8)
            else:
                gt_mixed[y][x] = sky_c
    in_mixed = _blur_rgb_linear(gt_mixed, 0.85)

    # 20. Alpha-to-Coverage Foliage Checkerboard Dither (anti-shimmer / anti-moire guard)
    in_checker: ImgRGB = [[(0.0, 0.0, 0.0)] * N for _ in range(N)]
    for y in range(N):
        for x in range(N):
            base_pq = 0.35 + (0.035 if ((x + y) % 2 == 0) else -0.035)
            in_checker[y][x] = (base_pq * 0.9, base_pq * 1.05, base_pq * 0.85)

    # 21. Native 4K Natural Micro-Texture (unblurred stone/fabric/foliage detail, 20-120 nits)
    # Measures real-world perceived sharpness pop (Barten SQRI JNDs) & slider headroom (I=0.5..2.0)
    in_native4k: ImgRGB = [[(0.0, 0.0, 0.0)] * N for _ in range(N)]
    for y in range(N):
        for x in range(N):
            t1 = math.sin(2.0 * math.pi * (0.21 * x + 0.13 * y))
            t2 = math.cos(2.0 * math.pi * (0.31 * y - 0.19 * x))
            t3 = math.sin(2.0 * math.pi * (0.09 * x - 0.11 * y))
            L = 55.0 * math.exp(0.16 * t1 + 0.11 * t2 + 0.25 * t3)
            in_native4k[y][x] = _make_rgb_pq(L * 1.04, L, L * 0.94)

    # 22. Sub-Pixel Anti-Aliased Shallow & Diagonal Edges (exact 8x8 = 64x SSAA at 16, 24, and 42 deg)
    # Top: midtone 16-deg (25->160 nits), Mid: HDR 24-deg (4->450 nits), Bot: HDR 42-deg (5->350 nits)
    # Sharpeners must NOT crush sub-pixel AA coverage into 0-px binary staircases (aliasing/jaggies)!
    in_aa_edges: ImgRGB = [[(0.0, 0.0, 0.0)] * N for _ in range(N)]
    for y in range(N):
        for x in range(N):
            acc = 0.0
            for sy in range(8):
                py = y + (sy + 0.5) / 8.0
                for sx in range(8):
                    px = x + (sx + 0.5) / 8.0
                    if y < 12:
                        acc += 160.0 if ((py - 6.0) > 0.287 * (px - 18.0)) else 25.0
                    elif y < 24:
                        acc += 450.0 if ((py - 18.0) > 0.445 * (px - 18.0)) else 4.0
                    else:
                        acc += 350.0 if ((py - 30.0) > 0.900 * (px - 18.0)) else 5.0
            pq = nits_to_pq(acc / 64.0)
            in_aa_edges[y][x] = (pq, pq, pq)
    in_aa_soft = _blur_rgb_linear(in_aa_edges, 0.65)

    # 23. High-Contrast, Bright Sunlit & Midtone Gravel Textures (Linear-photon DC energy & single-pixel stability)
    in_hc_tex: ImgRGB = [[(0.0, 0.0, 0.0)] * N for _ in range(N)]
    in_br_tex: ImgRGB = [[(0.0, 0.0, 0.0)] * N for _ in range(N)]
    in_gr_tex: ImgRGB = [[(0.0, 0.0, 0.0)] * N for _ in range(N)]
    for y in range(N):
        for x in range(N):
            w = 0.5 * math.sin(1.2 * x + 0.5 * y) + 0.5 * math.cos(1.1 * y - 0.6 * x)
            wg = (
                0.45 * math.sin(1.7 * x + 0.9 * y)
                + 0.35 * math.cos(1.5 * y - 1.2 * x)
                + 0.20 * math.sin(2.4 * x - 2.1 * y)
            )
            L_hc = 45.0 * math.exp(1.25 * w)    # ~12..160 nits
            L_br = 220.0 * math.exp(0.45 * w)   # ~140..345 nits
            L_gr = 32.0 * math.exp(0.85 * wg)   # ~14..75 nits (Cyberpunk gravel/dirt ground!)
            in_hc_tex[y][x] = _make_rgb_pq(L_hc, L_hc, L_hc)
            in_br_tex[y][x] = _make_rgb_pq(L_br, L_br, L_br)
            in_gr_tex[y][x] = _make_rgb_pq(L_gr * 1.12, L_gr * 0.98, L_gr * 0.72)

    base_sqri = {
        "taa": compute_sqri_jnd(in_taa),
        "micro": compute_sqri_jnd(in_micro),
        "motion": compute_sqri_jnd(in_motion),
        "mixed": compute_sqri_jnd(in_mixed),
        "neon_v": compute_sqri_jnd(in_neon_v),
        "native4k": compute_sqri_jnd(in_native4k),
    }

    return {
        "taa": (in_taa, gt_taa),
        "micro": (in_micro, gt_micro),
        "motion": (in_motion, gt_motion),
        "iso0": (in_iso0, gt_iso0),
        "iso45": (in_iso45, gt_iso45),
        "sky": (in_sky, gt_sky, sky_c),
        "wire": (in_wire, gt_wire, overcast_c),
        "palm": (in_palm, gt_palm, palm_sky),
        "neon_v": (in_neon_v, gt_neon_v),
        "neon_w": (in_neon_w, gt_neon_w),
        "forest_ramp": in_forest_ramp,
        "skin_sky": in_skin_sky,
        "dark_noise": (noisy_dark, clean_dark),
        "banding": in_banding,
        "oled_chroma": in_oled_chroma,
        "ff_hud": in_ff_hud,
        "lines": (in_lines, gt_lines),
        "hc_neon": (in_hc_neon, gt_hc_neon),
        "mixed": (in_mixed, gt_mixed, sky_c),
        "checker": in_checker,
        "native4k": in_native4k,
        "aa_edges": (in_aa_edges, in_aa_soft),
        "energy_tex": (in_hc_tex, in_br_tex, in_gr_tex),
        "base_sqri": base_sqri,
    }


# ---------------------------------------------------------------------------
# Per-Model Evaluation Across All 16 Scenarios & Intensities I in {0, 0.5, 1, 1.5, 2}
# ---------------------------------------------------------------------------

def evaluate_model(name: str, fn: SharpenerFn, scenes: dict[str, Any]) -> dict[str, Any]:
    # 0. Exact zero-at-I=0 check
    in_taa, gt_taa = scenes["taa"]
    out_i0 = fn(in_taa, 0.0)
    i0_max_err = max(
        abs(out_i0[y][x][c] - in_taa[y][x][c])
        for y in range(len(in_taa))
        for x in range(len(in_taa[0]))
        for c in range(3)
    )

    # 1. TAA MTF Deblur (I=1.0 and I=1.5)
    in_taa_mae = _luma_mae(in_taa, gt_taa)
    taa_vdp_in = hvs_vdp_compare(in_taa, gt_taa)["vdp_mean"]
    out_taa_10 = fn(in_taa, 1.0)
    out_taa_15 = fn(in_taa, 1.5)
    taa_mae_gain_10 = (1.0 - _luma_mae(out_taa_10, gt_taa) / max(in_taa_mae, 1e-9)) * 100.0
    taa_vdp_gain_10 = (1.0 - hvs_vdp_compare(out_taa_10, gt_taa)["vdp_mean"] / max(taa_vdp_in, 1e-9)) * 100.0
    taa_vdp_gain_15 = (1.0 - hvs_vdp_compare(out_taa_15, gt_taa)["vdp_mean"] / max(taa_vdp_in, 1e-9)) * 100.0

    # 2. DLSS Micro-Detail Recovery across dark/mid/bright (I=1.0 & I=1.5)
    in_mic, gt_mic = scenes["micro"]
    in_mic_mae = _luma_mae(in_mic, gt_mic)
    out_mic_10 = fn(in_mic, 1.0)
    out_mic_15 = fn(in_mic, 1.5)
    micro_gain_10 = (1.0 - _luma_mae(out_mic_10, gt_mic) / max(in_mic_mae, 1e-9)) * 100.0
    micro_gain_15 = (1.0 - _luma_mae(out_mic_15, gt_mic) / max(in_mic_mae, 1e-9)) * 100.0

    # 3. Camera-Pan Motion Smear Recovery (I=1.5 & I=2.0)
    in_mot, gt_mot = scenes["motion"]
    in_mot_mae = _luma_mae(in_mot, gt_mot)
    mot_gain_15 = (1.0 - _luma_mae(fn(in_mot, 1.5), gt_mot) / max(in_mot_mae, 1e-9)) * 100.0
    mot_gain_20 = (1.0 - _luma_mae(fn(in_mot, 2.0), gt_mot) / max(in_mot_mae, 1e-9)) * 100.0

    # 4. 0-deg vs 45-deg Rotational Isotropy (I=1.0, measured via MAE deblurring gain!)
    in_i0, gt_i0 = scenes["iso0"]
    in_i45, gt_i45 = scenes["iso45"]
    g0_gain = max(0.0, 1.0 - _luma_mae(fn(in_i0, 1.0), gt_i0) / max(_luma_mae(in_i0, gt_i0), 1e-9))
    g45_gain = max(0.0, 1.0 - _luma_mae(fn(in_i45, 1.0), gt_i45) / max(_luma_mae(in_i45, gt_i45), 1e-9))
    isotropy_ratio = (min(g0_gain, g45_gain) / max(g0_gain, g45_gain, 1e-9)) if max(g0_gain, g45_gain) > 0.01 else 1.0

    # 5 & 6. Dark-on-Bright Sky & Thin Wire Halo Visibility (I=1.0 and I=2.0, post-EOTF-Boost 1.4x!)
    in_sky, gt_sky, sky_c = scenes["sky"]
    sky_pq = luma2020_pq(sky_c)
    sky_halo_ov_10 = sky_halo_ov_20 = 0.0
    sky_halo_vdp_20 = 0.0
    for inten in (1.0, 2.0):
        out_s = fn(in_sky, inten)
        # Measure max bright overshoot above sky_pq AND dark-rim undershoot below roof
        ov_max = 0.0
        for y in range(4, len(in_sky) - 4):
            for x in range(4, len(in_sky[0]) - 4):
                l_out = luma2020_pq(out_s[y][x])
                l_in = luma2020_pq(in_sky[y][x])
                if l_out > sky_pq:
                    ov_max = max(ov_max, l_out - sky_pq)
                # Also detect severe dark-ramp undershoot below local GT roof
                l_gt = luma2020_pq(gt_sky[y][x])
                if l_in > l_gt and l_out < l_gt - 0.005:
                    ov_max = max(ov_max, l_gt - l_out)
        if inten == 1.0:
            sky_halo_ov_10 = ov_max
        else:
            sky_halo_ov_20 = ov_max
            # Evaluate post-EOTF-Boost perceptual halo distortion vs GT
            sky_halo_vdp_20 = hvs_vdp_compare(
                apply_eotf_boost_sim(out_s, 1.4), apply_eotf_boost_sim(gt_sky, 1.4)
            )["vdp_p99"]

    in_wire, gt_wire, overcast_c = scenes["wire"]
    wire_sky_pq = luma2020_pq(overcast_c)
    out_wire_20 = fn(in_wire, 2.0)
    wire_ov_20 = max(
        max(0.0, luma2020_pq(out_wire_20[y][x]) - wire_sky_pq)
        for y in range(4, len(in_wire) - 4)
        for x in range(4, len(in_wire[0]) - 4)
    )

    # 7. Backlit Palm Canopy (244-nit sky, I=1.0 & I=2.0)
    in_palm, gt_palm, palm_sky = scenes["palm"]
    palm_sky_pq = luma2020_pq(palm_sky)
    palm_peak_10 = palm_peak_20 = 0.0
    palm_ov_sum_20 = 0.0
    for inten in (1.0, 2.0):
        out_p = fn(in_palm, inten)
        pk = 0.0
        ovs = 0.0
        for y in range(4, len(in_palm) - 4):
            for x in range(4, len(in_palm[0]) - 4):
                lp = luma2020_pq(out_p[y][x])
                pk = max(pk, pq_to_nits(lp))
                if lp > palm_sky_pq:
                    ovs += lp - palm_sky_pq
        if inten == 1.0:
            palm_peak_10 = pk
        else:
            palm_peak_20 = pk
            palm_ov_sum_20 = ovs

    # 8 & 9. Cyberpunk Night Neons (Vivid & White-Core on Dark Night, I=1.0 & I=1.5)
    in_nv, gt_nv = scenes["neon_v"]
    in_nw, gt_nw = scenes["neon_w"]
    nv_vdp_in = hvs_vdp_compare(in_nv, gt_nv)["vdp_mean"]
    nw_vdp_in = hvs_vdp_compare(in_nw, gt_nw)["vdp_mean"]
    nv_mae_in = _luma_mae(in_nv, gt_nv)
    nw_mae_in = _luma_mae(in_nw, gt_nw)
    out_nv_10, out_nv_15 = fn(in_nv, 1.0), fn(in_nv, 1.5)
    out_nw_10, out_nw_15 = fn(in_nw, 1.0), fn(in_nw, 1.5)
    neon_v_gain_10 = (1.0 - _luma_mae(out_nv_10, gt_nv) / max(nv_mae_in, 1e-9)) * 100.0
    neon_v_vdp_10 = (1.0 - hvs_vdp_compare(out_nv_10, gt_nv)["vdp_mean"] / max(nv_vdp_in, 1e-9)) * 100.0
    neon_w_gain_10 = (1.0 - _luma_mae(out_nw_10, gt_nw) / max(nw_mae_in, 1e-9)) * 100.0
    neon_w_vdp_10 = (1.0 - hvs_vdp_compare(out_nw_10, gt_nw)["vdp_mean"] / max(nw_vdp_in, 1e-9)) * 100.0
    # Neon edge crispness lift (L2 RMS gradient gain on neon boundaries)
    neon_crisp_10 = (
        (_luma_grad_energy(out_nv_10) / max(_luma_grad_energy(in_nv), 1e-9) - 1.0)
        + (_luma_grad_energy(out_nw_10) / max(_luma_grad_energy(in_nw), 1e-9) - 1.0)
    ) * 50.0
    neon_crisp_15 = (
        (_luma_grad_energy(out_nv_15) / max(_luma_grad_energy(in_nv), 1e-9) - 1.0)
        + (_luma_grad_energy(out_nw_15) / max(_luma_grad_energy(in_nw), 1e-9) - 1.0)
    ) * 50.0

    # 10 & 11. Smooth Shading Ramps & Mach Bands (Dark Forest + Skin/Sky at I=1.0 & I=2.0)
    # Exclude the artificial horizontal seam at y=15..20 between the two test halves!
    in_fr = scenes["forest_ramp"]
    in_ss = scenes["skin_sky"]
    out_fr_10, out_fr_20 = fn(in_fr, 1.0), fn(in_fr, 2.0)
    out_ss_20 = fn(in_ss, 2.0)
    ramp_ys = list(range(4, 15)) + list(range(21, len(in_fr) - 4))
    forest_ramp_max_10 = max(
        abs(luma2020_pq(out_fr_10[y][x]) - luma2020_pq(in_fr[y][x]))
        for y in ramp_ys
        for x in range(4, len(in_fr[0]) - 4)
    )
    forest_ramp_max_20 = max(
        abs(luma2020_pq(out_fr_20[y][x]) - luma2020_pq(in_fr[y][x]))
        for y in ramp_ys
        for x in range(4, len(in_fr[0]) - 4)
    )
    skin_sky_ramp_max_20 = max(
        abs(luma2020_pq(out_ss_20[y][x]) - luma2020_pq(in_ss[y][x]))
        for y in ramp_ys
        for x in range(4, len(in_ss[0]) - 4)
    )

    # 12. Dark Forest Shadow Denoiser Noise Grit (Post-EOTF-Boost 1.6x at I=1.0 & I=2.0!)
    noisy_dark, clean_dark = scenes["dark_noise"]
    boost_clean = apply_eotf_boost_sim(clean_dark, 1.6)
    boost_noisy = apply_eotf_boost_sim(noisy_dark, 1.6)
    base_noise_vdp = hvs_vdp_compare(boost_noisy, boost_clean)["vdp_mean"]
    out_dn_10 = apply_eotf_boost_sim(fn(noisy_dark, 1.0), 1.6)
    out_dn_20 = apply_eotf_boost_sim(fn(noisy_dark, 2.0), 1.6)
    shadow_noise_mult_10 = hvs_vdp_compare(out_dn_10, boost_clean)["vdp_mean"] / max(base_noise_vdp, 1e-6)
    shadow_noise_mult_20 = hvs_vdp_compare(out_dn_20, boost_clean)["vdp_mean"] / max(base_noise_vdp, 1e-6)

    # 13. 10-bit Sky & Fog Banding Amplification (I=2.0, excluding horizontal band seams at y=12, 24)
    in_band = scenes["banding"]
    out_band_20 = fn(in_band, 2.0)
    band_ys = list(range(3, 10)) + list(range(14, 22)) + list(range(26, len(in_band) - 3))
    band_in_g = math.sqrt(
        sum((luma2020_pq(in_band[y][x + 1]) - luma2020_pq(in_band[y][x])) ** 2 for y in band_ys for x in range(4, len(in_band[0]) - 4))
    )
    band_out_g = math.sqrt(
        sum((luma2020_pq(out_band_20[y][x + 1]) - luma2020_pq(out_band_20[y][x])) ** 2 for y in band_ys for x in range(4, len(in_band[0]) - 4))
    )
    banding_mult_20 = band_out_g / max(band_in_g, 1e-9)

    # 14. OLED Pure-Black Floor & ITU-R BT.2124 Delta-E ITP Chroma Fidelity (I=2.0, swatch interiors!)
    in_oc = scenes["oled_chroma"]
    out_oc_20 = fn(in_oc, 2.0)
    oled_black_leak = 0.0
    max_de_chroma = 0.0
    max_dhue = 0.0
    oc_ys = list(range(2, 10)) + list(range(14, 22)) + list(range(26, 34))
    oc_xs = list(range(2, 16)) + list(range(20, 34))
    for y in oc_ys:
        for x in oc_xs:
            c_in = in_oc[y][x]
            c_out = out_oc_20[y][x]
            for ch in range(3):
                if c_in[ch] == 0.0:
                    oled_black_leak = max(oled_black_leak, c_out[ch])
            if max(c_in) > 0.1:
                _, _, dec, dh = delta_e_itp(c_in, c_out)
                max_de_chroma = max(max_de_chroma, dec)
                max_dhue = max(max_dhue, dh)

    # 15. 1-px Specular Fireflies & Crisp HUD Text Ringing (I=2.0)
    in_fh = scenes["ff_hud"]
    out_fh_20 = fn(in_fh, 2.0)
    ff_coords = [(8, 10), (8, 22), (13, 16)]
    firefly_max_delta = max(
        abs(luma2020_pq(out_fh_20[y][x]) - luma2020_pq(in_fh[y][x])) for y, x in ff_coords
    )
    # HUD ringing: max deviation from clean 0.06/0.75 binary strokes in bottom half
    hud_ring_max = max(
        abs(luma2020_pq(out_fh_20[y][x]) - luma2020_pq(in_fh[y][x]))
        for y in range(19, len(in_fh) - 2)
        for x in range(3, len(in_fh[0]) - 3)
    )

    # 16. Monotonicity across I = 0.5 -> 1.0 -> 1.5 -> 2.0 on midtone micro-detail
    g_levels = [
        _luma_grad_energy(fn(in_mic, inten)) for inten in (0.5, 1.0, 1.5, 2.0)
    ]
    monotonic_ok = (g_levels[0] <= g_levels[1] + 1e-6) and (g_levels[1] <= g_levels[2] + 1e-6) and (g_levels[2] <= g_levels[3] + 1e-6)

    # 17. Thin 1-px Bright & Dark Lines (hair/grass/neon filaments)
    in_lines, gt_lines = scenes["lines"]
    lines_mae_in = _luma_mae(in_lines, gt_lines)
    out_lines_10 = fn(in_lines, 1.0)
    lines_gain_10 = (1.0 - _luma_mae(out_lines_10, gt_lines) / max(lines_mae_in, 1e-9)) * 100.0

    # 18. High-Contrast Blurred Cyberpunk Neon Boundary (1 -> 850 nits, dPQ ~= 0.58)
    in_hcn, gt_hcn = scenes["hc_neon"]
    hcn_mae_in = _luma_mae(in_hcn, gt_hcn)
    out_hcn_10 = fn(in_hcn, 1.0)
    out_hcn_15 = fn(in_hcn, 1.5)
    hc_neon_gain_10 = (1.0 - _luma_mae(out_hcn_10, gt_hcn) / max(hcn_mae_in, 1e-9)) * 100.0
    hc_neon_gain_15 = (1.0 - _luma_mae(out_hcn_15, gt_hcn) / max(hcn_mae_in, 1e-9)) * 100.0

    # 19. Mixed Bark + Bright Sky (bark texture recovery on left half + zero sky halo on right half)
    in_mix, gt_mix, mix_sky = scenes["mixed"]
    mix_sky_pq = luma2020_pq(mix_sky)
    out_mix_10 = fn(in_mix, 1.0)
    mix_bark_in = sum(abs(luma2020_pq(in_mix[y][x]) - luma2020_pq(gt_mix[y][x])) for y in range(4, len(in_mix) - 4) for x in range(4, len(in_mix[0]) // 2 - 1))
    mix_bark_out = sum(abs(luma2020_pq(out_mix_10[y][x]) - luma2020_pq(gt_mix[y][x])) for y in range(4, len(in_mix) - 4) for x in range(4, len(in_mix[0]) // 2 - 1))
    mixed_bark_gain_10 = (1.0 - mix_bark_out / max(mix_bark_in, 1e-9)) * 100.0
    mixed_sky_ov_10 = max(
        max(0.0, luma2020_pq(out_mix_10[y][x]) - mix_sky_pq)
        for y in range(4, len(in_mix) - 4)
        for x in range(len(in_mix[0]) // 2, len(in_mix[0]) - 4)
    )

    # 20. Alpha-to-Coverage Foliage Checkerboard Dither (anti-shimmer ratio at I=2.0)
    in_chk = scenes["checker"]
    out_chk_20 = fn(in_chk, 2.0)
    checker_mult_20 = _luma_grad_energy(out_chk_20) / max(_luma_grad_energy(in_chk), 1e-9)

    # 21. Human Perceived Sharpness Intensity (Barten SQRI Acutance in JNDs) & Slider Scaling
    base_sqri = scenes["base_sqri"]
    in_nat = scenes["native4k"]
    out_taa_20 = fn(in_taa, 2.0)
    out_mot_10 = fn(in_mot, 1.0)
    out_mot_15 = fn(in_mot, 1.5)
    out_mot_20 = fn(in_mot, 2.0)
    out_nat_05 = fn(in_nat, 0.5)
    out_nat_10 = fn(in_nat, 1.0)
    out_nat_15 = fn(in_nat, 1.5)
    out_nat_20 = fn(in_nat, 2.0)

    dsqri_taa_10 = compute_sqri_jnd(out_taa_10) - base_sqri["taa"]
    dsqri_taa_15 = compute_sqri_jnd(out_taa_15) - base_sqri["taa"]
    dsqri_taa_20 = compute_sqri_jnd(out_taa_20) - base_sqri["taa"]
    dsqri_mic_10 = compute_sqri_jnd(out_mic_10) - base_sqri["micro"]
    dsqri_mot_10 = compute_sqri_jnd(out_mot_10) - base_sqri["motion"]
    dsqri_mot_15 = compute_sqri_jnd(out_mot_15) - base_sqri["motion"]
    dsqri_mot_20 = compute_sqri_jnd(out_mot_20) - base_sqri["motion"]
    dsqri_mix_10 = compute_sqri_jnd(out_mix_10) - base_sqri["mixed"]
    dsqri_nv_10  = compute_sqri_jnd(out_nv_10)  - base_sqri["neon_v"]
    dsqri_nat_05 = compute_sqri_jnd(out_nat_05) - base_sqri["native4k"]
    dsqri_nat_10 = compute_sqri_jnd(out_nat_10) - base_sqri["native4k"]
    dsqri_nat_15 = compute_sqri_jnd(out_nat_15) - base_sqri["native4k"]
    dsqri_nat_20 = compute_sqri_jnd(out_nat_20) - base_sqri["native4k"]

    sqri_mean_10 = (
        dsqri_taa_10 + dsqri_mic_10 + dsqri_mot_10 + dsqri_mix_10 + dsqri_nv_10 + dsqri_nat_10
    ) / 6.0
    # Slider responsiveness: mean perceived sharpness growth from I=1.0 -> 1.5 (Motion Boost) & I=1.0 -> 2.0
    if min(dsqri_taa_10, dsqri_mot_10, dsqri_nat_10) > 0.15:
        sqri_scale_15 = (
            dsqri_taa_15 / dsqri_taa_10 + dsqri_mot_15 / dsqri_mot_10 + dsqri_nat_15 / dsqri_nat_10
        ) / 3.0
        sqri_scale_20 = (
            dsqri_taa_20 / dsqri_taa_10 + dsqri_mot_20 / dsqri_mot_10 + dsqri_nat_20 / dsqri_nat_10
        ) / 3.0
    else:
        sqri_scale_15 = 0.0
        sqri_scale_20 = 0.0

    # 22. Sub-Pixel Anti-Aliasing Preservation (clean 64x SSAA 16/24/42-deg edges + soft TAA edge recovery)
    in_aa, in_aa_soft = scenes["aa_edges"]
    out_aa_10 = fn(in_aa, 1.0)
    out_aa_20 = fn(in_aa, 2.0)
    out_aa_soft_10 = fn(in_aa_soft, 1.0)
    aa_ys = list(range(3, 10)) + list(range(14, 22)) + list(range(26, 33))
    aa_max_10 = max(
        abs(luma2020_pq(out_aa_10[y][x]) - luma2020_pq(in_aa[y][x]))
        for y in aa_ys
        for x in range(4, len(in_aa[0]) - 4)
    )
    aa_max_20 = max(
        abs(luma2020_pq(out_aa_20[y][x]) - luma2020_pq(in_aa[y][x]))
        for y in aa_ys
        for x in range(4, len(in_aa[0]) - 4)
    )
    aa_soft_in = sum(abs(luma2020_pq(in_aa_soft[y][x]) - luma2020_pq(in_aa[y][x])) for y in aa_ys for x in range(4, len(in_aa[0]) - 4))
    aa_soft_out = sum(abs(luma2020_pq(out_aa_soft_10[y][x]) - luma2020_pq(in_aa[y][x])) for y in aa_ys for x in range(4, len(in_aa[0]) - 4))
    aa_soft_gain_10 = (1.0 - aa_soft_out / max(aa_soft_in, 1e-9)) * 100.0

    # 23. Scene Brightness Stability & Single-Pixel Linear-Photon Energy Conservation (I=2.0)
    in_hct, in_brt, in_grt = scenes["energy_tex"]
    out_hct_20 = fn(in_hct, 2.0)
    out_brt_20 = fn(in_brt, 2.0)
    out_grt_20 = fn(in_grt, 2.0)
    dc_nits_pct_20 = 0.0
    dc_pq_abs_20 = 0.0
    for inp_e, out_e in ((in_hct, out_hct_20), (in_brt, out_brt_20), (in_grt, out_grt_20)):
        in_n = sum(pq_to_nits(luma2020_pq(inp_e[y][x])) for y in range(4, 32) for x in range(4, 32)) / (28 * 28)
        ou_n = sum(pq_to_nits(luma2020_pq(out_e[y][x])) for y in range(4, 32) for x in range(4, 32)) / (28 * 28)
        # Perceived area brightness = PQ(mean linear photons), NOT mean(PQ(pixel)) (which ignores Jensen convexity!)
        dpq = abs(nits_to_pq(ou_n) - nits_to_pq(in_n))
        dc_pq_abs_20 = max(dc_pq_abs_20, dpq)
        dc_nits_pct_20 = max(dc_nits_pct_20, abs(ou_n / max(in_n, 1e-6) - 1.0) * 100.0)
    # Worst single-pixel linear-nit jump ratio at I=2.0 across high-contrast scenes
    max_px_ratio_20 = 1.0
    for inp_s, out_s in (
        (in_sky, fn(in_sky, 2.0)),
        (in_nv, fn(in_nv, 2.0)),
        (in_hcn, fn(in_hcn, 2.0)),
        (in_oc, out_oc_20),
        (in_palm, fn(in_palm, 2.0)),
    ):
        for y in range(4, 32):
            for x in range(4, 32):
                ni = max(pq_to_nits(luma2020_pq(inp_s[y][x])), 1.0)
                no = max(pq_to_nits(luma2020_pq(out_s[y][x])), 1.0)
                max_px_ratio_20 = max(max_px_ratio_20, no / ni, ni / no)

    # -----------------------------------------------------------------------
    # Normalized 0..100 Pillar Sub-Scores & Hard Perceptual Safety Gates
    # -----------------------------------------------------------------------
    # Pillar 0: Human Perceived Sharpness Intensity (Barten SQRI Acutance + Slider Headroom, 0..100)
    # Measures visible crispness in JNDs (not just GT distance) AND ensures I=1.5/2.0 & Motion Boost
    # deliver genuinely perceptible extra sharpness instead of plateauing at I=0.5-1.0.
    s_sqri_lvl = sat(sqri_mean_10 / 1.80) * 100.0
    s_sqri_s15 = sat((sqri_scale_15 - 1.00) / 0.30) * 100.0
    s_sqri_s20 = sat((sqri_scale_20 - 1.00) / 0.55) * 100.0
    score_acutance = 0.65 * s_sqri_lvl + 0.175 * s_sqri_s15 + 0.175 * s_sqri_s20

    # Pillar 1: Deblur & MTF (0..100)
    s_taa = sat((0.5 * taa_vdp_gain_10 + 0.5 * taa_mae_gain_10) / 35.0) * 100.0
    s_mic = sat((0.5 * micro_gain_10 + 0.5 * micro_gain_15) / 45.0) * 100.0
    s_mot = sat((0.5 * mot_gain_15 + 0.5 * mot_gain_20) / 25.0) * 100.0
    s_lin = sat(lines_gain_10 / 22.0) * 100.0
    s_mix = sat(mixed_bark_gain_10 / 20.0) * 100.0
    s_iso = sat((isotropy_ratio - 0.50) / 0.50) * 100.0
    score_deblur = 0.25 * s_taa + 0.22 * s_mic + 0.18 * s_mot + 0.15 * s_lin + 0.10 * s_mix + 0.10 * s_iso

    # Pillar 2: Dark-on-Bright Halo Control (0..100)
    s_sky10 = sat(1.0 - max(sky_halo_ov_10, mixed_sky_ov_10) / 0.015) * 100.0
    s_sky20 = sat(1.0 - sky_halo_ov_20 / 0.025) * 100.0
    s_wire = sat(1.0 - wire_ov_20 / 0.020) * 100.0
    s_palm = sat(1.0 - max(0.0, palm_peak_20 - 246.0) / 45.0) * 100.0
    score_halo = 0.30 * s_sky10 + 0.30 * s_sky20 + 0.20 * s_wire + 0.20 * s_palm

    # Pillar 3: Bright-on-Dark Emissive / Neon Clarity (0..100)
    s_nv = sat(neon_v_gain_10 / 15.0) * 100.0
    s_nw = sat(neon_w_gain_10 / 18.0) * 100.0
    s_hcn = sat((0.5 * hc_neon_gain_10 + 0.5 * hc_neon_gain_15) / 16.0) * 100.0
    s_nc = sat((0.5 * neon_crisp_10 + 0.5 * neon_crisp_15) / 14.0) * 100.0
    score_neon = 0.25 * s_nv + 0.25 * s_nw + 0.30 * s_hcn + 0.20 * s_nc

    # Pillar 4: Dark Forest Shadows & Smooth Ramps (0..100)
    s_fr10 = sat(1.0 - forest_ramp_max_10 / 0.012) * 100.0
    s_fr20 = sat(1.0 - forest_ramp_max_20 / 0.020) * 100.0
    s_ss20 = sat(1.0 - skin_sky_ramp_max_20 / 0.015) * 100.0
    s_dn10 = sat(1.0 - max(0.0, shadow_noise_mult_10 - 1.05) / 0.65) * 100.0
    s_dn20 = sat(1.0 - max(0.0, shadow_noise_mult_20 - 1.15) / 1.10) * 100.0
    score_shadow_ramp = 0.22 * s_fr10 + 0.22 * s_fr20 + 0.16 * s_ss20 + 0.20 * s_dn10 + 0.20 * s_dn20

    # Pillar 5: Artifact, Anti-Aliasing & Brightness Stability Safety (0..100)
    s_band = sat(1.0 - max(0.0, banding_mult_20 - 1.02) / 0.35) * 100.0
    s_oled = sat(1.0 - oled_black_leak / 0.001) * 100.0
    s_chr = sat(1.0 - max(0.0, max_de_chroma - 1.0) / 5.0) * 100.0
    s_ff = sat(1.0 - firefly_max_delta / 0.015) * 100.0
    s_hud = sat(1.0 - hud_ring_max / 0.020) * 100.0
    s_chk = sat(1.0 - max(0.0, checker_mult_20 - 1.15) / 0.60) * 100.0
    s_aa = sat(1.0 - aa_max_20 / 0.045) * 100.0
    s_brt = sat(1.0 - max(0.0, max_px_ratio_20 - 1.6) / 2.4) * 50.0 + sat(1.0 - dc_nits_pct_20 / 15.0) * 50.0
    s_mono = 100.0 if (monotonic_ok and i0_max_err < 1e-6) else 0.0
    score_safety = (
        0.11 * s_band + 0.11 * s_oled + 0.10 * s_chr + 0.10 * s_ff + 0.10 * s_hud + 0.10 * s_chk
        + 0.14 * s_aa + 0.15 * s_brt + 0.09 * s_mono
    )

    # Multiplicative Sharpness Activity Gate:
    # A do-nothing or timid sharpener cannot outscore real sharpeners by collecting 100% safety!
    # Reaches 1.0 once mean perceived sharpness gain reaches >= 1.00 Barten SQRI JND at I=1.0.
    activity_gate = sat(sqri_mean_10 / 1.00) ** 0.75
    raw_quality = (
        0.18 * score_acutance
        + 0.20 * score_deblur
        + 0.19 * score_halo
        + 0.14 * score_neon
        + 0.15 * score_shadow_ramp
        + 0.14 * score_safety
    )
    composite = activity_gate * raw_quality

    # Hard Perceptual PASS/FAIL Gates (17 gates for Phase 3 acceptance criteria)
    gates = {
        "zero_at_I0": i0_max_err < 1e-6,
        "oled_black_pure": oled_black_leak < 1e-5,
        "no_sky_halo_I2": sky_halo_ov_20 < 0.008 and wire_ov_20 < 0.008 and mixed_sky_ov_10 < 0.005,
        "palm_canopy_safe": palm_peak_20 < 268.0,
        "no_cartoon_ramp_I2": forest_ramp_max_20 < 0.005 and skin_sky_ramp_max_20 < 0.005,
        "shadow_noise_safe_I2": shadow_noise_mult_20 < 1.50,
        "no_banding_amp": banding_mult_20 < 1.08,
        "no_firefly_or_hud_ring": firefly_max_delta < 0.005 and hud_ring_max < 0.008,
        "chroma_safe": max_de_chroma < 4.5 and max_dhue < 1.5,
        "checker_no_shimmer_I2": checker_mult_20 < 1.35,
        "no_aliasing_aa_preserve": aa_max_10 < 0.015 and aa_max_20 < 0.020,
        "brightness_stability_I2": dc_pq_abs_20 < 0.015 and dc_nits_pct_20 < 6.0 and max_px_ratio_20 < 2.60,
        "neon_crisp_I1": neon_v_gain_10 > 5.0 and neon_w_gain_10 > 5.0,
        "hc_neon_deblur_I1": hc_neon_gain_10 > 6.0 and hc_neon_gain_15 > 8.0,
        "thin_lines_crisp_I1": lines_gain_10 > 8.0,
        "real_deblur_I1": taa_mae_gain_10 > 12.0 and micro_gain_10 > 12.0 and mot_gain_15 > 8.0,
        "visible_acutance_and_scaling": sqri_mean_10 >= 1.00 and sqri_scale_15 >= 1.15 and sqri_scale_20 >= 1.28,
    }

    return {
        "model": name,
        "composite": round(composite, 1),
        "activity_gate": round(activity_gate, 3),
        "pillars": {
            "acutance": round(score_acutance, 1),
            "deblur_mtf": round(score_deblur, 1),
            "halo_ctrl": round(score_halo, 1),
            "neon_dark": round(score_neon, 1),
            "shadow_ramp": round(score_shadow_ramp, 1),
            "safety": round(score_safety, 1),
        },
        "gates_passed": sum(1 for v in gates.values() if v),
        "gates_total": len(gates),
        "gates": gates,
        "metrics": {
            "sqri_mean_10_jnd": round(sqri_mean_10, 2),
            "sqri_taa_10_jnd": round(dsqri_taa_10, 2),
            "sqri_mot_10_jnd": round(dsqri_mot_10, 2),
            "sqri_nat_05_jnd": round(dsqri_nat_05, 2),
            "sqri_nat_10_jnd": round(dsqri_nat_10, 2),
            "sqri_nat_15_jnd": round(dsqri_nat_15, 2),
            "sqri_nat_20_jnd": round(dsqri_nat_20, 2),
            "sqri_scale_15": round(sqri_scale_15, 2),
            "sqri_scale_20": round(sqri_scale_20, 2),
            "aa_max_10": round(aa_max_10, 4),
            "aa_max_20": round(aa_max_20, 4),
            "aa_soft_gain_10": round(aa_soft_gain_10, 1),
            "dc_pq_abs_20": round(dc_pq_abs_20, 4),
            "dc_nits_pct_20": round(dc_nits_pct_20, 1),
            "max_px_ratio_20": round(max_px_ratio_20, 2),
            "taa_mae_gain_10": round(taa_mae_gain_10, 2),
            "taa_vdp_gain_10": round(taa_vdp_gain_10, 2),
            "taa_vdp_gain_15": round(taa_vdp_gain_15, 2),
            "micro_gain_10": round(micro_gain_10, 2),
            "micro_gain_15": round(micro_gain_15, 2),
            "motion_gain_15": round(mot_gain_15, 2),
            "motion_gain_20": round(mot_gain_20, 2),
            "lines_gain_10": round(lines_gain_10, 2),
            "mixed_bark_gain_10": round(mixed_bark_gain_10, 2),
            "mixed_sky_ov_10": round(mixed_sky_ov_10, 5),
            "isotropy_ratio": round(isotropy_ratio, 3),
            "sky_halo_ov_10": round(sky_halo_ov_10, 5),
            "sky_halo_ov_20": round(sky_halo_ov_20, 5),
            "sky_halo_vdp_20": round(sky_halo_vdp_20, 3),
            "wire_ov_20": round(wire_ov_20, 5),
            "palm_peak_10_nits": round(palm_peak_10, 1),
            "palm_peak_20_nits": round(palm_peak_20, 1),
            "palm_ov_sum_20": round(palm_ov_sum_20, 4),
            "neon_v_gain_10": round(neon_v_gain_10, 2),
            "neon_w_gain_10": round(neon_w_gain_10, 2),
            "hc_neon_gain_10": round(hc_neon_gain_10, 2),
            "hc_neon_gain_15": round(hc_neon_gain_15, 2),
            "neon_crisp_10": round(neon_crisp_10, 2),
            "neon_crisp_15": round(neon_crisp_15, 2),
            "forest_ramp_max_10": round(forest_ramp_max_10, 5),
            "forest_ramp_max_20": round(forest_ramp_max_20, 5),
            "skin_sky_ramp_max_20": round(skin_sky_ramp_max_20, 5),
            "shadow_noise_mult_10": round(shadow_noise_mult_10, 3),
            "shadow_noise_mult_20": round(shadow_noise_mult_20, 3),
            "banding_mult_20": round(banding_mult_20, 3),
            "checker_mult_20": round(checker_mult_20, 3),
            "oled_black_leak": round(oled_black_leak, 6),
            "max_de_chroma_itp": round(max_de_chroma, 2),
            "max_dhue_deg": round(max_dhue, 2),
            "firefly_max_delta": round(firefly_max_delta, 5),
            "hud_ring_max": round(hud_ring_max, 5),
            "monotonic_ok": monotonic_ok,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Automated HDR HVS Sharpening Benchmark.")
    parser.add_argument("--models", nargs="*", default=list(SHARPENERS.keys()), help="Models to evaluate")
    parser.add_argument("--json", default="", help="Optional JSON output file path")
    args = parser.parse_args()

    t0 = time.time()
    scenes = build_scenes()
    results = []
    for m in args.models:
        if m not in SHARPENERS:
            raise SystemExit(f"Unknown model: {m}. Available: {list(SHARPENERS.keys())}")
        results.append(evaluate_model(m, SHARPENERS[m], scenes))

    print("\n==================== HDR HVS SHARPENING BENCHMARK LEADERBOARD ====================")
    print(
        f"{'Model':17s} | {'Total':>5s} | {'Acut':>5s} | {'dSQRI':>6s} | {'Deblur':>6s} | {'Halo':>5s} | {'Neon':>5s} | {'Shad/Rmp':>8s} | {'Safety':>6s} | {'Gates':>5s}"
    )
    print("-" * 98)
    for r in sorted(results, key=lambda x: x["composite"], reverse=True):
        p = r["pillars"]
        m = r["metrics"]
        print(
            f"{r['model']:17s} | {r['composite']:5.1f} | {p['acutance']:5.1f} | {m['sqri_mean_10_jnd']:+5.2f}J | "
            f"{p['deblur_mtf']:6.1f} | {p['halo_ctrl']:5.1f} | {p['neon_dark']:5.1f} | {p['shadow_ramp']:8.1f} | "
            f"{p['safety']:6.1f} | {r['gates_passed']:2d}/{r['gates_total']:<2d}"
        )

    print("\n============================ DETAILED DIAGNOSTIC METRICS ===========================")
    for r in results:
        m = r["metrics"]
        failed = [k for k, v in r["gates"].items() if not v]
        print(f"\n[{r['model']}] Composite={r['composite']:.1f} (ActGate={r['activity_gate']:.2f}) | Failed gates: {failed if failed else 'NONE'}")
        print(
            f"  Acutance: Mean@1={m['sqri_mean_10_jnd']:+.2f}J (TAA={m['sqri_taa_10_jnd']:+.2f}J, Mot={m['sqri_mot_10_jnd']:+.2f}J) | "
            f"Native4K(0.5/1/1.5/2)={m['sqri_nat_05_jnd']:+.2f}/{m['sqri_nat_10_jnd']:+.2f}/{m['sqri_nat_15_jnd']:+.2f}/{m['sqri_nat_20_jnd']:+.2f}J | "
            f"Scale(1.5x/2.0x)={m['sqri_scale_15']:.2f}x/{m['sqri_scale_20']:.2f}x"
        )
        print(
            f"  Deblur:   TAA_MAE@1={m['taa_mae_gain_10']:+.1f}% (VDP@1={m['taa_vdp_gain_10']:+.1f}%, @1.5={m['taa_vdp_gain_15']:+.1f}%) | "
            f"Micro@1={m['micro_gain_10']:+.1f}%/@1.5={m['micro_gain_15']:+.1f}% | Motion@1.5={m['motion_gain_15']:+.1f}%/@2={m['motion_gain_20']:+.1f}% | "
            f"Lines@1={m['lines_gain_10']:+.1f}% | Bark@1={m['mixed_bark_gain_10']:+.1f}% | Iso={m['isotropy_ratio']:.2f}"
        )
        print(
            f"  Halos:    SkyOv@1={m['sky_halo_ov_10']:.4f}/@2={m['sky_halo_ov_20']:.4f} (MixSky={m['mixed_sky_ov_10']:.4f}) | "
            f"WireOv@2={m['wire_ov_20']:.4f} | PalmPeak@1={m['palm_peak_10_nits']:.1f}/@2={m['palm_peak_20_nits']:.1f} nits"
        )
        print(
            f"  Neons:    Vivid@1={m['neon_v_gain_10']:+.1f}% | White@1={m['neon_w_gain_10']:+.1f}% | "
            f"HC_850nit@1={m['hc_neon_gain_10']:+.1f}%/@1.5={m['hc_neon_gain_15']:+.1f}% | Crisp@1={m['neon_crisp_10']:+.1f}%/@1.5={m['neon_crisp_15']:+.1f}%"
        )
        print(
            f"  ShadRmp:  ForestRampMax@1={m['forest_ramp_max_10']:.4f}/@2={m['forest_ramp_max_20']:.4f} | "
            f"SkinSkyRamp@2={m['skin_sky_ramp_max_20']:.4f} | DarkNoiseMult@1={m['shadow_noise_mult_10']:.2f}x/@2={m['shadow_noise_mult_20']:.2f}x"
        )
        print(
            f"  Safety:   AA@1/@2={m['aa_max_10']:.4f}/{m['aa_max_20']:.4f} (SoftAA={m['aa_soft_gain_10']:+.1f}%) | "
            f"BrightStab@2: DC={m['dc_nits_pct_20']:.1f}% MaxPx={m['max_px_ratio_20']:.2f}x | Band@2={m['banding_mult_20']:.2f}x | "
            f"Chk={m['checker_mult_20']:.2f}x | dE_chr={m['max_de_chroma_itp']:.2f}J | FF={m['firefly_max_delta']:.4f} | HUD={m['hud_ring_max']:.4f} | Mono={m['monotonic_ok']}"
        )

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"elapsed_s": round(time.time() - t0, 2), "results": results}, f, indent=2)
        print(f"\nSaved JSON report -> {args.json}")

    print(f"\nBenchmark finished in {time.time() - t0:.2f}s.")


if __name__ == "__main__":
    main()
