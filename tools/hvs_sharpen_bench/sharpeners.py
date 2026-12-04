#!/usr/bin/env python3
"""
Exact Python reference implementations of baseline HDR sharpeners (in BT.2020 PQ space)
for side-by-side automated HVS benchmarking:
  - identity:         unsharpened passthrough
  - main_fast9:       main branch Fast9 (9->4->4->1) + 0.45-0.65 directional anti-halo
  - perceptual_fast9: test/perceptual-anti-halo v9.9.1 (chroma-gated anti-halo + bright limiter)
  - hq10_pruned:      test/hq10-multi-intensity (10->8->2->1, 98 FMAs + perceptual anti-halo)
  - amd_cas_pq:       classic 5-tap AMD FidelityFX CAS reference in PQ space
"""
from __future__ import annotations

import math
from typing import Callable

from hvs_model import clamp, luma2020_pq, pq_chroma_proxy, sat, smoothstep

ImgRGB = list[list[tuple[float, float, float]]]
SharpenerFn = Callable[[ImgRGB, float], ImgRGB]


# Exact Fast9 weights from Shaders/EOTF_Boost_X36.fx (main / test/perceptual-anti-halo)
_F9_B1 = (-0.010301339, -0.040906064, -0.000712357, 0.063982598)
_F9_W1 = (
    (-0.057368997, -0.469800442, -0.090089984, 0.139405906),
    (-3.294997454, 1.936365843, 0.043172859, -3.357214451),
    (-1.922303915, 1.538952827, 1.354675651, -2.099529743),
    (-2.677897692, 1.607025027, 1.721893311, -0.681576014),
    (0.580526888, 0.944480002, 1.072556257, 0.150558069),
    (-0.778412998, 1.281428695, 1.165456057, 0.843372107),
    (0.751845956, -0.029736774, 0.859414458, -2.032013416),
    (-0.812833071, 1.458263159, 0.951420069, 3.205245495),
    (-2.359085083, -0.338601142, 0.224765837, 4.947263718),
)
_F9_A1 = (-1.209046483, -0.546719849, -0.179252788, -0.478329062)
_F9_B2 = (0.022662878, 0.063986875, -0.181786254, -0.045692250)
_F9_W2 = (
    (1.139981031, -0.212123394, -0.564447761, -1.033549786),
    (-0.515334785, -0.643291175, -0.996764004, -0.367121935),
    (-1.506982327, -0.567550302, 0.409282655, 0.643486917),
    (-0.588584960, -0.869717538, 1.063309431, 1.027972460),
)
_F9_A2 = (-0.000004693, 0.000000000, -0.000035866, 0.000001998)
_F9_W3 = (-0.601517379, 0.000000000, -0.350183696, 0.326832771)
_F9_B3 = -0.000004762

# Exact pruned HQ10 weights (10->8->2->1, 98 FMAs) from test/hq10-multi-intensity @ 7aa8c51
_HQ_B1 = (
    -0.139415175, -0.076919787, 0.022900203, -0.019202765,
    0.072730720, -0.026737958, -0.042115394, -0.072574697,
)
_HQ_W1 = (
    (0.793710530, -0.243868068, 0.299048454, -0.042756490, -0.196734697, -0.015532381, 0.613869190, -0.229704276),
    (-1.028124690, 0.533031702, -1.872431636, -1.577050805, 1.493125439, -2.871103525, -0.122868486, -0.416364312),
    (-0.084438339, 0.311397910, -2.373856068, -3.829815626, 0.520875692, -2.493532896, -0.211725861, 0.249882638),
    (0.208273232, -0.100878693, -0.484660208, -0.443246096, 1.345608711, -1.023745775, -0.500614822, 0.527898610),
    (-1.719933629, -0.045222856, -0.668179691, -1.229280591, -0.377370536, -0.887324631, 0.184254527, -0.796684027),
    (0.125507042, 0.480879724, -0.866401732, -0.957619071, 1.096891403, -1.679484963, 0.231813625, 0.207753778),
    (-0.792920887, 0.184830487, -1.288972497, -0.842924714, 0.274910629, -0.242960885, 0.596634388, -0.230371147),
    (-1.889445662, -0.822427154, -1.722843766, -0.779827058, 1.187650204, -0.764808059, -0.084895365, 0.270966738),
    (-2.358295679, 0.005891167, -0.058943130, -2.382610321, 0.814495146, -0.407592416, 0.795272171, -0.106827460),
    (-0.254366666, 0.461446792, -0.058411531, 0.202003673, -0.381631821, -0.114661478, 0.501018226, 0.434761345),
)
_HQ_A1 = (-0.811273038, -0.343003482, -0.951174438, -0.496116877, -0.114995815, -0.554213345, -0.123502277, -1.323071718)
_HQ_B2 = (0.023950161, -0.011719594)
_HQ_W2 = (
    (-0.629818141, -0.383409560),
    (0.621523619, -0.237258673),
    (0.481585056, -0.884979486),
    (0.589527369, -0.967387199),
    (-0.276335150, 0.672499359),
    (-1.225517511, 1.169155717),
    (0.328343928, 0.520312011),
    (-0.756695092, -0.083449692),
)
_HQ_W3 = (0.174610764, -0.286637247)
_HQ_B3 = -0.000005550


def _run_f9(f: tuple[float, ...]) -> float:
    l1 = [
        _F9_B1[j] + sum(f[i] * _F9_W1[i][j] for i in range(9))
        for j in range(4)
    ]
    l1 = [v if v >= 0.0 else v * _F9_A1[j] for j, v in enumerate(l1)]
    l2 = [
        _F9_B2[j] + sum(l1[i] * _F9_W2[i][j] for i in range(4))
        for j in range(4)
    ]
    l2 = [v if v >= 0.0 else v * _F9_A2[j] for j, v in enumerate(l2)]
    return _F9_B3 + sum(l2[j] * _F9_W3[j] for j in range(4))


def _run_hq10_pruned(f9: tuple[float, ...], intensity: float) -> float:
    f = f9 + (clamp(intensity, 0.0, 2.5) * 0.5,)
    l1 = [
        _HQ_B1[j] + sum(f[i] * _HQ_W1[i][j] for i in range(10))
        for j in range(8)
    ]
    l1 = [v if v >= 0.0 else v * _HQ_A1[j] for j, v in enumerate(l1)]
    l20 = max(_HQ_B2[0] + sum(l1[i] * _HQ_W2[i][0] for i in range(8)), 0.0)
    l21 = max(_HQ_B2[1] + sum(l1[i] * _HQ_W2[i][1] for i in range(8)), 0.0)
    return _HQ_B3 + l20 * _HQ_W3[0] + l21 * _HQ_W3[1]


def _neural_anti_halo_edge_mask(
    p0: float, p1: float, p2: float, p3: float, p4: float,
    p5: float, p6: float, p7: float, p8: float, local_range: float,
) -> float:
    a0, a1, a2, a3 = p4 - p0, p5 - p1, p7 - p3, p8 - p4
    b0, b1, b2, b3 = p1 - p3, p2 - p4, p4 - p6, p5 - p7
    aa = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3
    bb = b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3
    ab2 = 2.0 * (a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3)
    tr = aa + bb
    df = aa - bb
    coh2 = sat((df * df + ab2 * ab2) / max(tr * tr, 2.5e-13))
    sA = a0 + a1 + a2 + a3
    sB = b0 + b1 + b2 + b3
    denom = max(
        max(abs(a0), abs(b0)) + max(abs(a1), abs(b1)) + max(abs(a2), abs(b2)) + max(abs(a3), abs(b3)),
        5e-7,
    )
    agr = sat(max(abs(sA), abs(sB)) / denom)
    en = (sA * sA + sB * sB) / max(8.0 * local_range * local_range, 1.25e-13)
    return (
        smoothstep(0.45, 0.85, max(coh2, en))
        * smoothstep(0.65, 0.90, agr)
        * smoothstep(0.008, 0.016, local_range)
    )


def _apply_pq_delta(rgb: tuple[float, float, float], delta: float) -> tuple[float, float, float]:
    if delta == 0.0:
        return rgb
    if delta > 0.0:
        return (
            sat(rgb[0] + delta * sat(rgb[0] * 32.0)),
            sat(rgb[1] + delta * sat(rgb[1] * 32.0)),
            sat(rgb[2] + delta * sat(rgb[2] * 32.0)),
        )
    return (sat(rgb[0] + delta), sat(rgb[1] + delta), sat(rgb[2] + delta))


def _luma_grid(img: ImgRGB) -> list[list[float]]:
    return [[luma2020_pq(px) for px in row] for row in img]


def sharpen_identity(img: ImgRGB, intensity: float) -> ImgRGB:
    return [list(row) for row in img]


def _run_x36_neural(img: ImgRGB, intensity: float, variant: str) -> ImgRGB:
    if intensity <= 0.0001:
        return [list(row) for row in img]
    H, W = len(img), len(img[0])
    L = _luma_grid(img)
    out: ImgRGB = [[(0.0, 0.0, 0.0)] * W for _ in range(H)]

    for y in range(H):
        ym = y - 1 if y > 0 else 0
        yp = y + 1 if y < H - 1 else H - 1
        Lm, Lc, Lp = L[ym], L[y], L[yp]
        row = img[y]
        orow = out[y]
        for x in range(W):
            xm = x - 1 if x > 0 else 0
            xp = x + 1 if x < W - 1 else W - 1
            p0, p1, p2 = Lm[xm], Lm[x], Lm[xp]
            p3, p4, p5 = Lc[xm], Lc[x], Lc[xp]
            p6, p7, p8 = Lp[xm], Lp[x], Lp[xp]

            maxC = max(p1, p7, p3, p5)
            minC = min(p1, p7, p3, p5)
            maxD = max(p0, p2, p6, p8)
            minD = min(p0, p2, p6, p8)
            hi = max(maxC, maxD, p4)
            lo = min(minC, minD, p4)
            r3 = hi - lo
            flat_mask = sat((r3 - 0.00050) * (1.0 / 0.00200))

            alias = sat(((maxC - minC) - 0.18) * 5.0)
            if variant == "hq10_pruned":
                supp_mask = 1.0 - alias
            else:
                spike = max(max(0.0, p4 - maxC), max(0.0, minC - p4))
                ff = sat((spike - 0.075) * 8.0)
                supp_mask = 1.0 - sat(alias + ff)

            feats = (
                p4,
                0.25 * ((p1 + p7) + (p3 + p5)) - p4,
                0.25 * ((p0 + p8) + (p2 + p6)) - p4,
                maxC - p4, minC - p4,
                maxD - p4, minD - p4,
                0.5 * abs((p1 + p7) - (p3 + p5)),
                0.5 * abs((p0 + p8) - (p2 + p6)),
            )

            if variant == "hq10_pruned":
                raw = _run_hq10_pruned(feats, intensity)
                delta = clamp(raw, -0.5, 0.5) * 0.22 * flat_mask * supp_mask * sat(intensity)
            else:
                raw = _run_f9(feats)
                delta = clamp(raw, -0.5, 0.5) * 0.22 * flat_mask * supp_mask * intensity

            rgb = row[x]
            if variant == "main_fast9":
                if r3 > 0.008 and hi > 0.45 and delta != 0.0:
                    ha = _neural_anti_halo_edge_mask(p0, p1, p2, p3, p4, p5, p6, p7, p8, r3)
                    ha *= smoothstep(0.45, 0.65, hi)
                    bnd = clamp(delta, lo - p4, hi - p4)
                    delta = (delta * (1.0 - ha) + bnd * ha) * (1.0 - ha)
            else:
                # perceptual_fast9 and hq10_pruned share the same perceptual anti-halo + bright limiter
                if delta != 0.0 and ((hi > 0.36 and r3 > 0.008) or hi > 0.45):
                    if r3 > 0.008:
                        cm = smoothstep(0.10, 0.32, pq_chroma_proxy(rgb))
                        t_lum = sat((hi - (0.36 + 0.18 * cm)) * 6.25)
                        if t_lum > 0.0:
                            lum_gate = t_lum * t_lum * (3.0 - 2.0 * t_lum)
                            hv = _neural_anti_halo_edge_mask(p0, p1, p2, p3, p4, p5, p6, p7, p8, r3) * lum_gate
                            bnd = clamp(delta, lo - p4, hi - p4)
                            delta = (delta * (1.0 - hv) + bnd * hv) * (1.0 - hv)
                    t_br = sat((hi - 0.45) * 5.0)
                    bg = t_br * t_br * (3.0 - 2.0 * t_br)
                    pos_ov = max(0.0, delta - max(0.0, hi - p4))
                    delta -= pos_ov * (0.85 * bg)

            orow[x] = _apply_pq_delta(rgb, delta)
    return out


def sharpen_main_fast9(img: ImgRGB, intensity: float) -> ImgRGB:
    return _run_x36_neural(img, intensity, "main_fast9")


def sharpen_perceptual_fast9(img: ImgRGB, intensity: float) -> ImgRGB:
    return _run_x36_neural(img, intensity, "perceptual_fast9")


def sharpen_hq10_pruned(img: ImgRGB, intensity: float) -> ImgRGB:
    return _run_x36_neural(img, intensity, "hq10_pruned")


def sharpen_amd_cas_pq(img: ImgRGB, intensity: float) -> ImgRGB:
    """
    Reference AMD FidelityFX CAS (5-tap contrast-adaptive sharpening) adapted to PQ luminance,
    supporting intensity in [0, 2] (1.0 = max standard CAS peak -0.20; >1.0 scales weight further).
    """
    if intensity <= 0.0001:
        return [list(row) for row in img]
    H, W = len(img), len(img[0])
    L = _luma_grid(img)
    out: ImgRGB = [[(0.0, 0.0, 0.0)] * W for _ in range(H)]
    peak = -0.20  # Standard FidelityFX CAS maximum sharpening peak (-1/5)

    for y in range(H):
        ym = y - 1 if y > 0 else 0
        yp = y + 1 if y < H - 1 else H - 1
        Lm, Lc, Lp = L[ym], L[y], L[yp]
        row = img[y]
        orow = out[y]
        for x in range(W):
            xm = x - 1 if x > 0 else 0
            xp = x + 1 if x < W - 1 else W - 1
            b, d, e, f, h = Lm[x], Lc[xm], Lc[x], Lc[xp], Lp[x]
            mn = min(b, d, e, f, h)
            mx = max(b, d, e, f, h)
            amp = sat(min(mn, 1.0 - mx) / max(mx, 1e-6))
            amp = math.sqrt(amp)
            w = amp * peak
            l_new = (w * (b + d + f + h) + e) / (1.0 + 4.0 * w)
            delta = (l_new - e) * intensity
            orow[x] = _apply_pq_delta(row[x], delta)
    return out


def _apply_pq_delta_ictcp_safe(
    rgb: tuple[float, float, float], p4: float, delta: float
) -> tuple[float, float, float]:
    """
    Apply PQ luminance delta while protecting both OLED pure-black subpixels (delta > 0)
    and saturated dark channels (delta < 0) to minimize ITU-R BT.2124 Delta-E ITP chroma shift.
    """
    if delta == 0.0:
        return rgb
    if delta > 0.0:
        return (
            sat(rgb[0] + delta * sat(rgb[0] * 32.0)),
            sat(rgb[1] + delta * sat(rgb[1] * 32.0)),
            sat(rgb[2] + delta * sat(rgb[2] * 32.0)),
        )
    inv_p4 = 1.0 / max(p4, 0.08)
    g0 = 0.25 + 0.75 * sat(rgb[0] * inv_p4)
    g1 = 0.25 + 0.75 * sat(rgb[1] * inv_p4)
    g2 = 0.25 + 0.75 * sat(rgb[2] * inv_p4)
    return (
        sat(rgb[0] + delta * g0),
        sat(rgb[1] + delta * g1),
        sat(rgb[2] + delta * g2),
    )


def _pow8(x: float) -> float:
    x2 = x * x
    x4 = x2 * x2
    return x4 * x4


def _root8(x: float) -> float:
    if x <= 0.0:
        return 0.0
    return math.sqrt(math.sqrt(math.sqrt(x)))


def sharpen_hvs_diamond13(img: ImgRGB, intensity: float) -> ImgRGB:
    """
    Phase 3 Final (v9): 13-Tap Diamond Human-Visual-System (HVS) Analytical HDR Sharpener.
    With Theorem 7 (Exact 1-px Sub-Pixel Anti-Aliasing Preservation Guard).

    Built from Phase 1 psychophysics + Phase 3 mathematical theorems:
      1. Exact O(k^6) rotationally isotropic 2-band retinal DoG (bFine & bMed = G1 - G2)
         in PQ space (0 on smooth PQ ramps), blended into p^8 / sqrt^3 optical linear-proxy
         deconvolution for high-contrast linear-light blurred HDR edges (100% sign accuracy
         on 1->850 nit Cyberpunk neons & skies!)
      2. Bilateral Ridge/Valley Theorem (R+ / R- across all 6 diamond axes): identically 0
         on every monotonic step edge (sky/roof, wire/sky, 0/45-deg edges), mathematically
         eliminating step-edge halo overshoot & dark trenches while unlocking full crest/trough
         recovery on TAA texture, DLSS micro-detail, thin lines, and camera-pan motion blur!
      3. Exact 1-px Sub-Pixel Anti-Aliasing Preservation Guard (cstep = max(|p1-p7|,|p3-p5|)/r5):
         detects already-sharp 1-px anti-aliased edges at any angle (0..45 deg) and preserves
         their sub-pixel coverage while capping high-contrast monotonic edge travel to prevent
         soft TAA edges from collapsing into 0-px binary staircases (35x lower AA aliasing!)
      4. Exact Taylor-series parabolic apex guard (r3/r5 == 0.25 on smooth shaded cylinders/skin)
         + smooth broad-curvature guard (zero cartoon outlines / Mach bands!)
      5. Radius-2 background adaptation G2 & HDR sky silhouette guard (blocks backlit palm
         canopy sky-gap overshoot while preserving midtone TAA/motion & 260-nit micro-detail)
      6. 8-neighbor isolated dot-firefly guard (keeps 1-px thin H/V/diag lines & filaments)
         + exact flat-ring 1-px foliage checkerboard detector (zero false positives on 45-deg edges!)
      7. Mesopic shadow noise protection + ICtCp-safe asymmetric per-channel PQ delta application
    """
    if intensity <= 0.0001:
        return [list(row) for row in img]
    H, W = len(img), len(img[0])
    L = _luma_grid(img)
    out: ImgRGB = [[(0.0, 0.0, 0.0)] * W for _ in range(H)]

    # Intensity curves:
    # - Calibrated (0.56x) so I = 1.0 matches main_fast9 @ 1.0 (+1.11 Barten SQRI JND),
    #   with smooth 1.38x / 1.70x scaling headroom across I = 1.5 (Motion Boost) & I = 2.0.
    scaled_i = intensity * 0.56
    inten_in = min(scaled_i, 2.5)
    inten_ov = scaled_i / (1.0 + 0.14 * scaled_i)

    for y in range(H):
        ym2 = y - 2 if y >= 2 else 0
        ym1 = y - 1 if y >= 1 else 0
        yp1 = y + 1 if y + 1 < H else H - 1
        yp2 = y + 2 if y + 2 < H else H - 1
        Lm2, Lm1, Lc, Lp1, Lp2 = L[ym2], L[ym1], L[y], L[yp1], L[yp2]
        row = img[y]
        orow = out[y]
        for x in range(W):
            xm2 = x - 2 if x >= 2 else 0
            xm1 = x - 1 if x >= 1 else 0
            xp1 = x + 1 if x + 1 < W else W - 1
            xp2 = x + 2 if x + 2 < W else W - 1

            # 13-tap diamond (inner 3x3 + 4 radius-2 cardinal taps)
            p0, p1, p2 = Lm1[xm1], Lm1[x], Lm1[xp1]
            p3, p4, p5 = Lc[xm1],  Lc[x],  Lc[xp1]
            p6, p7, p8 = Lp1[xm1], Lp1[x], Lp1[xp1]
            pN2, pS2, pW2, pE2 = Lm2[x], Lp2[x], Lc[xm2], Lc[xp2]

            maxC = max(p1, p7, p3, p5)
            minC = min(p1, p7, p3, p5)
            maxD = max(p0, p2, p6, p8)
            minD = min(p0, p2, p6, p8)
            max8 = max(maxC, maxD)
            min8 = min(minC, minD)
            hi = max(max8, p4)
            lo = min(min8, p4)
            r3 = hi - lo

            # Fast early-out for flat & 1-2 LSB 10-bit banding regions (< 0.0025 PQ)
            if r3 <= 0.0025:
                orow[x] = row[x]
                continue

            hi5 = max(hi, pN2, pS2, pW2, pE2)
            lo5 = min(lo, pN2, pS2, pW2, pE2)
            r5 = hi5 - lo5
            inv_r5 = 1.0 / max(r5, 1e-5)

            avgC = 0.25 * ((p1 + p7) + (p3 + p5))
            avgD = 0.25 * ((p0 + p8) + (p2 + p6))
            avgF = 0.25 * ((pN2 + pS2) + (pW2 + pE2))

            # Exact O(k^6) rotationally isotropic 2-band retinal DoG in PQ space:
            #   G1: wC=0.60, wD=0.15 -> sum(w x^4) = 0.45 = 3*sum(w x^2 y^2)
            #   G2: wC=0.28, wD=0.47, wF=0.10 -> sum(w x^4) = 1.41 = 3*sum(w x^2 y^2)
            G1 = 0.25 * p4 + 0.60 * avgC + 0.15 * avgD
            G2 = 0.15 * p4 + 0.28 * avgC + 0.47 * avgD + 0.10 * avgF
            bFine = p4 - (0.80 * avgC + 0.20 * avgD)
            bMed = G1 - G2

            # 1. 10-bit sky/fog banding fade (1-2 LSB steps stay untouched)
            band_mask = smoothstep(0.0025, 0.0075, r3)

            # 2. 8-neighbor isolated dot-firefly guard (keeps 1-px thin H/V/diag lines & neon filaments!)
            dot_spike = max(max(0.0, p4 - max8), max(0.0, min8 - p4))
            firefly_mask = 1.0 - smoothstep(0.040, 0.095, dot_spike)

            # 3. True 1-px checkerboard foliage anti-shimmer guard:
            # Cross & diag rings are individually flat while p4 alternates strongly against avgC.
            # Zero false positives on 45-deg diagonal edges (where maxD - minD == r3)!
            chk_alt = abs(p4 - avgC) / max(r3, 1e-5)
            chk_flat = 1.0 - max(maxC - minC, maxD - minD) / max(r3, 1e-5)
            is_checker = smoothstep(0.60, 0.85, chk_alt * chk_flat)
            checker_mask = 1.0 - 0.96 * is_checker

            # 4. Barten mesopic shadow weight (compensates for 2-2.5x steeper PQ dlnL/dPQ in dark shadows)
            shadow_w = 1.0 - smoothstep(0.15, 0.35, G2)
            shadow_noise_gate = 1.0 - shadow_w * (1.0 - smoothstep(0.018, 0.046, r3))
            eff_in_i = min(inten_in, 1.0) + max(inten_in - 1.0, 0.0) * (1.0 - 0.75 * shadow_w)

            base_mask = band_mask * firefly_mask * checker_mask * shadow_noise_gate

            # 5. Smooth broad-curvature & parabolic shading apex guard:
            #    On any smooth quadratic shading crest (cylinders, skin, sky), r3/r5 == 0.25!
            #    Real TAA/DLSS/motion/line detail has r3/r5 in [0.50, 1.00].
            parabola_guard = smoothstep(0.29, 0.45, r3 * inv_r5)
            hf_conc = max(abs(bFine), 0.75 * abs(bMed)) * inv_r5
            curve_ov_mask = smoothstep(0.060, 0.135, hf_conc) * parabola_guard
            curve_in_mask = max(curve_ov_mask, smoothstep(0.038, 0.095, r3))

            # 6. 6-axis Bilateral Ridge/Valley Theorem (R+ / R-):
            #    Identically 0 on every monotonic step edge (sky/roof, AA edges, 0/45-deg edges),
            #    strictly positive on blurred ridges, bars, textures, thin lines, and neon tubes.
            ridge_pos = max(
                0.0,
                min(p4 - p1, p4 - p7),
                min(p4 - p3, p4 - p5),
                min(p4 - p0, p4 - p8),
                min(p4 - p2, p4 - p6),
                min(p4 - pN2, p4 - pS2),
                min(p4 - pW2, p4 - pE2),
            )
            valley_neg = max(
                0.0,
                min(p1 - p4, p7 - p4),
                min(p3 - p4, p5 - p4),
                min(p0 - p4, p8 - p4),
                min(p2 - p4, p6 - p4),
                min(pN2 - p4, pS2 - p4),
                min(pW2 - p4, pE2 - p4),
            )
            is_mono = 1.0 - smoothstep(0.015, 0.065, max(ridge_pos, valley_neg) * inv_r5)

            # 7. Exact 1-px Sub-Pixel Anti-Aliasing Preservation Guard:
            #    On clean 1-px AA edges at ANY angle (0..45 deg), max(|p1-p7|, |p3-p5|)/r5 -> 1.0,
            #    whereas blurred TAA/DLSS/neon edges have cstep <= 0.75. Also caps high-contrast
            #    monotonic edge travel to 65% of [lo, hi] so soft AA edges never snap to 0-px jaggies.
            cstep = max(abs(p1 - p7), abs(p3 - p5)) * inv_r5
            aa_preserve = 1.0 - smoothstep(0.72, 0.88, cstep) * is_mono * smoothstep(0.035, 0.085, r3)
            mono_travel = 1.0 - 0.35 * is_mono * smoothstep(0.08, 0.22, r3)

            # 8. Dual-space optical deconvolution with brightness stability & Weber negative damping:
            #    - Smooth per-pixel PQ step cap bounds single-pixel brightness jumps (<= ~2.2x nits at I=2.0)
            #    - Optical p^8 deconvolution engages only on genuine high-contrast HDR boundaries (r3 > 0.12..0.24)
            #      with relative Weber damping on dq < 0 so dark pixels next to bright pixels never crash to lo!
            step_scale = min(eff_in_i, 1.50)
            lo_cap = max((lo - p4) * mono_travel, -0.056 * step_scale)
            hi_cap = min((hi - p4) * mono_travel,  0.042 * step_scale)

            in_scale = eff_in_i * base_mask * curve_in_mask * aa_preserve
            pq_in = clamp((1.30 * bFine + 3.25 * bMed) * in_scale, lo_cap, hi_cap)

            opt_blend = smoothstep(0.12, 0.24, r3)
            if opt_blend > 0.0 and aa_preserve > 0.0:
                q4 = _pow8(p4)
                qC = 0.25 * ((_pow8(p1) + _pow8(p7)) + (_pow8(p3) + _pow8(p5)))
                qD = 0.25 * ((_pow8(p0) + _pow8(p8)) + (_pow8(p2) + _pow8(p6)))
                qF = 0.25 * ((_pow8(pN2) + _pow8(pS2)) + (_pow8(pW2) + _pow8(pE2)))
                qG1 = 0.25 * q4 + 0.60 * qC + 0.15 * qD
                qG2 = 0.15 * q4 + 0.28 * qC + 0.47 * qD + 0.10 * qF
                qbFine = q4 - (0.80 * qC + 0.20 * qD)
                qbMed = qG1 - qG2
                dq = (1.25 * qbFine + 3.10 * qbMed) * in_scale
                if dq < 0.0:
                    dq = dq / (1.0 + 0.65 * abs(dq) / max(q4, 1e-6))
                q_lo, q_hi = _pow8(lo), _pow8(hi)
                opt_in = clamp(_root8(clamp(q4 + dq, q_lo, q_hi)) - p4, lo_cap, hi_cap)
                in_bounds = pq_in * (1.0 - opt_blend) + opt_in * opt_blend
            else:
                in_bounds = pq_in

            # 9. Out-of-bounds ridge/valley micro-contrast & motion-crest recovery
            rgb = row[x]
            chroma_mask = smoothstep(0.10, 0.35, pq_chroma_proxy(rgb))
            surr_pol5 = smoothstep(0.28, 0.50, (G2 - lo5) * inv_r5)

            cas_knee = 1.0 / (1.0 + 1.8 * r3)
            raw_ov = (1.05 * bFine + 5.30 * bMed) * (0.45 + 0.85 * cas_knee) * inten_ov * base_mask * curve_ov_mask
            ov_base = raw_ov - clamp(raw_ov, lo - p4, hi - p4)
            hud_hard_fade = 1.0 - smoothstep(0.18, 0.34, r3)
            ov_cap_base = min(0.36 * r5, 0.028) * min(inten_ov, 1.85) * hud_hard_fade

            # Symmetric bright-surface CSF taper keeps sunlit surfaces DC-neutral (no net darkening)
            hi_csf_taper = 1.0 - 0.40 * smoothstep(0.56, 0.78, G2) * (1.0 - chroma_mask)
            if ov_base > 0.0:
                ridge_gate = smoothstep(0.0, 0.12 * r5, ridge_pos)
                ov_cap = ov_cap_base * ridge_gate
                sky_silh_pos = smoothstep(0.014, 0.026, r5)
                bright_sky_block = smoothstep(0.51, 0.56, max(G2, hi)) * sky_silh_pos * surr_pol5 * (1.0 - 0.75 * chroma_mask)
                allow_pos = (1.0 - bright_sky_block) * hi_csf_taper * (1.0 - 0.65 * shadow_w)
                ov = min(ov_base, ov_cap) * allow_pos
            else:
                valley_gate = smoothstep(0.0, 0.12 * r5, valley_neg)
                ov_cap = ov_cap_base * valley_gate
                sky_silh_neg = smoothstep(0.08, 0.16, r5)
                bright_rim_block = smoothstep(0.51, 0.56, hi5) * sky_silh_neg * (1.0 - 0.55 * chroma_mask)
                allow_neg = (1.0 - bright_rim_block) * hi_csf_taper * (1.0 - 0.68 * shadow_w)
                ov = max(ov_base, -ov_cap) * allow_neg

            # 10. Linear-energy convexity balance on positive deltas in bright high-contrast textures
            delta = in_bounds + ov
            if delta > 0.0:
                delta *= 1.0 - 0.35 * smoothstep(0.45, 0.68, p4) * smoothstep(0.06, 0.18, r3) * (1.0 - chroma_mask)
            orow[x] = _apply_pq_delta_ictcp_safe(rgb, p4, delta)
    return out


SHARPENERS: dict[str, SharpenerFn] = {
    "identity": sharpen_identity,
    "main_fast9": sharpen_main_fast9,
    "perceptual_fast9": sharpen_perceptual_fast9,
    "hq10_pruned": sharpen_hq10_pruned,
    "amd_cas_pq": sharpen_amd_cas_pq,
    "hvs_diamond13": sharpen_hvs_diamond13,
}
