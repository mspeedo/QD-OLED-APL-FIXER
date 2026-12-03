#!/usr/bin/env python3
"""
Exact Mathematical HDR Human Visual System (HVS) Observer Model.

Implements peer-reviewed psychophysical equations in pure Python 3 stdlib:
  - SMPTE ST.2084 PQ EOTF / inverse EOTF & exact Weber Jacobian d(ln L)/d(PQ)
  - Barten (1999) / ITU-R BT.2246-4 Contrast Sensitivity Function (CSF)
  - Dolby ICtCp (ITU-R BT.2100) & Delta-E ITP (ITU-R BT.2124) HDR color difference
  - CIE / Stiles-Holladay local intraocular veiling glare
  - Multi-scale Peli band-limited contrast + ColorVideoVDP (Mantiuk et al. 2024)
    cross-channel mutual masking (p = 2.264, q_ach = 1.303)
  - Simulated EOTF Boost X36 post-sharpen luminance boost
"""
from __future__ import annotations

import math

# SMPTE ST.2084 PQ constants (normalized [0, 1] where 1.0 == 10,000 nits)
PQ_M1 = 2610.0 / 16384.0
PQ_M2 = (2523.0 / 4096.0) * 128.0
PQ_C1 = 3424.0 / 4096.0
PQ_C2 = (2413.0 / 4096.0) * 32.0
PQ_C3 = (2392.0 / 4096.0) * 32.0

# Reference 32" 4K QD-OLED at 70 cm viewing distance
DEFAULT_PPD = 68.4
DEFAULT_AMBIENT_REFL_NITS = 0.015  # ~10 lux dim room * 0.005 matte-ish QD-OLED AR / pi


def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def sat(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def smoothstep(e0: float, e1: float, x: float) -> float:
    t = sat((x - e0) / (e1 - e0))
    return t * t * (3.0 - 2.0 * t)


def pq_to_lin(v: float) -> float:
    """ST.2084 PQ [0, 1] -> normalized linear [0, 1] (1.0 == 10,000 nits)."""
    if v <= 0.0:
        return 0.0
    if v >= 1.0:
        return 1.0
    p = v ** (1.0 / PQ_M2)
    num = max(p - PQ_C1, 0.0)
    den = max(PQ_C2 - PQ_C3 * p, 1e-12)
    return (num / den) ** (1.0 / PQ_M1)


def pq_to_nits(v: float) -> float:
    return 10000.0 * pq_to_lin(v)


def lin_to_pq(x: float) -> float:
    """Normalized linear [0, 1] (1.0 == 10,000 nits) -> ST.2084 PQ [0, 1]."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    xm = x ** PQ_M1
    return ((PQ_C1 + PQ_C2 * xm) / (1.0 + PQ_C3 * xm)) ** PQ_M2


def nits_to_pq(L: float) -> float:
    return lin_to_pq(L * 0.0001)


def luma2020_pq(rgb: tuple[float, float, float]) -> float:
    return 0.2627 * rgb[0] + 0.6780 * rgb[1] + 0.0593 * rgb[2]


def pq_weber_jacobian(L_nits: float) -> float:
    """Exact d(ln L)/d(PQ) at luminance L_nits (cd/m^2)."""
    L = max(L_nits, 1e-4)
    eps = 1e-5
    dpq = nits_to_pq(L * math.exp(eps)) - nits_to_pq(L * math.exp(-eps))
    return (2.0 * eps) / max(dpq, 1e-12)


_BARTEN_CACHE: dict[tuple[int, int], float] = {}


def barten_csf(u_cpd: float, L_nits: float, X0: float = 40.0) -> float:
    """
    Exact Barten (1999) / ITU-R BT.2246-4 Contrast Sensitivity Function S(u, L).
    Cached on quantized (u, log10(L)) grid for fast 2D evaluation.
    """
    L_eff = max(L_nits, 1e-3)
    key = (int(round(u_cpd * 10.0)), int(round(math.log10(L_eff) * 200.0)))
    cached = _BARTEN_CACHE.get(key)
    if cached is not None:
        return cached

    d = 5.0 - 3.0 * math.tanh(0.4 * math.log10(L_eff * X0 * X0 / 1600.0))
    sigma = math.hypot(0.5 / 60.0, (0.08 / 60.0) * d)
    M_opt = math.exp(-2.0 * (math.pi ** 2) * (sigma ** 2) * (u_cpd ** 2))
    E = (math.pi * d * d * 0.25) * L_eff * (1.0 - (d / 9.7) ** 2 + (d / 12.4) ** 4)
    X_max = 12.0
    N_max = 15.0
    k = 3.0
    T = 0.1
    eta = 0.03
    p = 1.2274e6
    phi0 = 3e-8
    u0 = 7.0
    X = (1.0 / (X0 * X0) + 1.0 / (X_max * X_max) + (u_cpd * u_cpd) / (N_max * N_max)) ** -0.5
    M_as = 1.0 / (X * X)
    S = (M_opt / k) / math.sqrt(
        (2.0 / T) * M_as * (1.0 / max(eta * p * E, 1e-12) + phi0 / max(1.0 - math.exp(-((u_cpd / u0) ** 2)), 1e-12))
    )
    _BARTEN_CACHE[key] = S
    return S


def jnd_per_pq_step(pq: float, u_cpd: float = 11.0) -> float:
    """Approximate JND visibility per 1.0 PQ unit at spatial frequency u_cpd."""
    L = pq_to_nits(pq) + DEFAULT_AMBIENT_REFL_NITS
    return 0.5 * pq_weber_jacobian(L) * barten_csf(u_cpd, L)


def rgb2020_pq_to_ictcp(rgb_pq: tuple[float, float, float]) -> tuple[float, float, float]:
    """Exact ITU-R BT.2100 BT.2020 PQ RGB -> Dolby ICtCp."""
    r = pq_to_lin(rgb_pq[0])
    g = pq_to_lin(rgb_pq[1])
    b = pq_to_lin(rgb_pq[2])
    L = (1688.0 * r + 2146.0 * g + 262.0 * b) / 4096.0
    M = (683.0 * r + 2951.0 * g + 462.0 * b) / 4096.0
    S = (99.0 * r + 309.0 * g + 3688.0 * b) / 4096.0
    Lp, Mp, Sp = lin_to_pq(L), lin_to_pq(M), lin_to_pq(S)
    I = 0.5 * (Lp + Mp)
    Ct = (6610.0 * Lp - 13613.0 * Mp + 7003.0 * Sp) / 4096.0
    Cp = (17933.0 * Lp - 17390.0 * Mp - 543.0 * Sp) / 4096.0
    return I, Ct, Cp


def delta_e_itp(
    c1: tuple[float, float, float], c2: tuple[float, float, float]
) -> tuple[float, float, float, float]:
    """
    ITU-R BT.2124 Delta-E ITP (1.0 ~= 1 JND across HDR BT.2020 volume).
    Returns (de_total, de_luma, de_chroma, dhue_deg).
    """
    I1, Ct1, Cp1 = rgb2020_pq_to_ictcp(c1)
    I2, Ct2, Cp2 = rgb2020_pq_to_ictcp(c2)
    dI = I2 - I1
    dCt = 0.5 * (Ct2 - Ct1)
    dCp = Cp2 - Cp1
    de_luma = 720.0 * abs(dI)
    de_chroma = 720.0 * math.hypot(dCt, dCp)
    de_total = 720.0 * math.sqrt(dI * dI + dCt * dCt + dCp * dCp)
    c_mag1 = math.hypot(0.5 * Ct1, Cp1)
    c_mag2 = math.hypot(0.5 * Ct2, Cp2)
    if c_mag1 > 0.01 and c_mag2 > 0.01:
        h1 = math.degrees(math.atan2(Cp1, 0.5 * Ct1))
        h2 = math.degrees(math.atan2(Cp2, 0.5 * Ct2))
        dhue = abs((h2 - h1 + 180.0) % 360.0 - 180.0)
    else:
        dhue = 0.0
    return de_total, de_luma, de_chroma, dhue


def pq_chroma_proxy(rgb_pq: tuple[float, float, float]) -> float:
    """Fast perceptual saturation proxy in PQ [0, 1] matching EOTF_Boost_X36.fx."""
    c_max = max(rgb_pq[0], rgb_pq[1], rgb_pq[2])
    c_min = min(rgb_pq[0], rgb_pq[1], rgb_pq[2])
    return (c_max - c_min) / max(c_max, 1e-4)


def apply_eotf_boost_sim(
    img_rgb_pq: list[list[tuple[float, float, float]]], boost_mult: float = 1.5, rolloff_knee_nits: float = 500.0, peak_nits: float = 1300.0
) -> list[list[tuple[float, float, float]]]:
    """
    Simulate EOTF Boost X36 post-sharpen luminance boost with smooth highlight roll-off
    so benchmarks measure artifacts as actually displayed on a QD-OLED panel.
    """
    H = len(img_rgb_pq)
    W = len(img_rgb_pq[0])
    out = [[(0.0, 0.0, 0.0)] * W for _ in range(H)]
    for y in range(H):
        for x in range(W):
            r, g, b = img_rgb_pq[y][x]
            lr, lg, lb = pq_to_nits(r), pq_to_nits(g), pq_to_nits(b)
            L = 0.2627 * lr + 0.6780 * lg + 0.0593 * lb
            if L <= 1e-6:
                out[y][x] = (r, g, b)
                continue
            # Smooth roll-off above rolloff_knee_nits towards peak_nits
            t = smoothstep(rolloff_knee_nits, peak_nits, L)
            eff_gain = 1.0 + (boost_mult - 1.0) * (1.0 - t)
            out[y][x] = (
                nits_to_pq(min(lr * eff_gain, peak_nits)),
                nits_to_pq(min(lg * eff_gain, peak_nits)),
                nits_to_pq(min(lb * eff_gain, peak_nits)),
            )
    return out


# ---------------------------------------------------------------------------
# 2D Separable Gaussian, CIE Glare, and Multi-Scale ColorVideoVDP-Style Observer
# ---------------------------------------------------------------------------

def _gaussian_1d(sigma: float) -> list[float]:
    rad = max(1, int(math.ceil(sigma * 2.5)))
    k = [math.exp(-0.5 * (i * i) / (sigma * sigma)) for i in range(-rad, rad + 1)]
    s = sum(k)
    return [v / s for v in k]


def blur2d(grid: list[list[float]], sigma: float) -> list[list[float]]:
    H = len(grid)
    W = len(grid[0])
    k = _gaussian_1d(sigma)
    rad = len(k) // 2
    tmp = [[0.0] * W for _ in range(H)]
    for y in range(H):
        row = grid[y]
        trow = tmp[y]
        for x in range(W):
            acc = 0.0
            for j, w in enumerate(k):
                xx = x + j - rad
                if xx < 0:
                    xx = 0
                elif xx >= W:
                    xx = W - 1
                acc += row[xx] * w
            trow[x] = acc
    out = [[0.0] * W for _ in range(H)]
    for y in range(H):
        orow = out[y]
        for x in range(W):
            acc = 0.0
            for j, w in enumerate(k):
                yy = y + j - rad
                if yy < 0:
                    yy = 0
                elif yy >= H:
                    yy = H - 1
                acc += tmp[yy][x] * w
            orow[x] = acc
    return out


def compute_veiling_glare_2d(
    L_nits: list[list[float]], ppd: float = DEFAULT_PPD, age: float = 30.0
) -> list[list[float]]:
    """
    Approximate local CIE Stiles-Holladay intraocular veiling luminance (cd/m^2)
    for small viewing angles (~0.05..0.5 deg, radius ~3..6 px at 68 ppd).
    Models why bright HDR emissives on dark backgrounds carry a natural ocular veil.
    """
    age_factor = 1.0 + (age / 70.0) ** 4
    # Two-scale ocular PSF approximation (compact scatter + wider veil)
    # Normalized so a uniform field L adds ~0.04*L veiling luminance (typical young eye).
    g_near = blur2d(L_nits, 2.5)
    g_wide = blur2d(L_nits, 6.0)
    scale = 0.035 * age_factor
    H = len(L_nits)
    W = len(L_nits[0])
    return [[scale * (0.65 * g_near[y][x] + 0.35 * g_wide[y][x]) for x in range(W)] for y in range(H)]


def rgb_img_to_luma_nits(img_rgb_pq: list[list[tuple[float, float, float]]]) -> list[list[float]]:
    H = len(img_rgb_pq)
    W = len(img_rgb_pq[0])
    out = [[0.0] * W for _ in range(H)]
    for y in range(H):
        row = img_rgb_pq[y]
        orow = out[y]
        for x in range(W):
            r, g, b = row[x]
            orow[x] = 0.2627 * pq_to_nits(r) + 0.6780 * pq_to_nits(g) + 0.0593 * pq_to_nits(b) + DEFAULT_AMBIENT_REFL_NITS
    return out


def rgb_img_to_chroma_map(img_rgb_pq: list[list[tuple[float, float, float]]]) -> list[list[float]]:
    H = len(img_rgb_pq)
    W = len(img_rgb_pq[0])
    return [[pq_chroma_proxy(img_rgb_pq[y][x]) for x in range(W)] for y in range(H)]


def hvs_vdp_compare(
    test_rgb_pq: list[list[tuple[float, float, float]]],
    ref_rgb_pq: list[list[tuple[float, float, float]]],
    ppd: float = DEFAULT_PPD,
    margin: int = 4,
) -> dict[str, float]:
    """
    Multi-scale HVS perceptual difference predictor combining:
      - Display photometry + CIE Stiles-Holladay intraocular veiling glare
      - 3 spatial frequency bands (fine ~24 cpd, med ~11 cpd, low ~4.5 cpd)
      - Peli local band-limited contrast normalized by Barten (1999) CSF
      - ColorVideoVDP (2024) mutual masking (p=2.264, q_ach=1.303) + Switkes chromatic masking
    Returns dict with per-band mean/p99 perceptual distortion (VDP units) and combined score.
    """
    H = len(ref_rgb_pq)
    W = len(ref_rgb_pq[0])
    L_ref = rgb_img_to_luma_nits(ref_rgb_pq)
    L_tst = rgb_img_to_luma_nits(test_rgb_pq)
    veil_ref = compute_veiling_glare_2d(L_ref, ppd=ppd)
    veil_tst = compute_veiling_glare_2d(L_tst, ppd=ppd)
    chroma_ref = rgb_img_to_chroma_map(ref_rgb_pq)

    # Effective retinal luminance (emitted + ocular veiling glare)
    R_eff = [[L_ref[y][x] + veil_ref[y][x] for x in range(W)] for y in range(H)]
    T_eff = [[L_tst[y][x] + veil_tst[y][x] for x in range(W)] for y in range(H)]

    # 3-scale Gaussian pyramid -> DoG bands matching 24 cpd, 11 cpd, 4.5 cpd
    g1_r, g1_t = blur2d(R_eff, 0.85), blur2d(T_eff, 0.85)
    g2_r, g2_t = blur2d(R_eff, 1.80), blur2d(T_eff, 1.80)
    g3_r, g3_t = blur2d(R_eff, 3.80), blur2d(T_eff, 3.80)

    # Spatial frequencies (cycles per degree)
    bands = [
        ("fine", 0.35 * ppd, R_eff, g1_r, T_eff, g1_t, g1_r),
        ("med",  0.16 * ppd, g1_r,  g2_r, g1_t,  g2_t, g2_r),
        ("low",  0.065 * ppd, g2_r, g3_r, g2_t,  g3_t, g3_r),
    ]

    p_exp = 2.264
    q_ach = 1.303
    k_ach = 0.08
    k_chr = 1.25  # Switkes/ColorVideoVDP chromatic-masks-achromatic factor

    out: dict[str, float] = {}
    band_means = []
    band_p99s = []

    for bname, u_cpd, r_hi, r_lo, t_hi, t_lo, bkg in bands:
        # Compute CSF-normalized Peli contrast and mutual masking
        c_diff_grid = [[0.0] * W for _ in range(H)]
        c_mm_grid = [[0.0] * W for _ in range(H)]
        for y in range(H):
            for x in range(W):
                lbkg = max(bkg[y][x], 0.02)
                S = barten_csf(u_cpd, lbkg)
                cr = ((r_hi[y][x] - r_lo[y][x]) / lbkg) * S
                ct = ((t_hi[y][x] - t_lo[y][x]) / lbkg) * S
                c_diff_grid[y][x] = abs(ct - cr)
                c_mm_grid[y][x] = min(abs(ct), abs(cr))

        # Spatial pooling of mutual masker (ColorVideoVDP Eq. 11)
        mm_pow = [[c_mm_grid[y][x] ** q_ach for x in range(W)] for y in range(H)]
        mask_pool = blur2d(mm_pow, 1.2)

        vals = []
        for y in range(margin, H - margin):
            for x in range(margin, W - margin):
                cmask = k_ach * mask_pool[y][x] + k_chr * (chroma_ref[y][x] ** 1.5) * 4.0
                # Perceptual JND-like response D^(1/p)
                d_val = (c_diff_grid[y][x] ** p_exp) / (1.0 + cmask)
                # Retinal soft clamp (ColorVideoVDP Eq. 13)
                d_clamped = (64.0 * d_val) / (64.0 + d_val)
                vals.append(d_clamped ** (1.0 / p_exp))

        vals.sort()
        mean_v = sum(vals) / max(len(vals), 1)
        p99_v = vals[int(0.99 * (len(vals) - 1))] if vals else 0.0
        out[f"{bname}_mean"] = mean_v
        out[f"{bname}_p99"] = p99_v
        band_means.append(mean_v)
        band_p99s.append(p99_v)

    # Combined multi-band perceptual distortion (emphasizes low/med bands where halos live)
    out["vdp_mean"] = 0.25 * band_means[0] + 0.40 * band_means[1] + 0.35 * band_means[2]
    out["vdp_p99"] = 0.25 * band_p99s[0] + 0.40 * band_p99s[1] + 0.35 * band_p99s[2]
    return out


def compute_sqri_jnd(
    img_rgb_pq: list[list[tuple[float, float, float]]], margin: int = 4
) -> float:
    """
    Barten (1990 / 1999) Square-Root Integral (SQRI) human perceived sharpness (acutance)
    in Just-Noticeable Differences (JNDs):

        J_SQRI = (1 / ln 2) * integral sqrt(M(u) * S_Barten(u, L_adapt)) d(ln u)

    Evaluated across 4 retinal spatial-frequency octaves (4.5, 8.5, 15, 26 cpd at 68.4 ppd)
    in linear HDR luminance. A +1.0 JND delta represents one clearly perceptible step in
    human-perceived image sharpness.
    """
    H = len(img_rgb_pq)
    W = len(img_rgb_pq[0])
    L_nits = rgb_img_to_luma_nits(img_rgb_pq)
    g1 = blur2d(L_nits, 0.60)
    g2 = blur2d(L_nits, 1.15)
    g3 = blur2d(L_nits, 2.10)
    g4 = blur2d(L_nits, 3.80)
    bands = (
        (26.0, L_nits, g1, 0.79),
        (15.0, g1,     g2, 0.65),
        (8.5,  g2,     g3, 0.60),
        (4.5,  g3,     g4, 0.59),
    )
    inv_ln2 = 1.0 / math.log(2.0)
    sqri = 0.0
    for u_cpd, hi_b, lo_b, dln_u in bands:
        acc = 0.0
        cnt = 0
        for y in range(margin, H - margin):
            hrow = hi_b[y]
            lrow = lo_b[y]
            arow = g4[y]
            for x in range(margin, W - margin):
                L_ad = arow[x] if arow[x] > 0.5 else 0.5
                m = abs(hrow[x] - lrow[x]) / L_ad
                acc += math.sqrt(m * barten_csf(u_cpd, L_ad))
                cnt += 1
        sqri += inv_ln2 * (acc / max(cnt, 1)) * dln_u
    return sqri

