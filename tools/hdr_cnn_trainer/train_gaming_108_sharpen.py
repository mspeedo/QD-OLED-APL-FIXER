#!/usr/bin/env python3
"""Gaming-focused data-quality & multi-intensity refinement of the 108-MAC 9-tap HDR sharpener.

Preserves the exact 108-MAC decoupled dual-branch 9-tap architecture
(Fast9 9->4->4->1 + Protection 12->4->1, zero extra texture fetches, identical
0.227 ms runtime to current prot_new) while upgrading:
  1. Training data quality: 6 controlled linear-light HDR gaming scenarios
     - dark_foliage_clouds: dark textured foliage/branches against glowing HDR clouds
     - subpixel_wires: 8x-supersampled subpixel wires (0.12-0.75 px) with jitter/TAA aliasing
     - textured_object_bright_bg: richly textured interiors (bark/stone/brick) vs bright HDR sky
     - metallic_specular: brushed metal grain with intense GGX-like specular streaks & micro-glints
     - taa_degradation: 4-frame Halton-jittered TAA accumulation + subpixel shift + variance clamp
     - already_sharp: crisp native textures/edges that must not be over-sharpened
     combined with the verified 120-HDRI corpus and legacy stress scenarios.
  2. Multi-intensity protection & recoverable-vs-harmful discrimination across
     0.5x, 1.0x, 1.5x, and 2.0x sharpening intensity using an oracle safe-gain
     target so the network preserves genuinely recoverable detail instead of
     blanket-suppressing uncertain pixels.
  3. Direct apples-to-apples benchmarking against both the legacy teacher
     (b46b523) and current prot_new (prot_only-s43-e16) on real HDRIs, the
     192-tile legacy stress audit, and a disjoint 192-tile gaming stress audit.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import train_consolidated_sharpen as base
import train_dual_branch_108_sharpen as db108

NAME = "gaming_108"
MACS = 108
TRAIN_SEED = 960000
VAL_GAMING_SEED = 1460000
TEST_GAMING_SEED = 1760000
AUDIT_LEGACY_SEED = 1810000
AUDIT_GAMING_SEED = 1960000
CORPUS_MANIFEST = db108.CORPUS_MANIFEST

STRENGTHS_EXT = (0.5, 1.0, 1.5, 2.0)

LEGACY_SCENARIOS = db108.SCENARIOS
GAMING_SCENARIOS = (
    "dark_foliage_clouds",
    "subpixel_wires",
    "textured_object_bright_bg",
    "metallic_specular",
    "taa_degradation",
    "already_sharp",
)
ALL_SYNTH_SCENARIOS = GAMING_SCENARIOS + LEGACY_SCENARIOS
# 70% new controlled gaming scenarios + 30% legacy stress scenarios within the synthetic batch.
SYNTH_WEIGHTS = np.array([
    0.13, 0.12, 0.13, 0.11, 0.11, 0.10,  # 6 new gaming scenarios (sum = 0.70)
    0.08, 0.07, 0.07, 0.03, 0.03, 0.02,  # 6 legacy scenarios (sum = 0.30)
], dtype=np.float64)
SYNTH_WEIGHTS /= SYNTH_WEIGHTS.sum()

# Exact weights of current deployed prot_new (prot_only-s43-e16, run 46748952583)
# for direct baseline benchmarking and optional warm-start initialization.
PROT_NEW_BASELINE = dict(
    b1=[-1.113410950, -0.367344052, -0.823908925, -0.267839551],
    w1=[
        [0.738568246, 1.584003925, 1.054795742, -0.200436190],
        [0.568925142, 0.115491763, -0.344874740, 1.243169665],
        [-0.022535151, 0.001515907, -0.008486887, -0.327514261],
        [-0.566497147, -0.093570553, 0.240914389, 0.663089991],
        [0.471183419, 0.067942537, -0.295762360, 0.255396843],
        [0.064423859, 0.184396476, 0.006154021, 0.270800322],
        [-0.189263985, -0.067772418, 0.102950148, 0.320655614],
        [-0.008054100, 0.156660318, 0.106949568, -0.380908132],
        [0.042735692, 0.035020240, 0.135013029, -0.318512112],
        [0.989515007, 1.210783124, 1.164963365, -0.112392507],
        [0.429422140, -0.654878914, -0.043288358, 0.030786190],
        [0.406847626, -0.849546790, -0.265387118, 0.316156566],
    ],
    w2=[-0.933911443, 1.604357600, -1.428260088, -0.511258721],
    b2=1.153606653,
)


def make_model(init="teacher"):
    m = db108.DualBranch108()
    if init == "prot_new":
        with torch.no_grad():
            m.prot.weight.copy_(torch.tensor(PROT_NEW_BASELINE["w1"], dtype=torch.float32).T)
            m.prot.bias.copy_(torch.tensor(PROT_NEW_BASELINE["b1"], dtype=torch.float32))
            m.gain.weight.copy_(torch.tensor(PROT_NEW_BASELINE["w2"], dtype=torch.float32).reshape(1, 4))
            m.gain.bias.fill_(float(PROT_NEW_BASELINE["b2"]))
    elif init != "teacher":
        raise ValueError(f"Unknown init: {init}")
    return m


# ---------------------------------------------------------------------------
# Controlled Linear-Light HDR Gaming Scenario Generators
# ---------------------------------------------------------------------------

def _pq_to_lin(pq):
    return base.prev.pq_to_linear(pq)


def _lin_to_pq(lin):
    return base.prev.linear_to_pq(lin)


def _fbm_field(h, w, rng, octaves=(4, 9, 20), weights=(0.55, 0.30, 0.15)):
    acc = np.zeros((h, w), dtype=np.float32)
    for gs, wt in zip(octaves, weights):
        small = rng.normal(0.0, 1.0, (max(2, gs), max(2, gs))).astype(np.float32)
        up = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        acc += wt * up
    std = float(acc.std())
    return acc / max(std, 1e-5)


def _organic_texture(u, v, rng, h, w):
    """Multi-frequency wood bark / stone / foliage / fabric micro-texture in [-1, 1]."""
    mode = int(rng.integers(0, 4))
    if mode == 0:
        # Bark / brushed directional grain + cross-detail
        f1 = rng.uniform(0.18, 0.42)
        f2 = rng.uniform(0.05, 0.16)
        warp = 1.4 * _fbm_field(h, w, rng, (4, 8), (0.65, 0.35))
        tex = 0.65 * np.sin(2.0 * np.pi * (f1 * u + 0.35 * warp)) + 0.35 * _fbm_field(h, w, rng, (12, 28), (0.55, 0.45))
    elif mode == 1:
        # Multi-octave rock / foliage speckle
        tex = _fbm_field(h, w, rng, (8, 18, 36), (0.35, 0.35, 0.30)) * 0.55
    elif mode == 2:
        # Architectural brick / stone masonry / woven grid
        pu = rng.uniform(3.0, 8.0)
        pv = rng.uniform(2.2, 6.0)
        ph = rng.uniform(0.0, 4.0)
        row = np.floor((v + ph) / pv)
        u_off = u + 0.5 * pu * (row % 2)
        du = np.abs(((u_off + ph) % pu) / pu - 0.5)
        dv = np.abs(((v + ph) % pv) / pv - 0.5)
        mortar = np.maximum(du > 0.44, dv > 0.42).astype(np.float32)
        tex = (0.35 - 0.85 * mortar) + 0.25 * _fbm_field(h, w, rng, (10, 24), (0.6, 0.4))
    else:
        # Grass blades / fine needles
        f1 = rng.uniform(0.22, 0.46)
        f2 = rng.uniform(0.14, 0.34)
        ph = rng.uniform(0.0, 6.28)
        tex = 0.55 * np.sin(2.0 * np.pi * f1 * u + ph + 0.5 * np.sin(0.35 * v)) + 0.45 * np.cos(2.0 * np.pi * f2 * (u * 0.8 + v * 0.6))
    return np.clip(tex, -1.5, 1.5).astype(np.float32)


def _simulate_taa_degrade(lin_hi, ref, S, rng, strength_bias="normal"):
    """Realistic game TAA degradation: Halton subpixel jitter + temporal history
    accumulation + tiny subpixel motion shift + neighborhood variance clamp,
    mixed with occasional slight optical/upscale softening.
    """
    n = ref.shape[0]
    # 4-frame Halton-2,3 subpixel offsets in supersampled grid [0, S)
    halton = ((0, 0), (S // 2, S // 3), (S // 4, (2 * S) // 3), ((3 * S) // 4, S // 6))
    # Tiny subpixel residual motion / Catmull-Rom resample drift
    dx = float(rng.uniform(-0.35, 0.35))
    dy = float(rng.uniform(-0.35, 0.35))
    alpha = float(rng.uniform(0.18, 0.42)) if strength_bias == "normal" else float(rng.uniform(0.12, 0.28))

    # Build jittered frames in PQ-like perceptual space (matching typical TAA color space)
    frames = []
    ox0, oy0 = int(rng.integers(0, S)), int(rng.integers(0, S))
    for k, (hx, hy) in enumerate(halton):
        ox = (ox0 + hx) % S
        oy = (oy0 + hy) % S
        pts = lin_hi[oy::S, ox::S]
        # Slight per-frame subpixel shift mimicking imperfect motion vectors
        if k > 0 and (abs(dx) > 0.04 or abs(dy) > 0.04):
            M = np.array([[1.0, 0.0, dx * k / 3.0], [0.0, 1.0, dy * k / 3.0]], dtype=np.float32)
            pts = cv2.warpAffine(pts, M, (n, n), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        frames.append(_lin_to_pq(np.clip(pts, 0.0, 1.0)))

    # Temporal accumulation with 3x3 neighborhood variance clamping (classic game TAA!)
    hist = frames[0].copy()
    for cur in frames[1:]:
        # Resample history with mild bilinear softness (classic TAA reprojection blur)
        M_hist = np.array([[1.0, 0.0, float(rng.uniform(-0.22, 0.22))],
                           [0.0, 1.0, float(rng.uniform(-0.22, 0.22))]], dtype=np.float32)
        h_warp = cv2.warpAffine(hist, M_hist, (n, n), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        # 3x3 mean/std variance clip around current sample
        m1 = cv2.boxFilter(cur, -1, (3, 3), borderType=cv2.BORDER_REPLICATE)
        m2 = cv2.boxFilter(cur * cur, -1, (3, 3), borderType=cv2.BORDER_REPLICATE)
        sd = np.sqrt(np.maximum(m2 - m1 * m1, 0.0))
        gamma = float(rng.uniform(0.85, 1.35))
        h_clip = np.clip(h_warp, m1 - gamma * sd, m1 + gamma * sd)
        hist = (1.0 - alpha) * h_clip + alpha * cur

    out_lin = _pq_to_lin(np.clip(hist, 0.0, 1.0))
    # Mild optional post-TAA softness (e.g. DLSS/FSR/TAA slight softening)
    if rng.random() < 0.55:
        sig = float(rng.uniform(0.28, 0.72))
        out_lin = cv2.GaussianBlur(out_lin, (0, 0), sigmaX=sig, borderType=cv2.BORDER_REPLICATE)
    return out_lin


def gaming_tiles(scenario, count, seed, size=48):
    """Controlled high-resolution procedural HDR gaming scenes rendered in linear light."""
    if scenario in LEGACY_SCENARIOS:
        return base.prev.synthetic_tiles(scenario, count, seed, size=size)

    rng = np.random.default_rng(seed)
    n = size + 2
    S = 8 if scenario == "subpixel_wires" else 4
    hs = n * S
    yy, xx = np.mgrid[:hs, :hs].astype(np.float32) / float(S)
    xx -= n * 0.5
    yy -= n * 0.5

    xs, ys = [], []
    for i in range(count):
        theta = float(rng.uniform(0.0, 2.0 * np.pi))
        ct, st = math.cos(theta), math.sin(theta)
        u = xx * ct + yy * st
        v = -xx * st + yy * ct
        phase = float(rng.uniform(-3.0, 3.0))

        if scenario == "dark_foliage_clouds":
            # Bright glowing HDR clouds (PQ 0.62..0.92) behind dark/midtone textured leaves & twigs
            sky_base = float(rng.uniform(0.64, 0.86))
            cloud = _fbm_field(hs, hs, rng, (3, 7, 14), (0.60, 0.28, 0.12))
            bg_pq = np.clip(sky_base + rng.uniform(0.02, 0.09) * cloud, 0.55, 0.94)

            # Canopy mask: union of randomized organic leaf blobs + branch segments
            mask = np.zeros((hs, hs), dtype=bool)
            n_leaves = int(rng.integers(10, 24))
            for _ in range(n_leaves):
                cx = float(rng.uniform(-n * 0.48, n * 0.48))
                cy = float(rng.uniform(-n * 0.48, n * 0.48))
                ang = float(rng.uniform(0.0, np.pi))
                ca, sa = math.cos(ang), math.sin(ang)
                rx = float(rng.uniform(1.8, 7.5))
                ry = float(rng.uniform(0.7, 3.2))
                du = (xx - cx) * ca + (yy - cy) * sa
                dv = -(xx - cx) * sa + (yy - cy) * ca
                mask |= ((du / rx) ** 2 + (dv / ry) ** 2) < 1.0
            # Add 1-3 dark tree branches
            for _ in range(int(rng.integers(1, 4))):
                ang = float(rng.uniform(0.0, np.pi))
                bw = float(rng.uniform(0.55, 2.4))
                off = float(rng.uniform(-n * 0.35, n * 0.35))
                curv = float(rng.uniform(-0.02, 0.02))
                bu = xx * math.cos(ang) + yy * math.sin(ang)
                bv = -xx * math.sin(ang) + yy * math.cos(ang)
                mask |= np.abs(bu - off - curv * bv * bv) < (bw * 0.5)

            leaf_base = float(rng.uniform(0.10, 0.38))
            leaf_detail = _organic_texture(u, v, rng, hs, hs) * float(rng.uniform(0.025, 0.075))
            fg_pq = np.clip(leaf_base + leaf_detail, 0.04, 0.52)
            pq = np.where(mask, fg_pq, bg_pq)

        elif scenario == "subpixel_wires":
            # 8x supersampled subpixel wires/powerlines/fences at arbitrary angles & widths
            bg_base = float(rng.uniform(0.18, 0.85))
            bg_grad = float(rng.uniform(-0.004, 0.004)) * u + float(rng.uniform(-0.004, 0.004)) * v
            bg_cloud = float(rng.uniform(0.0, 0.04)) * _fbm_field(hs, hs, rng, (3, 7), (0.7, 0.3))
            pq = np.clip(bg_base + bg_grad + bg_cloud, 0.05, 0.93)

            n_wires = int(rng.integers(2, 6))
            for w_idx in range(n_wires):
                ang = theta + (0.0 if w_idx == 0 else float(rng.uniform(-1.3, 1.3)))
                wu = xx * math.cos(ang) + yy * math.sin(ang)
                wv = -xx * math.sin(ang) + yy * math.cos(ang)
                off = float(rng.uniform(-n * 0.38, n * 0.38))
                sag = float(rng.uniform(-0.015, 0.015))
                width = float(rng.uniform(0.12, 0.78))  # true subpixel to <1 px width!
                # High-contrast dark wire on bright sky OR sunlit wire on dark backdrop
                if bg_base > 0.52:
                    wire_val = float(rng.uniform(0.06, 0.32))
                else:
                    wire_val = float(rng.uniform(0.62, 0.94))
                dist = np.abs(wu - off - sag * wv * wv)
                pq = np.where(dist < (width * 0.5), wire_val, pq)

        elif scenario == "textured_object_bright_bg":
            # Richly textured foreground object (bark/stone/brick/grass) against bright HDR sky/water
            bg_base = float(rng.uniform(0.64, 0.90))
            bg_pq = np.clip(bg_base + float(rng.uniform(0.005, 0.045)) * _fbm_field(hs, hs, rng, (3, 8), (0.7, 0.3)), 0.55, 0.94)

            shape = int(rng.integers(0, 3))
            if shape == 0:
                # Curved silhouette edge (mountain/wall/tree trunk)
                edge = u + phase + float(rng.uniform(-0.025, 0.025)) * v * v
                mask = edge < 0.0
            elif shape == 1:
                # Vertical/angled trunk or pillar band
                width = float(rng.uniform(6.0, 18.0))
                mask = np.abs(u + phase + float(rng.uniform(-0.01, 0.01)) * v * v) < (width * 0.5)
            else:
                # Rounded object (balloon / boulder / roof)
                rx = float(rng.uniform(7.0, 18.0))
                ry = float(rng.uniform(7.0, 18.0))
                cx = float(rng.uniform(-8.0, 8.0))
                cy = float(rng.uniform(-8.0, 8.0))
                mask = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) < 1.0

            obj_base = float(rng.uniform(0.14, 0.48))
            obj_amp = float(rng.uniform(0.035, 0.115))
            fg_pq = np.clip(obj_base + obj_amp * _organic_texture(u, v, rng, hs, hs), 0.05, 0.62)
            pq = np.where(mask, fg_pq, bg_pq)

        elif scenario == "metallic_specular":
            # Brushed/curved metallic surface with intense HDR specular streaks & micro-glints
            metal_base = float(rng.uniform(0.12, 0.42))
            # Fine brushed metal streaks along u (recoverable micro-detail!)
            brushed = float(rng.uniform(0.018, 0.055)) * np.sin(2.0 * np.pi * float(rng.uniform(0.24, 0.46)) * v + 0.35 * _fbm_field(hs, hs, rng, (4, 10), (0.6, 0.4)))
            curvature = float(rng.uniform(-0.06, 0.06)) * (u / (n * 0.5))
            pq = np.clip(metal_base + brushed + curvature, 0.05, 0.58)

            # Add 1-3 intense GGX-like anisotropic specular highlights (PQ 0.72..0.98)
            for _ in range(int(rng.integers(1, 4))):
                cu = float(rng.uniform(-n * 0.32, n * 0.32))
                cv = float(rng.uniform(-n * 0.32, n * 0.32))
                su = float(rng.uniform(0.25, 1.8))
                sv = float(rng.uniform(0.8, 7.5))
                peak = float(rng.uniform(0.74, 0.97))
                # Heavy-tailed GGX-like falloff (sharper core + soft bloom skirt)
                r2 = ((u - cu) / su) ** 2 + ((v - cv) / sv) ** 2
                lobe = 1.0 / ((1.0 + 0.85 * r2) ** 2)
                pq = np.maximum(pq, metal_base + (peak - metal_base) * lobe)
            pq = np.clip(pq, 0.04, 0.98)

        elif scenario == "taa_degradation":
            # Rich multi-element game scene specifically degraded with Halton TAA + subpixel shift
            bg_pq = np.clip(float(rng.uniform(0.50, 0.85)) + 0.05 * _fbm_field(hs, hs, rng, (3, 7), (0.7, 0.3)), 0.10, 0.92)
            fg_base = float(rng.uniform(0.12, 0.48))
            fg_pq = np.clip(fg_base + float(rng.uniform(0.04, 0.12)) * _organic_texture(u, v, rng, hs, hs), 0.05, 0.72)
            edge = u + phase + float(rng.uniform(-0.03, 0.03)) * v * v
            pq = np.where(edge < 0.0, fg_pq, bg_pq)
            # Overlay thin high-contrast diagonal elements (grass/railing/wires)
            for _ in range(int(rng.integers(1, 4))):
                ang = float(rng.uniform(0.0, np.pi))
                wu = xx * math.cos(ang) + yy * math.sin(ang)
                off = float(rng.uniform(-n * 0.35, n * 0.35))
                w_px = float(rng.uniform(0.35, 1.4))
                val = float(rng.uniform(0.08, 0.28)) if bg_pq.mean() > 0.45 else float(rng.uniform(0.65, 0.90))
                pq = np.where(np.abs(wu - off) < w_px * 0.5, val, pq)

        elif scenario == "already_sharp":
            # Already-crisp multi-frequency textures + silhouettes (inp == ref or near-zero blur!)
            sub = int(rng.integers(0, 3))
            if sub == 0:
                base_v = float(rng.uniform(0.16, 0.65))
                amp = float(rng.uniform(0.04, 0.15))
                pq = np.clip(base_v + amp * _organic_texture(u, v, rng, hs, hs), 0.04, 0.92)
            elif sub == 1:
                low = float(rng.uniform(0.10, 0.45))
                high = float(rng.uniform(max(low + 0.18, 0.55), 0.90))
                edge = u + phase + float(rng.uniform(-0.02, 0.02)) * v * v
                tex = 0.045 * _organic_texture(u, v, rng, hs, hs)
                pq = np.clip(np.where(edge > 0.0, high, low + tex), 0.04, 0.94)
            else:
                # High-contrast foliage / crisp grid pattern
                freq = float(rng.uniform(0.16, 0.42))
                base_v = float(rng.uniform(0.20, 0.58))
                amp = float(rng.uniform(0.06, 0.18))
                pq = np.clip(base_v + amp * np.sign(np.sin(2.0 * np.pi * (freq * u + phase))) * 0.5 + 0.05 * _organic_texture(u, v, rng, hs, hs), 0.04, 0.92)
        else:
            raise ValueError(f"Unknown scenario: {scenario}")

        pq = np.clip(pq, 0.0, 1.0).astype(np.float32)
        lin_hi = _pq_to_lin(pq)
        ref = cv2.resize(lin_hi, (n, n), interpolation=cv2.INTER_AREA)

        # Apply scenario-realistic degradation in linear/PQ space
        if scenario == "already_sharp":
            if rng.random() < 0.75:
                inp = ref.copy()  # Strictly already sharp (e0 == 0!)
            else:
                # Very slight residual softness so transition is smooth
                inp = cv2.GaussianBlur(ref, (0, 0), sigmaX=float(rng.uniform(0.15, 0.30)), borderType=cv2.BORDER_REPLICATE)
        elif scenario == "taa_degradation":
            inp = _simulate_taa_degrade(lin_hi, ref, S, rng, strength_bias="strong")
        elif scenario == "subpixel_wires":
            mode_d = rng.random()
            if mode_d < 0.45:
                inp = _simulate_taa_degrade(lin_hi, ref, S, rng, strength_bias="normal")
            elif mode_d < 0.80:
                ox, oy = int(rng.integers(0, S)), int(rng.integers(0, S))
                point = lin_hi[oy::S, ox::S]
                mix = float(rng.uniform(0.35, 0.95))
                inp = ref * (1.0 - mix) + point * mix
            else:
                inp = ref.copy()
        elif scenario == "metallic_specular":
            if rng.random() < 0.55:
                inp = _simulate_taa_degrade(lin_hi, ref, S, rng, strength_bias="normal")
            elif rng.random() < 0.75:
                inp = cv2.GaussianBlur(ref, (0, 0), sigmaX=float(rng.uniform(0.30, 0.85)), borderType=cv2.BORDER_REPLICATE)
            else:
                inp = ref.copy()
        else:
            # dark_foliage_clouds / textured_object_bright_bg: mix of TAA, Gaussian blur, and 15% already-sharp
            mode_d = rng.random()
            if mode_d < 0.50:
                inp = _simulate_taa_degrade(lin_hi, ref, S, rng, strength_bias="normal")
            elif mode_d < 0.85:
                inp = cv2.GaussianBlur(ref, (0, 0), sigmaX=float(rng.uniform(0.32, 0.95)), borderType=cv2.BORDER_REPLICATE)
            else:
                inp = ref.copy()

        ip = _lin_to_pq(np.clip(inp, 0.0, 1.0))
        if scenario == "metallic_specular" and rng.random() < 0.55:
            # Add 2-8 bright subpixel metallic micro-glints / firefly sparkles
            for _ in range(int(rng.integers(2, 9))):
                gy, gx = int(rng.integers(2, n - 2)), int(rng.integers(2, n - 2))
                ip[gy, gx] = min(0.99, float(ip[gy, gx]) + float(rng.uniform(0.12, 0.42)))

        ip = np.round(np.clip(ip, 0.0, 1.0) * 1023.0) / 1023.0
        target = _lin_to_pq(np.clip(ref, 0.0, 1.0))[1:-1, 1:-1]
        xs.append(np.rint(np.clip(ip, 0.0, 1.0) * 65535.0).astype(np.uint16))
        ys.append(np.rint(np.clip(target, 0.0, 1.0) * 65535.0).astype(np.uint16))
    return np.stack(xs), np.stack(ys)


def build_gaming_synthetic(f, t):
    groups = []
    stats = {}
    for i, scenario in enumerate(ALL_SYNTH_SCENARIOS):
        sources = []
        counts = []
        n_shards = 3 if scenario in GAMING_SCENARIOS else 2
        for j in range(n_shards):
            seed = TRAIN_SEED + i * 1000 + j
            data = gaming_tiles(scenario, 64, seed)
            rows, n = base.mine_source(data, f, t, np.random.default_rng(seed + 100), 4096)
            sources.append(rows)
            counts.append(n)
        groups.append([[r[c] for r in sources if r[c] is not None] for c in range(len(base.CLASSES))])
        stats[scenario] = dict(
            seeds=[TRAIN_SEED + i * 1000 + j for j in range(n_shards)],
            tiles=64 * n_shards,
            counts=np.sum(counts, axis=0).tolist(),
        )
    print("Gaming + legacy synthetic training sources:", json.dumps(stats), flush=True)
    return groups, stats


def sample_synthetic(groups, rng, n):
    return torch.cat([base.sample(group, rng, int(k)) for group, k in zip(groups, rng.multinomial(n, SYNTH_WEIGHTS)) if k])


# ---------------------------------------------------------------------------
# Multi-Intensity Recoverable-vs-Harmful Loss (0.5x, 1.0x, 1.5x, 2.0x)
# ---------------------------------------------------------------------------

def huber(x):
    return F.smooth_l1_loss(x, torch.zeros_like(x), reduction="none")


def oracle_safe_gain(p, y, lo, hi, raw_clamped, strength):
    """Analytical per-pixel oracle gain in [0, 1] at given intensity.
    Computes how much of raw_clamped moves p strictly toward true sharp GT y
    without overshooting y or creating new excursion outside [lo, hi].
    Used strictly inside the training loss (zero GT leakage at inference).
    """
    d_full = raw_clamped * (0.22 * strength)
    guard = torch.where(d_full > 0.0, (p * 32.0).clamp(0.0, 1.0), torch.ones_like(p))
    step = d_full * guard
    ex0 = base.excursion(p, lo, hi)
    # Safe output interval that introduces zero new excursion beyond input
    safe_lo = (lo - ex0).clamp(0.0, 1.0)
    safe_hi = (hi + ex0).clamp(0.0, 1.0)
    # Ideal target clamped to safe interval
    y_safe = y.clamp(safe_lo, safe_hi)
    # Gain along `step` that lands on y_safe (0 if step opposes y_safe - p)
    same_sign = ((y_safe - p) * step) > 0.0
    denom = step.abs().clamp_min(1e-6)
    g_ideal = ((y_safe - p) / torch.where(step >= 0.0, denom, -denom)).clamp(0.0, 1.0)
    g_star = torch.where(same_sign & (step.abs() > 1e-5), g_ideal, torch.zeros_like(p))
    # Also ensure z(g_star) genuinely reduces |z - y|
    z_star = (p + step * g_star).clamp(0.0, 1.0)
    improves = ((p - y).abs() - (z_star - y).abs()) > (0.25 * base.CODE)
    return torch.where(improves, g_star, torch.zeros_like(p)), z_star, improves


def gaming_dual_branch_loss(m, a, t, improve, synthetic=False):
    raw, log_gain = m.heads(a)
    r, g = raw.clamp(-0.5, 0.5), log_gain.clamp(0.0, 1.0)
    target_raw = a[:, base.D] / 0.22
    with torch.no_grad():
        g_teacher = t(a)

    raw_loss = ((r - target_raw) / 0.08).square()
    gain_loss = (g - g_teacher).square()
    edge = (a[:, base.CLASS] == 6)
    relevant = target_raw.abs().clamp(max=0.1) / 0.1
    gain_out = (log_gain - g).square()
    raw_out = (raw - r).square() * (target_raw.abs() < 0.499)

    p, y, lo, hi = [a[:, i] for i in (base.P, base.Y, base.L, base.H)]
    target = a[:, base.T]
    e0 = (p - y).abs()
    ex0 = base.excursion(p, lo, hi)

    if not synthetic:
        # Real HDRI batch: preserve real quality at 0.5x/1.0x/1.5x AND add 2.0x safety + recoverable preservation!
        head = 0.65 * raw_loss + 1.35 * gain_loss * (0.25 + relevant + 2.0 * edge)
        zero = edge & (g_teacher < 1e-5)
        margin = 0.5 * zero * (log_gain + 0.015).clamp_min(0.0).square()

        # Extra 2.0x high-intensity real safety & recoverable-detail check
        z2 = base.output(p, r * g, 2.0)
        zt2 = base.output(p, target, 2.0)
        added2 = (base.excursion(z2, lo, hi) - ex0).clamp_min(0.0)
        tadded2 = (base.excursion(zt2, lo, hi) - ex0).clamp_min(0.0)
        amp2 = ((z2 - y).abs() - e0).clamp_min(0.0)
        tamp2 = ((zt2 - y).abs() - e0).clamp_min(0.0)
        xe2 = (added2 - tadded2).clamp_min(0.0)
        ae2 = (amp2 - tamp2).clamp_min(0.0)
        tail2 = (added2 - torch.maximum(tadded2, torch.full_like(tadded2, base.CODE * 0.5))).clamp_min(0.0)
        extra2 = (
            1.5 * huber(xe2 / 0.006)
            + 1.0 * huber(ae2 / 0.008)
            + 1.0 * edge.float() * huber(tail2 / base.CODE)
        )
        # Preserve recoverable real detail at 1.0x and 1.5x so the model does not over-damp texture
        rec_pen = 0.0
        for s_rec in (1.0, 1.5):
            with torch.no_grad():
                _, z_star, is_rec = oracle_safe_gain(p, y, lo, hi, target_raw, s_rec)
            zs = base.output(p, r * g, s_rec)
            regret = ((zs - y).abs() - (z_star - y).abs()).clamp_min(0.0)
            rec_pen = rec_pen + 0.45 * is_rec.float() * huber(regret / (0.006 * s_rec))

        return base.loss_rows(a, r * g, improve) + head + 0.25 * gain_out + 0.10 * raw_out + margin + 0.35 * extra2 + 0.5 * rec_pen

    # Controlled gaming + legacy synthetic scenes:
    # Check teacher harm across ALL intensities (0.5x, 1.0x, 1.5x, 2.0x), not just 1.0x!
    with torch.no_grad():
        teacher_harm = torch.zeros_like(p, dtype=torch.bool)
        for s_chk in STRENGTHS_EXT:
            zt = base.output(p, target, s_chk)
            tamp = ((zt - y).abs() - e0).clamp_min(0.0)
            tadded = (base.excursion(zt, lo, hi) - ex0).clamp_min(0.0)
            # Slightly tighter threshold on high intensities so 1.5x/2.0x leaks are unshackled
            thr = 0.25 * base.CODE * (1.0 if s_chk <= 1.0 else 1.25)
            teacher_harm |= (tamp > thr) | (tadded > thr)
        # Already-sharp pixels (e0 < 0.35 CODE) where raw sharpening would amplify contrast
        already_sharp_px = (e0 < 0.35 * base.CODE) & (target_raw.abs() > 0.015)

    safe_mask = (~teacher_harm & ~already_sharp_px).float()
    harm_mask = (teacher_harm | already_sharp_px).float()

    base_term = safe_mask * (
        base.loss_rows(a, r * g, 0.0)
        + 1.15 * gain_loss * (0.25 + relevant + 2.0 * edge)
    )
    zero_clean = edge & (g_teacher < 1e-5)
    clean_zero = 0.45 * safe_mask * zero_clean.float() * (log_gain + 0.015).clamp_min(0.0).square()

    extra = 0.0
    for strength in STRENGTHS_EXT:
        sw = 0.85 if strength == 0.5 else (1.0 if strength == 1.0 else (1.15 if strength == 1.5 else 1.25))
        z = base.output(p, r * g, strength)
        teacher = base.output(p, target, strength)
        amp = ((z - y).abs() - e0).clamp_min(0.0)
        tamp = ((teacher - y).abs() - e0).clamp_min(0.0)
        added = (base.excursion(z, lo, hi) - ex0).clamp_min(0.0)
        tadded = (base.excursion(teacher, lo, hi) - ex0).clamp_min(0.0)

        with torch.no_grad():
            g_star, z_star, is_rec = oracle_safe_gain(p, y, lo, hi, target_raw, strength)

        ae = (amp - tamp).clamp_min(0.0)
        xe = (added - tadded).clamp_min(0.0)
        tail = (added - torch.maximum(tadded, torch.full_like(tadded, base.CODE * 0.5))).clamp_min(0.0)

        # 1. Harmful contrast amplification & excursion penalty (stronger where teacher leaked or pixel is already sharp)
        harm_w = 0.20 + 0.65 * harm_mask * (~is_rec).float()
        harm_term = (
            1.8 * huber(ae / (0.004 * strength))
            + 2.0 * huber(xe / (0.003 * strength))
            + 1.1 * huber(tail / base.CODE)
            + harm_w * (huber(amp / (0.004 * strength)) + 1.25 * huber(added / (0.003 * strength)))
        )

        # 2. Recoverable detail preservation: reward matching safe ground-truth recovery
        #    so the network distinguishes true TAA-blurred texture from harmful amplification!
        rec_regret = ((z - y).abs() - (z_star - y).abs()).clamp_min(0.0)
        rec_term = is_rec.float() * (
            1.35 * huber(rec_regret / (0.005 * strength))
            + 0.45 * (g - g_star).square()
        )

        # 3. Direct push toward zero ONLY on genuinely harmful non-recoverable pixels
        non_rec_harm = harm_mask * (~is_rec).float()
        harm_zero = 0.85 * non_rec_harm * (log_gain + 0.015).clamp_min(0.0).square()

        extra = extra + sw * (harm_term + rec_term + harm_zero)

    return base_term + 0.65 * raw_loss + 0.25 * gain_out + 0.10 * raw_out + clean_zero + extra / len(STRENGTHS_EXT)


@torch.no_grad()
def hard_pools(pools, m, t, improve):
    return [[a[torch.topk(gaming_dual_branch_loss(m, a, t, improve), max(1, len(a) // 4), sorted=False).indices]
             for a in group] for group in pools]


# ---------------------------------------------------------------------------
# Multi-Intensity Evaluation (0.5x, 1.0x, 1.5x, 2.0x) on Real, Legacy, Gaming
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_multi(directory, entries, f, t, models, seed, synth_count, scenarios, strengths=STRENGTHS_EXT):
    """Streaming 16-tile evaluation across real HDRI entries + synthetic scenarios at all strengths."""
    acc = {}

    def add_dataset(key, data):
        for start in range(0, len(data[0]), 16):
            x, y_full = base.batch(data, slice(start, start + 16), torch.device("cpu"))
            a_ref = base.training_rows(f, t, x, y_full)
            p = a_ref[:, base.P]
            y = a_ref[:, base.Y]
            lo = a_ref[:, base.L]
            hi = a_ref[:, base.H]
            raw_t = a_ref[:, base.T]
            raw_u = a_ref[:, base.D] / 0.22
            ex0 = base.excursion(p, lo, hi)
            e0 = (p - y).abs()
            strong_mask = (a_ref[:, base.CLASS] == 6)

            B = len(x)
            Hi = y_full.shape[-2] - 2
            Wi = y_full.shape[-1] - 2

            preds = {"two_network": raw_t}
            for name, mod in models.items():
                preds[name] = mod(a_ref)

            for s in strengths:
                sk = str(s)
                zt = base.output(p, raw_t, s)
                _, _, is_rec = oracle_safe_gain(p, y, lo, hi, raw_u, s)
                useful_m = ((p - y).abs() > (zt - y).abs() + 0.15 * base.CODE) | is_rec
                n_all = int(len(p))
                n_use = int(useful_m.sum())
                n_rec = int(is_rec.sum())
                n_str = int(strong_mask.sum())

                for name, pred in preds.items():
                    z = base.output(p, pred, s)
                    err = (z - y).abs()
                    added = (base.excursion(z, lo, hi) - ex0).clamp_min(0.0)
                    amp = (err - e0).clamp_min(0.0)

                    er2d = (z - y).reshape(B, Hi, Wi)
                    dx = er2d[:, :, 1:] - er2d[:, :, :-1]
                    dy = er2d[:, 1:, :] - er2d[:, :-1, :]

                    k = (key, sk, name)
                    if k not in acc:
                        acc[k] = dict(
                            pq_sse=0.0, n=0,
                            grad_sse=0.0, grad_n=0,
                            useful_sum=0.0, useful_n=0,
                            rec_sum=0.0, rec_n=0,
                            broad_added_sum=0.0, broad_tail_sum=0.0,
                            strong_added_sum=0.0, strong_tail_sum=0.0, strong_n=0,
                            amp_sum=0.0, teacher_sse=0.0,
                        )
                    st = acc[k]
                    st["pq_sse"] += float(err.double().square().sum())
                    st["n"] += n_all
                    st["grad_sse"] += float(dx.double().square().sum() + dy.double().square().sum())
                    st["grad_n"] += int(dx.numel() + dy.numel())
                    if n_use:
                        st["useful_sum"] += float(err[useful_m].double().sum())
                        st["useful_n"] += n_use
                    if n_rec:
                        st["rec_sum"] += float(err[is_rec].double().sum())
                        st["rec_n"] += n_rec
                    st["broad_added_sum"] += float(added.double().sum())
                    st["broad_tail_sum"] += float((added > base.CODE).double().sum())
                    if n_str:
                        st["strong_added_sum"] += float(added[strong_mask].double().sum())
                        st["strong_tail_sum"] += float((added[strong_mask] > base.CODE).double().sum())
                        st["strong_n"] += n_str
                    st["amp_sum"] += float(amp.double().sum())
                    st["teacher_sse"] += float((z - zt).double().square().sum())

    for e in entries:
        add_dataset("real", base.prev.source_data(directory, e))
    for i, sc in enumerate(scenarios):
        add_dataset(sc, gaming_tiles(sc, synth_count, seed + i * 97))

    report = {}
    for (sc, sk, name), st in acc.items():
        n = max(st["n"], 1)
        report.setdefault(sc, {}).setdefault(sk, {})[name] = dict(
            pq_rmse=math.sqrt(st["pq_sse"] / n),
            gradient_rmse=math.sqrt(st["grad_sse"] / max(st["grad_n"], 1)),
            useful_mae=(st["useful_sum"] / st["useful_n"]) if st["useful_n"] > 0 else None,
            recoverable_mae=(st["rec_sum"] / st["rec_n"]) if st["rec_n"] > 0 else None,
            broad_added=st["broad_added_sum"] / n,
            broad_tail=st["broad_tail_sum"] / n,
            strong_added=(st["strong_added_sum"] / st["strong_n"]) if st["strong_n"] > 0 else 0.0,
            strong_tail=(st["strong_tail_sum"] / st["strong_n"]) if st["strong_n"] > 0 else 0.0,
            amp_mae=st["amp_sum"] / n,
            teacher_rmse=math.sqrt(st["teacher_sse"] / n),
        )
    return report


def check_vs_ref(report, candidate, ref_name="two_network"):
    """Compute pass/fail checks vs ref_name across all scenarios & strengths in report."""
    checks = []
    for sc, strengths in report.items():
        for sk, row in strengths.items():
            c, r = row[candidate], row[ref_name]
            broad_tol = max(r["broad_added"] * 1.03, r["broad_added"] + 1e-6)
            strong_tol = max(r["strong_added"] * 1.03, r["strong_added"] + 1e-6)
            tail_tol = max(r["strong_tail"] * 1.05, r["strong_tail"] + 0.0005)
            amp_tol = max(r["amp_mae"] * 1.03, r["amp_mae"] + 1e-6)
            halo_def = max(
                0.0,
                (c["broad_added"] - broad_tol) / max(r["broad_added"], 1e-6),
                (c["strong_added"] - strong_tol) / max(r["strong_added"], 1e-6),
                (c["strong_tail"] - tail_tol) / max(r["strong_tail"], 1e-4),
                (c["amp_mae"] - amp_tol) / max(r["amp_mae"], 1e-6),
            )
            strict_ok = (
                c["broad_added"] <= r["broad_added"] + 1e-7
                and c["strong_added"] <= r["strong_added"] + 1e-7
                and c["strong_tail"] <= r["strong_tail"] + 1e-7
                and c["amp_mae"] <= r["amp_mae"] + 1e-7
            )
            qreg = {}
            for k in ("pq_rmse", "gradient_rmse", "useful_mae", "recoverable_mae"):
                if c[k] is not None and r[k] is not None and r[k] > 1e-9:
                    qreg[k] = (c[k] - r[k]) / r[k]
                else:
                    qreg[k] = None
            checks.append(dict(
                scenario=sc,
                strength=sk,
                safety=(halo_def == 0.0),
                strict_safety=strict_ok,
                halo_deficit=halo_def,
                quality_regression=qreg,
            ))
    return checks


def rank_candidate(sel_base_report, sel_gaming_report, name):
    """Selection-only ranking balancing real HDRIs, legacy stress, and 6 gaming scenarios at 0.5x-2.0x."""
    c_base = base.checks_for(sel_base_report, name)
    real = [c for c in c_base if c["scenario"] == "real"]
    real_q = [v for c in real for v in c["quality_regression"].values() if v is not None]
    qbad = max(0.0, max(real_q, default=0.0) - 0.008)
    hbad = max(c["halo_deficit"] for c in real)
    real_pass = all(c["safety"] for c in real) and qbad == 0.0

    # Multi-intensity gaming + real checks vs current prot_new_baseline
    c_gam = check_vs_ref(sel_gaming_report, name, ref_name="prot_new_baseline")
    g_real = [c for c in c_gam if c["scenario"] == "real"]
    g_syn = [c for c in c_gam if c["scenario"] != "real"]
    g_def = float(np.mean([min(c["halo_deficit"], 5.0) for c in g_syn]))
    g_real_def = float(np.mean([min(c["halo_deficit"], 5.0) for c in g_real])) if g_real else 0.0

    # Combined error improvement vs prot_new_baseline across 0.5x..2.0x
    pq_real = float(np.mean([c["quality_regression"]["pq_rmse"] for c in g_real if c["quality_regression"]["pq_rmse"] is not None])) if g_real else 0.0
    rec_real = float(np.mean([c["quality_regression"]["recoverable_mae"] for c in g_real if c["quality_regression"]["recoverable_mae"] is not None])) if g_real else 0.0
    pq_syn = float(np.mean([c["quality_regression"]["pq_rmse"] for c in g_syn if c["quality_regression"]["pq_rmse"] is not None]))
    broad_syn = float(np.mean([
        (sel_gaming_report[sc][sk][name]["broad_added"] - sel_gaming_report[sc][sk]["prot_new_baseline"]["broad_added"])
        / max(sel_gaming_report[sc][sk]["prot_new_baseline"]["broad_added"], 1e-5)
        for sc in GAMING_SCENARIOS for sk in sel_gaming_report[sc]
    ]))
    # Guard against timid under-sharpening: penalize recoverable detail regression > 1.5% on real
    rec_bad = max(0.0, rec_real - 0.015)

    return (
        not real_pass,
        round(qbad + hbad + rec_bad, 4),
        g_real_def > 0.05,
        g_def + 0.5 * g_real_def,
        pq_real + 0.6 * pq_syn + 0.15 * broad_syn + 0.5 * max(0.0, rec_real),
    )


def run_arm(arm_name, seed_inits, freeze_sharp, pools, synth, val, t, args):
    shortlist = {}
    history = []
    ns = round(args.batch * args.synth_fraction)
    nr = args.batch - ns

    for seed, init_kind in seed_inits:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        m = make_model(init_kind)
        if freeze_sharp:
            for p in m.sharp_params():
                p.requires_grad_(False)
            opt = torch.optim.AdamW(m.prot_params(), lr=args.prot_lr, weight_decay=1e-6)
        else:
            opt = torch.optim.AdamW(
                [
                    {"params": m.sharp_params(), "lr": args.sharp_lr},
                    {"params": m.prot_params(), "lr": args.prot_lr},
                ],
                weight_decay=1e-6,
            )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=args.min_lr)
        hard = None
        best = []
        milestones = {max(1, args.epochs // 3), max(1, (2 * args.epochs) // 3), args.epochs}

        for ep in range(args.epochs):
            improve = args.max_improve * max(0.0, (ep + 1 - 0.65 * args.epochs) / (0.35 * args.epochs))
            if ep >= 10 and (ep - 10) % 10 == 0:
                hard = hard_pools(pools, m, t, improve)
            total = 0.0
            m.train()
            for _ in range(args.steps):
                hn = nr // 2 if hard is not None else 0
                a = base.sample(pools, rng, nr - hn)
                if hn:
                    a = torch.cat((a, base.sample(hard, rng, hn)))
                s = sample_synthetic(synth, rng, ns)
                loss = (
                    nr * gaming_dual_branch_loss(m, a, t, improve, False).mean()
                    + ns * gaming_dual_branch_loss(m, s, t, improve, True).mean()
                ) / args.batch
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.5)
                opt.step()
                total += float(loss.detach())
            scheduler.step()
            m.eval()
            with torch.no_grad():
                vl = float(gaming_dual_branch_loss(m, val, t, 0.0, False).mean())
            if not math.isfinite(vl):
                raise RuntimeError(f"nonfinite selection loss in {arm_name} seed {seed} epoch {ep + 1}")
            history.append(dict(arm=arm_name, init=init_kind, seed=seed, epoch=ep + 1, train_loss=total / args.steps, selection_loss=vl))
            print(f"{NAME} [{arm_name}:{init_kind}] seed {seed} epoch {ep + 1}/{args.epochs}: {total / args.steps:.6f} / {vl:.6f}", flush=True)
            state = {k: v.detach().clone() for k, v in m.state_dict().items()}
            rec = (vl, seed, ep + 1, arm_name, init_kind, state)
            best.append(rec)
            best.sort(key=lambda q: q[0])
            best = best[:2]
            if (ep + 1) in milestones:
                shortlist[f"{arm_name}-s{seed}-e{ep + 1}"] = rec
        for rec in best:
            shortlist[f"{rec[3]}-s{rec[1]}-e{rec[2]}"] = rec
    return shortlist, history


def self_test():
    torch.manual_seed(42)
    f, t = base.FrozenFast9().eval(), base.FrozenRetention().eval()
    m_t = make_model("teacher")
    m_p = make_model("prot_new")

    for i, scenario in enumerate(GAMING_SCENARIOS):
        data = gaming_tiles(scenario, 3, TRAIN_SEED + 9000 + i)
        assert data[0].shape == (3, 50, 50) and data[1].shape == (3, 48, 48), (scenario, data[0].shape, data[1].shape)
        x, y = base.batch(data, slice(None), torch.device("cpu"))
        a = base.training_rows(f, t, x, y)

        # Explicit zero-GT-leakage test: zeroing y must produce 0.0 change in inference output!
        a_zero_y = base.training_rows(f, t, x, torch.zeros_like(y))
        with torch.no_grad():
            assert float((m_t(a) - m_t(a_zero_y)).abs().max()) < 1e-7, f"GT leakage in teacher model on {scenario}"
            assert float((m_p(a) - m_p(a_zero_y)).abs().max()) < 1e-7, f"GT leakage in prot_new model on {scenario}"
            if i == 0:
                assert float((m_t(a) - a[:, base.T]).abs().max()) < 1e-6
                pe = db108.parity(m_p, a)
                assert max(pe.values()) < 3e-6, f"export parity failed: {pe}"

        m_p.zero_grad(set_to_none=True)
        loss = gaming_dual_branch_loss(m_p, a, t, 0.05, synthetic=(i % 2 == 1)).mean()
        loss.backward()
        assert torch.isfinite(loss), f"non-finite loss on {scenario}"
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m_p.parameters())

    # Verify already_sharp generator truly produces near-zero input-vs-GT diff on >=50% of tiles
    as_x, as_y = gaming_tiles("already_sharp", 16, TRAIN_SEED + 9999)
    diffs = np.abs(as_x[:, 1:-1, 1:-1].astype(np.float32) - as_y.astype(np.float32)) / 65535.0
    exact_sharp_frac = float((diffs.mean(axis=(1, 2)) < 0.001).mean())
    assert exact_sharp_frac >= 0.50, f"already_sharp exact fraction too low: {exact_sharp_frac}"

    # Verify streaming evaluate_multi + check_vs_ref across all 6 gaming scenarios and 4 strengths
    rep = evaluate_multi(Path("."), [], f, t, {"prot_new_baseline": m_p.eval()}, TRAIN_SEED + 9500, 2, GAMING_SCENARIOS, STRENGTHS_EXT)
    chks = check_vs_ref(rep, "prot_new_baseline", "two_network")
    assert len(chks) == len(GAMING_SCENARIOS) * len(STRENGTHS_EXT), len(chks)

    print(
        f"Gaming108 self-test passed: all 6 gaming HDR generators, zero-GT-leakage, export parity, "
        f"multi-intensity (0.5x-2.0x) oracle safe-gain loss, streaming evaluate_multi ({len(chks)} checks) & gradients verified "
        f"(already_sharp exact={exact_sharp_frac:.2f}).",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="dataset/consolidated_120")
    p.add_argument("--out", default="dataset/gaming_108_results")
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--prot-lr", type=float, default=6e-4)
    p.add_argument("--sharp-lr", type=float, default=8e-5)
    p.add_argument("--min-lr", type=float, default=2e-5)
    p.add_argument("--synth-fraction", type=float, default=0.30)
    p.add_argument("--max-improve", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        self_test()
        return

    torch.set_num_threads(min(4, torch.get_num_threads()))
    directory = Path(args.data)
    manifest_bytes = (directory / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    if manifest_sha != CORPUS_MANIFEST:
        raise RuntimeError(f"Corpus manifest mismatch: {manifest_sha}")
    train, selection, test = ([x for x in manifest["sources"] if x["role"] == role] for role in ("train", "selection", "test"))
    assert (len(train), len(selection), len(test)) == (78, 18, 24)

    f, t = base.FrozenFast9().eval(), base.FrozenRetention().eval()
    pools, stats = base.build_pools(directory, train, f, t, args.seed, 3200)
    valp, _ = base.build_pools(directory, selection, f, t, args.seed + 30000, 800)
    val = base.sample(valp, np.random.default_rng(args.seed + 32000), 65536)
    synth, synth_stats = build_gaming_synthetic(f, t)

    teacher_model = make_model("teacher").eval()
    prot_new_model = make_model("prot_new").eval()
    with torch.no_grad():
        teacher_vl = float(gaming_dual_branch_loss(teacher_model, val, t, 0.0, False).mean())
        prot_new_vl = float(gaming_dual_branch_loss(prot_new_model, val, t, 0.0, False).mean())

    shortlist = {
        "teacher_baseline": (teacher_vl, 0, 0, "teacher_baseline", "teacher", {k: v.detach().clone() for k, v in teacher_model.state_dict().items()}),
        "prot_new_baseline": (prot_new_vl, 43, 16, "prot_new_baseline", "prot_new", {k: v.detach().clone() for k, v in prot_new_model.state_dict().items()}),
    }
    history = []

    # Arm A: Frozen Fast9 + refined 12->4->1 protection (1 seed from teacher, 1 seed from prot_new)
    s_prot, h_prot = run_arm("prot_only", [(args.seed, "teacher"), (args.seed + 1, "prot_new")], True, pools, synth, val, t, args)
    shortlist.update(s_prot)
    history.extend(h_prot)

    # Arm B: Jointly refined 108-MAC dual-branch (1 seed from teacher, 1 seed from prot_new)
    s_joint, h_joint = run_arm("joint_108", [(args.seed + 2, "teacher"), (args.seed + 3, "prot_new")], False, pools, synth, val, t, args)
    shortlist.update(s_joint)
    history.extend(h_joint)

    candidates = {}
    for cname, (_, _, _, _, _, state) in shortlist.items():
        cm = db108.DualBranch108()
        cm.load_state_dict(state)
        candidates[cname] = cm.eval()

    # Selection evaluation on both legacy base report (0.5x/1.0x/1.5x) and extended gaming report (0.5x/1.0x/1.5x/2.0x)
    sel_base = base.evaluate(directory, selection, f, t, candidates, args.seed + 30000, 24)
    sel_gaming = evaluate_multi(directory, selection, f, t, candidates, VAL_GAMING_SEED, 24, GAMING_SCENARIOS, STRENGTHS_EXT)

    ranking = {n: rank_candidate(sel_base, sel_gaming, n) for n in candidates}
    prot_names = [n for n in candidates if n.startswith("prot_only-")]
    joint_names = [n for n in candidates if n.startswith("joint_108-")]
    trained_names = prot_names + joint_names

    selected = min(trained_names, key=lambda n: ranking[n])
    best_prot = min(prot_names, key=lambda n: ranking[n])
    best_joint = min(joint_names, key=lambda n: ranking[n])

    eval_models = {
        "prot_new_baseline": prot_new_model,
        NAME: candidates[selected],
        "best_prot_only": candidates[best_prot],
        "best_joint_108": candidates[best_joint],
    }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model_details = {}
    for label, key_name in ((NAME, selected), ("best_prot_only", best_prot), ("best_joint_108", best_joint)):
        cm = candidates[key_name]
        pe = db108.parity(cm, val)
        if max(pe.values()) > 3e-6:
            raise RuntimeError(f"export parity failed for {label} ({key_name}): {pe}")
        vl, seed, epoch, arm_name, init_kind, _ = shortlist[key_name]
        model_details[label] = dict(
            parameters=sum(p.numel() for p in cm.parameters()),
            macs=MACS,
            arm=arm_name,
            init=init_kind,
            seed=seed,
            epoch=epoch,
            selected_checkpoint=key_name,
            selection_rank=list(ranking[key_name]),
            selection_loss=vl,
            export_max_abs_error=max(pe.values()),
            export_head_errors=pe,
        )
        torch.save(dict(arch=NAME, arm=arm_name, init=init_kind, checkpoint=key_name, state_dict=cm.state_dict()), out / f"{label}.pt")
        (out / f"{label}.hlsl").write_text(db108.export(cm))

    # Full unseen evaluation across:
    # 1. Legacy 24-HDRI + 6 legacy stress scenarios (0.5x/1.0x/1.5x) via base.evaluate
    report_legacy = base.evaluate(directory, test, f, t, eval_models, args.seed + 60000, 48)
    # 2. Independent 192-tile legacy stress audit (0.5x/1.0x/1.5x)
    audit_legacy = base.evaluate(directory, [], f, t, eval_models, AUDIT_LEGACY_SEED, 192)
    # 3. Extended 0.5x/1.0x/1.5x/2.0x real 24-HDRI + 6 gaming stress scenarios (48 tiles)
    report_gaming = evaluate_multi(directory, test, f, t, eval_models, TEST_GAMING_SEED, 48, GAMING_SCENARIOS, STRENGTHS_EXT)
    # 4. Disjoint Independent 192-tile Gaming Stress Audit at 0.5x/1.0x/1.5x/2.0x (24 checks)
    audit_gaming = evaluate_multi(directory, [], f, t, eval_models, AUDIT_GAMING_SEED, 192, GAMING_SCENARIOS, STRENGTHS_EXT)

    acceptance = {}
    for label in ("prot_new_baseline", NAME, "best_prot_only", "best_joint_108"):
        checks_l = base.checks_for(report_legacy, label)
        real_l = [c for c in checks_l if c["scenario"] == "real"]
        qual_l = [v for c in real_l for v in c["quality_regression"].values() if v is not None]
        audit_l = base.checks_for(audit_legacy, label)
        checks_g_vs_t = check_vs_ref(report_gaming, label, "two_network")
        checks_g_vs_pn = check_vs_ref(report_gaming, label, "prot_new_baseline")
        audit_g_vs_t = check_vs_ref(audit_gaming, label, "two_network")
        audit_g_vs_pn = check_vs_ref(audit_gaming, label, "prot_new_baseline")
        acceptance[label] = dict(
            real_halo_parity=all(c["safety"] for c in real_l),
            near_real_quality_parity=all(v <= 0.005 for v in qual_l),
            legacy_test_passes=f"{sum(c['safety'] for c in checks_l)}/{len(checks_l)}",
            legacy_audit_passes=f"{sum(c['safety'] for c in audit_l)}/{len(audit_l)}",
            gaming_test_vs_teacher=f"{sum(c['safety'] for c in checks_g_vs_t)}/{len(checks_g_vs_t)}",
            gaming_test_vs_prot_new=f"{sum(c['safety'] for c in checks_g_vs_pn)}/{len(checks_g_vs_pn)}",
            gaming_audit_vs_teacher=f"{sum(c['safety'] for c in audit_g_vs_t)}/{len(audit_g_vs_t)}",
            gaming_audit_vs_prot_new=f"{sum(c['safety'] for c in audit_g_vs_pn)}/{len(audit_g_vs_pn)}",
            checks_legacy=checks_l,
            audit_legacy=audit_l,
            checks_gaming_vs_prot_new=checks_g_vs_pn,
            audit_gaming_vs_prot_new=audit_g_vs_pn,
        )

    result = dict(
        teacher=base.TEACHER,
        prot_new_baseline=PROT_NEW_BASELINE,
        frozen_shader_commit=base.WEIGHTS["shader_commit"],
        data_manifest_sha256=manifest_sha,
        strengths_ext=list(STRENGTHS_EXT),
        gaming_scenarios=list(GAMING_SCENARIOS),
        legacy_scenarios=list(LEGACY_SCENARIOS),
        synthetic_training_fraction=args.synth_fraction,
        synthetic_training_sources=synth_stats,
        models=model_details,
        selected_on_selection_only=selected,
        best_prot_only=best_prot,
        best_joint_108=best_joint,
        selection_ranking={n: list(k) for n, k in ranking.items()},
        acceptance=acceptance,
        test_legacy=report_legacy,
        audit_legacy=audit_legacy,
        test_gaming=report_gaming,
        audit_gaming=audit_gaming,
        config=vars(args),
        history=history,
    )
    (out / "validation.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    summary = {
        "selected_on_selection_only": selected,
        "best_prot_only": best_prot,
        "best_joint_108": best_joint,
        "models": model_details,
        "acceptance_compact": {
            k: {kk: vv for kk, vv in v.items() if not isinstance(vv, list)}
            for k, v in acceptance.items()
        },
    }
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
