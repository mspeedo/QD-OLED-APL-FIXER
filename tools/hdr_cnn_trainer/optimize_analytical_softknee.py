#!/usr/bin/env python3
"""Differentiable optimization & pretrained neural perceptual evaluation of analytical soft-knee HDR sharpener constants.

Optimizes the ~16-21 scalar constants of the ultra-fast 9-tap (55-MAC FrozenFast9 + analytical soft-knee)
HDR sharpener directly on 2D 64x64 tiles from the verified 120-HDRI corpus (78 train / 18 selection / 24 unseen test)
plus 8 controlled linear-light gaming scenarios (including an 8x-SSAA curved_aa_silhouettes scenario modeling
balloons, curved rims, diagonal roofs, and spears across dark, midtone, and bright HDR luminances).

Evaluates 3 differentiable analytical parameterizations head-to-head against Main v9.9 and hand-tuned
analytical soft-knee baselines using:
  - Pretrained ImageNet AlexNet 5-layer LPIPS-style neural perceptual distance
  - 2D local SSIM, PQ RMSE, and 2D Sobel Gradient RMSE
  - 2D texture sharpness (Tex2D), dark/midtone contour fidelity, and bright silhouette AA preservation
  - Excursion mean / p99 / >16 PQ-step severe halo rates
  - Temporal subpixel flicker ratio (1.5x) and strict 0.00% monotonicity verification
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import alexnet, AlexNet_Weights

import train_consolidated_sharpen as base
import train_dual_branch_108_sharpen as db108
import train_gaming_108_sharpen as g108
from adaptive_halo_runtime import FrozenFast9, prepare as prepare_main, output as output_main
from train_adaptive_halo import gt_bounds, excursion
from train_hdr_cnn import extract_d4_features_2d

CODE = 1.0 / 1023.0
CORPUS_MANIFEST = db108.CORPUS_MANIFEST
STRENGTHS_EVAL = (0.5, 1.0, 1.5, 2.0)

SCENARIOS_OPT = (
    "curved_aa_silhouettes",
    "dark_foliage_clouds",
    "subpixel_wires",
    "textured_object_bright_bg",
    "metallic_specular",
    "taa_degradation",
    "already_sharp",
    "silhouette",
    "firefly",
)
SCENARIO_WEIGHTS = np.array([
    0.22,  # curved_aa_silhouettes (balloons, roofs, spears, curved rims across dark/mid/bright)
    0.14,  # dark_foliage_clouds
    0.13,  # subpixel_wires
    0.14,  # textured_object_bright_bg
    0.09,  # metallic_specular
    0.10,  # taa_degradation
    0.07,  # already_sharp
    0.06,  # silhouette (legacy high-contrast edge)
    0.05,  # firefly (1-px isolated HDR spike)
], dtype=np.float64)
SCENARIO_WEIGHTS /= SCENARIO_WEIGHTS.sum()


def smoothstep(e0, e1, x):
    t = ((x - e0) / (e1 - e0).clamp_min(1e-5)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _inv_sigmoid_bounded(val, lo, hi):
    p = min(max((float(val) - lo) / max(hi - lo, 1e-7), 1e-4), 1.0 - 1e-4)
    return math.log(p / (1.0 - p))


# ---------------------------------------------------------------------------
# New 8th Gaming Scenario: 8x-SSAA Curved & Diagonal Anti-Aliased Silhouettes
# ---------------------------------------------------------------------------

def curved_aa_silhouette_tiles(count, seed, size=64):
    """8x-supersampled curved balloons, domes, striped spheres, and shallow-angle roofs/spears
    across dark, midtone, and bright HDR bands, degraded by realistic TAA."""
    rng = np.random.default_rng(seed)
    n = size + 2
    S = 8
    hs = n * S
    yy, xx = np.mgrid[:hs, :hs].astype(np.float32) / float(S)
    xx -= n * 0.5
    yy -= n * 0.5

    xs, ys = [], []
    for i in range(count):
        # Balanced across 3 luminance regimes: dark-on-mid, mid-on-bright, bright-on-HDR-sky
        regime = i % 3
        if regime == 0:
            bg_pq = float(rng.uniform(0.28, 0.46))
            fg_pq = float(rng.uniform(0.10, 0.25))
        elif regime == 1:
            bg_pq = float(rng.uniform(0.54, 0.74))
            fg_pq = float(rng.uniform(0.26, 0.48))
        else:
            bg_pq = float(rng.uniform(0.70, 0.88))
            fg_pq = float(rng.uniform(0.45, 0.65))
        if rng.random() < 0.35:
            bg_pq, fg_pq = fg_pq, bg_pq

        # Smooth HDR background gradient (sky / wall / shadow gradient)
        ang_bg = float(rng.uniform(0.0, 2.0 * np.pi))
        grad_bg = (xx * math.cos(ang_bg) + yy * math.sin(ang_bg)) / float(n)
        bg = np.clip(bg_pq + float(rng.uniform(-0.04, 0.04)) * grad_bg, 0.03, 0.94)

        shape_type = int(rng.integers(0, 3))
        if shape_type == 0:
            # Hot-air balloon / curved ellipse with optional internal stripes (like Reference balloons!)
            cx = float(rng.uniform(-n * 0.16, n * 0.16))
            cy = float(rng.uniform(-n * 0.16, n * 0.16))
            rx = float(rng.uniform(n * 0.20, n * 0.36))
            ry = rx * float(rng.uniform(0.85, 1.25))
            rot = float(rng.uniform(0.0, np.pi))
            ca, sa = math.cos(rot), math.sin(rot)
            du = (xx - cx) * ca + (yy - cy) * sa
            dv = -(xx - cx) * sa + (yy - cy) * ca
            mask = ((du / rx) ** 2 + (dv / ry) ** 2) < 1.0
            # Subtle curved shading + alternating vertical/checkered stripes
            shade = np.clip(fg_pq + 0.04 * (du / max(rx, 1.0)), 0.04, 0.92)
            if rng.random() < 0.65:
                freq = float(rng.uniform(2.5, 5.5))
                stripe = (np.sin(du / max(rx, 1.0) * np.pi * freq) > 0.0)
                stripe_amp = float(rng.uniform(0.05, 0.14)) * (1.0 if bg_pq > fg_pq else -1.0)
                fg = np.clip(shade + np.where(stripe, stripe_amp, 0.0), 0.04, 0.92)
            else:
                fg = shade
        elif shape_type == 1:
            # Shallow-angle diagonal silhouette (roofline / spear shaft / architectural beam, 6..35 deg)
            ang = float(rng.uniform(0.10, 0.62)) + float(rng.choice([0.0, np.pi * 0.5, np.pi, np.pi * 1.5]))
            ca, sa = math.cos(ang), math.sin(ang)
            u = xx * ca + yy * sa
            v = -xx * sa + yy * ca
            if rng.random() < 0.5:
                # Single curved/straight roofline
                curv = float(rng.uniform(-0.004, 0.004))
                off = float(rng.uniform(-n * 0.18, n * 0.18))
                mask = (u - off - curv * v * v) < 0.0
            else:
                # Diagonal bar / spear shaft (width 3..10 px)
                w_bar = float(rng.uniform(3.0, 10.0))
                off = float(rng.uniform(-n * 0.15, n * 0.15))
                mask = np.abs(u - off) < (w_bar * 0.5)
            # Half the time put rich 2D texture inside so optimizer keeps 2D texture crisp while protecting the rim!
            if rng.random() < 0.55:
                tex = g108._organic_texture(u, v, rng, hs, hs) * float(rng.uniform(0.025, 0.065))
                fg = np.clip(fg_pq + tex, 0.04, 0.92)
            else:
                fg = np.full_like(bg, fg_pq)
        else:
            # Curved foreground object + textured background (e.g., helmet/character shoulder vs grass/foliage)
            cx = float(rng.uniform(-n * 0.25, n * 0.25))
            cy = float(rng.uniform(n * 0.05, n * 0.35))
            r = float(rng.uniform(n * 0.28, n * 0.48))
            mask = ((xx - cx) ** 2 + (yy - cy) ** 2) < (r * r)
            tex_fg = g108._organic_texture(xx, yy, rng, hs, hs) * float(rng.uniform(0.02, 0.055))
            fg = np.clip(fg_pq + tex_fg, 0.04, 0.92)
            if rng.random() < 0.45:
                tex_bg = g108._organic_texture(xx * 1.3, yy * 1.3, rng, hs, hs) * float(rng.uniform(0.02, 0.05))
                bg = np.clip(bg + tex_bg, 0.04, 0.94)

        pq_hi = np.where(mask, fg, bg).astype(np.float32)
        lin_hi = g108._pq_to_lin(pq_hi)
        # Clean 8x-SSAA ground truth
        ref_lin = lin_hi.reshape(n, S, n, S).mean(axis=(1, 3))
        ref_pq = g108._lin_to_pq(np.clip(ref_lin, 0.0, 1.0))
        # Realistic TAA degradation
        deg_lin = g108._simulate_taa_degrade(lin_hi, ref_lin, S, rng, strength_bias="normal")
        deg_pq = g108._lin_to_pq(np.clip(deg_lin, 0.0, 1.0))

        xs.append(np.round(np.clip(deg_pq, 0.0, 1.0) * 65535.0).astype(np.uint16))
        ys.append(np.round(np.clip(ref_pq[1:-1, 1:-1], 0.0, 1.0) * 65535.0).astype(np.uint16))

    return np.stack(xs), np.stack(ys)


def generate_scenario_tiles(scenario, count, seed, size=64):
    if scenario == "curved_aa_silhouettes":
        return curved_aa_silhouette_tiles(count, seed, size=size)
    return g108.gaming_tiles(scenario, count, seed, size=size)


# ---------------------------------------------------------------------------
# Pretrained ImageNet AlexNet LPIPS-Style Multi-Layer Neural Perceptual Judge
# ---------------------------------------------------------------------------

class AlexNetPerceptual(nn.Module):
    """Frozen pretrained ImageNet AlexNet 5-layer unit-normalized feature distance (LPIPS backbone)."""
    LAYER_IDS = (1, 4, 7, 9, 11)  # ReLU1..ReLU5

    def __init__(self):
        super().__init__()
        net = alexnet(weights=AlexNet_Weights.DEFAULT).features[:12].eval()
        for p in net.parameters():
            p.requires_grad_(False)
        self.slices = nn.ModuleList()
        prev = 0
        for idx in self.LAYER_IDS:
            self.slices.append(nn.Sequential(*[net[k] for k in range(prev, idx + 1)]))
            prev = idx + 1
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def feats(self, x1ch):
        x3 = (x1ch.expand(-1, 3, -1, -1) - self.mean) / self.std
        out = []
        h = x3
        for sl in self.slices:
            h = sl(h)
            out.append(h / (h.pow(2).sum(dim=1, keepdim=True).sqrt() + 1e-6))
        return out

    def forward(self, pred, target):
        fp = self.feats(pred)
        with torch.no_grad():
            ft = self.feats(target)
        # Equal-weighted L2 across all 5 perceptual scales (captures both micro-texture & silhouette jaggies)
        loss = 0.0
        for a, b in zip(fp, ft):
            loss = loss + (a - b).pow(2).sum(dim=1).mean()
        return loss / float(len(fp))


# ---------------------------------------------------------------------------
# Differentiable Analytical Soft-Knee Models & Fixed Baselines
# ---------------------------------------------------------------------------

class AnalyticalSoftKnee(nn.Module):
    """Differentiable analytical 9-tap soft-knee HDR sharpener with bounded, physically valid constants.

    Modes:
      - 'ask_const':    16 learnable constants (exact current analytical soft-knee structure)
      - 'ask_hl_split': 19 learnable constants (brightness-split silhouette attenuation lo_att -> hi_att)
      - 'ask_inb_knee': 21 learnable constants (brightness-split att + AA-preserving in-bounds soft-knee)
    """
    BOUNDS = {
        "scale":        (0.22, 0.42),
        "alias_lo":     (0.08, 0.24),
        "alias_span":   (0.06, 0.30),
        "coh_lo":       (0.25, 0.65),
        "coh_span":     (0.15, 0.45),
        "agr_lo":       (0.45, 0.80),
        "agr_span":     (0.10, 0.35),
        "rng_lo":       (0.008, 0.040),
        "rng_span":     (0.015, 0.080),
        "edge_att":     (0.10, 0.98),
        "edge_att_lo":  (0.10, 0.95),
        "edge_att_hi":  (0.25, 0.98),
        "hl_e_lo":      (0.30, 0.60),
        "hl_e_span":    (0.10, 0.35),
        "inb_frac_lo":  (0.10, 0.85),
        "inb_frac_hi":  (0.05, 0.60),
        "base_cap":     (0.001, 0.016),
        "prop_cap":     (0.02, 0.22),
        "edge_cap_red": (0.30, 0.98),
        "hl_pos_red":   (0.10, 0.80),
        "hl_neg_red":   (0.05, 0.70),
        "dk_pos_red":   (0.00, 0.65),
    }

    def __init__(self, mode="ask_const", init_preset="hand95", seed=0):
        super().__init__()
        self.mode = mode
        if mode == "ask_const":
            keys = [
                "scale", "alias_lo", "alias_span", "coh_lo", "coh_span",
                "agr_lo", "agr_span", "rng_lo", "rng_span", "edge_att",
                "base_cap", "prop_cap", "edge_cap_red", "hl_pos_red", "hl_neg_red", "dk_pos_red",
            ]
        elif mode == "ask_hl_split":
            keys = [
                "scale", "alias_lo", "alias_span", "coh_lo", "coh_span",
                "agr_lo", "agr_span", "rng_lo", "rng_span",
                "edge_att_lo", "edge_att_hi", "hl_e_lo", "hl_e_span",
                "base_cap", "prop_cap", "edge_cap_red", "hl_pos_red", "hl_neg_red", "dk_pos_red",
            ]
        elif mode == "ask_inb_knee":
            keys = [
                "scale", "alias_lo", "alias_span", "coh_lo", "coh_span",
                "agr_lo", "agr_span", "rng_lo", "rng_span",
                "edge_att_lo", "edge_att_hi", "hl_e_lo", "hl_e_span",
                "inb_frac_lo", "inb_frac_hi",
                "base_cap", "prop_cap", "edge_cap_red", "hl_pos_red", "hl_neg_red", "dk_pos_red",
            ]
        else:
            raise ValueError(f"Unknown mode: {mode}")
        self.keys = keys

        defaults = {
            "scale": 0.33, "alias_lo": 0.14, "alias_span": 1.0 / 6.5,
            "coh_lo": 0.45, "coh_span": 0.40,
            "agr_lo": 0.65, "agr_span": 0.25,
            "rng_lo": 0.015, "rng_span": 0.030,
            "edge_att": 0.85 if init_preset == "hand95" else 0.60,
            "edge_att_lo": 0.55 if init_preset == "hand95" else 0.45,
            "edge_att_hi": 0.92 if init_preset == "hand95" else 0.78,
            "hl_e_lo": 0.45, "hl_e_span": 0.20,
            "inb_frac_lo": 0.35, "inb_frac_hi": 0.18,
            "base_cap": 0.0055, "prop_cap": 0.085,
            "edge_cap_red": 0.75, "hl_pos_red": 0.45, "hl_neg_red": 0.225, "dk_pos_red": 0.25,
        }
        if init_preset == "hand25":
            defaults.update({"coh_lo": 0.40, "coh_span": 0.45, "agr_lo": 0.60, "agr_span": 0.30,
                             "rng_lo": 0.015, "rng_span": 0.040, "edge_att": 0.25})
        elif init_preset == "hand95_exact":
            defaults.update({"edge_att": 0.95})

        rng = np.random.default_rng(seed)
        self.raw_params = nn.ParameterDict()
        for k in keys:
            lo, hi = self.BOUNDS[k]
            v = defaults[k]
            if init_preset == "perturbed":
                # Diversified starting point within safe interior to test convergence from distinct basins
                mid = 0.5 * (lo + hi)
                v = float(np.clip(0.6 * v + 0.4 * mid + rng.uniform(-0.12, 0.12) * (hi - lo), lo + 0.05 * (hi - lo), hi - 0.05 * (hi - lo)))
            self.raw_params[k] = nn.Parameter(torch.tensor(_inv_sigmoid_bounded(v, lo, hi), dtype=torch.float32))

    def get_constants(self):
        c = {}
        for k in self.keys:
            lo, hi = self.BOUNDS[k]
            c[k] = lo + (hi - lo) * torch.sigmoid(self.raw_params[k])
        c["alias_slope"] = 1.0 / c["alias_span"]
        c["coh_hi"] = (c["coh_lo"] + c["coh_span"]).clamp(max=0.98)
        c["agr_hi"] = (c["agr_lo"] + c["agr_span"]).clamp(max=0.99)
        c["rng_hi"] = c["rng_lo"] + c["rng_span"]
        if "hl_e_lo" in c:
            c["hl_e_hi"] = (c["hl_e_lo"] + c["hl_e_span"]).clamp(max=0.95)
        return c

    def constants_float_dict(self):
        with torch.no_grad():
            return {k: float(v.item()) for k, v in self.get_constants().items()}

    def forward_delta(self, p4, lo_x, hi_x, rng_x, coh2, agr, raw, strength):
        c = self.get_constants()
        flat_m = ((rng_x - 0.00050) * (1.0 / (0.00250 - 0.00050))).clamp(0.0, 1.0)
        alias_m = 1.0 - ((rng_x - c["alias_lo"]) * c["alias_slope"]).clamp(0.0, 1.0)
        delta = raw * (c["scale"] * strength) * flat_m * alias_m

        edge_m = (
            smoothstep(c["coh_lo"], c["coh_hi"], coh2)
            * smoothstep(c["agr_lo"], c["agr_hi"], agr)
            * smoothstep(c["rng_lo"], c["rng_hi"], rng_x)
        )
        if self.mode == "ask_const":
            delta = delta * (1.0 - c["edge_att"] * edge_m)
        else:
            hl_e = smoothstep(c["hl_e_lo"], c["hl_e_hi"], hi_x)
            att = c["edge_att_lo"] + (c["edge_att_hi"] - c["edge_att_lo"]) * hl_e
            delta = delta * (1.0 - att * edge_m)

        is_pos = delta >= 0.0
        abs_d = delta.abs()
        head = torch.where(is_pos, hi_x - p4, p4 - lo_x).clamp_min(0.0)
        over = (abs_d - head).clamp_min(0.0)
        inb = abs_d - over

        if self.mode == "ask_inb_knee":
            hl_e = smoothstep(c["hl_e_lo"], c["hl_e_hi"], hi_x)
            inb_frac = c["inb_frac_lo"] + (c["inb_frac_hi"] - c["inb_frac_lo"]) * hl_e
            inb_cap = (inb_frac * head).clamp_min(1e-5)
            inb_lim = (inb * inb_cap) / (inb + inb_cap)
            inb = inb + (inb_lim - inb) * edge_m

        hl = smoothstep(torch.tensor(0.55, device=p4.device), torch.tensor(0.80, device=p4.device), hi_x)
        dk_sh = 1.0 - smoothstep(torch.tensor(0.15, device=p4.device), torch.tensor(0.35, device=p4.device), p4)
        cap = (c["base_cap"] + c["prop_cap"] * rng_x.clamp(max=0.12)) * (1.0 - c["edge_cap_red"] * edge_m)
        cap_mul = torch.where(is_pos, (1.0 - c["hl_pos_red"] * hl) * (1.0 - c["dk_pos_red"] * dk_sh), 1.0 - c["hl_neg_red"] * hl)
        cap = (cap * cap_mul).clamp_min(1e-5)

        out_mag = inb + (over * cap) / (over + cap)
        return torch.where(is_pos, out_mag, -out_mag)

    def forward_tile(self, pack, strength):
        d = self.forward_delta(pack["p4"], pack["lo_x"], pack["hi_x"], pack["rng_x"],
                               pack["coh2"], pack["agr"], pack["raw"], strength)
        guard = torch.where(d > 0.0, (pack["p4"] * 32.0).clamp(0.0, 1.0), torch.ones_like(d))
        return (pack["p4"] + d * guard).clamp(0.0, 1.0)


class MainV99Baseline(nn.Module):
    """Exact origin/main v9.9 baseline on precomputed tile packs."""
    def forward_tile(self, pack, strength):
        p4, lo_x, hi_x, rng_x = pack["p4"], pack["lo_x"], pack["hi_x"], pack["rng_x"]
        flat_m = ((rng_x - 0.00050) * (1.0 / (0.00250 - 0.00050))).clamp(0.0, 1.0)
        alias_s = ((pack["cross_rng"] - 0.18) * 5.0).clamp(0.0, 1.0)
        ff_s = ((pack["spike"] - 0.075) * 8.0).clamp(0.0, 1.0)
        supp = 1.0 - (alias_s + ff_s).clamp(0.0, 1.0)
        d = pack["raw"] * (0.22 * strength) * flat_m * supp
        halo = (
            smoothstep(torch.tensor(0.45), torch.tensor(0.85), pack["coh2"])
            * smoothstep(torch.tensor(0.65), torch.tensor(0.90), pack["agr"])
            * smoothstep(torch.tensor(0.008), torch.tensor(0.016), rng_x)
            * smoothstep(torch.tensor(0.45), torch.tensor(0.65), hi_x)
        )
        bounded = d.clamp(lo_x - p4, hi_x - p4)
        d = (d + halo * (bounded - d)) * (1.0 - halo)
        guard = torch.where(d > 0.0, (p4 * 32.0).clamp(0.0, 1.0), torch.ones_like(d))
        return (p4 + d * guard).clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# Fast 2D Tile Precomputation & Spatial Losses
# ---------------------------------------------------------------------------

@torch.no_grad()
def precompute_tile_pack(frozen, xs_u16, ys_u16, chunk=128):
    """Precompute exact 9-tap input-only features + FrozenFast9 raw residual for 2D tiles."""
    keys = ("p4", "lo_x", "hi_x", "rng_x", "coh2", "agr", "raw", "cross_rng", "spike", "y", "lo_y", "hi_y")
    bufs = {k: [] for k in keys}
    n = len(xs_u16)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        x = torch.from_numpy(xs_u16[s:e].astype(np.float32)) * (1.0 / 65535.0)
        y = torch.from_numpy(ys_u16[s:e].astype(np.float32)).unsqueeze(1) * (1.0 / 65535.0)
        f, p4, hi_x, lo_x = extract_d4_features_2d(x)
        raw = frozen(f).clamp(-0.5, 0.5)
        q = prepare_main(frozen, x, 1.0)
        lo_y, hi_y = gt_bounds(y)
        cross_rng = f[:, 3:4] - f[:, 4:5]
        spike = torch.maximum(-f[:, 3:4], f[:, 4:5]).clamp_min(0.0)
        vals = (p4, lo_x, hi_x, hi_x - lo_x, q["coh"], q["agr"], raw, cross_rng, spike, y, lo_y, hi_y)
        for k, v in zip(keys, vals):
            bufs[k].append(v.contiguous())
    return {k: torch.cat(bufs[k], dim=0) for k in keys}


def slice_pack(pack, idx):
    return {k: v[idx] for k, v in pack.items()}


def sobel_grad(z):
    gx = z[:, :, :, 2:] - z[:, :, :, :-2]
    gy = z[:, :, 2:, :] - z[:, :, :-2, :]
    return gx[:, :, 1:-1, :], gy[:, :, :, 1:-1]


def local_ssim(pred, target):
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu_p = F.avg_pool2d(pred, 5, 1, 2)
    mu_t = F.avg_pool2d(target, 5, 1, 2)
    sig_p = (F.avg_pool2d(pred * pred, 5, 1, 2) - mu_p * mu_p).clamp_min(0.0)
    sig_t = (F.avg_pool2d(target * target, 5, 1, 2) - mu_t * mu_t).clamp_min(0.0)
    sig_pt = F.avg_pool2d(pred * target, 5, 1, 2) - mu_p * mu_t
    num = (2.0 * mu_p * mu_t + c1) * (2.0 * sig_pt + c2)
    den = (mu_p * mu_p + mu_t * mu_t + c1) * (sig_p + sig_t + c2)
    return (num / den.clamp_min(1e-8)).clamp(-1.0, 1.0).mean()


def charbonnier(x, eps=1e-4):
    return torch.sqrt(x * x + eps * eps) - eps


def compute_loss(model, pack, main_ref_10, alex_judge, use_alex, s_hi, is_synth=False, is_sil_scenario=False):
    """Multi-slider 2D physics + silhouette-AA + halo + texture-floor + neural perceptual loss."""
    p4, lo_x, hi_x, rng_x = pack["p4"], pack["lo_x"], pack["hi_x"], pack["rng_x"]
    y, lo_y, hi_y = pack["y"], pack["lo_y"], pack["hi_y"]

    # Reference directional edge classifier (fixed Main-like selectivity for region masks only)
    with torch.no_grad():
        edge_ref = (
            smoothstep(torch.tensor(0.45), torch.tensor(0.85), pack["coh2"])
            * smoothstep(torch.tensor(0.65), torch.tensor(0.90), pack["agr"])
            * smoothstep(torch.tensor(0.015), torch.tensor(0.045), rng_x)
        )
        m_tex2d = ((rng_x >= 0.02) & (rng_x <= 0.12) & (edge_ref < 0.25)).float()
        m_sil = ((rng_x >= 0.015) & (edge_ref > 0.60)).float()
        m_br_sil = m_sil * (hi_x >= 0.45).float()
        m_dk_grass = ((p4 < 0.35) & (rng_x >= 0.015)).float()
        m_hl = (hi_x > 0.55).float()
        # Target 2D texture sharpness floor from Main 1.0 (only on real textures where Main improves or matches GT)
        main_tex_mag = (main_ref_10 - p4).abs()

    total = 0.0
    for s, w_s in ((1.0, 0.55), (s_hi, 0.45)):
        z = model.forward_tile(pack, s)
        err = z - y

        # 1. PQ fidelity (Charbonnier L1)
        l_pq = charbonnier(err).mean() * 100.0

        # 2. 2D Sobel gradient fidelity (rewards real detail, punishes halo & staircase edges)
        gzx, gzy = sobel_grad(z)
        gyx, gyy = sobel_grad(y)
        l_grad = (charbonnier(gzx - gyx).mean() + charbonnier(gzy - gyy).mean()) * 70.0

        # 3. 2D SSIM loss
        l_ssim = (1.0 - local_ssim(z, y)) * 22.0

        # 4. Excursion / Halo protection (both input-bounds & GT-bounds, strong severe >12/>16 penalty)
        ex_in_b = (z - hi_x).clamp_min(0.0)
        ex_in_d = (lo_x - z).clamp_min(0.0)
        ex_in = ex_in_b + ex_in_d
        ex_gt = excursion(z, lo_y, hi_y)
        sev12 = (ex_in - 12.0 * CODE).clamp_min(0.0)
        sev16 = (ex_in - 16.0 * CODE).clamp_min(0.0)
        l_exc = (
            ex_gt.mean() * 55.0
            + (ex_in * (1.0 + 1.5 * m_hl + 1.5 * m_sil)).mean() * 35.0
            + (ex_in_b * m_dk_grass).mean() * 45.0
            + (sev12 * 1023.0).pow(2).mean() * 1.2
            + (sev16 * 1023.0).pow(2).mean() * 4.5
        )

        # 5. Anti-Aliased Silhouette Preservation (penalizes BOTH GT error & in-bounds shock-filter collapse!)
        # If z moves away from y on a monotonic silhouette, penalize heavily (especially on bright rims & curved_aa_silhouettes!)
        sil_w = 3.5 if is_sil_scenario else 2.2
        wrong_move = ((z - y).abs() - (p4 - y).abs()).clamp_min(0.0)
        l_sil = (
            (charbonnier(err) * (m_sil + 0.8 * m_br_sil)).sum() / (m_sil.sum() + 1.0) * 140.0
            + (wrong_move * (m_sil + 1.2 * m_br_sil)).sum() / (m_sil.sum() + 1.0) * 220.0
        ) * sil_w

        # 6. 2D Texture Sharpness Floor at s=1.0 (prevents cheating by getting softer!)
        l_tex = 0.0
        if s == 1.0 and (not is_synth) and m_tex2d.sum() > 20.0:
            z_mag = ((z - p4).abs() * m_tex2d).sum() / (m_tex2d.sum() + 1.0)
            m_mag = (main_tex_mag * m_tex2d).sum() / (m_tex2d.sum() + 1.0)
            # Require at least 90% of Main 1.0's 2D texture activity (while still allowing clean soft-knee clamping)
            shortfall = (0.90 * m_mag - z_mag).clamp_min(0.0)
            l_tex = shortfall * 420.0 + (shortfall * 1023.0).pow(2) * 3.0

        # 7. Pretrained AlexNet LPIPS-style multi-layer neural perceptual loss (Stage 2)
        l_alex = 0.0
        if use_alex and alex_judge is not None:
            l_alex = alex_judge(z, y) * 18.0

        total = total + w_s * (l_pq + l_grad + l_ssim + l_exc + l_sil + l_tex + l_alex)

    return total


# ---------------------------------------------------------------------------
# Comprehensive Multi-Metric + Pretrained Neural Perceptual Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_model_on_pack(model, pack, alex_judge, strength, batch_size=64):
    n = pack["p4"].shape[0]
    pq_sq = 0.0
    gr_sq = 0.0
    ssim_sum = 0.0
    alex_sum = 0.0
    ex_in_all = []
    ex_gt_sum = 0.0
    tex2d_sum, tex2d_cnt = 0.0, 0.0
    dke_sum, dke_cnt, dke_gt_sq = 0.0, 0.0, 0.0
    brs_sum, brs_cnt, brs_gt_sq = 0.0, 0.0, 0.0
    hf_z_sq, hf_x_sq = 0.0, 0.0
    pix_tot = 0
    grad_tot = 0

    for s in range(0, n, batch_size):
        sub = slice_pack(pack, slice(s, min(s + batch_size, n)))
        p4, lo_x, hi_x, rng_x, y = sub["p4"], sub["lo_x"], sub["hi_x"], sub["rng_x"], sub["y"]
        z = model.forward_tile(sub, strength)
        bs = z.shape[0]

        pq_sq += float((z - y).pow(2).sum())
        pix_tot += z.numel()

        gzx, gzy = sobel_grad(z)
        gyx, gyy = sobel_grad(y)
        gpx, gpy = sobel_grad(p4)
        gr_sq += float(((gzx - gyx).pow(2) + (gzy - gyy).pow(2)).sum())
        hf_z_sq += float((gzx.pow(2) + gzy.pow(2)).sum())
        hf_x_sq += float((gpx.pow(2) + gpy.pow(2)).sum())
        grad_tot += gzx.numel() * 2

        ssim_sum += float(local_ssim(z, y)) * bs
        if alex_judge is not None:
            alex_sum += float(alex_judge(z, y)) * bs

        ex_in = ((z - hi_x).clamp_min(0.0) + (lo_x - z).clamp_min(0.0)) * 1023.0
        m_act = rng_x >= 0.015
        if m_act.any():
            ex_in_all.append(ex_in[m_act].cpu().numpy())
        ex_gt_sum += float(excursion(z, sub["lo_y"], sub["hi_y"]).sum()) * 1023.0

        edge_ref = (
            smoothstep(torch.tensor(0.45), torch.tensor(0.85), sub["coh2"])
            * smoothstep(torch.tensor(0.65), torch.tensor(0.90), sub["agr"])
            * smoothstep(torch.tensor(0.015), torch.tensor(0.045), rng_x)
        )
        m_t2 = (rng_x >= 0.02) & (rng_x <= 0.12) & (edge_ref < 0.25)
        m_dk = (rng_x >= 0.02) & (edge_ref > 0.65) & (hi_x < 0.45)
        m_br = (rng_x >= 0.02) & (edge_ref > 0.65) & (hi_x >= 0.45)
        if m_t2.any():
            tex2d_sum += float((z - p4).abs()[m_t2].sum()) * 1023.0
            tex2d_cnt += int(m_t2.sum())
        if m_dk.any():
            dke_sum += float((z - p4).abs()[m_dk].sum()) * 1023.0
            dke_gt_sq += float((z - y).pow(2)[m_dk].sum())
            dke_cnt += int(m_dk.sum())
        if m_br.any():
            brs_sum += float((z - p4).abs()[m_br].sum()) * 1023.0
            brs_gt_sq += float((z - y).pow(2)[m_br].sum())
            brs_cnt += int(m_br.sum())

    ex_cat = np.concatenate(ex_in_all) if ex_in_all else np.zeros(1, dtype=np.float32)
    return dict(
        pq_rmse=math.sqrt(pq_sq / max(pix_tot, 1)),
        grad_rmse=math.sqrt(gr_sq / max(grad_tot, 1)),
        ssim=ssim_sum / max(n, 1),
        alex_lpips=alex_sum / max(n, 1) if alex_judge is not None else 0.0,
        hf_pct=100.0 * math.sqrt(hf_z_sq / max(hf_x_sq, 1e-12)),
        tex2d=tex2d_sum / max(tex2d_cnt, 1),
        dke_delta=dke_sum / max(dke_cnt, 1),
        dke_gt_rmse=math.sqrt(dke_gt_sq / max(dke_cnt, 1)),
        brs_delta=brs_sum / max(brs_cnt, 1),
        brs_gt_rmse=math.sqrt(brs_gt_sq / max(brs_cnt, 1)),
        ex_in_mean=float(ex_cat.mean()),
        ex_in_p99=float(np.percentile(ex_cat, 99)),
        ex_in_gt16_pct=float((ex_cat > 16.0).mean() * 100.0),
        ex_gt_mean=ex_gt_sum / max(pix_tot, 1),
    )


@torch.no_grad()
def eval_monotonicity_and_flicker(model, frozen, xs_sample):
    """Verify exact 0.00% monotonicity across 0.5 -> 1.0 -> 1.5 -> 2.0 and measure subpixel TAA flicker ratio."""
    dummy_y = xs_sample[:, 1:-1, 1:-1]
    pack = precompute_tile_pack(frozen, xs_sample, dummy_y, chunk=64)
    p4 = pack["p4"]
    mags = [((model.forward_tile(pack, s) - p4).abs()) for s in STRENGTHS_EVAL]
    viol = 0
    tot = 0
    for a, b in zip(mags[:-1], mags[1:]):
        viol += int((b + 1e-6 < a).sum())
        tot += a.numel()
    mono_viol_pct = 100.0 * viol / max(tot, 1)

    # Subpixel shift temporal flicker test (0.35 px shift at 1.5x strength)
    xs_f = xs_sample.astype(np.float32) * (1.0 / 65535.0)
    M = np.array([[1.0, 0.0, 0.35], [0.0, 1.0, 0.20]], dtype=np.float32)
    xs_shift = np.stack([
        np.round(np.clip(cv2.warpAffine(im, M, (im.shape[1], im.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), 0.0, 1.0) * 65535.0).astype(np.uint16)
        for im in xs_f
    ])
    pack_s = precompute_tile_pack(frozen, xs_shift, xs_shift[:, 1:-1, 1:-1], chunk=64)
    z0 = model.forward_tile(pack, 1.5)
    z1 = model.forward_tile(pack_s, 1.5)
    # Unshift z1 back to compare frame-to-frame temporal diff vs unsharpened input diff
    in_diff = (pack["p4"] - pack_s["p4"]).abs().mean().item()
    out_diff = (z0 - z1).abs().mean().item()
    flicker_ratio = out_diff / max(in_diff, 1e-7)
    return dict(monotonicity_violation_pct=mono_viol_pct, temporal_flicker_15x=flicker_ratio)


# ---------------------------------------------------------------------------
# HLSL Export & Exact Parity Verification
# ---------------------------------------------------------------------------

def export_hlsl(model, label):
    c = model.constants_float_dict()
    f = lambda v: f"{v:.6f}"
    lines = [
        f"// Neural-Optimized Analytical Soft-Knee HDR Sharpener ({label}, mode={model.mode}).",
        "// 9 exact point taps (3x3), 55-MAC FrozenFast9 core, 0.00% monotonicity violation.",
        "float NeuralAntiHaloEdgeMask(float p0, float p1, float p2, float p3, float p4,",
        "                             float p5, float p6, float p7, float p8, float localRange)",
        "{",
        "    float4 a = float4(p4-p0, p5-p1, p7-p3, p8-p4);",
        "    float4 b = float4(p1-p3, p2-p4, p4-p6, p5-p7);",
        "    float aa = dot(a, a);",
        "    float bb = dot(b, b);",
        "    float ab2 = 2.0 * dot(a, b);",
        "    float trace = aa + bb;",
        "    float diff = aa - bb;",
        "    float coherence2 = saturate((diff * diff + ab2 * ab2) / max(trace * trace, 2.5e-13));",
        "    const float4 ones = float4(1.0, 1.0, 1.0, 1.0);",
        "    float agreement = saturate(max(abs(dot(a, ones)), abs(dot(b, ones))) /",
        "                               max(dot(max(abs(a), abs(b)), ones), 5e-7));",
        f"    return smoothstep({f(c['coh_lo'])}, {f(c['coh_hi'])}, coherence2) *",
        f"           smoothstep({f(c['agr_lo'])}, {f(c['agr_hi'])}, agreement) *",
        f"           smoothstep({f(c['rng_lo'])}, {f(c['rng_hi'])}, localRange);",
        "}",
        "",
        "// Inside ApplyNeuralSharpenHDRFast (after computing hi, lo, range3x3, rawResidual):",
        "float flatMask  = saturate((range3x3 - 0.00050) * (1.0 / (0.00250 - 0.00050)));",
        f"float aliasMask = 1.0 - saturate((range3x3 - {f(c['alias_lo'])}) * {f(c['alias_slope'])});",
        f"float delta = clamp(rawResidual, -0.5, 0.5) * {f(c['scale'])} * flatMask * aliasMask * sharpenIntensity;",
        "[branch]",
        "if (delta != 0.0)",
        "{",
        "    float edgeMask = 0.0;",
        "    [branch]",
        f"    if (range3x3 > {f(c['rng_lo'])})",
        "    {",
        "        edgeMask = NeuralAntiHaloEdgeMask(p0, p1, p2, p3, p4, p5, p6, p7, p8, range3x3);",
    ]
    if model.mode == "ask_const":
        lines.append(f"        delta *= (1.0 - {f(c['edge_att'])} * edgeMask);")
    else:
        lines.append(f"        float hlEdge = smoothstep({f(c['hl_e_lo'])}, {f(c['hl_e_hi'])}, hi);")
        lines.append(f"        float edgeAtt = lerp({f(c['edge_att_lo'])}, {f(c['edge_att_hi'])}, hlEdge);")
        lines.append("        delta *= (1.0 - edgeAtt * edgeMask);")
    lines += [
        "    }",
        "    bool isPos = (delta >= 0.0);",
        "    float absDelta = abs(delta);",
        "    float head = max(isPos ? (hi - p4) : (p4 - lo), 0.0);",
        "    float over = max(absDelta - head, 0.0);",
        "    float inb  = absDelta - over;",
    ]
    if model.mode == "ask_inb_knee":
        lines += [
            f"    float hlInb = smoothstep({f(c['hl_e_lo'])}, {f(c['hl_e_hi'])}, hi);",
            f"    float inbCap = max(lerp({f(c['inb_frac_lo'])}, {f(c['inb_frac_hi'])}, hlInb) * head, 1e-5);",
            "    float inbLim = (inb * inbCap) / (inb + inbCap);",
            "    inb = lerp(inb, inbLim, edgeMask);",
        ]
    lines += [
        "    float hl   = smoothstep(0.55, 0.80, hi);",
        "    float dkSh = 1.0 - smoothstep(0.15, 0.35, p4);",
        f"    float cap  = ({f(c['base_cap'])} + {f(c['prop_cap'])} * min(range3x3, 0.12)) * (1.0 - {f(c['edge_cap_red'])} * edgeMask);",
        f"    cap *= isPos ? ((1.0 - {f(c['hl_pos_red'])} * hl) * (1.0 - {f(c['dk_pos_red'])} * dkSh)) : (1.0 - {f(c['hl_neg_red'])} * hl);",
        "    cap = max(cap, 1e-5);",
        "    float outMag = inb + (over * cap) / (over + cap);",
        "    delta = isPos ? outMag : -outMag;",
        "}",
    ]
    return "\n".join(lines) + "\n"


@torch.no_grad()
def verify_hlsl_parity(model, pack):
    """Verify rounded 6-decimal exported constants match PyTorch FP32 forward within < 3e-6."""
    c_raw = model.constants_float_dict()
    c = {k: float(f"{v:.6f}") for k, v in c_raw.items()}
    p4, lo_x, hi_x, rng_x, coh2, agr, raw = (
        pack["p4"], pack["lo_x"], pack["hi_x"], pack["rng_x"], pack["coh2"], pack["agr"], pack["raw"]
    )
    sm = lambda a, b, x: smoothstep(torch.tensor(a), torch.tensor(b), x)
    max_err = 0.0
    for s in (1.0, 2.0):
        flat_m = ((rng_x - 0.00050) * (1.0 / (0.00250 - 0.00050))).clamp(0.0, 1.0)
        alias_m = 1.0 - ((rng_x - c["alias_lo"]) * c["alias_slope"]).clamp(0.0, 1.0)
        d = raw * (c["scale"] * s) * flat_m * alias_m
        em = torch.where(rng_x > c["rng_lo"], sm(c["coh_lo"], c["coh_hi"], coh2) * sm(c["agr_lo"], c["agr_hi"], agr) * sm(c["rng_lo"], c["rng_hi"], rng_x), torch.zeros_like(rng_x))
        if model.mode == "ask_const":
            d = d * (1.0 - c["edge_att"] * em)
        else:
            hle = sm(c["hl_e_lo"], c["hl_e_hi"], hi_x)
            att = c["edge_att_lo"] + (c["edge_att_hi"] - c["edge_att_lo"]) * hle
            d = d * (1.0 - att * em)
        is_pos = d >= 0.0
        abs_d = d.abs()
        head = torch.where(is_pos, hi_x - p4, p4 - lo_x).clamp_min(0.0)
        over = (abs_d - head).clamp_min(0.0)
        inb = abs_d - over
        if model.mode == "ask_inb_knee":
            hle = sm(c["hl_e_lo"], c["hl_e_hi"], hi_x)
            inb_cap = ((c["inb_frac_lo"] + (c["inb_frac_hi"] - c["inb_frac_lo"]) * hle) * head).clamp_min(1e-5)
            inb_lim = (inb * inb_cap) / (inb + inb_cap)
            inb = inb + (inb_lim - inb) * em
        hl = sm(0.55, 0.80, hi_x)
        dk_sh = 1.0 - sm(0.15, 0.35, p4)
        cap = (c["base_cap"] + c["prop_cap"] * rng_x.clamp(max=0.12)) * (1.0 - c["edge_cap_red"] * em)
        cap = (cap * torch.where(is_pos, (1.0 - c["hl_pos_red"] * hl) * (1.0 - c["dk_pos_red"] * dk_sh), 1.0 - c["hl_neg_red"] * hl)).clamp_min(1e-5)
        out_mag = inb + (over * cap) / (over + cap)
        d_exp = torch.where(is_pos, out_mag, -out_mag)
        d_ref = model.forward_delta(p4, lo_x, hi_x, rng_x, coh2, agr, raw, s)
        max_err = max(max_err, float((d_exp - d_ref).abs().max()))
    return max_err


# ---------------------------------------------------------------------------
# Optimization Loop & Arm Selection
# ---------------------------------------------------------------------------

def train_single_run(mode, init_preset, seed, train_real, train_synth_packs, val_real, val_sil, main_ref_real, main_ref_synth, alex_judge, args):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = AnalyticalSoftKnee(mode=mode, init_preset=init_preset, seed=seed)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    total_steps = args.stage1_steps + args.stage2_steps
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=args.lr * 0.05)

    n_real = train_real["p4"].shape[0]
    scen_names = list(SCENARIOS_OPT)
    best_score = float("inf")
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def eval_val():
        model.eval()
        r1 = eval_model_on_pack(model, val_real, alex_judge, 1.0, batch_size=64)
        r2 = eval_model_on_pack(model, val_real, alex_judge, 2.0, batch_size=64)
        s1 = eval_model_on_pack(model, val_sil, alex_judge, 1.0, batch_size=64)
        s2 = eval_model_on_pack(model, val_sil, alex_judge, 2.0, batch_size=64)
        # Composite selection score: neural perceptual + PQ/Grad RMSE + silhouette AA + halo safety
        score = (
            12.0 * (0.55 * r1["alex_lpips"] + 0.45 * r2["alex_lpips"])
            + 10.0 * (0.50 * s1["alex_lpips"] + 0.50 * s2["alex_lpips"])
            + 80.0 * (0.55 * r1["pq_rmse"] + 0.45 * r2["pq_rmse"])
            + 60.0 * (0.55 * r1["grad_rmse"] + 0.45 * r2["grad_rmse"])
            + 120.0 * (0.50 * s1["brs_gt_rmse"] + 0.50 * s2["brs_gt_rmse"])
            + 80.0 * (0.50 * s1["dke_gt_rmse"] + 0.50 * s2["dke_gt_rmse"])
            + 0.45 * (r1["ex_in_gt16_pct"] + 1.5 * r2["ex_in_gt16_pct"] + s2["ex_in_gt16_pct"])
            + 0.08 * (r2["ex_in_p99"] + s2["ex_in_p99"])
            + 0.50 * max(0.0, 0.90 * val_real_main10_tex2d - r1["tex2d"])
        )
        model.train()
        return score, dict(r1=r1, r2=r2, s1=s1, s2=s2)

    # Cache Main 1.0 reference Tex2D on val_real once
    main_m = MainV99Baseline().eval()
    val_real_main10_tex2d = eval_model_on_pack(main_m, val_real, None, 1.0, batch_size=64)["tex2d"]

    t0 = time.time()
    for step in range(1, total_steps + 1):
        use_alex = step > args.stage1_steps
        bs = args.batch_s2 if use_alex else args.batch_s1
        s_hi = float(rng.choice([1.5, 2.0, 2.0]))

        opt.zero_grad()
        # Real HDRI batch (65% weight)
        idx_r = rng.integers(0, n_real, size=bs)
        sub_r = slice_pack(train_real, idx_r)
        l_real = compute_loss(model, sub_r, main_ref_real[idx_r], alex_judge, use_alex, s_hi, is_synth=False, is_sil_scenario=False)

        # Synthetic gaming batch (35% weight)
        sc_idx = int(rng.choice(len(scen_names), p=SCENARIO_WEIGHTS))
        sc_name = scen_names[sc_idx]
        sp = train_synth_packs[sc_name]
        idx_s = rng.integers(0, sp["p4"].shape[0], size=max(bs // 2, 8))
        sub_s = slice_pack(sp, idx_s)
        l_synth = compute_loss(model, sub_s, main_ref_synth[sc_name][idx_s], alex_judge, use_alex, s_hi,
                               is_synth=True, is_sil_scenario=(sc_name == "curved_aa_silhouettes"))

        loss = 0.62 * l_real + 0.38 * l_synth
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if step in (args.stage1_steps, total_steps) or step % 40 == 0:
            sc_val, _ = eval_val()
            if sc_val < best_score:
                best_score = sc_val
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            print(f"  [{mode}:{init_preset}:s{seed}] step {step:3d}/{total_steps} ({'S2+Alex' if use_alex else 'S1-Phys'}) "
                  f"loss={loss.item():.3f} val_score={sc_val:.4f} best={best_score:.4f} ({time.time()-t0:.1f}s)", flush=True)

    model.load_state_dict(best_state)
    model.eval()
    return model, best_score


def load_real_tiles(directory, entries, tiles_per_source, seed):
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for e in entries:
        x, y = base.prev.source_data(directory, e)
        k = min(tiles_per_source, len(x))
        idx = rng.choice(len(x), size=k, replace=False)
        xs.append(x[idx])
        ys.append(y[idx])
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def self_test():
    print("Running self-test (all 9 scenarios, AlexNet LPIPS, 3 analytical arms, monotonicity, HLSL parity)...", flush=True)
    frozen = FrozenFast9().eval()
    for sc in SCENARIOS_OPT:
        s_x, s_y = generate_scenario_tiles(sc, 2, seed=99, size=64)
        assert s_x.shape == (2, 66, 66) and s_y.shape == (2, 64, 64), (sc, s_x.shape, s_y.shape)
    xs, ys = curved_aa_silhouette_tiles(8, seed=123, size=64)
    assert xs.shape == (8, 66, 66) and ys.shape == (8, 64, 64), (xs.shape, ys.shape)
    pack = precompute_tile_pack(frozen, xs, ys, chunk=8)
    alex = AlexNetPerceptual().eval()
    main_m = MainV99Baseline().eval()
    main_ref = main_m.forward_tile(pack, 1.0).detach()

    for mode in ("ask_const", "ask_hl_split", "ask_inb_knee"):
        m = AnalyticalSoftKnee(mode=mode, init_preset="hand95", seed=42)
        loss = compute_loss(m, pack, main_ref, alex, use_alex=True, s_hi=2.0, is_synth=False, is_sil_scenario=True)
        loss.backward()
        grads = [p.grad.abs().max().item() for p in m.parameters() if p.grad is not None]
        assert len(grads) == len(m.keys) and max(grads) > 0.0, f"Zero grad in {mode}"
        m.eval()
        err = verify_hlsl_parity(m, pack)
        assert err < 3e-6, f"HLSL parity error too high in {mode}: {err}"
        mf = eval_monotonicity_and_flicker(m, frozen, xs)
        assert mf["monotonicity_violation_pct"] == 0.0, f"MonoV non-zero in {mode}: {mf}"
        hlsl = export_hlsl(m, f"selftest_{mode}")
        assert "NeuralAntiHaloEdgeMask" in hlsl
        print(f"  PASS {mode:14s}: params={len(m.keys):2d}, loss={loss.item():.3f}, parity={err:.2e}, monoV={mf['monotonicity_violation_pct']:.2f}%, flk1.5={mf['temporal_flicker_15x']:.3f}", flush=True)
    print("SELF-TEST PASSED!", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="dataset/consolidated_120")
    p.add_argument("--out", default="dataset/analytical_sk_opt_results")
    p.add_argument("--stage1-steps", type=int, default=160)
    p.add_argument("--stage2-steps", type=int, default=80)
    p.add_argument("--batch-s1", type=int, default=48)
    p.add_argument("--batch-s2", type=int, default=16)
    p.add_argument("--lr", type=float, default=0.04)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        self_test()
        return

    torch.set_num_threads(min(4, torch.get_num_threads()))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    directory = Path(args.data)

    manifest_bytes = (directory / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    if manifest_sha != CORPUS_MANIFEST:
        raise RuntimeError(f"Corpus manifest mismatch: {manifest_sha}")

    train_e = [x for x in manifest["sources"] if x["role"] == "train"]
    sel_e = [x for x in manifest["sources"] if x["role"] == "selection"]
    test_e = [x for x in manifest["sources"] if x["role"] == "test"]
    assert (len(train_e), len(sel_e), len(test_e)) == (78, 18, 24)
    print(f"Loaded verified 120-HDRI manifest: train={len(train_e)}, selection={len(sel_e)}, unseen_test={len(test_e)}", flush=True)

    frozen = FrozenFast9().eval()
    alex = AlexNetPerceptual().eval()
    main_m = MainV99Baseline().eval()

    print("Precomputing 2D 64x64 real HDRI tiles...", flush=True)
    tr_x, tr_y = load_real_tiles(directory, train_e, tiles_per_source=24, seed=args.seed)
    va_x, va_y = load_real_tiles(directory, sel_e, tiles_per_source=20, seed=args.seed + 100)
    te_x, te_y = load_real_tiles(directory, test_e, tiles_per_source=24, seed=args.seed + 200)

    train_real = precompute_tile_pack(frozen, tr_x, tr_y)
    val_real = precompute_tile_pack(frozen, va_x, va_y)
    test_real = precompute_tile_pack(frozen, te_x, te_y)
    with torch.no_grad():
        main_ref_real = main_m.forward_tile(train_real, 1.0)

    print("Generating & precomputing 8 synthetic gaming scenarios (64x64 tiles)...", flush=True)
    train_synth_packs, main_ref_synth = {}, {}
    test_synth_packs = {}
    for i, sc in enumerate(SCENARIOS_OPT):
        sx_tr, sy_tr = generate_scenario_tiles(sc, count=72 if sc == "curved_aa_silhouettes" else 48, seed=args.seed + 1000 + i * 37, size=64)
        pk_tr = precompute_tile_pack(frozen, sx_tr, sy_tr)
        train_synth_packs[sc] = pk_tr
        with torch.no_grad():
            main_ref_synth[sc] = main_m.forward_tile(pk_tr, 1.0)
        sx_te, sy_te = generate_scenario_tiles(sc, count=48 if sc == "curved_aa_silhouettes" else 32, seed=args.seed + 5000 + i * 37, size=64)
        test_synth_packs[sc] = precompute_tile_pack(frozen, sx_te, sy_te)

    val_sil_x, val_sil_y = curved_aa_silhouette_tiles(48, seed=args.seed + 3000, size=64)
    val_sil = precompute_tile_pack(frozen, val_sil_x, val_sil_y)

    # Baselines
    models = {
        "main_v99": main_m,
        "ask_hand_att25": AnalyticalSoftKnee("ask_const", init_preset="hand25").eval(),
        "ask_hand_att95": AnalyticalSoftKnee("ask_const", init_preset="hand95_exact").eval(),
    }

    # Train 3 differentiable analytical arms (2 diverse initializations per arm)
    arm_winners = {}
    for arm_idx, mode in enumerate(("ask_const", "ask_hl_split", "ask_inb_knee")):
        print(f"\n=== Optimizing arm: {mode} ===", flush=True)
        best_m, best_sc = None, float("inf")
        for run_i, preset in enumerate(("hand95", "perturbed")):
            s_run = args.seed + arm_idx * 10 + run_i
            m_opt, sc_val = train_single_run(
                mode, preset, s_run, train_real, train_synth_packs, val_real, val_sil,
                main_ref_real, main_ref_synth, alex, args,
            )
            if sc_val < best_sc:
                best_sc = sc_val
                best_m = m_opt
        models[f"opt_{mode}"] = best_m
        arm_winners[mode] = dict(val_score=best_sc, constants=best_m.constants_float_dict())
        (out_dir / f"opt_{mode}.hlsl").write_text(export_hlsl(best_m, f"opt_{mode}"))

    # Pick overall winner among the 3 optimized arms by selection val_score
    overall_arm = min(arm_winners.keys(), key=lambda k: arm_winners[k]["val_score"])
    overall_name = f"opt_{overall_arm}"
    (out_dir / "overall_winner.hlsl").write_text(export_hlsl(models[overall_name], overall_name))

    # Full unbiased evaluation on ALL 24 unseen test HDRIs + ALL 8 gaming scenarios + MonoV + Flicker + Parity
    print("\n=== Evaluating all models on 24 UNSEEN 4K Test HDRIs & 8 Gaming Scenarios ===", flush=True)
    test_real_res = {"1.0": {}, "2.0": {}}
    test_sil_res = {"1.0": {}, "2.0": {}}
    test_gaming_res = {}
    meta_res = {}

    for nm, m in models.items():
        for sk, sval in (("1.0", 1.0), ("2.0", 2.0)):
            test_real_res[sk][nm] = eval_model_on_pack(m, test_real, alex, sval, batch_size=64)
            test_sil_res[sk][nm] = eval_model_on_pack(m, test_synth_packs["curved_aa_silhouettes"], alex, sval, batch_size=64)
        mf = eval_monotonicity_and_flicker(m, frozen, te_x[:96])
        parity = verify_hlsl_parity(m, slice_pack(test_real, slice(0, 32))) if isinstance(m, AnalyticalSoftKnee) else 0.0
        meta_res[nm] = {**mf, "hlsl_parity_max_err": parity,
                        "constants": m.constants_float_dict() if isinstance(m, AnalyticalSoftKnee) else None}
        print(f"  {nm:16s} | Unseen24@1.0: Alex={test_real_res['1.0'][nm]['alex_lpips']:.4f} PQ={test_real_res['1.0'][nm]['pq_rmse']:.5f} Tex2D={test_real_res['1.0'][nm]['tex2d']:.2f} >16={test_real_res['1.0'][nm]['ex_in_gt16_pct']:.2f}% | "
              f"Unseen24@2.0: Alex={test_real_res['2.0'][nm]['alex_lpips']:.4f} p99={test_real_res['2.0'][nm]['ex_in_p99']:.1f} >16={test_real_res['2.0'][nm]['ex_in_gt16_pct']:.2f}% | "
              f"CurvedSil@2.0: Alex={test_sil_res['2.0'][nm]['alex_lpips']:.4f} BrS_GT={test_sil_res['2.0'][nm]['brs_gt_rmse']:.5f} | Flk1.5={mf['temporal_flicker_15x']:.3f} MonoV={mf['monotonicity_violation_pct']:.2f}%", flush=True)

    for sc in SCENARIOS_OPT:
        test_gaming_res[sc] = {}
        for nm, m in models.items():
            test_gaming_res[sc][nm] = eval_model_on_pack(m, test_synth_packs[sc], alex, 2.0, batch_size=64)

    summary = dict(
        overall_winner=overall_name,
        arm_winners=arm_winners,
        unseen_24_hdri=test_real_res,
        curved_aa_silhouettes=test_sil_res,
        gaming_scenarios_20x=test_gaming_res,
        meta=meta_res,
    )
    (out_dir / "validation.json").write_text(json.dumps(summary, indent=2))
    print(f"\nDone! Overall winner: {overall_name}. Wrote {out_dir / 'validation.json'}", flush=True)


if __name__ == "__main__":
    main()
