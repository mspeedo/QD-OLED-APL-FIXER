#!/usr/bin/env python3
"""Sharpness-constrained, intensity-aware 108-MAC HDR neural protection trainer with
independent bright overshoot & dark undershoot penalties and full ablation suite.

Key improvements over train_gaming_108_sharpen.py:
  1. Sharpness-constrained optimization (prevents cheating via global attenuation):
     - Explicit batch-level texture sharpness floor on recoverable mid-contrast
       texture regions so models cannot lower excursions simply by dimming sharpening.
     - Per-pixel recoverable-detail preservation against clean supersampled GT.
  2. Independent bright overshoot and dark undershoot losses & tail metrics:
     - Separate mean, Huber, p95/p99 tail, and >4/>16 PQ-step penalties on bright
       overshoot (z > hi) and dark undershoot (z < lo), gated by GT harm so valid
       supersampled detail recovery is never penalized.
     - Asymmetric dark-tail safeguard countering Fast9's dark-edge bias.
  3. Zero-per-pixel-cost intensity-conditioned neural protection:
     - `retention = G(image_features_12, eff_intensity)` (13->4->1).
     - Because `eff_intensity` is frame-uniform (post motion-boost), its 4 weights
       fold into `protBias = b_base + (eff_intensity - 1.0) * b_slope` in VS_MainPass
       for 0 extra per-pixel MACs (exact 108 per-pixel MACs, ~0.227 ms).
     - Continuous stratified intensity sampling over [0.25, 2.50] with smoothness
       and monotonicity regularization (monotone on valid texture, plateau on edges).
  4. Enhanced gaming scenarios + temporal jitter stability proxy:
     - Reuses all 6 gaming scenarios + adds `neon_dark_edges` (dark urban/metal
       structures against intense HDR lights/signs targeting Cyberpunk-style dark
       undershoot) + 6 legacy scenarios.
     - Evaluates temporal flicker across consecutive Halton-jittered subpixel frames.
  5. 4-arm ablation matrix + true nonlinear calibrated matched-sharpness validation:
     - loss_prot (revised loss only, frozen Fast9, static 12->4->1)
     - icond_prot (revised loss + intensity conditioning, frozen Fast9)
     - loss_joint (revised loss + constrained joint Fast9, static 12->4->1)
     - icond_joint (full: revised loss + intensity conditioning + constrained joint)
     Compared against fixed (Main v9.9), two_network (b46b523), prot_new_baseline
     (prot_only-s43-e16), and gaming_joint_baseline (joint_108-s44-e40).
"""
import argparse
import gc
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
import train_gaming_108_sharpen as g108

NAME = "intensity_aware_108"
MACS = 108
TRAIN_SEED = 980000
VAL_GAMING_SEED = 1480000
TEST_GAMING_SEED = 1780000
AUDIT_LEGACY_SEED = 1810000
AUDIT_GAMING_SEED = 1980000
TEMPORAL_SEED = 2080000
CORPUS_MANIFEST = db108.CORPUS_MANIFEST

EVAL_STRENGTHS = (0.5, 1.0, 1.5, 2.0, 2.5)
INTENSITY_MIN = 0.25
INTENSITY_MAX = 2.50

LEGACY_SCENARIOS = db108.SCENARIOS
GAMING_SCENARIOS = g108.GAMING_SCENARIOS + ("neon_dark_edges",)
ALL_SYNTH_SCENARIOS = GAMING_SCENARIOS + LEGACY_SCENARIOS

# 75% controlled gaming scenarios + 25% legacy stress scenarios within synthetic batches.
SYNTH_WEIGHTS = np.array([
    0.11, 0.10, 0.11, 0.10, 0.11, 0.10, 0.12,  # 7 gaming scenarios (sum = 0.75)
    0.06, 0.05, 0.05, 0.04, 0.03, 0.02,        # 6 legacy scenarios (sum = 0.25)
], dtype=np.float64)
SYNTH_WEIGHTS /= SYNTH_WEIGHTS.sum()

# Exact weights of gaming_joint_baseline (joint_108-s44-e40, run 46841904138) for regression tracking.
GAMING_JOINT_BASELINE = dict(
    b1=[-0.011606130, -0.041358344, 0.005545963, 0.071179725],
    w1=[
        [-0.048170317, -0.471256614, -0.096940391, 0.125338674],
        [-0.413328767, 0.183419615, 0.020637307, -0.407726645],
        [-0.235607669, 0.210503191, 0.164990276, -0.271228999],
        [-0.341822088, 0.189787582, 0.220123634, -0.049308386],
        [0.080123514, 0.105253711, 0.147203103, -0.001525316],
        [-0.092018187, 0.171419054, 0.135726035, 0.077761523],
        [0.086107664, 0.007238782, 0.111410871, -0.233170196],
        [-0.120569721, 0.200215653, 0.133103341, 0.418469757],
        [-0.290044069, -0.041702807, 0.031077355, 0.600113750],
    ],
    a1=[-1.195321202, -0.531830013, -0.126338944, -0.509987891],
    b2=[0.018687269, 0.063986875, -0.171203285, -0.050899107],
    w2=[
        [1.141914845, -0.212123394, -0.555294096, -1.027778506],
        [-0.479363889, -0.643291175, -1.032185555, -0.389999002],
        [-1.510449529, -0.567550302, 0.322181880, 0.639325023],
        [-0.592051923, -0.869717538, 1.050940752, 1.020954251],
    ],
    a2=[-0.009111000, 0.000000000, 0.000274142, 0.001737840],
    w3=[-0.596005321, 0.000000000, -0.332934350, 0.318144619],
    b3=-0.000300975,
    pb1=[-1.031278849, -0.342907697, -0.877106607, -0.274506360],
    pw1=[
        [0.849105239, 1.526590943, 1.001933575, -0.063745886],
        [0.606422007, 0.114687413, -0.284886628, 1.312718749],
        [-0.000102440, -0.034851685, -0.051394969, -0.297789186],
        [-0.532909453, -0.036547095, 0.238614321, 0.645225406],
        [0.411312729, 0.068031013, -0.285971940, 0.194540858],
        [0.017661460, 0.139764383, -0.019957818, 0.192525595],
        [-0.135356262, -0.021529045, 0.116744407, 0.240571126],
        [0.079286449, 0.162158147, 0.140977621, -0.662038565],
        [-0.047392566, 0.063244089, 0.222388446, -0.365217894],
        [1.034908891, 1.216509581, 1.057964802, -0.093736216],
        [0.439599335, -0.732643843, -0.116342232, 0.104715101],
        [0.254749209, -0.775768757, -0.074764200, 0.167999551],
    ],
    pw2=[-0.819037676, 1.499651551, -1.330952525, -0.538743436],
    pb2=1.043489933,
)


# ---------------------------------------------------------------------------
# Intensity-Aware 108-MAC Architecture (VS-Foldable Intensity Bias)
# ---------------------------------------------------------------------------

class IntensityAware108(nn.Module):
    """Decoupled 108-MAC 9-tap HDR sharpener with optional frame-uniform intensity
    conditioning folded into the 4 protection hidden biases (0 extra per-pixel MACs).
    """

    def __init__(self, intensity_aware=True, init="prot_new"):
        super().__init__()
        self.intensity_aware = bool(intensity_aware)
        self.l1 = nn.Linear(9, 4)
        self.a1 = nn.PReLU(4)
        self.l2 = nn.Linear(4, 4)
        self.a2 = nn.PReLU(4)
        self.raw = nn.Linear(4, 1)
        self.prot = nn.Linear(12, 4)
        self.gain = nn.Linear(4, 1)
        # 4 extra weights for (eff_intensity - 1.0); folded into prot.bias per frame in VS_MainPass!
        self.prot_intensity = nn.Parameter(torch.zeros(4, dtype=torch.float32), requires_grad=self.intensity_aware)
        self._init_weights(init)

    def _init_weights(self, init):
        with torch.no_grad():
            if init == "gaming_joint":
                g = GAMING_JOINT_BASELINE
                self.l1.weight.copy_(torch.tensor(g["w1"], dtype=torch.float32).T)
                self.l1.bias.copy_(torch.tensor(g["b1"], dtype=torch.float32))
                self.a1.weight.copy_(torch.tensor(g["a1"], dtype=torch.float32))
                self.l2.weight.copy_(torch.tensor(g["w2"], dtype=torch.float32).T)
                self.l2.bias.copy_(torch.tensor(g["b2"], dtype=torch.float32))
                self.a2.weight.copy_(torch.tensor(g["a2"], dtype=torch.float32))
                self.raw.weight.copy_(torch.tensor(g["w3"], dtype=torch.float32).reshape(1, 4))
                self.raw.bias.fill_(float(g["b3"]))
                self.prot.weight.copy_(torch.tensor(g["pw1"], dtype=torch.float32).T)
                self.prot.bias.copy_(torch.tensor(g["pb1"], dtype=torch.float32))
                self.gain.weight.copy_(torch.tensor(g["pw2"], dtype=torch.float32).reshape(1, 4))
                self.gain.bias.fill_(float(g["pb2"]))
                self.prot_intensity.zero_()
                return

            w = base.WEIGHTS
            self.l1.weight.copy_(torch.tensor(w["w1"], dtype=torch.float32).T)
            self.l1.weight[:, 1:9].div_(8.0)
            self.l1.bias.copy_(torch.tensor(w["b1"], dtype=torch.float32))
            self.a1.weight.copy_(torch.tensor(w["a1"], dtype=torch.float32))
            self.l2.weight.copy_(torch.tensor(w["w2"], dtype=torch.float32).T)
            self.l2.bias.copy_(torch.tensor(w["b2"], dtype=torch.float32))
            self.a2.weight.copy_(torch.tensor(w["a2"], dtype=torch.float32))
            self.raw.weight.copy_(torch.tensor(w["w3"], dtype=torch.float32).reshape(1, 4))
            self.raw.bias.fill_(float(w["b3"]))

            src = g108.PROT_NEW_BASELINE if init == "prot_new" else base.TEACHER
            self.prot.weight.copy_(torch.tensor(src["w1"], dtype=torch.float32).T)
            self.prot.bias.copy_(torch.tensor(src["b1"], dtype=torch.float32))
            self.gain.weight.copy_(torch.tensor(src["w2"], dtype=torch.float32).reshape(1, 4))
            self.gain.bias.fill_(float(src["b2"]))
            self.prot_intensity.zero_()

    def sharp_params(self):
        return (
            list(self.l1.parameters())
            + list(self.a1.parameters())
            + list(self.l2.parameters())
            + list(self.a2.parameters())
            + list(self.raw.parameters())
        )

    def prot_params(self):
        ps = list(self.prot.parameters()) + list(self.gain.parameters())
        if self.intensity_aware:
            ps.append(self.prot_intensity)
        return ps

    def heads(self, a, strength=1.0):
        h = self.a1(self.l1(a[:, :9]))
        s = self.a2(self.l2(h))
        raw = self.raw(s).squeeze(-1)
        p_pre = self.prot(a[:, :12])
        if self.intensity_aware:
            if isinstance(strength, torch.Tensor):
                sn = (strength - 1.0).unsqueeze(-1)
            else:
                sn = float(strength) - 1.0
            p_pre = p_pre + sn * self.prot_intensity
        p = p_pre.relu()
        gain = self.gain(p).squeeze(-1)
        return raw, gain

    def forward(self, a, strength=1.0):
        raw, gain = self.heads(a, strength)
        return raw.clamp(-0.5, 0.5) * gain.clamp(0.0, 1.0)


class FixedMainBaseline(nn.Module):
    """Exact Main v9.9 analytical 4-mask baseline wrapped with identical `(a, strength)` interface."""

    def __init__(self):
        super().__init__()
        self.intensity_aware = False
        self.register_buffer("prot_intensity", torch.zeros(4, dtype=torch.float32))

    def forward(self, a, strength=1.0):
        s = float(strength)
        p = a[:, base.P]
        raw = (a[:, base.D] / 0.22).clamp(-0.5, 0.5)
        lo_x, hi_x = input_bounds_from_a(a)
        rng = hi_x - lo_x
        maxC_d, minC_d = a[:, 3] * 0.125, a[:, 4] * 0.125
        hi, coh2, agr = a[:, 9], a[:, 10], a[:, 11]
        flat = ((rng - 0.00050) / (0.00250 - 0.00050)).clamp(0.0, 1.0)
        alias = (((maxC_d - minC_d) - 0.18) * 5.0).clamp(0.0, 1.0)
        spike = torch.maximum((-maxC_d).clamp_min(0.0), minC_d.clamp_min(0.0))
        ff = ((spike - 0.075) * 8.0).clamp(0.0, 1.0)
        supp = 1.0 - (alias + ff).clamp(0.0, 1.0)
        delta = raw * (0.22 * s) * flat * supp

        def ss(e0, e1, v):
            u = ((v - e0) / (e1 - e0)).clamp(0.0, 1.0)
            return u * u * (3.0 - 2.0 * u)

        halo = ss(0.45, 0.85, coh2) * ss(0.65, 0.90, agr) * ss(0.008, 0.016, rng) * ss(0.45, 0.65, hi)
        active = (rng > 0.008) & (hi > 0.45) & (delta != 0.0)
        bounded = delta.clamp(lo_x - p, hi_x - p)
        delta = torch.where(active, (delta + (bounded - delta) * halo) * (1.0 - halo), delta)
        return delta / (0.22 * max(s, 1e-6))


# ---------------------------------------------------------------------------
# Controlled HDR Gaming Scenarios + Neon Dark Edges + Temporal Sequences
# ---------------------------------------------------------------------------

def extended_gaming_tiles(scenario, count, seed, size=48):
    if scenario != "neon_dark_edges":
        return g108.gaming_tiles(scenario, count, seed, size=size)

    # Dark urban/metallic architecture & shadowed surfaces (PQ 0.05..0.32) next to
    # intense HDR neon signs, light strips, and bright windows (PQ 0.65..0.97)
    # specifically targeting Cyberpunk-style dark undershoot alongside bright glints.
    rng = np.random.default_rng(seed)
    n = size + 2
    S = 4
    hs = n * S
    yy, xx = np.mgrid[:hs, :hs].astype(np.float32) / float(S)
    xx -= n * 0.5
    yy -= n * 0.5
    xs, ys = [], []
    for _ in range(count):
        theta = float(rng.uniform(0.0, 2.0 * np.pi))
        u = xx * math.cos(theta) + yy * math.sin(theta)
        v = -xx * math.sin(theta) + yy * math.cos(theta)
        # Dark textured urban wall / wet asphalt / metal interior (recoverable mid-dark detail!)
        dark_base = float(rng.uniform(0.07, 0.30))
        dark_tex = float(rng.uniform(0.015, 0.065)) * g108._organic_texture(u, v, rng, hs, hs)
        pq = np.clip(dark_base + dark_tex, 0.03, 0.42)

        # Overlay 1-4 sharp HDR neon light bars / illuminated window rectangles / bright wires
        n_lights = int(rng.integers(1, 5))
        for _ in range(n_lights):
            kind = int(rng.integers(0, 3))
            peak = float(rng.uniform(0.65, 0.96))
            ang = theta + float(rng.uniform(-0.8, 0.8))
            lu = xx * math.cos(ang) + yy * math.sin(ang)
            lv = -xx * math.sin(ang) + yy * math.cos(ang)
            cu = float(rng.uniform(-n * 0.34, n * 0.34))
            cv = float(rng.uniform(-n * 0.34, n * 0.34))
            if kind == 0:
                # Sharp neon tube / light strip (0.4..2.5 px wide)
                w_bar = float(rng.uniform(0.4, 2.5))
                l_bar = float(rng.uniform(6.0, 24.0))
                mask = (np.abs(lu - cu) < w_bar * 0.5) & (np.abs(lv - cv) < l_bar * 0.5)
                pq = np.where(mask, peak, pq)
            elif kind == 1:
                # Glowing neon strip with soft bloom halo skirt on dark wall
                w_bar = float(rng.uniform(0.5, 2.0))
                d2 = ((lu - cu) / max(w_bar, 0.5)) ** 2
                glow = peak * np.exp(-0.5 * d2)
                pq = np.maximum(pq, glow)
            else:
                # Crisp bright window / HUD-like high-contrast cutout
                rw = float(rng.uniform(3.0, 12.0))
                rh = float(rng.uniform(3.0, 12.0))
                mask = (np.abs(lu - cu) < rw * 0.5) & (np.abs(lv - cv) < rh * 0.5)
                pq = np.where(mask, peak, pq)

        pq = np.clip(pq, 0.0, 1.0).astype(np.float32)
        lin_hi = g108._pq_to_lin(pq)
        ref = cv2.resize(lin_hi, (n, n), interpolation=cv2.INTER_AREA)
        r_mode = rng.random()
        if r_mode < 0.55:
            inp = g108._simulate_taa_degrade(lin_hi, ref, S, rng, strength_bias="normal")
        elif r_mode < 0.85:
            inp = cv2.GaussianBlur(ref, (0, 0), sigmaX=float(rng.uniform(0.28, 0.85)), borderType=cv2.BORDER_REPLICATE)
        else:
            inp = ref.copy()
        ip = np.round(np.clip(g108._lin_to_pq(np.clip(inp, 0.0, 1.0)), 0.0, 1.0) * 1023.0) / 1023.0
        target = g108._lin_to_pq(np.clip(ref, 0.0, 1.0))[1:-1, 1:-1]
        xs.append(np.rint(np.clip(ip, 0.0, 1.0) * 65535.0).astype(np.uint16))
        ys.append(np.rint(np.clip(target, 0.0, 1.0) * 65535.0).astype(np.uint16))
    return np.stack(xs), np.stack(ys)


def build_synthetic_pools(f, t):
    groups = []
    stats = {}
    for i, scenario in enumerate(ALL_SYNTH_SCENARIOS):
        sources, counts = [], []
        n_shards = 3 if scenario in GAMING_SCENARIOS else 2
        for j in range(n_shards):
            seed = TRAIN_SEED + i * 1000 + j
            data = extended_gaming_tiles(scenario, 64, seed)
            rows, n = base.mine_source(data, f, t, np.random.default_rng(seed + 100), 4096)
            sources.append(rows)
            counts.append(n)
        groups.append([[r[c] for r in sources if r[c] is not None] for c in range(len(base.CLASSES))])
        stats[scenario] = dict(tiles=64 * n_shards, counts=np.sum(counts, axis=0).tolist())
    print("Synthetic training sources:", json.dumps(stats), flush=True)
    return groups, stats


def sample_synthetic(groups, rng, n):
    return torch.cat([base.sample(group, rng, int(k)) for group, k in zip(groups, rng.multinomial(n, SYNTH_WEIGHTS)) if k])


# ---------------------------------------------------------------------------
# Sharpness-Constrained, Independent Bright/Dark, Intensity-Aware Loss
# ---------------------------------------------------------------------------

def huber(x):
    return F.smooth_l1_loss(x, torch.zeros_like(x), reduction="none")


def input_bounds_from_a(a):
    """Exact 3x3 input luminance bounds lo_x, hi_x reconstructed strictly from input features."""
    p = a[:, base.P]
    hi_x = p + torch.maximum(a[:, 3], a[:, 5]).clamp_min(0.0) * 0.125
    lo_x = p + torch.minimum(a[:, 4], a[:, 6]).clamp_max(0.0) * 0.125
    return lo_x, hi_x


def tail_severity_loss(ex, scale):
    """Bounded smooth-L1 p95/p99 + >4/>16 PQ-step tail penalty (never explodes quadratically)."""
    if len(ex) < 32:
        return ex.mean() * 0.0
    k95 = max(1, int(0.05 * len(ex)))
    k99 = max(1, int(0.01 * len(ex)))
    top95 = torch.topk(ex, k95, sorted=False).values
    top99 = torch.topk(ex, k99, sorted=False).values
    gt4 = (ex - 4.0 * base.CODE).clamp_min(0.0)
    gt16 = (ex - 16.0 * base.CODE).clamp_min(0.0)
    return (
        0.20 * huber(top95 / scale).mean()
        + 0.30 * huber(top99 / scale).mean()
        + 0.25 * huber(gt4 / (6.0 * base.CODE)).mean()
        + 0.45 * huber(gt16 / (12.0 * base.CODE)).mean()
    )


def sample_stratified_strengths(rng):
    """4 continuous stratified intensity samples spanning [0.25, 2.50] every step."""
    return (
        float(rng.uniform(0.25, 0.85)),
        float(rng.uniform(0.85, 1.40)),
        float(rng.uniform(1.40, 1.95)),
        float(rng.uniform(1.95, 2.50)),
    )


def sharpness_constrained_loss(m, a, ref_model, strengths, synthetic=False, main_model=None):
    """Run 3 equal-slider perceptual-contrast & symmetric bright/dark loss:
    - Locks ALL mid-contrast textures (0.015<=rng<=0.14) 1:1 to Main v9.9 at exact 0.22 scale
      (no post-hoc multiplier needed, no over-sharpening on dark-luma grass).
    - Symmetric bright & dark penalties (1.15x / 1.15x) measured against the stricter ceiling
      min(prot_new, Main v9.9) with extra bright protection on HDR sky edges (PQ>0.60) and
      shadowed grass peaks (PQ<0.35).
    - Preserves anti-shock-filter AA-slope fidelity guard, low-contrast/flat cleanliness, and
      strictly monotonic intensity conditioning.
    """
    if main_model is None:
        main_model = FixedMainBaseline()
    p, y, lo_ref, hi_ref = [a[:, i] for i in (base.P, base.Y, base.L, base.H)]
    lo_x, hi_x = input_bounds_from_a(a)
    rng_x = hi_x - lo_x
    e0 = (p - y).abs()
    target_raw = a[:, base.D] / 0.22
    edge = (a[:, base.CLASS] == 6)

    # Precompute prot_new reference once
    with torch.no_grad():
        ref_raw, ref_gain = ref_model.heads(a, 1.0)
        ref_g_clamped = ref_gain.clamp(0.0, 1.0)
        ref_unit = ref_raw.clamp(-0.5, 0.5) * ref_g_clamped

    ex0_hi_gt = (p - hi_ref).clamp_min(0.0)
    ex0_lo_gt = (lo_ref - p).clamp_min(0.0)

    mid_tex = (rng_x >= 0.015) & (rng_x <= 0.14) & (~edge)
    already_sharp_px = (e0 < 0.35 * base.CODE) & (target_raw.abs() > 0.015)
    is_slope = (p > lo_x + 0.5 * base.CODE) & (p < hi_x - 0.5 * base.CODE) & (rng_x >= 0.012)
    # Luminance-targeted bright overshoot weight: protects BOTH bright HDR sky edges (PQ>0.60)
    # and shadowed dark-luma texture tips (PQ<0.35) where Run 2 leaked bright overshoots!
    bright_luma_w = 1.0 + 0.55 * (p > 0.60).float() + 0.40 * (p < 0.35).float()

    total_loss = 0.0
    eff_list = []
    gain_list = []

    for s in strengths:
        raw, log_gain = m.heads(a, s)
        r = raw.clamp(-0.5, 0.5)
        g = log_gain.clamp(0.0, 1.0)
        unit = r * g
        z = base.output(p, unit, s)
        with torch.no_grad():
            z_ref = base.output(p, ref_unit, s)
            z_main = base.output(p, main_model(a, s), s)

        eff_list.append(s * g)
        gain_list.append(g)

        err = (z - y).abs()
        err_ref = (z_ref - y).abs()
        err_main = (z_main - y).abs()
        amp = (err - e0).clamp_min(0.0)
        amp_ceil = torch.minimum((err_ref - e0).clamp_min(0.0), (err_main - e0).clamp_min(0.0))

        # Independent bright overshoot & dark undershoot relative to clean GT [lo_ref, hi_ref]
        gt_bright = ((z - hi_ref).clamp_min(0.0) - ex0_hi_gt).clamp_min(0.0)
        gt_dark = ((lo_ref - z).clamp_min(0.0) - ex0_lo_gt).clamp_min(0.0)
        ref_gt_bright = ((z_ref - hi_ref).clamp_min(0.0) - ex0_hi_gt).clamp_min(0.0)
        ref_gt_dark = ((lo_ref - z_ref).clamp_min(0.0) - ex0_lo_gt).clamp_min(0.0)
        main_gt_bright = ((z_main - hi_ref).clamp_min(0.0) - ex0_hi_gt).clamp_min(0.0)
        main_gt_dark = ((lo_ref - z_main).clamp_min(0.0) - ex0_lo_gt).clamp_min(0.0)
        ceil_gt_bright = torch.minimum(ref_gt_bright, main_gt_bright)
        ceil_gt_dark = torch.minimum(ref_gt_dark, main_gt_dark)

        # Independent input-relative bright & dark excursions, gated strictly on HARMFUL pixels
        harm_flag = (amp > 0.25 * base.CODE).float()
        in_bright_harm = (z - hi_x).clamp_min(0.0) * harm_flag
        in_dark_harm = (lo_x - z).clamp_min(0.0) * harm_flag
        in_b_excess = ((z - hi_x).clamp_min(0.0) - torch.minimum((z_ref - hi_x).clamp_min(0.0), (z_main - hi_x).clamp_min(0.0))).clamp_min(0.0) * harm_flag
        in_d_excess = ((lo_x - z).clamp_min(0.0) - torch.minimum((lo_x - z_ref).clamp_min(0.0), (lo_x - z_main).clamp_min(0.0))).clamp_min(0.0) * harm_flag

        with torch.no_grad():
            g_star, z_star, is_rec = g108.oracle_safe_gain(p, y, lo_ref, hi_ref, target_raw, s)
        valid_rec = is_rec & (~already_sharp_px)

        # 1. Strong Ground-Truth Reconstruction & Recoverable-Detail Preservation
        rec_regret = (err - (z_star - y).abs()).clamp_min(0.0)
        ref_regret = (err - torch.minimum(err_ref, err_main)).clamp_min(0.0)
        tex_w = 1.0 + 1.8 * mid_tex.float()
        rec_loss = (
            valid_rec.float() * tex_w * (
                2.80 * huber(rec_regret / (0.0040 * max(s, 0.5)))
                + 1.40 * huber(ref_regret / (0.0045 * max(s, 0.5)))
                + 0.90 * (g - g_star).square()
            )
        ).mean()

        # 2. Equal-Slider Perceptual Contrast Lock directly against Main v9.9 across ALL mid_tex!
        #    - Locks ALL mid-contrast textures (not just valid_rec!) into [target_lo, 1.05] of Main v9.9
        #      at exact 0.22 scale so slider 1.0x/2.0x matches Main v9.9 1:1 with zero post-hoc scaling!
        #    - Also enforces GT-signed useful progress on valid_rec & mid_tex so shock-filtering gets 0 credit.
        floor_pen = 0.0
        if mid_tex.sum() >= 32:
            z_bnd = z.clamp(lo_x - 2.0 * base.CODE, hi_x + 2.0 * base.CODE)
            zm_bnd = z_main.clamp(lo_x - 2.0 * base.CODE, hi_x + 2.0 * base.CODE)
            e_mod = (z_bnd[mid_tex] - p[mid_tex]).abs().mean()
            e_main = (zm_bnd[mid_tex] - p[mid_tex]).abs().mean().clamp_min(1e-5)
            ratio_m = e_mod / e_main
            target_lo = 0.97 if s <= 1.25 else (0.95 if s <= 1.85 else 0.92)
            floor_pen = (
                35.0 * (target_lo - ratio_m).clamp_min(0.0).square()
                + 15.0 * (ratio_m - 1.05).clamp_min(0.0).square()
            )
        safe_tex = valid_rec & mid_tex
        if safe_tex.sum() >= 16:
            gt_dir = torch.sign(y[safe_tex] - p[safe_tex])
            gt_dist = (y[safe_tex] - p[safe_tex]).abs()
            prog_mod = ((z[safe_tex] - p[safe_tex]) * gt_dir).clamp(0.0, 1.0).minimum(gt_dist).mean()
            prog_main = ((z_main[safe_tex] - p[safe_tex]) * gt_dir).clamp(0.0, 1.0).minimum(gt_dist).mean().clamp_min(1e-5)
            target_prog = 0.97 if s <= 1.25 else (0.94 if s <= 1.85 else 0.90)
            floor_pen = floor_pen + 25.0 * (target_prog - prog_mod / prog_main).clamp_min(0.0).square()

        # 3. SYMMETRIC Independent Bright Overshoot & Dark Undershoot Penalties (1.15x / 1.15x)
        #    Measured against strict ceiling min(prot_new, Main v9.9) so NEITHER bright NOR dark
        #    can regress on bright HDR sky edges (PQ>0.60) or dark-luma grass (PQ<0.35)!
        tau = 0.0033 * max(s, 0.5)
        non_rec = (~valid_rec).float()
        edge_w = 1.0 + 2.2 * edge.float() + 1.2 * already_sharp_px.float()

        bright_excess = (gt_bright - ceil_gt_bright).clamp_min(0.0)
        dark_excess = (gt_dark - ceil_gt_dark).clamp_min(0.0)
        amp_excess = (amp - amp_ceil).clamp_min(0.0)

        bright_loss = (
            edge_w * bright_luma_w * (
                1.15 * huber(bright_excess / tau)
                + (0.25 + 0.45 * non_rec) * huber(gt_bright / tau)
                + 0.35 * huber(in_bright_harm / (0.0055 * max(s, 0.5)))
                + 0.70 * huber(in_b_excess / (0.0050 * max(s, 0.5)))
            )
        ).mean() + 0.45 * tail_severity_loss(gt_bright, tau) + 0.35 * tail_severity_loss(in_bright_harm, 0.0055 * max(s, 0.5))

        dark_loss = (
            edge_w * (
                1.15 * huber(dark_excess / tau)
                + (0.25 + 0.45 * non_rec) * huber(gt_dark / tau)
                + 0.35 * huber(in_dark_harm / (0.0055 * max(s, 0.5)))
                + 0.70 * huber(in_d_excess / (0.0050 * max(s, 0.5)))
            )
        ).mean() + 0.45 * tail_severity_loss(gt_dark, tau) + 0.35 * tail_severity_loss(in_dark_harm, 0.0055 * max(s, 0.5))

        # 4. Anti-Shock-Filter AA-Slope Fidelity + Low-Contrast & Flat Cleanliness
        flat_m = (rng_x < 0.004).float()
        low_c = ((rng_x >= 0.004) & (rng_x < 0.02) & (~valid_rec)).float()
        low_c_excess = ((z - p).abs() - (z_main - p).abs()).clamp_min(0.0)
        slope_harm = is_slope.float() * (non_rec + 0.7 * already_sharp_px.float())
        amp_loss = (
            1.60 * huber(amp_excess / (0.0040 * max(s, 0.5)))
            + (0.35 + 0.85 * non_rec) * huber(amp / (0.0040 * max(s, 0.5)))
            + 2.20 * slope_harm * huber(amp / (0.0035 * max(s, 0.5)))
            + 1.50 * low_c * huber(low_c_excess / (0.0035 * max(s, 0.5)))
            + 3.50 * flat_m * ((z - p) / (0.5 * base.CODE)).square()
        ).mean()

        # 5. Anchor Fast9 residual & soft logit saturation guards
        raw_anchor = 1.25 * ((r - target_raw) / 0.07).square().mean()
        raw_out = 0.12 * ((raw - r).square() * (target_raw.abs() < 0.499)).mean()
        gain_out = 0.15 * (log_gain - g).square().mean()

        if not synthetic:
            safe_real = ((amp_ceil < 0.30 * base.CODE) & (ceil_gt_bright < 0.30 * base.CODE) & (ceil_gt_dark < 0.30 * base.CODE)).float()
            anchor_g = 0.55 * (safe_real * (g - ref_g_clamped).square()).mean()
        else:
            anchor_g = 0.0

        sw = 0.90 if s < 0.85 else (1.10 if s < 1.45 else (1.10 if s < 2.0 else 1.15))
        total_loss = total_loss + sw * (
            rec_loss + floor_pen + bright_loss + dark_loss + amp_loss + raw_anchor + raw_out + gain_out + anchor_g
        )

    loss_avg = total_loss / len(strengths)

    # 6. Structurally Monotonic & Bounded Intensity Conditioning (for intensity-aware models)
    if m.intensity_aware and len(eff_list) >= 2:
        with torch.no_grad():
            _, _, is_rec_mid = g108.oracle_safe_gain(p, y, lo_ref, hi_ref, target_raw, 1.0)
        rec_f = (is_rec_mid & (~already_sharp_px)).float()
        mono_pen = 0.0
        for i in range(len(eff_list) - 1):
            mono_pen = mono_pen + 16.0 * (rec_f * (eff_list[i] - eff_list[i + 1]).clamp_min(0.0).square()).mean()
            mono_pen = mono_pen + 1.0 * (gain_list[i + 1] - gain_list[i]).clamp_min(0.0).square().mean()
        _, lg10 = m.heads(a, 1.0)
        _, lg25 = m.heads(a, 2.5)
        e10, e25 = 1.0 * lg10.clamp(0.0, 1.0), 2.5 * lg25.clamp(0.0, 1.0)
        span_pen = 20.0 * (rec_f * (e10 - e25).clamp_min(0.0).square()).mean()
        icond_reg = 0.50 * m.prot_intensity.square().sum()
        loss_avg = loss_avg + mono_pen / (len(eff_list) - 1) + span_pen + icond_reg

    return loss_avg


# ---------------------------------------------------------------------------
# Comprehensive Mandatory Validation Suite (Section 6)
# ---------------------------------------------------------------------------

class ExcursionTracker:
    """Constant-memory (16 KB) streaming tracker for mean, p95, p99, >4 & >16 PQ-step tails."""
    __slots__ = ("sum_v", "gt4", "gt16", "n", "hist")

    def __init__(self):
        self.sum_v = 0.0
        self.gt4 = 0
        self.gt16 = 0
        self.n = 0
        self.hist = np.zeros(2048, dtype=np.int64)

    def update(self, ex_np):
        steps = ex_np * 1023.0
        self.sum_v += float(steps.sum(dtype=np.float64))
        self.gt4 += int((steps > 4.0).sum())
        self.gt16 += int((steps > 16.0).sum())
        self.n += int(steps.size)
        bins = np.clip(np.rint(steps * 2.0).astype(np.int32), 0, 2047)
        self.hist += np.bincount(bins, minlength=2048)

    def summarize(self):
        if self.n == 0:
            return dict(mean=0.0, p95=0.0, p99=0.0, gt4_pct=0.0, gt16_pct=0.0)
        cdf = np.cumsum(self.hist)
        p95 = float(np.searchsorted(cdf, int(math.ceil(0.95 * self.n))) * 0.5)
        p99 = float(np.searchsorted(cdf, int(math.ceil(0.99 * self.n))) * 0.5)
        return dict(
            mean=self.sum_v / self.n,
            p95=p95,
            p99=p99,
            gt4_pct=100.0 * self.gt4 / self.n,
            gt16_pct=100.0 * self.gt16 / self.n,
        )


def _summarize_excursion(ex_arr):
    tr = ExcursionTracker()
    if len(ex_arr) > 0:
        tr.update(ex_arr)
    return tr.summarize()


@torch.no_grad()
def evaluate_comprehensive(directory, entries, f, t, models, seed, synth_count, scenarios, strengths=EVAL_STRENGTHS, include_fixed=True):
    """Constant-memory streaming evaluation at fixed intensities with independent bright/dark
    excursion mean + p95/p99 + >4/>16 step tails, useful texture sharpness, and GT accuracy.
    """
    extra_keys = (("fixed", "two_network") if include_fixed else ("two_network",))

    def eval_dataset_iter(dataset_iter):
        per_s = {str(s): {nm: dict(
            pq_sse=0.0, grad_sse=0.0, grad_n=0, n=0,
            rec_sum=0.0, rec_n=0, tex_inb_sum=0.0, tex_n=0,
            hf_num=0.0, hf_den=0.0,
            in_t=ExcursionTracker(), in_b=ExcursionTracker(), in_d=ExcursionTracker(),
            gt_t=ExcursionTracker(), gt_b=ExcursionTracker(), gt_d=ExcursionTracker(),
        ) for nm in extra_keys + tuple(models.keys())} for s in strengths}

        for data in dataset_iter:
            for start in range(0, len(data[0]), 16):
                x, y_full = base.batch(data, slice(start, start + 16), torch.device("cpu"))
                a_ref = base.training_rows(f, t, x, y_full)
                p = a_ref[:, base.P]
                y = a_ref[:, base.Y]
                lo_ref, hi_ref = a_ref[:, base.L], a_ref[:, base.H]
                lo_x, hi_x = input_bounds_from_a(a_ref)
                rng_x = hi_x - lo_x
                raw_t = a_ref[:, base.T]
                raw_u = a_ref[:, base.D] / 0.22
                ex0_hi_gt = (p - hi_ref).clamp_min(0.0)
                ex0_lo_gt = (lo_ref - p).clamp_min(0.0)
                B, Hi, Wi = len(x), y_full.shape[-2] - 2, y_full.shape[-1] - 2
                p2d = p.reshape(B, Hi, Wi)
                y2d = y.reshape(B, Hi, Wi)
                gx_p, gy_p = p2d[:, :, 1:] - p2d[:, :, :-1], p2d[:, 1:, :] - p2d[:, :-1, :]
                hf_den_b = float(gx_p.double().square().sum() + gy_p.double().square().sum())
                edge = (a_ref[:, base.CLASS] == 6)

                for s in strengths:
                    sk = str(s)
                    _, _, is_rec = g108.oracle_safe_gain(p, y, lo_ref, hi_ref, raw_u, s)
                    tex_m = is_rec & (rng_x >= 0.015) & (rng_x <= 0.14) & (~edge)
                    n_all = int(len(p))
                    n_rec = int(is_rec.sum())
                    n_tex = int(tex_m.sum())

                    outs = {"two_network": base.output(p, raw_t, s)}
                    if include_fixed:
                        a_s, *_ = base.prev.rows_for(f, x, y_full, s)
                        outs["fixed"] = a_s[:, base.FIX]
                    for nm, mod in models.items():
                        outs[nm] = base.output(p, mod(a_ref, s), s)

                    for nm, z in outs.items():
                        st = per_s[sk][nm]
                        err = (z - y).abs()
                        z2d = z.reshape(B, Hi, Wi)
                        er2d = z2d - y2d
                        dx, dy = er2d[:, :, 1:] - er2d[:, :, :-1], er2d[:, 1:, :] - er2d[:, :-1, :]
                        gx_z, gy_z = z2d[:, :, 1:] - z2d[:, :, :-1], z2d[:, 1:, :] - z2d[:, :-1, :]

                        st["pq_sse"] += float(err.double().square().sum())
                        st["grad_sse"] += float(dx.double().square().sum() + dy.double().square().sum())
                        st["grad_n"] += int(dx.numel() + dy.numel())
                        st["n"] += n_all
                        st["hf_num"] += float(gx_z.double().square().sum() + gy_z.double().square().sum())
                        st["hf_den"] += hf_den_b
                        if n_rec:
                            st["rec_sum"] += float(err[is_rec].double().sum())
                            st["rec_n"] += n_rec
                        if n_tex:
                            z_in = z.clamp(lo_x, hi_x)
                            st["tex_inb_sum"] += float((z_in[tex_m] - p[tex_m]).abs().double().sum())
                            st["tex_n"] += n_tex

                        in_b = (z - hi_x).clamp_min(0.0).numpy()
                        in_d = (lo_x - z).clamp_min(0.0).numpy()
                        gt_b = ((z - hi_ref).clamp_min(0.0) - ex0_hi_gt).clamp_min(0.0).numpy()
                        gt_d = ((lo_ref - z).clamp_min(0.0) - ex0_lo_gt).clamp_min(0.0).numpy()
                        st["in_b"].update(in_b)
                        st["in_d"].update(in_d)
                        st["in_t"].update(in_b + in_d)
                        st["gt_b"].update(gt_b)
                        st["gt_d"].update(gt_d)
                        st["gt_t"].update(gt_b + gt_d)

        out = {}
        for sk, by_m in per_s.items():
            out[sk] = {}
            for nm, st in by_m.items():
                n = max(st["n"], 1)
                out[sk][nm] = dict(
                    pq_rmse=math.sqrt(st["pq_sse"] / n),
                    gradient_rmse=math.sqrt(st["grad_sse"] / max(st["grad_n"], 1)),
                    recoverable_mae=(st["rec_sum"] / st["rec_n"]) if st["rec_n"] > 0 else None,
                    tex_inbounds_sharp=(st["tex_inb_sum"] / st["tex_n"]) if st["tex_n"] > 0 else 0.0,
                    hf_contrast_pct=100.0 * math.sqrt(st["hf_num"] / max(st["hf_den"], 1e-12)),
                    in_excursion=st["in_t"].summarize(),
                    in_bright=st["in_b"].summarize(),
                    in_dark=st["in_d"].summarize(),
                    gt_excursion=st["gt_t"].summarize(),
                    gt_bright=st["gt_b"].summarize(),
                    gt_dark=st["gt_d"].summarize(),
                )
        return out

    report = {}
    if entries:
        report["real"] = eval_dataset_iter(base.prev.source_data(directory, e) for e in entries)
    for i, sc in enumerate(scenarios):
        report[sc] = eval_dataset_iter([extended_gaming_tiles(sc, synth_count, seed + i * 97)])
    return report


@torch.no_grad()
def evaluate_calibrated_matched(directory, entries, f, t, models, ref_name, target_strengths=(1.0, 2.0), match_metric="tex_inbounds_sharp"):
    """TRUE nonlinear matched-sharpness validation:
    Finds calibrated intensity `s_cal` for each model via bisection using ACTUAL model
    execution `mod(a, s_cal)` to match `ref_name`'s mid-contrast texture sharpness OR
    global HF contrast on real HDRIs, reporting bright/dark excursions, tails, and GT RMSE.
    """
    xs, ys = [], []
    per_e = max(1, 64 // max(len(entries), 1))
    for e in entries:
        bx, by = base.prev.source_data(directory, e)
        xs.append(bx[:per_e])
        ys.append(by[:per_e])
    data = (np.concatenate(xs, axis=0), np.concatenate(ys, axis=0))
    x, y_full = base.batch(data, slice(None), torch.device("cpu"))
    a_ref = base.training_rows(f, t, x, y_full)
    p, y = a_ref[:, base.P], a_ref[:, base.Y]
    lo_ref, hi_ref = a_ref[:, base.L], a_ref[:, base.H]
    lo_x, hi_x = input_bounds_from_a(a_ref)
    rng_x = hi_x - lo_x
    raw_u = a_ref[:, base.D] / 0.22
    ex0_hi_gt = (p - hi_ref).clamp_min(0.0)
    ex0_lo_gt = (lo_ref - p).clamp_min(0.0)
    edge = (a_ref[:, base.CLASS] == 6)
    tex_all = (rng_x >= 0.015) & (rng_x <= 0.14) & (~edge)
    B, Hi, Wi = len(x), y_full.shape[-2] - 2, y_full.shape[-1] - 2
    p2d, y2d = p.reshape(B, Hi, Wi), y.reshape(B, Hi, Wi)
    hf_den = float(((p2d[:, :, 1:] - p2d[:, :, :-1]).double().square().sum() + (p2d[:, 1:, :] - p2d[:, :-1, :]).double().square().sum()))

    results = {}
    for s_ref in target_strengths:
        sk = str(s_ref)
        _, _, is_rec = g108.oracle_safe_gain(p, y, lo_ref, hi_ref, raw_u, s_ref)

        def run_metrics(mod, s_val):
            z = base.output(p, mod(a_ref, s_val), s_val)
            z_in = z.clamp(lo_x, hi_x)
            tex_sharp = float((z_in[tex_all] - p[tex_all]).abs().mean()) if tex_all.any() else 0.0
            z2d = z.reshape(B, Hi, Wi)
            hf_num = float(((z2d[:, :, 1:] - z2d[:, :, :-1]).double().square().sum() + (z2d[:, 1:, :] - z2d[:, :-1, :]).double().square().sum()))
            hf_pct = 100.0 * math.sqrt(hf_num / max(hf_den, 1e-12))
            err = (z - y).abs()
            er2d = z2d - y2d
            dx_e = er2d[:, :, 1:] - er2d[:, :, :-1]
            dy_e = er2d[:, 1:, :] - er2d[:, :-1, :]
            grad_rmse = math.sqrt(float(dx_e.double().square().sum() + dy_e.double().square().sum()) / max(dx_e.numel() + dy_e.numel(), 1))
            in_b = (z - hi_x).clamp_min(0.0).numpy()
            in_d = (lo_x - z).clamp_min(0.0).numpy()
            gt_b = ((z - hi_ref).clamp_min(0.0) - ex0_hi_gt).clamp_min(0.0).numpy()
            gt_d = ((lo_ref - z).clamp_min(0.0) - ex0_lo_gt).clamp_min(0.0).numpy()
            return dict(
                calibrated_intensity=round(float(s_val), 4),
                tex_inbounds_sharp=tex_sharp,
                hf_contrast_pct=hf_pct,
                pq_rmse=float(err.double().square().mean().sqrt()),
                gradient_rmse=grad_rmse,
                recoverable_mae=float(err[is_rec].mean()) if is_rec.any() else None,
                in_excursion=_summarize_excursion(in_b + in_d),
                in_bright=_summarize_excursion(in_b),
                in_dark=_summarize_excursion(in_d),
                gt_excursion=_summarize_excursion(gt_b + gt_d),
                gt_bright=_summarize_excursion(gt_b),
                gt_dark=_summarize_excursion(gt_d),
            )

        ref_m = run_metrics(models[ref_name], s_ref)
        ref_m["calibration_converged"] = True
        target_val = ref_m[match_metric]
        results[sk] = {ref_name: ref_m}

        for nm, mod in models.items():
            if nm == ref_name:
                continue
            lo_s, hi_s = max(0.25, s_ref * 0.50), min(4.0, s_ref * 2.50)
            for _ in range(11):
                mid = 0.5 * (lo_s + hi_s)
                z_mid = base.output(p, mod(a_ref, mid), mid)
                if match_metric == "hf_contrast_pct":
                    z2d = z_mid.reshape(B, Hi, Wi)
                    hn = float(((z2d[:, :, 1:] - z2d[:, :, :-1]).double().square().sum() + (z2d[:, 1:, :] - z2d[:, :-1, :]).double().square().sum()))
                    v_mid = 100.0 * math.sqrt(hn / max(hf_den, 1e-12))
                else:
                    v_mid = float((z_mid.clamp(lo_x, hi_x)[tex_all] - p[tex_all]).abs().mean()) if tex_all.any() else 0.0
                if v_mid < target_val:
                    lo_s = mid
                else:
                    hi_s = mid
            m_out = run_metrics(mod, 0.5 * (lo_s + hi_s))
            tol = 0.02 if match_metric == "hf_contrast_pct" else 0.05
            m_out["calibration_converged"] = bool(abs(m_out[match_metric] / max(target_val, 1e-6) - 1.0) <= tol)
            results[sk][nm] = m_out
    return results


@torch.no_grad()
def evaluate_temporal_and_monotonicity(f, t, models, seed=TEMPORAL_SEED):
    """Measures (a) temporal flicker across 4 consecutive subpixel camera jitters on
    foliage/wires/TAA scenes, and (b) intensity monotonicity across 0.25x..2.50x.
    """
    rng = np.random.default_rng(seed)
    n, S = 50, 4
    hs = n * S
    yy, xx = np.mgrid[:hs, :hs].astype(np.float32) / float(S)
    xx -= n * 0.5
    yy -= n * 0.5

    # Build 24 high-frequency foliage+wire scenes, each rendered at 4 consecutive subpixel camera positions
    flicker_acc = {nm: [] for nm in models}
    for i in range(24):
        theta = float(rng.uniform(0, 2 * np.pi))
        u = xx * math.cos(theta) + yy * math.sin(theta)
        v = -xx * math.sin(theta) + yy * math.cos(theta)
        bg = np.clip(0.75 + 0.06 * g108._fbm_field(hs, hs, rng, (3, 7), (0.7, 0.3)), 0.58, 0.92)
        fg = np.clip(0.22 + 0.05 * g108._organic_texture(u, v, rng, hs, hs), 0.06, 0.45)
        edge = u + rng.uniform(-2, 2) + rng.uniform(-0.02, 0.02) * v * v
        pq = np.where(edge < 0, fg, bg)
        # Add 2 subpixel wires
        for _ in range(2):
            ang = float(rng.uniform(0, np.pi))
            wu = xx * math.cos(ang) + yy * math.sin(ang)
            pq = np.where(np.abs(wu - rng.uniform(-12, 12)) < rng.uniform(0.25, 0.7), 0.14, pq)
        lin_hi = g108._pq_to_lin(np.clip(pq, 0, 1).astype(np.float32))
        ref = cv2.resize(lin_hi, (n, n), interpolation=cv2.INTER_AREA)

        # 4 consecutive Halton subpixel jitters
        offsets = ((0, 0), (2, 1), (1, 3), (3, 2))
        seq_frames = []
        for ox, oy in offsets:
            pts = lin_hi[oy::S, ox::S]
            # Mild TAA blend with reference
            bl = 0.65 * ref + 0.35 * pts
            ip = np.round(np.clip(g108._lin_to_pq(bl), 0, 1) * 1023.0) / 1023.0
            seq_frames.append(np.rint(ip * 65535.0).astype(np.uint16))
        x_seq = np.stack(seq_frames)
        y_seq = np.repeat(np.rint(g108._lin_to_pq(ref)[1:-1, 1:-1] * 65535.0).astype(np.uint16)[None], 4, axis=0)
        xt, yt = base.batch((x_seq, y_seq), slice(None), torch.device("cpu"))
        a_seq = base.training_rows(f, t, xt, yt)
        p_seq = a_seq[:, base.P].reshape(4, -1)
        # Input temporal std across the 4 frames
        in_std = float(p_seq.std(dim=0).mean())
        for nm, mod in models.items():
            z15 = base.output(a_seq[:, base.P], mod(a_seq, 1.5), 1.5).reshape(4, -1)
            out_std = float(z15.std(dim=0).mean())
            flicker_acc[nm].append(out_std / max(in_std, 1e-6))

    # Monotonicity check across [0.25, 0.5, 1.0, 1.5, 2.0, 2.5] on recoverable pixels
    data_m = extended_gaming_tiles("textured_object_bright_bg", 16, seed + 500)
    xm, ym = base.batch(data_m, slice(None), torch.device("cpu"))
    am = base.training_rows(f, t, xm, ym)
    _, _, is_rec = g108.oracle_safe_gain(am[:, base.P], am[:, base.Y], am[:, base.L], am[:, base.H], am[:, base.D] / 0.22, 1.0)
    grid = (0.25, 0.5, 1.0, 1.5, 2.0, 2.5)
    out = {}
    for nm, mod in models.items():
        effs = [s * mod(am, s).abs() for s in grid]
        viols = [float((effs[k + 1][is_rec] + 1e-4 < effs[k][is_rec]).float().mean()) for k in range(len(grid) - 1)]
        out[nm] = dict(
            temporal_flicker_ratio_15x=float(np.mean(flicker_acc[nm])),
            rec_monotonicity_violation_pct=100.0 * float(np.mean(viols)),
            prot_intensity_weights=[round(float(v), 6) for v in mod.prot_intensity.detach().cpu().tolist()],
        )
    return out


# ---------------------------------------------------------------------------
# Export HLSL (with VS-Foldable Intensity Bias) & Parity Test
# ---------------------------------------------------------------------------

def export_hlsl(model, label="intensity_aware_108"):
    fl = lambda v: f"{float(v):.9f}"
    vec4 = lambda v: "float4(" + ", ".join(fl(x) for x in v) + ")"
    val = lambda x: x.detach().cpu().numpy()

    terms12 = ["centerPQ", "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "peakPQ", "coherence2", "agreement"]
    lines = [
        f"// Sharpness-constrained, intensity-aware 108-MAC 9-tap HDR sharpener ({label}).",
        "// Zero extra texture fetches; intensity bias folds into VS_MainPass (0 extra per-pixel MACs).",
    ]
    pb = val(model.prot.bias)
    ps = val(model.prot_intensity) if model.intensity_aware else np.zeros(4, np.float32)
    lines.extend([
        "float4 ComputeNeuralRetentionBias(float sharpenIntensity)",
        "{",
        f"    return {vec4(pb)} + (sharpenIntensity - 1.0) * {vec4(ps)};",
        "}",
        "",
        "float RunUnifiedNeuralSharpen(float centerPQ, float avgCrossDiff, float avgDiagDiff, float maxCrossDiff, float minCrossDiff, float maxDiagDiff, float minDiagDiff, float anisoHV, float anisoDiag, float peakPQ, float coherence2, float agreement, float4 protBias)",
        "{",
        "    float f1 = avgCrossDiff * 8.0;",
        "    float f2 = avgDiagDiff * 8.0;",
        "    float f3 = maxCrossDiff * 8.0;",
        "    float f4 = minCrossDiff * 8.0;",
        "    float f5 = maxDiagDiff * 8.0;",
        "    float f6 = minDiagDiff * 8.0;",
        "    float f7 = anisoHV * 8.0;",
        "    float f8 = anisoDiag * 8.0;",
    ])
    for layer, act, name, src_terms in (
        (model.l1, model.a1, "h", terms12[:9]),
        (model.l2, model.a2, "s", ["h.x", "h.y", "h.z", "h.w"]),
    ):
        w, b = val(layer.weight), val(layer.bias)
        lines.append(f"    float4 {name} = {vec4(b)};")
        lines.extend(f"    {name} += {term} * {vec4(w[:, i])};" for i, term in enumerate(src_terms))
        lines.append(f"    {name} = NeuralPReLU4({name}, {vec4(val(act.weight))});")
    lines.append(
        f"    float raw = clamp(dot(s, {vec4(val(model.raw.weight)[0])}) + ({fl(val(model.raw.bias)[0])}), -0.5, 0.5);"
    )
    pw = val(model.prot.weight)
    lines.append("    float4 p = protBias;")
    lines.extend(f"    p += {term} * {vec4(pw[:, i])};" for i, term in enumerate(terms12))
    lines.append("    p = max(p, 0.0.xxxx);")
    lines.append(
        f"    float gain = saturate(dot(p, {vec4(val(model.gain.weight)[0])}) + ({fl(val(model.gain.bias)[0])}));"
    )
    lines.append("    return raw * gain;")
    lines.append("}")
    return "\n".join(lines) + "\n"


@torch.no_grad()
def check_export_parity(model, a, strengths=(0.25, 0.5, 1.0, 1.5, 2.0, 2.5)):
    rnd = lambda t: torch.tensor(np.round(t.detach().cpu().numpy(), 9), dtype=torch.float32)

    def lin(x, w, b):
        acc = b[None, :].expand(len(x), len(b)).clone()
        for i in range(x.shape[1]):
            acc = acc + x[:, i:i + 1] * w[:, i][None, :]
        return acc

    w1, b1, a1 = rnd(model.l1.weight), rnd(model.l1.bias), rnd(model.a1.weight)
    w2, b2, a2 = rnd(model.l2.weight), rnd(model.l2.bias), rnd(model.a2.weight)
    w3, b3 = rnd(model.raw.weight), rnd(model.raw.bias)
    pw, pb = rnd(model.prot.weight), rnd(model.prot.bias)
    ps = rnd(model.prot_intensity) if model.intensity_aware else torch.zeros(4)
    gw, gb = rnd(model.gain.weight), rnd(model.gain.bias)

    h = lin(a[:, :9], w1, b1)
    h = torch.where(h >= 0.0, h, h * a1)
    s = lin(h, w2, b2)
    s = torch.where(s >= 0.0, s, s * a2)
    r = lin(s, w3, b3)[:, 0].clamp(-0.5, 0.5)

    max_err = 0.0
    for st in strengths:
        bias_vs = pb + (st - 1.0) * ps
        p = lin(a[:, :12], pw, bias_vs).clamp_min(0.0)
        g = lin(p, gw, gb)[:, 0].clamp(0.0, 1.0)
        ref = model(a, st)
        max_err = max(max_err, float((r * g - ref).abs().max()))
    return max_err


# ---------------------------------------------------------------------------
# Candidate Ranking (Matched-Sharpness + Independent Bright/Dark Safety)
# ---------------------------------------------------------------------------

def rank_candidate(sel_report, sel_matched_tex, sel_matched_hf, name):
    """Run 3 selection ranking strictly enforcing:
    1. Equal-slider 1:1 perceptual texture sharpness vs Main v9.9 (no 1.5x multiplier needed!).
    2. Zero bright OR dark overshoot regression vs Main v9.9 at BOTH matched TexInB and matched Global HF%.
    3. Zero clean-GT gradient RMSE regression (anti-staircasing).
    """
    b_tex, d_tex, tot_tex, gt16_tex, pq_tex, grad_tex = [], [], [], [], [], []
    b_hf, d_hf, tot_hf = [], [], []
    cal_fail = False
    over_scale = 0.0
    for sk in ("1.0", "2.0"):
        s_ref = float(sk)
        ct = sel_matched_tex[sk][name]
        rt = sel_matched_tex[sk]["main_v99_baseline"]
        ch = sel_matched_hf[sk][name]
        rh = sel_matched_hf[sk]["main_v99_baseline"]
        if (not ct.get("calibration_converged", True)) or (not ch.get("calibration_converged", True)):
            cal_fail = True
        over_scale += max(0.0, ct["calibrated_intensity"] / s_ref - 1.15)
        b_tex.append(ct["in_bright"]["mean"] / max(rt["in_bright"]["mean"], 1e-6) - 1.0)
        d_tex.append(ct["in_dark"]["mean"] / max(rt["in_dark"]["mean"], 1e-6) - 1.0)
        tot_tex.append(ct["in_excursion"]["mean"] / max(rt["in_excursion"]["mean"], 1e-6) - 1.0)
        gt16_tex.append((ct["in_excursion"]["gt16_pct"] - rt["in_excursion"]["gt16_pct"]) / max(rt["in_excursion"]["gt16_pct"], 0.1))
        pq_tex.append(ct["pq_rmse"] / max(rt["pq_rmse"], 1e-6) - 1.0)
        grad_tex.append(ct["gradient_rmse"] / max(rt["gradient_rmse"], 1e-6) - 1.0)
        b_hf.append(ch["in_bright"]["mean"] / max(rh["in_bright"]["mean"], 1e-6) - 1.0)
        d_hf.append(ch["in_dark"]["mean"] / max(rh["in_dark"]["mean"], 1e-6) - 1.0)
        tot_hf.append(ch["in_excursion"]["mean"] / max(rh["in_excursion"]["mean"], 1e-6) - 1.0)

    sign_reg_tex = max(0.0, max(b_tex) - 0.02) + max(0.0, max(d_tex) - 0.02)
    sign_reg_hf = max(0.0, max(b_hf) - 0.03) + max(0.0, max(d_hf) - 0.03)
    grad_reg = max(0.0, max(grad_tex) - 0.02)

    gam_exc = []
    for sc in GAMING_SCENARIOS:
        for sk in ("1.0", "2.0"):
            c = sel_report[sc][sk][name]
            r = sel_report[sc][sk]["main_v99_baseline"]
            gam_exc.append(c["gt_excursion"]["mean"] / max(r["gt_excursion"]["mean"], 1e-4) - 1.0)

    tex_ratio_1 = sel_report["real"]["1.0"][name]["tex_inbounds_sharp"] / max(sel_report["real"]["1.0"]["main_v99_baseline"]["tex_inbounds_sharp"], 1e-6)
    atten_bad = max(0.0, 0.93 - tex_ratio_1)
    hard_fail = cal_fail or (atten_bad > 0.0) or (over_scale > 0.0) or (sign_reg_tex > 0.0) or (sign_reg_hf > 0.0) or (grad_reg > 0.0)

    return (
        hard_fail,
        round(sign_reg_tex + sign_reg_hf + 2.0 * grad_reg + 3.0 * atten_bad + 2.0 * over_scale, 4),
        0.55 * float(np.mean(tot_tex))
        + 0.45 * float(np.mean(tot_hf))
        + 0.30 * float(np.mean(gt16_tex))
        + 0.30 * float(np.mean(gam_exc))
        + 0.55 * float(np.mean(pq_tex))
        + 0.55 * float(np.mean(grad_tex)),
    )


def run_arm(arm_name, seed_inits, freeze_sharp, intensity_aware, pools, synth, val, ref_model, main_model, args):
    shortlist = {}
    history = []
    ns = round(args.batch * args.synth_fraction)
    nr = args.batch - ns

    for seed, init_kind in seed_inits:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        m = IntensityAware108(intensity_aware=intensity_aware, init=init_kind)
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
        best = []
        milestones = {max(1, args.epochs // 2), args.epochs}

        for ep in range(args.epochs):
            total = 0.0
            m.train()
            for _ in range(args.steps):
                a = base.sample(pools, rng, nr)
                s_batch = sample_synthetic(synth, rng, ns)
                s_grid = sample_stratified_strengths(rng)
                loss = (
                    nr * sharpness_constrained_loss(m, a, ref_model, s_grid, synthetic=False, main_model=main_model)
                    + ns * sharpness_constrained_loss(m, s_batch, ref_model, s_grid, synthetic=True, main_model=main_model)
                ) / args.batch
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.5)
                opt.step()
                total += float(loss.detach())
            scheduler.step()
            m.eval()
            with torch.no_grad():
                vl = float(sharpness_constrained_loss(m, val, ref_model, (0.5, 1.0, 1.5, 2.0), synthetic=False, main_model=main_model))
            if not math.isfinite(vl):
                raise RuntimeError(f"nonfinite loss in {arm_name} seed {seed} epoch {ep + 1}")
            history.append(dict(arm=arm_name, init=init_kind, seed=seed, epoch=ep + 1, train_loss=total / args.steps, val_loss=vl))
            if (ep + 1) % 10 == 0 or ep == 0 or (ep + 1) == args.epochs:
                print(f"{NAME} [{arm_name}:{init_kind}] s{seed} ep {ep + 1}/{args.epochs}: {total / args.steps:.5f} / {vl:.5f}", flush=True)
            state = {k: v.detach().clone() for k, v in m.state_dict().items()}
            rec = (vl, seed, ep + 1, arm_name, init_kind, intensity_aware, state)
            best.append(rec)
            best.sort(key=lambda q: q[0])
            best = best[:1]
            if (ep + 1) in milestones:
                shortlist[f"{arm_name}-s{seed}-e{ep + 1}"] = rec
        for rec in best:
            shortlist[f"{rec[3]}-s{rec[1]}-e{rec[2]}"] = rec
    return shortlist, history


def self_test():
    torch.manual_seed(42)
    f, t = base.FrozenFast9().eval(), base.FrozenRetention().eval()
    ref_pn = IntensityAware108(intensity_aware=False, init="prot_new").eval()
    m_ic = IntensityAware108(intensity_aware=True, init="prot_new")
    m_gj = IntensityAware108(intensity_aware=False, init="gaming_joint").eval()

    for i, sc in enumerate(GAMING_SCENARIOS):
        data = extended_gaming_tiles(sc, 3, TRAIN_SEED + 9000 + i)
        assert data[0].shape == (3, 50, 50) and data[1].shape == (3, 48, 48), (sc, data[0].shape)
        x, y = base.batch(data, slice(None), torch.device("cpu"))
        a = base.training_rows(f, t, x, y)

        # 1. Zero-GT-leakage assertion across multiple intensities
        a0 = base.training_rows(f, t, x, torch.zeros_like(y))
        with torch.no_grad():
            for s in (0.5, 1.0, 2.0):
                assert float((m_ic(a, s) - m_ic(a0, s)).abs().max()) < 1e-7, f"GT leakage on {sc} @{s}"
            # Verify exact init parity with prot_new at s=1.0
            assert float((m_ic(a, 1.0) - ref_pn(a, 1.0)).abs().max()) < 1e-6

        # 2. Gradient & sharpness-constrained loss check (including prot_intensity gradient!)
        m_ic.zero_grad(set_to_none=True)
        loss = sharpness_constrained_loss(m_ic, a, ref_pn, (0.5, 1.0, 1.5, 2.0), synthetic=(i % 2 == 1))
        loss.backward()
        assert torch.isfinite(loss), f"non-finite loss on {sc}"
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m_ic.parameters())

    # 3. Export parity check with non-zero prot_intensity across [0.25..2.5]
    with torch.no_grad():
        m_ic.prot_intensity.copy_(torch.tensor([-0.15, 0.08, 0.12, -0.05]))
    err = check_export_parity(m_ic, a)
    assert err < 3e-6, f"VS-folded export parity failed: {err}"
    hlsl = export_hlsl(m_ic, "self_test")
    assert "ComputeNeuralRetentionBias" in hlsl

    # 4. Verify FixedMainBaseline parity against base.prev.rows_for FIX column + evaluators
    m_main = FixedMainBaseline().eval()
    with torch.no_grad():
        a15, *_ = base.prev.rows_for(f, x, y, 1.5)
        z_main = base.output(a[:, base.P], m_main(a, 1.5), 1.5)
        main_err = float((z_main - a15[:, base.FIX]).abs().max())
        assert main_err < 1e-5, f"FixedMainBaseline parity failed: {main_err}"
    rep = evaluate_comprehensive(Path("."), [], f, t, {"main_v99_baseline": m_main, "prot_new_baseline": ref_pn, "gaming_joint_baseline": m_gj, "ic": m_ic.eval()}, TRAIN_SEED + 9500, 2, ("neon_dark_edges", "already_sharp"), (1.0, 2.0), include_fixed=False)
    assert "in_bright" in rep["neon_dark_edges"]["2.0"]["ic"] and "in_dark" in rep["neon_dark_edges"]["2.0"]["ic"]
    # 5. Verify ExcursionTracker streaming histogram accuracy against exact np.percentile
    tr = ExcursionTracker()
    probe = np.random.default_rng(7).exponential(0.008, size=50000).astype(np.float32)
    tr.update(probe[:20000])
    tr.update(probe[20000:])
    tr_s = tr.summarize()
    probe_steps = probe * 1023.0
    assert abs(tr_s["mean"] - float(probe_steps.mean())) < 1e-4
    assert abs(tr_s["p95"] - float(np.percentile(probe_steps, 95))) <= 0.55
    assert abs(tr_s["p99"] - float(np.percentile(probe_steps, 99))) <= 0.55
    tmp = evaluate_temporal_and_monotonicity(f, t, {"main_v99_baseline": m_main, "prot_new_baseline": ref_pn, "ic": m_ic.eval()}, seed=TEMPORAL_SEED + 1)
    assert tmp["ic"]["temporal_flicker_ratio_15x"] > 0.0

    print(
        f"IntensityAware108 self-test passed: all {len(GAMING_SCENARIOS)} gaming generators (incl. neon_dark_edges), "
        f"zero-GT-leakage, VS-folded export parity (err={err:.2e}), Main v9.9 parity (err={main_err:.2e}), "
        f"independent bright/dark & sharpness-floor loss, streaming ExcursionTracker, and temporal/monotonicity checks verified.",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="dataset/consolidated_120")
    p.add_argument("--out", default="dataset/intensity_aware_108_results")
    p.add_argument("--phase", choices=("all", "train", "eval"), default="all")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--prot-lr", type=float, default=6e-4)
    p.add_argument("--sharp-lr", type=float, default=6e-5)
    p.add_argument("--min-lr", type=float, default=2e-5)
    p.add_argument("--synth-fraction", type=float, default=0.30)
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
    main_v99_m = FixedMainBaseline().eval()
    prot_new_m = IntensityAware108(intensity_aware=False, init="prot_new").eval()
    gaming_joint_m = IntensityAware108(intensity_aware=False, init="gaming_joint").eval()

    out = Path(args.out)
    ckpt_dir = out / "checkpoints"
    bundle_path = ckpt_dir / "shortlist_bundle.pt"

    arms = [
        ("loss_prot",   [(args.seed, "prot_new")],                                   True,  False),
        ("icond_prot",  [(args.seed + 1, "prot_new"), (args.seed + 2, "teacher")],   True,  True),
        ("loss_joint",  [(args.seed + 3, "prot_new")],                               False, False),
        ("icond_joint", [(args.seed + 4, "prot_new"), (args.seed + 5, "teacher")],   False, True),
    ]

    if args.phase in ("all", "train"):
        pools, stats = base.build_pools(directory, train, f, t, args.seed, 3200)
        valp, _ = base.build_pools(directory, selection, f, t, args.seed + 30000, 800)
        val = base.sample(valp, np.random.default_rng(args.seed + 32000), 65536)
        synth, synth_stats = build_synthetic_pools(f, t)

        shortlist = {}
        history = []
        for arm_name, seed_inits, freeze_s, icond in arms:
            sl, hist = run_arm(arm_name, seed_inits, freeze_s, icond, pools, synth, val, prot_new_m, main_v99_m, args)
            shortlist.update(sl)
            history.extend(hist)

        # Immediately persist every trained checkpoint (.pt + .hlsl + bundle) BEFORE any validation!
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        val_parity = val[:4096].detach().cpu()
        torch.save(
            dict(
                manifest_sha=manifest_sha,
                config=vars(args),
                shortlist=shortlist,
                history=history,
                val_parity=val_parity,
            ),
            bundle_path,
        )
        (ckpt_dir / "train_history.json").write_text(json.dumps(history, indent=2, allow_nan=False))
        for cname, (vl, seed, ep, arm_name, init_kind, icond, state) in shortlist.items():
            cm = IntensityAware108(intensity_aware=icond, init="prot_new")
            cm.load_state_dict(state)
            cm.eval()
            torch.save(
                dict(arch=NAME, arm=arm_name, init=init_kind, intensity_aware=icond, seed=seed, epoch=ep, val_loss=vl, checkpoint=cname, state_dict=state),
                ckpt_dir / f"{cname}.pt",
            )
            (ckpt_dir / f"{cname}.hlsl").write_text(export_hlsl(cm, cname))
        print(f"Training complete: saved {len(shortlist)} backup checkpoints (.pt + .hlsl) to {ckpt_dir}", flush=True)

        # Free multi-GB training/validation pools immediately
        del pools, synth, valp, val
        gc.collect()

        if args.phase == "train":
            return
    else:
        if not bundle_path.exists():
            raise FileNotFoundError(f"Missing trained checkpoint bundle: {bundle_path}")
        try:
            bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
        except TypeError:
            bundle = torch.load(bundle_path, map_location="cpu")
        if bundle["manifest_sha"] != manifest_sha:
            raise RuntimeError("Checkpoint bundle manifest mismatch!")
        shortlist = bundle["shortlist"]
        history = bundle["history"]
        val_parity = bundle["val_parity"]
        print(f"Loaded {len(shortlist)} trained checkpoints from {bundle_path}", flush=True)

    candidates = {
        "main_v99_baseline": main_v99_m,
        "prot_new_baseline": prot_new_m,
        "gaming_joint_baseline": gaming_joint_m,
    }
    for cname, (_, _, _, _, _, icond, state) in shortlist.items():
        cm = IntensityAware108(intensity_aware=icond, init="prot_new")
        cm.load_state_dict(state)
        candidates[cname] = cm.eval()

    # Selection evaluation (real HDRIs + 7 gaming scenarios + DUAL calibrated matched-sharpness vs Main v9.9!)
    print(f"Running selection evaluation across {len(candidates)} candidates...", flush=True)
    sel_report = evaluate_comprehensive(directory, selection, f, t, candidates, VAL_GAMING_SEED, 20, GAMING_SCENARIOS, (1.0, 2.0), include_fixed=False)
    gc.collect()
    sel_matched_tex = evaluate_calibrated_matched(directory, selection, f, t, candidates, "main_v99_baseline", (1.0, 2.0), match_metric="tex_inbounds_sharp")
    sel_matched_hf = evaluate_calibrated_matched(directory, selection, f, t, candidates, "main_v99_baseline", (1.0, 2.0), match_metric="hf_contrast_pct")
    gc.collect()

    ranking = {n: rank_candidate(sel_report, sel_matched_tex, sel_matched_hf, n) for n in candidates}
    arm_winners = {}
    for arm_name, _, _, _ in arms:
        names = [n for n in shortlist if n.startswith(arm_name + "-")]
        arm_winners[arm_name] = min(names, key=lambda n: ranking[n])
    overall_winner = min(shortlist.keys(), key=lambda n: ranking[n])
    print(f"Selection complete: overall_winner={overall_winner} | arm_winners={arm_winners}", flush=True)

    eval_models = {
        "main_v99_baseline": main_v99_m,
        "prot_new_baseline": prot_new_m,
        "gaming_joint_baseline": gaming_joint_m,
        "overall_winner": candidates[overall_winner],
        **{f"best_{a}": candidates[arm_winners[a]] for a in arm_winners},
    }

    out.mkdir(parents=True, exist_ok=True)
    model_details = {}
    for label, key_name in [("overall_winner", overall_winner)] + [(f"best_{a}", arm_winners[a]) for a in arm_winners]:
        cm = candidates[key_name]
        pe = check_export_parity(cm, val_parity)
        if pe > 3e-6:
            raise RuntimeError(f"Export parity failed for {label} ({key_name}): {pe}")
        vl, seed, ep, arm_name, init_kind, icond, _ = shortlist[key_name]
        model_details[label] = dict(
            checkpoint=key_name,
            arm=arm_name,
            init=init_kind,
            intensity_aware=icond,
            seed=seed,
            epoch=ep,
            macs_per_pixel=MACS,
            selection_rank=list(ranking[key_name]),
            val_loss=vl,
            export_max_abs_error=pe,
            prot_intensity_weights=[round(float(v), 6) for v in cm.prot_intensity.detach().cpu().tolist()],
        )
        torch.save(dict(arch=NAME, arm=arm_name, intensity_aware=icond, checkpoint=key_name, state_dict=cm.state_dict()), out / f"{label}.pt")
        (out / f"{label}.hlsl").write_text(export_hlsl(cm, f"{label}:{key_name}"))

    # Free unselected candidate models before full unseen test & audits
    del candidates, shortlist, sel_report, sel_matched_tex, sel_matched_hf, val_parity
    gc.collect()

    # Full unseen test & audits:
    print("Running unseen 24-HDRI + 7-gaming-scenario test evaluation...", flush=True)
    test_gaming = evaluate_comprehensive(directory, test, f, t, eval_models, TEST_GAMING_SEED, 48, GAMING_SCENARIOS, EVAL_STRENGTHS)
    gc.collect()
    print("Running disjoint 192-tile gaming & legacy stress audits...", flush=True)
    audit_gaming = evaluate_comprehensive(directory, [], f, t, eval_models, AUDIT_GAMING_SEED, 192, GAMING_SCENARIOS, (1.0, 1.5, 2.0))
    gc.collect()
    audit_legacy = evaluate_comprehensive(directory, [], f, t, eval_models, AUDIT_LEGACY_SEED, 192, LEGACY_SCENARIOS, (1.0, 1.5, 2.0))
    gc.collect()
    print("Running dual true calibrated matched-sharpness (TexInB & Global HF) & temporal/monotonicity audits...", flush=True)
    test_matched = evaluate_calibrated_matched(directory, test, f, t, eval_models, "main_v99_baseline", (1.0, 2.0), match_metric="tex_inbounds_sharp")
    test_matched_hf = evaluate_calibrated_matched(directory, test, f, t, eval_models, "main_v99_baseline", (1.0, 2.0), match_metric="hf_contrast_pct")
    temporal_mono = evaluate_temporal_and_monotonicity(f, t, eval_models, seed=TEMPORAL_SEED)
    gc.collect()

    result = dict(
        data_manifest_sha256=manifest_sha,
        overall_winner=overall_winner,
        arm_winners=arm_winners,
        models=model_details,
        selection_ranking={k: list(v) for k, v in ranking.items()},
        test_matched_sharpness=test_matched,
        test_matched_hf_contrast=test_matched_hf,
        temporal_and_monotonicity=temporal_mono,
        test_gaming=test_gaming,
        audit_gaming=audit_gaming,
        audit_legacy=audit_legacy,
        config=vars(args),
        history=history,
    )
    (out / "validation.json").write_text(json.dumps(result, indent=2, allow_nan=False))

    # Print crisp dual ablation summary
    for label_t, tm_obj in [
        ("Matched Mid-Contrast Texture Sharpness vs Main v9.9", test_matched),
        ("Matched Global HF Contrast vs Main v9.9", test_matched_hf),
    ]:
        print(f"\n=== ABLATION SUMMARY ({label_t} on Unseen 24 Real HDRIs) ===", flush=True)
        for sk in ("1.0", "2.0"):
            print(f"\n--- Matched to Main v9.9 @{sk}x ---")
            ref = tm_obj[sk]["main_v99_baseline"]
            for nm in ("main_v99_baseline", "prot_new_baseline", "gaming_joint_baseline", "best_loss_prot", "best_icond_prot", "best_loss_joint", "best_icond_joint"):
                c = tm_obj[sk][nm]
                pct = lambda a, b: (a / max(b, 1e-9) - 1.0) * 100.0
                print(
                    f"  {nm:22s} (s={c['calibrated_intensity']:.3f}, conv={c.get('calibration_converged', True)}) | "
                    f"tot={c['in_excursion']['mean']:.3f}({pct(c['in_excursion']['mean'], ref['in_excursion']['mean']):+5.1f}%) "
                    f"bright={c['in_bright']['mean']:.3f}({pct(c['in_bright']['mean'], ref['in_bright']['mean']):+5.1f}%) "
                    f"dark={c['in_dark']['mean']:.3f}({pct(c['in_dark']['mean'], ref['in_dark']['mean']):+5.1f}%) | "
                    f">16={c['in_excursion']['gt16_pct']:.2f}% p99={c['in_excursion']['p99']:.1f} | pq={c['pq_rmse']:.5f} grad={c['gradient_rmse']:.5f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
