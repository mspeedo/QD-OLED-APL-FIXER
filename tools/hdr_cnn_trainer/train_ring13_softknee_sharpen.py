#!/usr/bin/env python3
"""9+4 Bilinear Color-Ring Soft-Knee HDR Neural Sharpener & Anti-Halo Protection Trainer.

Architecture:
  - 9 exact point taps (3x3 inner neighborhood) + 4 hardware bilinear taps at (±1.5px, ±1.5px)
    via a LINEAR clamped sampler (12 total tex2Dlod fetches; L1-cached ~+0.02 ms over 9-tap).
  - Exact D4-invariant 4 outer-ring features:
      f12 = (avgOuter - p4) * 8.0      (5x5 multi-scale Laplacian)
      f13 = (maxOuter - p4) * 8.0      (outer bright extent; f13 - f14 = outerRange * 8)
      f14 = (minOuter - p4) * 8.0      (outer dark extent; f14 - f4 detects 1-px wires!)
      f15 = 0.25 * sum(|q_k - p_k|) * 8.0  (radial shoulder: silhouettes ~ 0, textures high)
  - Tiny 16->4->3 ReLU soft-knee gate (76 MACs, 1 float4 hidden register!) outputting:
      g_in  = saturate(dot(p, w_in) + b_in)          in-bounds retention
      cap_b = CAP_MAX * saturate(dot(p, w_cb) + b_cb) bright overshoot Reinhard knee cap
      cap_d = CAP_MAX * saturate(dot(p, w_cd) + b_cd) dark undershoot Reinhard knee cap
  - C1-smooth, strictly monotonic Reinhard soft-knee output (0.00% MonoV guaranteed by math):
      dRaw  = clamp(rawResidual, -0.5, 0.5) * (0.22 * sharpenIntensity) * g_in
      dIn   = clamp(dRaw, lo - p4, hi - p4)
      over  = dRaw - dIn
      cap   = max((over >= 0.0) ? cap_b : cap_d, 1e-5)
      delta = dIn + over * (cap / (abs(over) + cap))

2-Arm Ablation (2 seeds each = 4 models):
  - ring13_sk_f9  (131 MACs): Joint 9->4->4->1 Fast9 (55 MACs) + 16->4->3 Soft-Knee (76 MACs)
  - ring13_sk_f13 (147 MACs): Joint 13->4->4->1 Fast13 (71 MACs, true 5x5 TAA deblur) + 16->4->3 Soft-Knee (76 MACs)

Benchmarked directly against:
  - main_v99_baseline (Main v9.9)
  - r3_loss_joint_baseline (Run 3 deployed 9-tap 108-MAC @ 0.286)
  - analytical_softknee_baseline (3-guard analytical directional Reinhard soft-knee, commit 69db7bf)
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
import train_intensity_aware_108_sharpen as ia108

NAME = "ring13_softknee"
CAP_MAX = 0.032  # ~32.7 10-bit PQ steps max asymptotic soft-knee overshoot cap
F13_START = 26
F13_END = 30
CORPUS_MANIFEST = db108.CORPUS_MANIFEST

TRAIN_SEED = 990000
VAL_GAMING_SEED = 1490000
TEST_GAMING_SEED = 1790000
TEMPORAL_SEED = 2090000

EVAL_STRENGTHS = (0.5, 1.0, 1.5, 2.0, 2.5)
GAMING_SCENARIOS = ia108.GAMING_SCENARIOS
ALL_SYNTH_SCENARIOS = ia108.ALL_SYNTH_SCENARIOS
SYNTH_WEIGHTS = ia108.SYNTH_WEIGHTS

# Exact deployed Run 3 r3_loss_joint weights (loss_joint-s45-e71, run 46916363299)
R3_LOSS_JOINT_WEIGHTS = dict(
    b1=[0.015559821, -0.044759430, -0.015456632, 0.041440342],
    w1=[
        [-0.011141798, -0.401205331, -0.082048386, 0.070158817],
        [-0.436509103, 0.207459852, 0.027534740, -0.424682617],
        [-0.264488280, 0.182895958, 0.185616031, -0.279154956],
        [-0.318948269, 0.145055681, 0.238571540, -0.058876727],
        [0.086882584, 0.074364595, 0.160662681, 0.007643454],
        [-0.093598418, 0.132341325, 0.161685586, 0.119797722],
        [0.112187043, -0.067842916, 0.126014769, -0.281435937],
        [-0.103266276, 0.162868485, 0.100937828, 0.402264655],
        [-0.287287384, -0.005364660, 0.028177496, 0.623494387],
    ],
    a1=[-1.214739680, -0.492005795, -0.230247468, -0.293262392],
    b2=[0.046754982, 0.105861932, -0.172782078, -0.053674642],
    w2=[
        [1.162402391, -0.265184462, -0.634011745, -0.944631815],
        [-0.431153595, -0.660657525, -0.951797783, -0.421415925],
        [-1.545619726, -0.512313187, 0.512589395, 0.502017140],
        [-0.506927788, -0.951284766, 1.058608532, 1.066555381],
    ],
    a2=[-0.033260789, -0.084343195, -0.007624782, -0.004225923],
    w3=[-0.599814475, 0.098466046, -0.344203830, 0.333794743],
    b3=0.001185075,
    pb1=[-1.047099948, -0.586624563, -0.503727198, 0.095986798],
    pw1=[
        [0.249365851, 1.523709059, 1.102856636, 0.019538976],
        [0.329075634, 0.065957256, -0.244857565, 1.614157200],
        [-0.106809042, -0.104406849, 0.112172022, -0.846673906],
        [-1.009016514, 0.017810419, 0.047010757, 0.786807656],
        [0.838706017, -0.028144991, -0.276558667, 0.218617097],
        [0.377793849, 0.043808162, -0.082978167, -0.200834394],
        [-0.146737620, 0.063259393, 0.069859684, 0.168713868],
        [0.358007044, 0.181919798, 0.243578166, -0.498314559],
        [-0.136932984, 0.171119094, 0.328200072, -0.411441118],
        [0.563413084, 1.122138977, 1.223171592, 0.063695945],
        [0.570253730, -0.277000546, -0.141688794, -0.081082404],
        [0.443031371, -0.571939588, -0.456873834, -0.046823438],
    ],
    pw2=[-0.689636946, 1.221630573, -1.291201353, -0.915380836],
    pb2=0.778702557,
)


# ---------------------------------------------------------------------------
# Exact 9+4 Bilinear Color-Ring Feature Extraction (Zero GT Leakage, D4-Invariant)
# ---------------------------------------------------------------------------

def extract_ring4_flat(x):
    """Extract 4 exact D4-invariant 9+4 bilinear color-ring features strictly from input x (2:-2, 2:-2).
    Matches hardware LINEAR sampler fetches at (±1.5px, ±1.5px) in PQ space bit-for-bit!
    """
    p0 = x[:, 1:-3, 1:-3]
    p2 = x[:, 1:-3, 3:-1]
    p4 = x[:, 2:-2, 2:-2]
    p6 = x[:, 3:-1, 1:-3]
    p8 = x[:, 3:-1, 3:-1]

    # Hardware 2x2 bilinear taps at (-1.5,-1.5), (+1.5,-1.5), (-1.5,+1.5), (+1.5,+1.5)
    q0 = 0.25 * (x[:, 0:-4, 0:-4] + x[:, 0:-4, 1:-3] + x[:, 1:-3, 0:-4] + p0)
    q1 = 0.25 * (x[:, 0:-4, 3:-1] + x[:, 0:-4, 4:]   + p2               + x[:, 1:-3, 4:])
    q2 = 0.25 * (x[:, 3:-1, 0:-4] + p6               + x[:, 4:,   0:-4] + x[:, 4:,   1:-3])
    q3 = 0.25 * (p8               + x[:, 3:-1, 4:]   + x[:, 4:,   3:-1] + x[:, 4:,   4:])

    avg_outer = (0.25 * ((q0 + q3) + (q1 + q2)) - p4) * 8.0
    max_outer = (torch.maximum(torch.maximum(q0, q1), torch.maximum(q2, q3)) - p4) * 8.0
    min_outer = (torch.minimum(torch.minimum(q0, q1), torch.minimum(q2, q3)) - p4) * 8.0
    outer_shoulder = (
        0.25 * ((q0 - p0).abs() + (q1 - p2).abs() + (q2 - p6).abs() + (q3 - p8).abs())
    ) * 8.0
    return torch.stack(
        (avg_outer.reshape(-1), max_outer.reshape(-1), min_outer.reshape(-1), outer_shoulder.reshape(-1)),
        dim=1,
    )


@torch.no_grad()
def training_rows_ring13(frozen, retention, x, y):
    a = base.training_rows(frozen, retention, x, y)
    extra4 = extract_ring4_flat(x)
    return torch.cat((a, extra4), dim=1)


def input_bounds_from_a(a):
    p = a[:, base.P]
    lo_x = p + torch.minimum(torch.minimum(a[:, 4], a[:, 6]), torch.zeros_like(p)) * 0.125
    hi_x = a[:, 9]
    return lo_x, hi_x


def apply_delta_pq(p, delta):
    guard = torch.where(delta > 0.0, (p * 32.0).clamp(0.0, 1.0), torch.ones_like(p))
    return (p + delta * guard).clamp(0.0, 1.0)


def _smoothstep(e0, e1, x):
    t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# ---------------------------------------------------------------------------
# Baselines (Main v9.9, Deployed Run 3 r3_loss_joint @ 0.286, 3-Guard Analytical Soft-Knee)
# ---------------------------------------------------------------------------

class FixedMainBaseline(nn.Module):
    def __init__(self):
        super().__init__()

    @torch.no_grad()
    def delta(self, a, strength=1.0):
        raw = (a[:, base.D] / 0.22).clamp(-0.5, 0.5)
        p = a[:, base.P]
        lo_x, hi_x = input_bounds_from_a(a)
        rng = hi_x - lo_x
        max_c_d, min_c_d = a[:, 3] * 0.125, a[:, 4] * 0.125
        coh2, agr = a[:, 10], a[:, 11]

        flat_m = ((rng - 0.00050) / (0.00250 - 0.00050)).clamp(0.0, 1.0)
        alias_s = (((max_c_d - min_c_d) - 0.18) * 5.0).clamp(0.0, 1.0)
        spike = torch.maximum((-max_c_d).clamp_min(0.0), min_c_d.clamp_min(0.0))
        ff_s = ((spike - 0.075) * 8.0).clamp(0.0, 1.0)
        supp = 1.0 - (alias_s + ff_s).clamp(0.0, 1.0)

        d = raw * (0.22 * float(strength)) * flat_m * supp
        active = (rng > 0.008) & (hi_x > 0.45) & (d != 0.0)
        halo = _smoothstep(0.45, 0.85, coh2) * _smoothstep(0.65, 0.90, agr) * _smoothstep(0.008, 0.016, rng) * _smoothstep(0.45, 0.65, hi_x)
        bounded = torch.maximum(torch.minimum(d, hi_x - p), lo_x - p)
        d_edge = (d + (bounded - d) * halo) * (1.0 - halo)
        return torch.where(active, d_edge, d)

    def forward(self, a, strength=1.0):
        return self.delta(a, strength) / max(0.22 * float(strength), 1e-8)


class AnalyticalSoftKneeBaseline(nn.Module):
    """Exact 3-guard analytical directional Reinhard soft-knee (test/x36-analytical-softknee, commit 69db7bf)."""
    def __init__(self):
        super().__init__()

    @torch.no_grad()
    def delta(self, a, strength=1.0):
        raw = (a[:, base.D] / 0.22).clamp(-0.5, 0.5)
        p = a[:, base.P]
        lo_x, hi_x = input_bounds_from_a(a)
        rng = hi_x - lo_x
        coh2, agr = a[:, 10], a[:, 11]

        flat_m = ((rng - 0.00050) / (0.00250 - 0.00050)).clamp(0.0, 1.0)
        alias_m = 1.0 - ((rng - 0.14) * 6.5).clamp(0.0, 1.0)
        d = raw * (0.22 * float(strength)) * flat_m * alias_m

        edge_m = torch.where(
            rng > 0.015,
            _smoothstep(0.40, 0.85, coh2) * _smoothstep(0.60, 0.90, agr) * _smoothstep(0.015, 0.055, rng),
            torch.zeros_like(rng),
        )
        d = d * (1.0 - 0.25 * edge_m)

        is_pos = d >= 0.0
        abs_d = d.abs()
        head = torch.where(is_pos, hi_x - p, p - lo_x).clamp_min(0.0)
        over = (abs_d - head).clamp_min(0.0)
        inb = abs_d - over

        hl = _smoothstep(0.55, 0.80, hi_x)
        dk_sh = 1.0 - _smoothstep(0.15, 0.35, p)
        cap = (0.0055 + 0.085 * rng.clamp_max(0.12)) * (1.0 - 0.75 * edge_m)
        cap = cap * torch.where(is_pos, (1.0 - 0.45 * hl) * (1.0 - 0.25 * dk_sh), 1.0 - 0.225 * hl)
        cap = cap.clamp_min(1e-5)

        out_mag = inb + (over * cap) / (over + cap)
        return torch.where(is_pos, out_mag, -out_mag)

    def forward(self, a, strength=1.0):
        return self.delta(a, strength) / max(0.22 * float(strength), 1e-8)


class R3LossJointBaseline(nn.Module):
    """Exact deployed Run 3 r3_loss_joint (loss_joint-s45-e71) with 1.3x (0.286) scale normalization."""
    def __init__(self, scale_mult=1.30):
        super().__init__()
        self.scale_mult = float(scale_mult)
        self.l1 = nn.Linear(9, 4)
        self.a1 = nn.PReLU(4)
        self.l2 = nn.Linear(4, 4)
        self.a2 = nn.PReLU(4)
        self.raw = nn.Linear(4, 1)
        self.prot = nn.Linear(12, 4)
        self.gain = nn.Linear(4, 1)
        w = R3_LOSS_JOINT_WEIGHTS
        with torch.no_grad():
            self.l1.bias.copy_(torch.tensor(w["b1"]))
            self.l1.weight.copy_(torch.tensor(w["w1"]).T)
            self.a1.weight.copy_(torch.tensor(w["a1"]))
            self.l2.bias.copy_(torch.tensor(w["b2"]))
            self.l2.weight.copy_(torch.tensor(w["w2"]).T)
            self.a2.weight.copy_(torch.tensor(w["a2"]))
            self.raw.weight.copy_(torch.tensor([w["w3"]]))
            self.raw.bias.copy_(torch.tensor([w["b3"]]))
            self.prot.bias.copy_(torch.tensor(w["pb1"]))
            self.prot.weight.copy_(torch.tensor(w["pw1"]).T)
            self.gain.weight.copy_(torch.tensor([w["pw2"]]))
            self.gain.bias.copy_(torch.tensor([w["pb2"]]))
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def delta(self, a, strength=1.0):
        r = self.raw(self.a2(self.l2(self.a1(self.l1(a[:, :9])))))[:, 0].clamp(-0.5, 0.5)
        g = self.gain(F.relu(self.prot(a[:, :12])))[:, 0].clamp(0.0, 1.0)
        return r * g * (0.22 * self.scale_mult * float(strength))

    def forward(self, a, strength=1.0):
        return self.delta(a, strength) / max(0.22 * float(strength), 1e-8)


# ---------------------------------------------------------------------------
# 9+4 Color-Ring Soft-Knee Neural Model (131 MACs Fast9 / 147 MACs Fast13)
# ---------------------------------------------------------------------------

class Ring13SoftKnee(nn.Module):
    def __init__(self, use_fast13=False, seed=42):
        super().__init__()
        self.use_fast13 = bool(use_fast13)
        in_sharp = 13 if self.use_fast13 else 9
        self.l1 = nn.Linear(in_sharp, 4)
        self.a1 = nn.PReLU(4)
        self.l2 = nn.Linear(4, 4)
        self.a2 = nn.PReLU(4)
        self.raw = nn.Linear(4, 1)
        self.prot = nn.Linear(16, 4)
        self.head3 = nn.Linear(4, 3)  # outputs: (g_in, cap_b_u, cap_d_u)
        self._init_weights(seed)

    @property
    def macs(self):
        return 147 if self.use_fast13 else 131

    def _init_weights(self, seed):
        g_rng = torch.Generator().manual_seed(seed + 777)
        w = base.WEIGHTS
        r3 = R3_LOSS_JOINT_WEIGHTS
        with torch.no_grad():
            # Warm-start sharpener branch from Main v9.9's exact Fast9 (native 0.22 sharpness!)
            self.l1.bias.copy_(torch.tensor(w["b1"], dtype=torch.float32))
            self.l1.weight[:, :9].copy_(torch.tensor(w["w1"], dtype=torch.float32).T)
            self.l1.weight[:, 1:9].div_(8.0)  # a[:, 1:9] is x8-scaled
            if self.use_fast13:
                self.l1.weight[:, 9:13].copy_(torch.randn(4, 4, generator=g_rng) * 0.01)
            self.a1.weight.copy_(torch.tensor(w["a1"], dtype=torch.float32))
            self.l2.bias.copy_(torch.tensor(w["b2"], dtype=torch.float32))
            self.l2.weight.copy_(torch.tensor(w["w2"], dtype=torch.float32).T)
            self.a2.weight.copy_(torch.tensor(w["a2"], dtype=torch.float32))
            self.raw.weight.copy_(torch.tensor(w["w3"], dtype=torch.float32).reshape(1, 4))
            self.raw.bias.fill_(float(w["b3"]))

            # Warm-start 16->4->3 soft-knee branch from Run 3 r3_loss_joint on [:12]
            self.prot.bias.copy_(torch.tensor(r3["pb1"], dtype=torch.float32))
            self.prot.weight[:, :12].copy_(torch.tensor(r3["pw1"], dtype=torch.float32).T)
            self.prot.weight[:, 12:16].copy_(torch.randn(4, 4, generator=g_rng) * 0.025)

            pw2 = torch.tensor(r3["pw2"], dtype=torch.float32)
            pb2 = float(r3["pb2"])
            # Row 0: g_in (higher starting point since soft-knee handles overshoot!)
            self.head3.weight[0].copy_(pw2)
            self.head3.bias[0].fill_(pb2 + 0.18)
            # Rows 1 & 2: cap_b_u, cap_d_u (~0.38 -> cap ~ 0.012 PQ on textures, lower on silhouettes)
            self.head3.weight[1].copy_(0.35 * pw2 + torch.randn(4, generator=g_rng) * 0.02)
            self.head3.bias[1].fill_(0.38)
            self.head3.weight[2].copy_(0.35 * pw2 + torch.randn(4, generator=g_rng) * 0.02)
            self.head3.bias[2].fill_(0.38)

    def sharp_params(self):
        return (
            list(self.l1.parameters())
            + list(self.a1.parameters())
            + list(self.l2.parameters())
            + list(self.a2.parameters())
            + list(self.raw.parameters())
        )

    def prot_params(self):
        return list(self.prot.parameters()) + list(self.head3.parameters())

    def heads(self, a):
        x_sharp = torch.cat((a[:, :9], a[:, F13_START:F13_END]), dim=1) if self.use_fast13 else a[:, :9]
        x16 = torch.cat((a[:, :12], a[:, F13_START:F13_END]), dim=1)
        h = self.a1(self.l1(x_sharp))
        s = self.a2(self.l2(h))
        raw = self.raw(s)[:, 0]
        p_h = F.relu(self.prot(x16))
        out3 = self.head3(p_h)
        return raw, out3[:, 0], out3[:, 1], out3[:, 2]

    def delta(self, a, strength=1.0):
        raw, lg_in, lg_cb, lg_cd = self.heads(a)
        r = raw.clamp(-0.5, 0.5)
        g_in = lg_in.clamp(0.0, 1.0)
        cap_b = CAP_MAX * lg_cb.clamp(0.0, 1.0)
        cap_d = CAP_MAX * lg_cd.clamp(0.0, 1.0)

        p = a[:, base.P]
        lo_x, hi_x = input_bounds_from_a(a)
        d_raw = r * (0.22 * float(strength)) * g_in
        d_in = torch.maximum(torch.minimum(d_raw, hi_x - p), lo_x - p)
        over = d_raw - d_in
        cap = torch.where(over >= 0.0, cap_b, cap_d).clamp_min(1e-5)
        return d_in + over * (cap / (over.abs() + cap))

    def forward(self, a, strength=1.0):
        return self.delta(a, strength) / max(0.22 * float(strength), 1e-8)


# ---------------------------------------------------------------------------
# Pool Mining & Synthetic Pool Generation (with 9+4 columns!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def mine_source_ring13(dataset, frozen, retention, rng, cap):
    rows = [None] * len(base.CLASSES)
    keys = [None] * len(base.CLASSES)
    counts = np.zeros(len(base.CLASSES), dtype=np.int64)
    for start in range(0, len(dataset[0]), 16):
        x, y = base.batch(dataset, slice(start, start + 16), torch.device("cpu"))
        a = training_rows_ring13(frozen, retention, x, y).numpy()
        for c in range(len(base.CLASSES)):
            ix = np.flatnonzero(a[:, base.CLASS] == c)
            n = len(ix)
            counts[c] += n
            if not n:
                continue
            rk = rng.random(n)
            if n > cap:
                k = np.argpartition(rk, -cap)[-cap:]
                ix = ix[k]
                rk = rk[k]
            z = a[ix]
            if rows[c] is not None:
                z = np.concatenate((rows[c], z))
                rk = np.concatenate((keys[c], rk))
            if len(rk) > cap:
                k = np.argpartition(rk, -cap)[-cap:]
                z = z[k]
                rk = rk[k]
            rows[c] = z
            keys[c] = rk
    return [torch.from_numpy(z) if z is not None else None for z in rows], counts.tolist()


def build_pools_ring13(directory, entries, frozen, retention, seed, cap):
    pools = []
    stats = {}
    for i, e in enumerate(entries):
        rows, counts = mine_source_ring13(base.prev.source_data(directory, e), frozen, retention, np.random.default_rng(seed + i), cap)
        pools.append(rows)
        stats[e["id"]] = counts
        print("mined", e["id"], counts, flush=True)
    return [[r[c] for r in pools if r[c] is not None] for c in range(len(base.CLASSES))], stats


@torch.no_grad()
def build_synthetic_pools_ring13(f, t):
    groups = []
    stats = {}
    for i, sc in enumerate(ALL_SYNTH_SCENARIOS):
        sources, counts = [], []
        n_shards = 4 if sc == "subpixel_wires" else (3 if sc in GAMING_SCENARIOS else 2)
        for j in range(n_shards):
            seed = TRAIN_SEED + i * 1000 + j
            data = ia108.extended_gaming_tiles(sc, 64, seed)
            rows, n = mine_source_ring13(data, f, t, np.random.default_rng(seed + 100), 4096)
            sources.append(rows)
            counts.append(n)
        groups.append([[r[c] for r in sources if r[c] is not None] for c in range(len(base.CLASSES))])
        stats[sc] = dict(tiles=64 * n_shards, counts=np.sum(counts, axis=0).tolist())
    print("Synthetic 9+4 training sources:", json.dumps(stats), flush=True)
    return groups


# ---------------------------------------------------------------------------
# Loss Function (9+4 Soft-Knee: Equal-Slider Main Lock + Selective Extrema + Wire/Sky Guard)
# ---------------------------------------------------------------------------

def ring13_softknee_loss(m, a, r3_model, main_model, strengths, synthetic=False):
    p, y, lo_ref, hi_ref = [a[:, i] for i in (base.P, base.Y, base.L, base.H)]
    lo_x, hi_x = input_bounds_from_a(a)
    rng_x = hi_x - lo_x
    e0 = (p - y).abs()
    target_raw = a[:, base.D] / 0.22
    edge = (a[:, base.CLASS] == 6)

    # Outer-ring 1-pixel wire/thin-structure emphasis (strictly from input ring features, zero GT leakage!)
    outer_rng = (a[:, F13_START + 1] - a[:, F13_START + 2]) * 0.125
    is_thin_wire = (rng_x >= 0.08) & (outer_rng < 0.65 * rng_x)

    ex0_hi_gt = (p - hi_ref).clamp_min(0.0)
    ex0_lo_gt = (lo_ref - p).clamp_min(0.0)

    mid_tex = (rng_x >= 0.015) & (rng_x <= 0.14) & (~edge)
    already_sharp_px = (e0 < 0.35 * base.CODE) & (target_raw.abs() > 0.015)
    is_slope = (p > lo_x + 0.5 * base.CODE) & (p < hi_x - 0.5 * base.CODE) & (rng_x >= 0.012)
    is_extremum = ((p >= hi_x - 0.5 * base.CODE) | (p <= lo_x + 0.5 * base.CODE)) & (rng_x >= 0.012)
    bright_luma_w = 1.0 + 0.60 * (p > 0.60).float() + 0.45 * (p < 0.35).float()

    raw, lg_in, lg_cb, lg_cd = m.heads(a)
    r = raw.clamp(-0.5, 0.5)
    g_in = lg_in.clamp(0.0, 1.0)
    cb_u = lg_cb.clamp(0.0, 1.0)
    cd_u = lg_cd.clamp(0.0, 1.0)
    cap_b = CAP_MAX * cb_u
    cap_d = CAP_MAX * cd_u

    total_loss = 0.0
    for s in strengths:
        d_raw = r * (0.22 * float(s)) * g_in
        d_in = torch.maximum(torch.minimum(d_raw, hi_x - p), lo_x - p)
        over = d_raw - d_in
        cap = torch.where(over >= 0.0, cap_b, cap_d).clamp_min(1e-5)
        d = d_in + over * (cap / (over.abs() + cap))
        z = apply_delta_pq(p, d)

        with torch.no_grad():
            z_r3 = apply_delta_pq(p, r3_model.delta(a, s))
            z_main = apply_delta_pq(p, main_model.delta(a, s))

        err = (z - y).abs()
        err_r3 = (z_r3 - y).abs()
        err_main = (z_main - y).abs()
        amp = (err - e0).clamp_min(0.0)
        amp_ceil = torch.minimum((err_r3 - e0).clamp_min(0.0), (err_main - e0).clamp_min(0.0))

        gt_bright = ((z - hi_ref).clamp_min(0.0) - ex0_hi_gt).clamp_min(0.0)
        gt_dark = ((lo_ref - z).clamp_min(0.0) - ex0_lo_gt).clamp_min(0.0)
        ceil_gt_bright = torch.minimum(
            ((z_r3 - hi_ref).clamp_min(0.0) - ex0_hi_gt).clamp_min(0.0),
            ((z_main - hi_ref).clamp_min(0.0) - ex0_hi_gt).clamp_min(0.0),
        )
        ceil_gt_dark = torch.minimum(
            ((lo_ref - z_r3).clamp_min(0.0) - ex0_lo_gt).clamp_min(0.0),
            ((lo_ref - z_main).clamp_min(0.0) - ex0_lo_gt).clamp_min(0.0),
        )

        harm_flag = (amp > 0.25 * base.CODE).float()
        in_bright_harm = (z - hi_x).clamp_min(0.0) * harm_flag
        in_dark_harm = (lo_x - z).clamp_min(0.0) * harm_flag
        in_b_excess = ((z - hi_x).clamp_min(0.0) - torch.minimum((z_r3 - hi_x).clamp_min(0.0), (z_main - hi_x).clamp_min(0.0))).clamp_min(0.0) * harm_flag
        in_d_excess = ((lo_x - z).clamp_min(0.0) - torch.minimum((lo_x - z_r3).clamp_min(0.0), (lo_x - z_main).clamp_min(0.0))).clamp_min(0.0) * harm_flag

        with torch.no_grad():
            _, z_star, is_rec = g108.oracle_safe_gain(p, y, lo_ref, hi_ref, target_raw, s)
        valid_rec = is_rec & (~already_sharp_px)

        # 1. Ground-Truth Reconstruction & Recoverable-Extrema Fidelity (anti-staircasing!)
        rec_regret = (err - (z_star - y).abs()).clamp_min(0.0)
        ref_regret = (err - torch.minimum(err_r3, err_main)).clamp_min(0.0)
        # Extra weight on recoverable local extrema so the 9+4 ring opens cap_b/cap_d on real textures!
        tex_w = 1.0 + 1.8 * mid_tex.float() + 0.8 * is_extremum.float()
        rec_loss = (
            valid_rec.float() * tex_w * (
                3.00 * ia108.huber(rec_regret / (0.0038 * max(s, 0.5)))
                + 1.60 * ia108.huber(ref_regret / (0.0042 * max(s, 0.5)))
            )
        ).mean()
        # Direct full-batch GT fidelity bonus for Fast13 5x5 TAA deblurring
        if m.use_fast13:
            rec_loss = rec_loss + 0.90 * (valid_rec.float() * ia108.huber(err / (0.0055 * max(s, 0.5)))).mean()

        # 2. Equal-Slider 1:1 Perceptual Texture Lock directly to Main v9.9 at exact 0.22 scale
        floor_pen = 0.0
        if mid_tex.sum() >= 32:
            z_bnd = z.clamp(lo_x, hi_x)
            zm_bnd = z_main.clamp(lo_x, hi_x)
            e_mod = (z_bnd[mid_tex] - p[mid_tex]).abs().mean()
            e_main = (zm_bnd[mid_tex] - p[mid_tex]).abs().mean().clamp_min(1e-5)
            ratio_m = e_mod / e_main
            target_lo = 0.98 if s <= 1.25 else 0.96
            floor_pen = (
                40.0 * (target_lo - ratio_m).clamp_min(0.0).square()
                + 18.0 * (ratio_m - 1.05).clamp_min(0.0).square()
            )
        safe_tex = valid_rec & mid_tex
        if safe_tex.sum() >= 16:
            gt_dir = torch.sign(y[safe_tex] - p[safe_tex])
            gt_dist = (y[safe_tex] - p[safe_tex]).abs()
            prog_mod = ((z[safe_tex] - p[safe_tex]) * gt_dir).clamp(0.0, 1.0).minimum(gt_dist).mean()
            prog_main = ((z_main[safe_tex] - p[safe_tex]) * gt_dir).clamp(0.0, 1.0).minimum(gt_dist).mean().clamp_min(1e-5)
            target_prog = 0.98 if s <= 1.25 else 0.95
            floor_pen = floor_pen + 28.0 * (target_prog - prog_mod / prog_main).clamp_min(0.0).square()

        # 3. Symmetric Bright & Dark Overshoot Penalties vs strict min(r3_loss_joint, Main v9.9)
        tau = 0.0030 * max(s, 0.5)
        non_rec = (~valid_rec).float()
        edge_w = 1.0 + 2.2 * edge.float() + 1.2 * already_sharp_px.float() + 1.8 * is_thin_wire.float()

        bright_excess = (gt_bright - ceil_gt_bright).clamp_min(0.0)
        dark_excess = (gt_dark - ceil_gt_dark).clamp_min(0.0)
        amp_excess = (amp - amp_ceil).clamp_min(0.0)

        bright_loss = (
            edge_w * bright_luma_w * (
                1.25 * ia108.huber(bright_excess / tau)
                + (0.30 + 0.55 * non_rec) * ia108.huber(gt_bright / tau)
                + 0.45 * ia108.huber(in_bright_harm / (0.0048 * max(s, 0.5)))
                + 0.85 * ia108.huber(in_b_excess / (0.0045 * max(s, 0.5)))
            )
        ).mean() + 0.55 * ia108.tail_severity_loss(gt_bright, tau) + 0.45 * ia108.tail_severity_loss(in_bright_harm, 0.0048 * max(s, 0.5))

        dark_loss = (
            edge_w * (
                1.25 * ia108.huber(dark_excess / tau)
                + (0.30 + 0.55 * non_rec) * ia108.huber(gt_dark / tau)
                + 0.45 * ia108.huber(in_dark_harm / (0.0048 * max(s, 0.5)))
                + 0.85 * ia108.huber(in_d_excess / (0.0045 * max(s, 0.5)))
            )
        ).mean() + 0.55 * ia108.tail_severity_loss(gt_dark, tau) + 0.45 * ia108.tail_severity_loss(in_dark_harm, 0.0048 * max(s, 0.5))

        # 4. Anti-Shock-Filter AA-Slope Fidelity + Low-Contrast & Flat Cleanliness
        flat_m = (rng_x < 0.004).float()
        low_c = ((rng_x >= 0.004) & (rng_x < 0.02) & (~valid_rec)).float()
        low_c_excess = ((z - p).abs() - (z_main - p).abs()).clamp_min(0.0)
        slope_harm = is_slope.float() * (non_rec + 0.7 * already_sharp_px.float())
        amp_loss = (
            1.70 * ia108.huber(amp_excess / (0.0038 * max(s, 0.5)))
            + (0.35 + 0.90 * non_rec) * ia108.huber(amp / (0.0038 * max(s, 0.5)))
            + 2.40 * slope_harm * ia108.huber(amp / (0.0033 * max(s, 0.5)))
            + 1.50 * low_c * ia108.huber(low_c_excess / (0.0035 * max(s, 0.5)))
            + 3.50 * flat_m * ((z - p) / (0.5 * base.CODE)).square()
        ).mean()

        sw = 0.90 if s < 0.85 else (1.10 if s < 1.45 else (1.15 if s < 2.0 else 1.25))
        total_loss = total_loss + sw * (rec_loss + floor_pen + bright_loss + dark_loss + amp_loss)

    # 5. Gentle anchor + logit saturation guard (lighter raw_anchor on Fast13 so 5x5 deblur shines!)
    raw_anchor_w = 0.25 if m.use_fast13 else 0.85
    raw_anchor = raw_anchor_w * ((r - target_raw) / 0.08).square().mean()
    raw_out = 0.12 * ((raw - r).square() * (target_raw.abs() < 0.499)).mean()
    gate_out = 0.12 * ((lg_in - g_in).square() + (lg_cb - cb_u).square() + (lg_cd - cd_u).square()).mean()

    return total_loss / len(strengths) + raw_anchor + raw_out + gate_out


# ---------------------------------------------------------------------------
# Constant-Memory Streaming Validation Suite (Unseen 24 Real HDRIs + Gaming Audit)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_comprehensive_ring13(directory, entries, f, t, models, seed, synth_count, scenarios, strengths=EVAL_STRENGTHS):
    def eval_dataset_iter(dataset_iter):
        per_s = {str(s): {nm: dict(
            pq_sse=0.0, grad_sse=0.0, grad_n=0, n=0,
            rec_sum=0.0, rec_n=0, tex_inb_sum=0.0, tex_n=0,
            hf_num=0.0, hf_den=0.0,
            in_t=ia108.ExcursionTracker(), in_b=ia108.ExcursionTracker(), in_d=ia108.ExcursionTracker(),
            gt_t=ia108.ExcursionTracker(), gt_b=ia108.ExcursionTracker(), gt_d=ia108.ExcursionTracker(),
        ) for nm in models} for s in strengths}

        for data in dataset_iter:
            for start in range(0, len(data[0]), 16):
                x, y_full = base.batch(data, slice(start, start + 16), torch.device("cpu"))
                a_ref = training_rows_ring13(f, t, x, y_full)
                p, y = a_ref[:, base.P], a_ref[:, base.Y]
                lo_ref, hi_ref = a_ref[:, base.L], a_ref[:, base.H]
                lo_x, hi_x = input_bounds_from_a(a_ref)
                rng_x = hi_x - lo_x
                raw_u = a_ref[:, base.D] / 0.22
                ex0_hi_gt = (p - hi_ref).clamp_min(0.0)
                ex0_lo_gt = (lo_ref - p).clamp_min(0.0)
                B, Hi, Wi = len(x), y_full.shape[-2] - 2, y_full.shape[-1] - 2
                p2d, y2d = p.reshape(B, Hi, Wi), y.reshape(B, Hi, Wi)
                gx_p, gy_p = p2d[:, :, 1:] - p2d[:, :, :-1], p2d[:, 1:, :] - p2d[:, :-1, :]
                hf_den_b = float(gx_p.double().square().sum() + gy_p.double().square().sum())
                edge = (a_ref[:, base.CLASS] == 6)

                for s in strengths:
                    sk = str(s)
                    _, _, is_rec = g108.oracle_safe_gain(p, y, lo_ref, hi_ref, raw_u, s)
                    tex_m = is_rec & (rng_x >= 0.015) & (rng_x <= 0.14) & (~edge)
                    n_all, n_rec, n_tex = int(len(p)), int(is_rec.sum()), int(tex_m.sum())

                    for nm, mod in models.items():
                        z = apply_delta_pq(p, mod.delta(a_ref, s))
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
        report[sc] = eval_dataset_iter([ia108.extended_gaming_tiles(sc, synth_count, seed + i * 97)])
    return report


@torch.no_grad()
def evaluate_calibrated_matched_ring13(directory, entries, f, t, models, ref_name, target_strengths=(1.0, 2.0), match_metric="tex_inbounds_sharp"):
    chunks = []
    for e in entries:
        data = base.prev.source_data(directory, e)
        for start in range(0, len(data[0]), 16):
            x, y_full = base.batch(data, slice(start, start + 16), torch.device("cpu"))
            a_ref = training_rows_ring13(f, t, x, y_full)
            p, y = a_ref[:, base.P], a_ref[:, base.Y]
            lo_ref, hi_ref = a_ref[:, base.L], a_ref[:, base.H]
            lo_x, hi_x = input_bounds_from_a(a_ref)
            rng_x = hi_x - lo_x
            edge = (a_ref[:, base.CLASS] == 6)
            B, Hi, Wi = len(x), y_full.shape[-2] - 2, y_full.shape[-1] - 2
            p2d, y2d = p.reshape(B, Hi, Wi), y.reshape(B, Hi, Wi)
            gx_p, gy_p = p2d[:, :, 1:] - p2d[:, :, :-1], p2d[:, 1:, :] - p2d[:, :-1, :]
            hf_den_b = float(gx_p.double().square().sum() + gy_p.double().square().sum())
            chunks.append((a_ref, p, y, lo_ref, hi_ref, lo_x, hi_x, rng_x, edge, B, Hi, Wi, y2d, hf_den_b))

    def measure_scalar(mod, s, tex_masks):
        t_sum, t_n, hf_num, hf_den = 0.0, 0, 0.0, 0.0
        for idx, (a_ref, p, y, lo_ref, hi_ref, lo_x, hi_x, rng_x, edge, B, Hi, Wi, y2d, hf_den_b) in enumerate(chunks):
            z = apply_delta_pq(p, mod.delta(a_ref, s))
            if match_metric == "tex_inbounds_sharp":
                tm = tex_masks[idx]
                if int(tm.sum()) > 0:
                    t_sum += float((z.clamp(lo_x, hi_x)[tm] - p[tm]).abs().double().sum())
                    t_n += int(tm.sum())
            else:
                z2d = z.reshape(B, Hi, Wi)
                gx, gy = z2d[:, :, 1:] - z2d[:, :, :-1], z2d[:, 1:, :] - z2d[:, :-1, :]
                hf_num += float(gx.double().square().sum() + gy.double().square().sum())
                hf_den += hf_den_b
        return (t_sum / max(t_n, 1)) if match_metric == "tex_inbounds_sharp" else (100.0 * math.sqrt(hf_num / max(hf_den, 1e-12)))

    def full_eval_at(mod, s, tex_masks):
        pq_sse, grad_sse, grad_n, n_tot = 0.0, 0.0, 0, 0
        t_sum, t_n, hf_num, hf_den = 0.0, 0, 0.0, 0.0
        in_t, in_b, in_d = ia108.ExcursionTracker(), ia108.ExcursionTracker(), ia108.ExcursionTracker()
        gt_t, gt_b, gt_d = ia108.ExcursionTracker(), ia108.ExcursionTracker(), ia108.ExcursionTracker()
        for idx, (a_ref, p, y, lo_ref, hi_ref, lo_x, hi_x, rng_x, edge, B, Hi, Wi, y2d, hf_den_b) in enumerate(chunks):
            z = apply_delta_pq(p, mod.delta(a_ref, s))
            err = (z - y).abs()
            z2d = z.reshape(B, Hi, Wi)
            er2d = z2d - y2d
            dx, dy = er2d[:, :, 1:] - er2d[:, :, :-1], er2d[:, 1:, :] - er2d[:, :-1, :]
            gx_z, gy_z = z2d[:, :, 1:] - z2d[:, :, :-1], z2d[:, 1:, :] - z2d[:, :-1, :]
            pq_sse += float(err.double().square().sum())
            grad_sse += float(dx.double().square().sum() + dy.double().square().sum())
            grad_n += int(dx.numel() + dy.numel())
            n_tot += len(p)
            hf_num += float(gx_z.double().square().sum() + gy_z.double().square().sum())
            hf_den += hf_den_b
            tm = tex_masks[idx]
            if int(tm.sum()) > 0:
                t_sum += float((z.clamp(lo_x, hi_x)[tm] - p[tm]).abs().double().sum())
                t_n += int(tm.sum())
            ib = (z - hi_x).clamp_min(0.0).numpy()
            id_ = (lo_x - z).clamp_min(0.0).numpy()
            ex0_h = (p - hi_ref).clamp_min(0.0)
            ex0_l = (lo_ref - p).clamp_min(0.0)
            gb = ((z - hi_ref).clamp_min(0.0) - ex0_h).clamp_min(0.0).numpy()
            gd = ((lo_ref - z).clamp_min(0.0) - ex0_l).clamp_min(0.0).numpy()
            in_b.update(ib)
            in_d.update(id_)
            in_t.update(ib + id_)
            gt_b.update(gb)
            gt_d.update(gd)
            gt_t.update(gb + gd)
        return dict(
            calibrated_intensity=float(s),
            pq_rmse=math.sqrt(pq_sse / max(n_tot, 1)),
            gradient_rmse=math.sqrt(grad_sse / max(grad_n, 1)),
            tex_inbounds_sharp=t_sum / max(t_n, 1),
            hf_contrast_pct=100.0 * math.sqrt(hf_num / max(hf_den, 1e-12)),
            in_excursion=in_t.summarize(),
            in_bright=in_b.summarize(),
            in_dark=in_d.summarize(),
            gt_excursion=gt_t.summarize(),
            gt_bright=gt_b.summarize(),
            gt_dark=gt_d.summarize(),
        )

    out = {}
    for ts in target_strengths:
        tex_masks = []
        for (a_ref, p, y, lo_ref, hi_ref, lo_x, hi_x, rng_x, edge, *_) in chunks:
            _, _, is_rec = g108.oracle_safe_gain(p, y, lo_ref, hi_ref, a_ref[:, base.D] / 0.22, ts)
            tex_masks.append(is_rec & (rng_x >= 0.015) & (rng_x <= 0.14) & (~edge))
        target_val = measure_scalar(models[ref_name], ts, tex_masks)
        by_m = {}
        for nm, mod in models.items():
            if nm == ref_name:
                res = full_eval_at(mod, ts, tex_masks)
                res["calibration_converged"] = True
                by_m[nm] = res
                continue
            lo_s, hi_s = 0.20, min(6.0, ts * 3.0)
            v_hi = measure_scalar(mod, hi_s, tex_masks)
            converged = True
            if v_hi < target_val:
                best_s = hi_s
                converged = abs(v_hi - target_val) / max(target_val, 1e-6) < 0.02
            else:
                for _ in range(11):
                    mid = 0.5 * (lo_s + hi_s)
                    if measure_scalar(mod, mid, tex_masks) < target_val:
                        lo_s = mid
                    else:
                        hi_s = mid
                best_s = 0.5 * (lo_s + hi_s)
            res = full_eval_at(mod, best_s, tex_masks)
            achv = res["tex_inbounds_sharp"] if match_metric == "tex_inbounds_sharp" else res["hf_contrast_pct"]
            res["calibration_converged"] = converged and (abs(achv - target_val) / max(target_val, 1e-6) < 0.025)
            by_m[nm] = res
        out[str(ts)] = by_m
    return out


@torch.no_grad()
def evaluate_temporal_and_monotonicity_ring13(f, t, models, seed=TEMPORAL_SEED):
    rng = np.random.default_rng(seed)
    n, S = 50, 4
    hs = n * S
    yy, xx = np.mgrid[:hs, :hs].astype(np.float32) / float(S)
    xx -= n * 0.5
    yy -= n * 0.5

    flicker_acc = {nm: [] for nm in models}
    for _ in range(24):
        theta = float(rng.uniform(0, 2 * np.pi))
        u = xx * math.cos(theta) + yy * math.sin(theta)
        v = -xx * math.sin(theta) + yy * math.cos(theta)
        bg = np.clip(0.75 + 0.06 * g108._fbm_field(hs, hs, rng, (3, 7), (0.7, 0.3)), 0.58, 0.92)
        fg = np.clip(0.22 + 0.05 * g108._organic_texture(u, v, rng, hs, hs), 0.06, 0.45)
        edge = u + rng.uniform(-2, 2) + rng.uniform(-0.02, 0.02) * v * v
        pq = np.where(edge < 0, fg, bg)
        for _w in range(2):
            ang = float(rng.uniform(0, np.pi))
            wu = xx * math.cos(ang) + yy * math.sin(ang)
            pq = np.where(np.abs(wu - rng.uniform(-12, 12)) < rng.uniform(0.25, 0.7), 0.14, pq)
        lin_hi = g108._pq_to_lin(np.clip(pq, 0, 1).astype(np.float32))
        ref = cv2.resize(lin_hi, (n, n), interpolation=cv2.INTER_AREA)

        offsets = ((0, 0), (2, 1), (1, 3), (3, 2))
        seq_frames = []
        for ox, oy in offsets:
            pts = lin_hi[oy::S, ox::S]
            bl = 0.65 * ref + 0.35 * pts
            ip = np.round(np.clip(g108._lin_to_pq(bl), 0, 1) * 1023.0) / 1023.0
            seq_frames.append(np.rint(ip * 65535.0).astype(np.uint16))
        x_seq = np.stack(seq_frames)
        y_seq = np.repeat(np.rint(g108._lin_to_pq(ref)[1:-1, 1:-1] * 65535.0).astype(np.uint16)[None], 4, axis=0)
        xt, yt = base.batch((x_seq, y_seq), slice(None), torch.device("cpu"))
        a_seq = training_rows_ring13(f, t, xt, yt)
        p_seq = a_seq[:, base.P].reshape(4, -1)
        in_std = float(p_seq.std(dim=0).mean())
        for nm, mod in models.items():
            z15 = apply_delta_pq(a_seq[:, base.P], mod.delta(a_seq, 1.5)).reshape(4, -1)
            flicker_acc[nm].append(float(z15.std(dim=0).mean()) / max(in_std, 1e-6))

    data_m = ia108.extended_gaming_tiles("textured_object_bright_bg", 16, seed + 500)
    xm, ym = base.batch(data_m, slice(None), torch.device("cpu"))
    am = training_rows_ring13(f, t, xm, ym)
    _, _, is_rec = g108.oracle_safe_gain(am[:, base.P], am[:, base.Y], am[:, base.L], am[:, base.H], am[:, base.D] / 0.22, 1.0)
    grid = (0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
    out = {}
    for nm, mod in models.items():
        mags = [mod.delta(am, s).abs() for s in grid]
        viols = [float((mags[k + 1][is_rec] + 1e-5 < mags[k][is_rec]).float().mean()) for k in range(len(grid) - 1)]
        out[nm] = dict(
            temporal_flicker_ratio_15x=float(np.mean(flicker_acc[nm])),
            rec_monotonicity_violation_pct=100.0 * float(np.mean(viols)),
        )
    return out


# ---------------------------------------------------------------------------
# Export HLSL & Exact Bit-Level Parity Verification
# ---------------------------------------------------------------------------

def export_hlsl(model, label="ring13_softknee"):
    fl = lambda v: f"{float(v):.9f}"
    vec4 = lambda v: "float4(" + ", ".join(fl(x) for x in v) + ")"
    val = lambda x: x.detach().cpu().numpy()

    terms16 = [
        "centerPQ", "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8",
        "peakPQ", "coherence2", "agreement", "f12", "f13", "f14", "f15",
    ]
    sharp_terms = (terms16[:9] + terms16[12:16]) if model.use_fast13 else terms16[:9]
    sharp_tag = "13->4->4->1 Fast13 (71 MACs)" if model.use_fast13 else "9->4->4->1 Fast9 (55 MACs)"

    lines = [
        f"// 9+4 Bilinear Color-Ring Soft-Knee HDR Sharpener ({label}, {model.macs} MACs total).",
        f"// Sharpener: {sharp_tag} | Gate: 16->4->3 Reinhard Soft-Knee (76 MACs, 0.00% MonoV).",
        "// 9 exact point taps (3x3) + 4 hardware LINEAR bilinear taps at (±1.5px, ±1.5px).",
        "float RunRing13SoftKneeSharpen(",
        "    float centerPQ, float lo3, float hi3,",
        "    float avgCrossDiff, float avgDiagDiff,",
        "    float maxCrossDiff, float minCrossDiff,",
        "    float maxDiagDiff, float minDiagDiff,",
        "    float anisoHV, float anisoDiag,",
        "    float coherence2, float agreement,",
        "    float avgOuterDiff, float maxOuterDiff, float minOuterDiff, float outerShoulder,",
        "    float sharpenIntensity)",
        "{",
        "    float peakPQ = hi3;",
        "    float f1  = avgCrossDiff  * 8.0;",
        "    float f2  = avgDiagDiff   * 8.0;",
        "    float f3  = maxCrossDiff  * 8.0;",
        "    float f4  = minCrossDiff  * 8.0;",
        "    float f5  = maxDiagDiff   * 8.0;",
        "    float f6  = minDiagDiff   * 8.0;",
        "    float f7  = anisoHV       * 8.0;",
        "    float f8  = anisoDiag     * 8.0;",
        "    float f12 = avgOuterDiff  * 8.0;",
        "    float f13 = maxOuterDiff  * 8.0;",
        "    float f14 = minOuterDiff  * 8.0;",
        "    float f15 = outerShoulder * 8.0;",
    ]
    for layer, act, name, src_terms in (
        (model.l1, model.a1, "h", sharp_terms),
        (model.l2, model.a2, "s", ["h.x", "h.y", "h.z", "h.w"]),
    ):
        w, b = val(layer.weight), val(layer.bias)
        lines.append(f"    float4 {name} = {vec4(b)};")
        lines.extend(f"    {name} += {term} * {vec4(w[:, i])};" for i, term in enumerate(src_terms))
        lines.append(f"    {name} = NeuralPReLU4({name}, {vec4(val(act.weight))});")
    lines.append(
        f"    float raw = clamp(dot(s, {vec4(val(model.raw.weight)[0])}) + ({fl(val(model.raw.bias)[0])}), -0.5, 0.5);"
    )
    pw, pb = val(model.prot.weight), val(model.prot.bias)
    lines.append(f"    float4 p = {vec4(pb)};")
    lines.extend(f"    p += {term} * {vec4(pw[:, i])};" for i, term in enumerate(terms16))
    lines.append("    p = max(p, 0.0.xxxx);")

    hw, hb = val(model.head3.weight), val(model.head3.bias)
    lines.extend([
        f"    float g_in  = saturate(dot(p, {vec4(hw[0])}) + ({fl(hb[0])}));",
        f"    float cap_b = {CAP_MAX:.6f} * saturate(dot(p, {vec4(hw[1])}) + ({fl(hb[1])}));",
        f"    float cap_d = {CAP_MAX:.6f} * saturate(dot(p, {vec4(hw[2])}) + ({fl(hb[2])}));",
        "    float dRaw  = raw * (0.22 * sharpenIntensity) * g_in;",
        "    float dIn   = clamp(dRaw, lo3 - centerPQ, hi3 - centerPQ);",
        "    float over  = dRaw - dIn;",
        "    float cap   = max((over >= 0.0) ? cap_b : cap_d, 1e-5);",
        "    return dIn + over * (cap / (abs(over) + cap));",
        "}",
    ])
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
    hw, hb = rnd(model.head3.weight), rnd(model.head3.bias)

    x_s = torch.cat((a[:, :9], a[:, F13_START:F13_END]), dim=1) if model.use_fast13 else a[:, :9]
    x16 = torch.cat((a[:, :12], a[:, F13_START:F13_END]), dim=1)
    h = lin(x_s, w1, b1)
    h = torch.where(h >= 0.0, h, h * a1)
    s = lin(h, w2, b2)
    s = torch.where(s >= 0.0, s, s * a2)
    r = lin(s, w3, b3)[:, 0].clamp(-0.5, 0.5)
    p_h = lin(x16, pw, pb).clamp_min(0.0)
    out3 = lin(p_h, hw, hb)
    g_in = out3[:, 0].clamp(0.0, 1.0)
    cap_b = CAP_MAX * out3[:, 1].clamp(0.0, 1.0)
    cap_d = CAP_MAX * out3[:, 2].clamp(0.0, 1.0)

    p = a[:, base.P]
    lo_x, hi_x = input_bounds_from_a(a)

    max_err = 0.0
    for st in strengths:
        d_raw = r * (0.22 * float(st)) * g_in
        d_in = torch.maximum(torch.minimum(d_raw, hi_x - p), lo_x - p)
        over = d_raw - d_in
        cap = torch.where(over >= 0.0, cap_b, cap_d).clamp_min(1e-5)
        d_hlsl = d_in + over * (cap / (over.abs() + cap))
        d_ref = model.delta(a, st)
        max_err = max(max_err, float((d_hlsl - d_ref).abs().max()))
    return max_err


# ---------------------------------------------------------------------------
# Candidate Ranking & Arm Training
# ---------------------------------------------------------------------------

def rank_candidate(sel_report, sel_matched_tex, sel_matched_hf, name):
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

    sign_reg_tex = max(0.0, max(b_tex) - 0.01) + max(0.0, max(d_tex) - 0.01)
    sign_reg_hf = max(0.0, max(b_hf) - 0.02) + max(0.0, max(d_hf) - 0.02)
    grad_reg = max(0.0, max(grad_tex) - 0.01)

    gam_exc = []
    for sc in GAMING_SCENARIOS:
        for sk in ("1.0", "2.0"):
            c = sel_report[sc][sk][name]
            r = sel_report[sc][sk]["main_v99_baseline"]
            gam_exc.append(c["gt_excursion"]["mean"] / max(r["gt_excursion"]["mean"], 1e-4) - 1.0)

    tex_ratio_1 = sel_report["real"]["1.0"][name]["tex_inbounds_sharp"] / max(sel_report["real"]["1.0"]["main_v99_baseline"]["tex_inbounds_sharp"], 1e-6)
    atten_bad = max(0.0, 0.94 - tex_ratio_1)
    hard_fail = cal_fail or (atten_bad > 0.0) or (over_scale > 0.0) or (sign_reg_tex > 0.0) or (sign_reg_hf > 0.0) or (grad_reg > 0.0)

    return (
        hard_fail,
        round(sign_reg_tex + sign_reg_hf + 2.0 * grad_reg + 3.0 * atten_bad + 2.0 * over_scale, 4),
        0.55 * float(np.mean(tot_tex))
        + 0.40 * float(np.mean(tot_hf))
        + 0.30 * float(np.mean(gt16_tex))
        + 0.30 * float(np.mean(gam_exc))
        + 0.65 * float(np.mean(pq_tex))
        + 0.65 * float(np.mean(grad_tex)),
    )


def run_arm(arm_name, seeds, use_fast13, pools, synth, val, r3_model, main_model, args):
    shortlist = {}
    history = []
    ns = round(args.batch * args.synth_fraction)
    nr = args.batch - ns

    for seed in seeds:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        m = Ring13SoftKnee(use_fast13=use_fast13, seed=seed)
        sharp_lr = args.sharp_lr * (2.5 if use_fast13 else 1.0)
        opt = torch.optim.AdamW(
            [
                {"params": m.sharp_params(), "lr": sharp_lr},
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
                s_batch = ia108.sample_synthetic(synth, rng, ns)
                s_grid = ia108.sample_stratified_strengths(rng)
                loss = (
                    nr * ring13_softknee_loss(m, a, r3_model, main_model, s_grid, synthetic=False)
                    + ns * ring13_softknee_loss(m, s_batch, r3_model, main_model, s_grid, synthetic=True)
                ) / args.batch
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.5)
                opt.step()
                total += float(loss.detach())
            scheduler.step()
            m.eval()
            with torch.no_grad():
                vl = float(ring13_softknee_loss(m, val, r3_model, main_model, (0.5, 1.0, 1.5, 2.0), synthetic=False))
            if not math.isfinite(vl):
                raise RuntimeError(f"nonfinite loss in {arm_name} seed {seed} epoch {ep + 1}")
            history.append(dict(arm=arm_name, seed=seed, epoch=ep + 1, train_loss=total / args.steps, val_loss=vl))
            if (ep + 1) % 10 == 0 or ep == 0 or (ep + 1) == args.epochs:
                print(f"{NAME} [{arm_name}] s{seed} ep {ep + 1}/{args.epochs}: {total / args.steps:.5f} / {vl:.5f}", flush=True)
            state = {k: v.detach().clone() for k, v in m.state_dict().items()}
            rec = (vl, seed, ep + 1, arm_name, use_fast13, state)
            best.append(rec)
            best.sort(key=lambda q: q[0])
            best = best[:1]
            if (ep + 1) in milestones:
                shortlist[f"{arm_name}-s{seed}-e{ep + 1}"] = rec
        for rec in best:
            shortlist[f"{rec[3]}-s{rec[1]}-e{rec[2]}"] = rec
    return shortlist, history


# ---------------------------------------------------------------------------
# Comprehensive Self-Test (D4 Invariance, Zero-Leakage, Bilinear Parity, MonoV, HLSL Parity)
# ---------------------------------------------------------------------------

def self_test():
    torch.manual_seed(42)
    f, t = base.FrozenFast9().eval(), base.FrozenRetention().eval()
    r3 = R3LossJointBaseline(1.30).eval()
    main_m = FixedMainBaseline().eval()
    ask_m = AnalyticalSoftKneeBaseline().eval()

    # 1. Zero GT leakage & exact D4 dihedral invariance (all 8 rotations & flips) on 5x5 patches!
    x = torch.rand(4, 10, 10)
    y1 = torch.rand(4, 8, 8)
    y2 = torch.rand(4, 8, 8)
    r1 = extract_ring4_flat(x)
    a1 = training_rows_ring13(f, t, x, y1)
    a2 = training_rows_ring13(f, t, x, y2)
    assert torch.allclose(a1[:, F13_START:F13_END], a2[:, F13_START:F13_END], atol=0.0), "GT leaked into ring4 features!"

    patch = torch.rand(1, 5, 5)
    ref_feat = extract_ring4_flat(patch)
    for k in range(4):
        rot = torch.rot90(patch, k, dims=(1, 2))
        assert float((extract_ring4_flat(rot) - ref_feat).abs().max()) < 1e-6, f"D4 rot90({k}) failed!"
        flp = torch.flip(rot, dims=(2,))
        assert float((extract_ring4_flat(flp) - ref_feat).abs().max()) < 1e-6, f"D4 flip+rot90({k}) failed!"

    # 2. Exact hardware bilinear (±1.5px, ±1.5px) verification using grid_sample (align_corners=False)
    coords = torch.tensor([[
        [-1.5, -1.5], [1.5, -1.5], [-1.5, 1.5], [1.5, 1.5]
    ]], dtype=torch.float32)  # pixel offsets from center (2, 2) of 5x5 -> pixel coords (0.5,0.5), (3.5,0.5), etc.
    grid = torch.zeros(1, 1, 4, 2)
    for j, (dx, dy) in enumerate(((-1.5, -1.5), (1.5, -1.5), (-1.5, 1.5), (1.5, 1.5))):
        px_x = 2.0 + dx
        px_y = 2.0 + dy
        grid[0, 0, j, 0] = (px_x + 0.5) / 5.0 * 2.0 - 1.0
        grid[0, 0, j, 1] = (px_y + 0.5) / 5.0 * 2.0 - 1.0
    qs = F.grid_sample(patch.unsqueeze(1), grid, mode="bilinear", padding_mode="border", align_corners=False)[0, 0, 0]
    p4 = patch[0, 2, 2]
    avg_gs = (qs.mean() - p4) * 8.0
    max_gs = (qs.max() - p4) * 8.0
    min_gs = (qs.min() - p4) * 8.0
    sh_gs = 0.25 * ((qs[0] - patch[0, 1, 1]).abs() + (qs[1] - patch[0, 1, 3]).abs() + (qs[2] - patch[0, 3, 1]).abs() + (qs[3] - patch[0, 3, 3]).abs()) * 8.0
    gs_vec = torch.stack((avg_gs, max_gs, min_gs, sh_gs)).unsqueeze(0)
    assert float((gs_vec - ref_feat).abs().max()) < 1e-6, f"Bilinear grid_sample mismatch: {gs_vec} vs {ref_feat}"

    # 3. Verify both Ring13SoftKnee arms: HLSL export parity, exact 0.00% monotonicity, and gradient flow
    data = ia108.extended_gaming_tiles("subpixel_wires", 4, 12345)
    xt, yt = base.batch(data, slice(None), torch.device("cpu"))
    a_test = training_rows_ring13(f, t, xt, yt)
    for use_f13 in (False, True):
        m = Ring13SoftKnee(use_fast13=use_f13, seed=42)
        err = check_export_parity(m, a_test)
        assert err < 3e-6, f"Export parity error too high (use_f13={use_f13}): {err}"
        # Strict monotonicity test across 0.25..3.0
        prev = m.delta(a_test, 0.25).abs()
        for s in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
            cur = m.delta(a_test, s).abs()
            assert float((prev - cur).clamp_min(0.0).max()) < 1e-6, f"Monotonicity violated at s={s}!"
            prev = cur
        # Loss + backward check
        loss = ring13_softknee_loss(m, a_test, r3, main_m, (0.5, 1.0, 2.0), synthetic=True)
        assert math.isfinite(float(loss)), f"Non-finite loss: {loss}"
        loss.backward()
        assert m.prot.weight.grad[:, 12:16].abs().sum() > 0.0, "Zero grad on outer-ring protection weights!"
        if use_f13:
            assert m.l1.weight.grad[:, 9:13].abs().sum() > 0.0, "Zero grad on outer-ring Fast13 weights!"
        hlsl = export_hlsl(m, f"test_f13_{use_f13}")
        assert "RunRing13SoftKneeSharpen" in hlsl

    # Sanity check baselines
    for bm in (r3, main_m, ask_m):
        assert torch.isfinite(bm.delta(a_test, 1.5)).all()

    print("ring13_softknee_self_test: ok (D4=0, bilinear=0, MonoV=0.00%, export_parity<3e-6, grads=ok)", flush=True)


# ---------------------------------------------------------------------------
# Main Entrypoint (--phase train / --phase eval / --phase all)
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("dataset/consolidated_120"))
    ap.add_argument("--out", type=Path, default=Path("dataset/ring13_softknee_results"))
    ap.add_argument("--epochs", type=int, default=70)
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--prot-lr", type=float, default=0.0008)
    ap.add_argument("--sharp-lr", type=float, default=0.00006)
    ap.add_argument("--min-lr", type=float, default=0.00002)
    ap.add_argument("--synth-fraction", type=float, default=0.30)
    ap.add_argument("--pool-cap", type=int, default=18000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--phase", choices=("all", "train", "eval"), default="all")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    manifest = json.loads((args.data / "manifest.json").read_text())
    mhash = hashlib.sha256((args.data / "manifest.json").read_bytes()).hexdigest()
    assert mhash == CORPUS_MANIFEST, f"corpus manifest mismatch: {mhash}"

    args.out.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.out / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_index_path = ckpt_dir / "shortlist_index.json"

    f, t = base.FrozenFast9().eval(), base.FrozenRetention().eval()
    r3_base = R3LossJointBaseline(1.30).eval()
    main_base = FixedMainBaseline().eval()
    ask_base = AnalyticalSoftKneeBaseline().eval()

    train_e = [e for e in manifest["sources"] if e["split"] == "train"]
    val_e = [e for e in manifest["sources"] if e["split"] == "val"]
    test_e = [e for e in manifest["sources"] if e["split"] == "test"]

    arm_specs = [
        ("ring13_sk_f9",  (args.seed, args.seed + 1), False),
        ("ring13_sk_f13", (args.seed + 2, args.seed + 3), True),
    ]

    candidates = {}
    cand_meta = {}
    history_all = {}

    if args.phase in ("all", "train"):
        print("Mining 9+4 color-ring training & validation pools...", flush=True)
        pools, pool_stats = build_pools_ring13(args.data, train_e, f, t, TRAIN_SEED, args.pool_cap)
        synth_pools = build_synthetic_pools_ring13(f, t)
        val_pools, _ = build_pools_ring13(args.data, val_e, f, t, TRAIN_SEED + 10000, 6000)
        val_rows = torch.cat([c for p in val_pools for c in p if c is not None])
        del val_pools
        gc.collect()

        saved_meta = {}
        for arm_name, seeds, use_f13 in arm_specs:
            print(f"\n=== Training arm: {arm_name} (use_fast13={use_f13}, seeds={seeds}) ===", flush=True)
            shortlist, hist = run_arm(arm_name, seeds, use_f13, pools, synth_pools, val_rows, r3_base, main_base, args)
            history_all[arm_name] = hist
            for cname, rec in shortlist.items():
                vl, seed, ep, aname, uf13, state = rec
                m = Ring13SoftKnee(use_fast13=uf13, seed=seed).eval()
                m.load_state_dict(state)
                candidates[cname] = m
                cand_meta[cname] = dict(arm=aname, seed=seed, epoch=ep, use_fast13=uf13, macs=m.macs, val_loss=vl)
                torch.save({"state_dict": state, "meta": cand_meta[cname]}, ckpt_dir / f"{cname}.pt")
                (ckpt_dir / f"{cname}.hlsl").write_text(export_hlsl(m, cname))
                saved_meta[cname] = cand_meta[cname]
            gc.collect()

        ckpt_index_path.write_text(json.dumps(dict(candidates=saved_meta, history=history_all, pool_stats=pool_stats), indent=2))
        print(f"Saved {len(saved_meta)} trained checkpoints to {ckpt_dir}", flush=True)
        del pools, synth_pools, val_rows
        gc.collect()
        if args.phase == "train":
            return

    if args.phase == "eval":
        idx_data = json.loads(ckpt_index_path.read_text())
        history_all = idx_data.get("history", {})
        for cname, meta in idx_data["candidates"].items():
            blob = torch.load(ckpt_dir / f"{cname}.pt", map_location="cpu", weights_only=True)
            m = Ring13SoftKnee(use_fast13=meta["use_fast13"], seed=meta["seed"]).eval()
            m.load_state_dict(blob["state_dict"])
            candidates[cname] = m
            cand_meta[cname] = meta
        print(f"Loaded {len(candidates)} trained checkpoints for validation", flush=True)

    # Validation selection on val_e + val gaming scenarios
    sel_models = dict(
        main_v99_baseline=main_base,
        r3_loss_joint_baseline=r3_base,
        analytical_softknee_baseline=ask_base,
        **candidates,
    )
    print("\n=== Running Validation Selection (Val Real HDRIs + Gaming Audit) ===", flush=True)
    sel_report = evaluate_comprehensive_ring13(args.data, val_e, f, t, sel_models, VAL_GAMING_SEED, 12, GAMING_SCENARIOS, strengths=(1.0, 2.0))
    sel_matched_tex = evaluate_calibrated_matched_ring13(args.data, val_e, f, t, sel_models, "main_v99_baseline", (1.0, 2.0), "tex_inbounds_sharp")
    sel_matched_hf = evaluate_calibrated_matched_ring13(args.data, val_e, f, t, sel_models, "main_v99_baseline", (1.0, 2.0), "hf_contrast_pct")

    arm_winners = {}
    ranks = {}
    for cname in candidates:
        ranks[cname] = rank_candidate(sel_report, sel_matched_tex, sel_matched_hf, cname)
        print(f"  rank {cname:24s} -> {ranks[cname]}", flush=True)
    for arm_name, _, _ in arm_specs:
        arm_cands = [c for c, meta in cand_meta.items() if meta["arm"] == arm_name]
        best_c = min(arm_cands, key=lambda c: ranks[c])
        arm_winners[arm_name] = best_c
    overall_winner = min(arm_winners.values(), key=lambda c: ranks[c])
    print(f"Arm winners: {arm_winners} | Overall winner: {overall_winner}", flush=True)

    # Save winning .pt and .hlsl artifacts
    final_models = dict(
        main_v99_baseline=main_base,
        r3_loss_joint_baseline=r3_base,
        analytical_softknee_baseline=ask_base,
    )
    for arm_name, cname in arm_winners.items():
        m = candidates[cname]
        final_models[f"best_{arm_name}"] = m
        torch.save({"state_dict": m.state_dict(), "meta": cand_meta[cname]}, args.out / f"best_{arm_name}.pt")
        (args.out / f"best_{arm_name}.hlsl").write_text(export_hlsl(m, f"best_{arm_name}:{cname}"))
    torch.save({"state_dict": candidates[overall_winner].state_dict(), "meta": cand_meta[overall_winner]}, args.out / "overall_winner.pt")
    (args.out / "overall_winner.hlsl").write_text(export_hlsl(candidates[overall_winner], f"overall_winner:{overall_winner}"))

    # Unseen 24 Real HDRI Test + Gaming Audit + Temporal/Monotonicity + Parity
    print("\n=== Evaluating Unseen 24 Real HDRIs & Audits ===", flush=True)
    test_report = evaluate_comprehensive_ring13(args.data, test_e, f, t, final_models, TEST_GAMING_SEED, 16, GAMING_SCENARIOS, strengths=EVAL_STRENGTHS)
    test_matched_tex = evaluate_calibrated_matched_ring13(args.data, test_e, f, t, final_models, "main_v99_baseline", (1.0, 2.0), "tex_inbounds_sharp")
    test_matched_hf = evaluate_calibrated_matched_ring13(args.data, test_e, f, t, final_models, "main_v99_baseline", (1.0, 2.0), "hf_contrast_pct")
    temporal_mono = evaluate_temporal_and_monotonicity_ring13(f, t, final_models, TEMPORAL_SEED)

    # Export parity verification on final winners
    data_p = ia108.extended_gaming_tiles("subpixel_wires", 8, 99999)
    xp, yp = base.batch(data_p, slice(None), torch.device("cpu"))
    ap_rows = training_rows_ring13(f, t, xp, yp)
    export_parity = {}
    for arm_name, cname in arm_winners.items():
        err = check_export_parity(candidates[cname], ap_rows)
        export_parity[f"best_{arm_name}"] = err
        assert err < 3e-6, f"Parity check failed for {cname}: {err}"

    summary = dict(
        name=NAME,
        cap_max=CAP_MAX,
        corpus_manifest=mhash,
        arm_winners=arm_winners,
        overall_winner=overall_winner,
        candidate_meta=cand_meta,
        candidate_ranks={k: [bool(v[0]), float(v[1]), float(v[2])] for k, v in ranks.items()},
        export_parity_max_abs_err=export_parity,
        temporal_and_monotonicity=temporal_mono,
        test_fixed=test_report,
        test_matched_sharpness=test_matched_tex,
        test_matched_hf_contrast=test_matched_hf,
        history=history_all,
    )
    (args.out / "validation.json").write_text(json.dumps(summary, indent=2))
    print("Saved validation.json cleanly!", flush=True)


if __name__ == "__main__":
    main()
