#!/usr/bin/env python3
"""13-tap diamond + in-bounds/excursion dual-gate HDR sharpening refinement.

Single-pass 13-tap stencil: 3x3 inner neighborhood plus 4 L1-cached cardinal
+/-2 px cross taps (zero extra render targets, zero extra border loss since
rows_for already crops 2 px from each tile edge).

Replaces the single scalar retention gate with an intensity-aware dual gate:
    dRaw    = clamp(raw, -0.5, 0.5) * 0.22 * sharpenIntensity
    bounded = clamp(dRaw, lo - p4, hi - p4)
    delta   = g_in * bounded + g_out * (dRaw - bounded)

Wherever g_out == 0, overshoot halos are mathematically impossible at ANY
sharpenIntensity (including 1.5x-2.0x), while g_in can still tighten edges
cleanly inside [lo, hi]. Compares frozen Fast9 + 13-tap dual-gate protection
(Arm A) vs. joint 13-tap sharpening + dual-gate protection with awakened s.y
(Arm B), warm-started at exact 0.000 parity with prot_only-s43-e16 (run 46748952583).
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import train_consolidated_sharpen as base

NAME = "dual_gate_13tap"
TRAIN_SEED = 930000
AUDIT_SEED = 1810000
SCENARIOS = ("silhouette", "thin_geometry_alias", "firefly", "fine_texture", "smooth_gradient", "specular")
SYNTH_WEIGHTS = np.array([0.28, 0.24, 0.24, 0.08, 0.08, 0.08])
CORPUS_MANIFEST = "595dd13c4f3daaf97471a479b534b69454b0aa89bacc04cabe47bb7d3e9426f9"
TRAIN_STRENGTHS = (0.5, 1.0, 1.5, 2.0)

# Exact winning 12->4->1 protection weights from run 46748952583 (prot_only-s43-e16)
# for exact 0.000-parity warm start without external artifact coupling.
PROT_WARMSTART = dict(
    source_run=46748952583,
    checkpoint="prot_only-s43-e16",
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

F13_START = 26
F13_END = 30
NAMES_16 = base.NAMES + ["avgOuterDiff", "outerRange", "outerShoulder", "centerPos"]


def input_bounds_from_a(a):
    """Exact input-only 3x3 bounds (lo_x, hi_x) from input features a[:, :10] — zero GT leakage."""
    p = a[:, base.P]
    lo_x = p + torch.minimum(torch.minimum(a[:, 4], a[:, 6]), torch.zeros_like(p)) * 0.125
    hi_x = a[:, 9]
    return lo_x, hi_x


def extract_outer4_flat(x):
    """Extract 4 D4-invariant 13-tap outer-ring & rank features strictly from input x (2:-2, 2:-2)."""
    p0 = x[:, 1:-3, 1:-3]
    p1 = x[:, 1:-3, 2:-2]
    p2 = x[:, 1:-3, 3:-1]
    p3 = x[:, 2:-2, 1:-3]
    p4 = x[:, 2:-2, 2:-2]
    p5 = x[:, 2:-2, 3:-1]
    p6 = x[:, 3:-1, 1:-3]
    p7 = x[:, 3:-1, 2:-2]
    p8 = x[:, 3:-1, 3:-1]
    pN2 = x[:, 0:-4, 2:-2]
    pS2 = x[:, 4:,   2:-2]
    pW2 = x[:, 2:-2, 0:-4]
    pE2 = x[:, 2:-2, 4:]

    max_c = torch.maximum(torch.maximum(p1, p7), torch.maximum(p3, p5))
    min_c = torch.minimum(torch.minimum(p1, p7), torch.minimum(p3, p5))
    max_d = torch.maximum(torch.maximum(p0, p2), torch.maximum(p6, p8))
    min_d = torch.minimum(torch.minimum(p0, p2), torch.minimum(p6, p8))
    hi_x = torch.maximum(torch.maximum(max_c, max_d), p4)
    lo_x = torch.minimum(torch.minimum(min_c, min_d), p4)

    avg_outer = (0.25 * ((pN2 + pS2) + (pW2 + pE2)) - p4) * 8.0
    max_outer = torch.maximum(torch.maximum(pN2, pS2), torch.maximum(pW2, pE2))
    min_outer = torch.minimum(torch.minimum(pN2, pS2), torch.minimum(pW2, pE2))
    outer_range = (max_outer - min_outer) * 8.0
    outer_shoulder = (
        0.25 * ((pN2 - p1).abs() + (pS2 - p7).abs() + (pW2 - p3).abs() + (pE2 - p5).abs())
    ) * 8.0

    # Smooth rank in [0, 1] strictly from input 3x3 bounds (lo_x, hi_x).
    center_pos = (((p4 - lo_x) + 0.5e-4) / ((hi_x - lo_x) + 1e-4)).clamp(0.0, 1.0)
    return torch.stack(
        (avg_outer.reshape(-1), outer_range.reshape(-1), outer_shoulder.reshape(-1), center_pos.reshape(-1)),
        dim=1,
    )


@torch.no_grad()
def training_rows_13tap(frozen, retention, x, y):
    a = base.training_rows(frozen, retention, x, y)
    extra4 = extract_outer4_flat(x)
    return torch.cat((a, extra4), dim=1)


@torch.no_grad()
def mine_source_13tap(dataset, frozen, retention, rng, cap):
    rows = [None] * len(base.CLASSES)
    keys = [None] * len(base.CLASSES)
    counts = np.zeros(len(base.CLASSES), dtype=np.int64)
    for start in range(0, len(dataset[0]), 16):
        x, y = base.batch(dataset, slice(start, start + 16), torch.device("cpu"))
        a = training_rows_13tap(frozen, retention, x, y).numpy()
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


def build_pools_13tap(directory, entries, frozen, retention, seed, cap):
    pools = []
    stats = {}
    for i, e in enumerate(entries):
        rows, counts = mine_source_13tap(base.prev.source_data(directory, e), frozen, retention, np.random.default_rng(seed + i), cap)
        pools.append(rows)
        stats[e["id"]] = counts
        print("mined", e["id"], counts, flush=True)
    return [[r[c] for r in pools if r[c] is not None] for c in range(len(base.CLASSES))], stats


def build_synthetic_13tap(f, t):
    groups = []
    stats = {}
    for i, scenario in enumerate(SCENARIOS):
        sources = []
        counts = []
        for j in range(4 if i < 3 else 2):
            seed = TRAIN_SEED + i * 1000 + j
            data = base.prev.synthetic_tiles(scenario, 64, seed)
            rows, n = mine_source_13tap(data, f, t, np.random.default_rng(seed + 100), 4096)
            sources.append(rows)
            counts.append(n)
        groups.append([[r[c] for r in sources if r[c] is not None] for c in range(len(base.CLASSES))])
        stats[scenario] = dict(
            seeds=[TRAIN_SEED + i * 1000 + j for j in range(len(sources))],
            tiles=64 * len(sources),
            counts=np.sum(counts, axis=0).tolist(),
        )
    print("Synthetic 13-tap training sources:", json.dumps(stats), flush=True)
    return groups, stats


def sample_synthetic(groups, rng, n):
    return torch.cat([base.sample(group, rng, int(k)) for group, k in zip(groups, rng.multinomial(n, SYNTH_WEIGHTS)) if k])


class DualGate13Tap(nn.Module):
    """13-tap diamond sharpening + 16->8->2 in-bounds/excursion dual-gate protection."""

    def __init__(self, sharp_13tap=True, wake_dead_sy=False, init_seed=42):
        super().__init__()
        self.sharp_13tap = sharp_13tap
        self.sharp_in = 12 if sharp_13tap else 9
        self.macs = (self.sharp_in * 4 + 16 + 4) + (16 * 8 + 8 * 2)

        self.l1 = nn.Linear(self.sharp_in, 4)
        self.a1 = nn.PReLU(4)
        self.l2 = nn.Linear(4, 4)
        self.a2 = nn.PReLU(4)
        self.raw = nn.Linear(4, 1)

        self.prot0 = nn.Linear(16, 4)
        self.prot1 = nn.Linear(16, 4)
        self.g_in = nn.Linear(8, 1)
        self.g_out = nn.Linear(8, 1)
        self.warm_start(wake_dead_sy=wake_dead_sy, init_seed=init_seed)

    def warm_start(self, wake_dead_sy=False, init_seed=42):
        gen = torch.Generator().manual_seed(init_seed + 777)
        w = base.WEIGHTS
        pw = PROT_WARMSTART
        with torch.no_grad():
            # Branch A: exact Fast9 warm start; outer-ring weights start at 0.
            self.l1.weight.zero_()
            self.l1.weight[:, :9].copy_(torch.tensor(w["w1"], dtype=torch.float32).T)
            self.l1.weight[:, 1:9].div_(8.0)
            self.l1.bias.copy_(torch.tensor(w["b1"], dtype=torch.float32))
            self.a1.weight.copy_(torch.tensor(w["a1"], dtype=torch.float32))
            self.l2.weight.copy_(torch.tensor(w["w2"], dtype=torch.float32).T)
            self.l2.bias.copy_(torch.tensor(w["b2"], dtype=torch.float32))
            self.a2.weight.copy_(torch.tensor(w["a2"], dtype=torch.float32))
            self.raw.weight.copy_(torch.tensor(w["w3"], dtype=torch.float32).reshape(1, 4))
            self.raw.bias.fill_(float(w["b3"]))

            if wake_dead_sy:
                # Re-seed dead s.y row in l2 with positive/mixed weights while keeping
                # raw.weight[0, 1] = 0.0 -> exact 0.000 epoch-0 output, immediate gradient on step 1!
                self.l2.weight[1].uniform_(-0.35, 0.55, generator=gen)
                self.l2.bias[1].fill_(0.05)
                self.a2.weight[1].fill_(0.10)
                self.raw.weight[0, 1].fill_(0.0)

            # Branch B: prot0 exact warm start from prot_only-s43-e16; prot1 fresh 4 ReLU units
            # seeded for outer-ring & rank specialization with zero initial output weights -> exact parity!
            self.prot0.weight.zero_()
            self.prot0.weight[:, :12].copy_(torch.tensor(pw["w1"], dtype=torch.float32).T)
            self.prot0.bias.copy_(torch.tensor(pw["b1"], dtype=torch.float32))

            self.prot1.weight.uniform_(-0.12, 0.12, generator=gen)
            self.prot1.bias.fill_(-0.08)

            w2 = torch.tensor(pw["w2"], dtype=torch.float32)
            self.g_in.weight.zero_()
            self.g_in.weight[0, :4].copy_(w2)
            self.g_in.bias.fill_(float(pw["b2"]))

            self.g_out.weight.zero_()
            self.g_out.weight[0, :4].copy_(w2)
            self.g_out.bias.fill_(float(pw["b2"]))

    def sharp_params(self):
        return (
            list(self.l1.parameters())
            + list(self.a1.parameters())
            + list(self.l2.parameters())
            + list(self.a2.parameters())
            + list(self.raw.parameters())
        )

    def prot_params(self):
        return (
            list(self.prot0.parameters())
            + list(self.prot1.parameters())
            + list(self.g_in.parameters())
            + list(self.g_out.parameters())
        )

    def heads(self, a):
        x16 = torch.cat((a[:, :12], a[:, F13_START:F13_END]), dim=1)
        if self.sharp_13tap:
            xs = torch.cat((a[:, :9], a[:, F13_START:F13_START + 3]), dim=1)
        else:
            xs = a[:, :9]
        h = self.a1(self.l1(xs))
        s = self.a2(self.l2(h))
        raw = self.raw(s).squeeze(-1)

        p0 = self.prot0(x16).relu()
        p1 = self.prot1(x16).relu()
        p = torch.cat((p0, p1), dim=1)
        log_in = self.g_in(p).squeeze(-1)
        log_out = self.g_out(p).squeeze(-1)
        return raw, log_in, log_out

    def apply(self, a, strength):
        raw, log_in, log_out = self.heads(a)
        lo_x, hi_x = input_bounds_from_a(a)
        return apply_dualgate(a[:, base.P], lo_x, hi_x, raw, log_in, log_out, strength)


def apply_dualgate(p, lo_x, hi_x, raw, log_in, log_out, strength):
    """Apply sharpenIntensity BEFORE bounded/excursion split using INPUT-ONLY bounds (lo_x, hi_x)."""
    d_raw = raw.clamp(-0.5, 0.5) * (0.22 * strength)
    bounded = torch.maximum(torch.minimum(d_raw, hi_x - p), lo_x - p)
    exc = d_raw - bounded
    delta = log_in.clamp(0.0, 1.0) * bounded + log_out.clamp(0.0, 1.0) * exc
    guard = torch.where(delta > 0.0, (p * 32.0).clamp(0.0, 1.0), torch.ones_like(p))
    return (p + delta * guard).clamp(0.0, 1.0)


def huber(x):
    return F.smooth_l1_loss(x, torch.zeros_like(x), reduction="none")


def dual_gate_loss(m, a, t, improve, synthetic=False):
    raw, log_in, log_out = m.heads(a)
    r = raw.clamp(-0.5, 0.5)
    gi = log_in.clamp(0.0, 1.0)
    go = log_out.clamp(0.0, 1.0)
    target_raw = a[:, base.D] / 0.22
    p, y, lo_ref, hi_ref = [a[:, i] for i in (base.P, base.Y, base.L, base.H)]
    lo_x, hi_x = input_bounds_from_a(a)
    target = a[:, base.T]
    with torch.no_grad():
        g_teacher = t(a)

    e0 = (p - y).abs()
    ex0 = base.excursion(p, lo_ref, hi_ref)
    edge = (a[:, base.CLASS] == 6)
    rare = edge | (a[:, base.CLASS] == 7)
    spike = (a[:, base.CLASS] == 2)
    relevant = target_raw.abs().clamp(max=0.1) / 0.1

    raw_anchor = 0.55 * ((r - target_raw) / 0.08).square()
    clamp_reg = 0.20 * ((log_in - gi).square() + (log_out - go).square()) + 0.10 * (raw - r).square() * (target_raw.abs() < 0.499)

    if not synthetic:
        # Output-space real HDRI fidelity, halo parity & useful detail preservation across 0.5x/1.0x/1.5x/2.0x.
        protect = 0.0
        preserve = 0.0
        imitate = 0.0
        ref_gain = 0.0
        for s in base.STRENGTHS:
            z = apply_dualgate(p, lo_x, hi_x, raw, log_in, log_out, s)
            zt = base.output(p, target, s)
            allowed = torch.maximum(ex0, base.excursion(zt, lo_ref, hi_ref))
            extra = (base.excursion(z, lo_ref, hi_ref) - allowed).clamp_min(0.0)
            protect = protect + (extra / (0.005 * s)).square() * (1.0 + 3.0 * rare + 2.0 * spike)

            added = (base.excursion(z, lo_ref, hi_ref) - ex0).clamp_min(0.0)
            tadded = (base.excursion(zt, lo_ref, hi_ref) - ex0).clamp_min(0.0)
            edge_extra = (added - tadded).clamp_min(0.0)
            tail_extra = (added - torch.maximum(tadded, torch.full_like(added, base.CODE * 0.5))).clamp_min(0.0)
            protect = protect + edge * (4.0 * (edge_extra / (0.002 * s)).square() + 2.0 * (tail_extra / base.CODE).square())

            useful = e0 > (zt - y).abs() + 0.15 * base.CODE
            regret = ((z - y).abs() - (zt - y).abs()).clamp_min(0.0)
            preserve = preserve + (regret / (0.006 * s)).square() * useful
            protect = protect + spike * (regret / (0.007 * s)).square()
            imitate = imitate + ((z - zt) / (0.018 * s)).square()
            if improve > 0.0:
                ref_gain = ref_gain + huber((z - y) / (0.012 * s))

        # High-intensity 2.0x safety anchor on real strong edges & spikes: keep g_out zero!
        z2 = apply_dualgate(p, lo_x, hi_x, raw, log_in, log_out, 2.0)
        zt2 = base.output(p, target, 2.0)
        extra2 = (base.excursion(z2, lo_ref, hi_ref) - torch.maximum(ex0, base.excursion(zt2, lo_ref, hi_ref))).clamp_min(0.0)
        protect2 = (extra2 / 0.010).square() * (1.0 + 3.0 * rare + 2.0 * spike)

        # Anchor g_out closely to teacher on real strong edges; keep g_in anchored softly so it can stay crisp in-bounds!
        zero_edge = edge & (g_teacher < 1e-5)
        gate_anchor = (
            1.10 * (go - g_teacher).square() * (0.25 + relevant + 2.0 * edge)
            + 0.45 * (gi - g_teacher).square() * (0.25 + relevant)
            + 0.60 * zero_edge * (log_out + 0.020).clamp_min(0.0).square()
        )
        n_s = float(len(base.STRENGTHS))
        return (
            raw_anchor
            + gate_anchor
            + 2.2 * protect / n_s
            + 0.6 * protect2
            + 2.2 * preserve / n_s
            + 0.35 * imitate / n_s
            + improve * (ref_gain / n_s)
            + clamp_reg
        )

    # Synthetic stress scenes: mask teacher imitation where frozen teacher harms output,
    # and train across 0.5x, 1.0x, 1.5x, AND 2.0x for rock-solid high-intensity safety!
    with torch.no_grad():
        zt1 = base.output(p, target, 1.0)
        tamp1 = ((zt1 - y).abs() - e0).clamp_min(0.0)
        tadded1 = (base.excursion(zt1, lo_ref, hi_ref) - ex0).clamp_min(0.0)
        teacher_harm = (tamp1 > 0.25 * base.CODE) | (tadded1 > 0.25 * base.CODE)
        # Check whether in-bounds sharpening alone (g_in=1, g_out=0) harms this pixel (e.g., 1px dark wire / firefly)
        zb1 = apply_dualgate(p, lo_x, hi_x, target_raw, torch.ones_like(p), torch.zeros_like(p), 1.0)
        inbounds_harm = ((zb1 - y).abs() - e0) > 0.25 * base.CODE

    safe_mask = (~teacher_harm).float()
    harm_mask = teacher_harm.float()
    inbounds_harm_mask = (teacher_harm & inbounds_harm).float()

    harm_zero = (
        1.4 * harm_mask * (log_out + 0.020).clamp_min(0.0).square()
        + 1.0 * inbounds_harm_mask * (log_in + 0.015).clamp_min(0.0).square()
    )

    extra = 0.0
    clean_preserve = 0.0
    for s in TRAIN_STRENGTHS:
        z = apply_dualgate(p, lo_x, hi_x, raw, log_in, log_out, s)
        zt = base.output(p, target, s)
        amp = ((z - y).abs() - e0).clamp_min(0.0)
        tamp = ((zt - y).abs() - e0).clamp_min(0.0)
        added = (base.excursion(z, lo_ref, hi_ref) - ex0).clamp_min(0.0)
        tadded = (base.excursion(zt, lo_ref, hi_ref) - ex0).clamp_min(0.0)

        ae = (amp - tamp).clamp_min(0.0)
        xe = (added - tadded).clamp_min(0.0)
        tail = (added - torch.maximum(tadded, torch.full_like(tadded, base.CODE * 0.5))).clamp_min(0.0)
        extra = extra + 2.0 * huber(ae / (0.004 * s)) + 2.2 * huber(xe / (0.003 * s)) + huber(tail / base.CODE)
        direct_w = 0.15 + 0.60 * harm_mask
        extra = extra + direct_w * (huber(amp / (0.004 * s)) + huber(added / (0.003 * s)))

        useful_clean = safe_mask * (e0 > (zt - y).abs() + 0.15 * base.CODE).float()
        regret = ((z - y).abs() - (zt - y).abs()).clamp_min(0.0)
        clean_preserve = clean_preserve + useful_clean * (regret / (0.006 * s)).square()

    safe_anchor = safe_mask * (
        1.0 * (go - g_teacher).square() * (0.25 + relevant + 2.0 * edge)
        + 0.45 * (gi - g_teacher).square() * (0.25 + relevant)
    )
    n_ts = float(len(TRAIN_STRENGTHS))
    return raw_anchor + safe_anchor + harm_zero + 1.5 * clean_preserve / n_ts + extra / n_ts + clamp_reg


@torch.no_grad()
def hard_pools(pools, m, t, improve):
    return [
        [a[torch.topk(dual_gate_loss(m, a, t, improve, False), max(1, len(a) // 4), sorted=False).indices] for a in group]
        for group in pools
    ]


@torch.no_grad()
def evaluate_13tap(directory, entries, frozen, retention, models, seed, synthetic_count, strengths=None):
    if strengths is None:
        strengths = base.STRENGTHS
    acc = {}

    def add(key, dataset, scenario=None):
        for start in range(0, len(dataset[0]), 16):
            x, y = base.batch(dataset, slice(start, start + 16), torch.device("cpu"))
            a0, *_ = base.prev.rows_for(frozen, x, y, 1.0, scenario)
            extra4 = extract_outer4_flat(x)
            a_ext = torch.cat((a0, torch.zeros((len(a0), 1), dtype=a0.dtype), extra4), dim=1)
            lo_x, hi_x = input_bounds_from_a(a_ext)
            rteacher = a0[:, base.D] / 0.22 * retention(a0)
            heads_cache = {name: m.heads(a_ext) for name, m in models.items()}

            for strength in strengths:
                a, strong, broad, recover = base.prev.rows_for(frozen, x, y, strength, scenario)
                flags = torch.stack((strong, broad, recover), 1)
                p = a[:, base.P]
                zt = base.output(p, rteacher, strength)
                results = {"input": p, "fixed": a[:, base.FIX], "two_network": zt}
                for name, (raw, log_in, log_out) in heads_cache.items():
                    results[name] = apply_dualgate(p, lo_x, hi_x, raw, log_in, log_out, strength)
                for name, z in results.items():
                    v = base.prev.metric_values(a, flags, z)
                    er = (z - a[:, base.Y]).reshape(len(x), y.shape[-2] - 2, y.shape[-1] - 2)
                    dx = er[:, :, 1:] - er[:, :, :-1]
                    dy = er[:, 1:, :] - er[:, :-1, :]
                    v["grad_sse"] = float(dx.double().square().sum() + dy.double().square().sum())
                    v["grad_n"] = dx.numel() + dy.numel()
                    v["teacher_sse"] = float((z - zt).double().square().sum())
                    k = (key, str(strength), name)
                    if k not in acc:
                        acc[k] = v
                    else:
                        for mk, mv in v.items():
                            acc[k][mk] += mv

    for e in entries:
        add("real", base.prev.source_data(directory, e))
    for i, name in enumerate(SCENARIOS):
        add(name, base.prev.synthetic_tiles(name, synthetic_count, seed + 10000 + i), name)

    report = {}
    for (scenario, strength, model), a in acc.items():
        r = base.prev.summarize(a)
        r["gradient_rmse"] = math.sqrt(a["grad_sse"] / a["grad_n"])
        r["teacher_rmse"] = math.sqrt(a["teacher_sse"] / a["n"])
        report.setdefault(scenario, {}).setdefault(strength, {})[model] = r
    return report


def export(model, fn_name="RunNeuralSharpen13TapDualGate"):
    def fl(v):
        return f"{float(v):.9f}"

    def vec4(v):
        return "float4(" + ", ".join(fl(x) for x in v) + ")"

    def values(x):
        return x.detach().cpu().numpy()

    sharp_desc = "12->4->4->1 (68 MACs)" if model.sharp_13tap else "9->4->4->1 (56 MACs)"
    lines = [
        f"// 13-tap diamond + in-bounds/excursion dual-gate HDR sharpener: {sharp_desc} + 16->8->2 (144 MACs), {model.macs} total MACs.",
        "// Returns final PQ delta directly: apply sharpenIntensity BEFORE bounded/excursion split for guaranteed zero-halo when g_out == 0.",
        f"float {fn_name}(" + ", ".join("float " + x for x in NAMES_16) + ", float loPQ, float hiPQ, float sharpenIntensity)",
        "{",
        "    float f1  = avgCrossDiff * 8.0;",
        "    float f2  = avgDiagDiff * 8.0;",
        "    float f3  = maxCrossDiff * 8.0;",
        "    float f4  = minCrossDiff * 8.0;",
        "    float f5  = maxDiagDiff * 8.0;",
        "    float f6  = minDiagDiff * 8.0;",
        "    float f7  = anisoHV * 8.0;",
        "    float f8  = anisoDiag * 8.0;",
        "    float f12 = avgOuterDiff * 8.0;",
        "    float f13 = outerRange * 8.0;",
        "    float f14 = outerShoulder * 8.0;",
    ]
    terms16 = [
        "centerPQ", "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8",
        "peakPQ", "coherence2", "agreement", "f12", "f13", "f14", "centerPos",
    ]
    terms_s = terms16[:9] + (["f12", "f13", "f14"] if model.sharp_13tap else [])

    # Branch A: sharpening residual
    for layer, act, name, src_terms in (
        (model.l1, model.a1, "h", terms_s),
        (model.l2, model.a2, "s", ["h.x", "h.y", "h.z", "h.w"]),
    ):
        w, b = values(layer.weight), values(layer.bias)
        lines.append(f"    float4 {name} = {vec4(b)};")
        lines.extend(f"    {name} += {term} * {vec4(w[:, i])};" for i, term in enumerate(src_terms))
        lines.append(f"    {name} = max({name}, 0.0) + min({name}, 0.0) * {vec4(values(act.weight))};")
    lines.append(
        f"    float raw = clamp(dot(s, {vec4(values(model.raw.weight)[0])}) + ({fl(values(model.raw.bias)[0])}), -0.5, 0.5);"
    )

    # Branch B: 16->8->2 dual-gate protection
    for layer, name in ((model.prot0, "p0"), (model.prot1, "p1")):
        w, b = values(layer.weight), values(layer.bias)
        lines.append(f"    float4 {name} = {vec4(b)};")
        lines.extend(f"    {name} += {term} * {vec4(w[:, i])};" for i, term in enumerate(terms16))
        lines.append(f"    {name} = max({name}, 0.0);")

    wi, bi = values(model.g_in.weight)[0], values(model.g_in.bias)[0]
    wo, bo = values(model.g_out.weight)[0], values(model.g_out.bias)[0]
    lines.append(f"    float g_in  = saturate(dot(p0, {vec4(wi[:4])}) + dot(p1, {vec4(wi[4:])}) + ({fl(bi)}));")
    lines.append(f"    float g_out = saturate(dot(p0, {vec4(wo[:4])}) + dot(p1, {vec4(wo[4:])}) + ({fl(bo)}));")
    lines.append("    float dRaw    = raw * (0.22 * sharpenIntensity);")
    lines.append("    float bounded = clamp(dRaw, loPQ - centerPQ, hiPQ - centerPQ);")
    lines.append("    return g_in * bounded + g_out * (dRaw - bounded);")
    lines.append("}")
    return "\n".join(lines) + "\n"


@torch.no_grad()
def parity(model, a):
    def rounded(t):
        return torch.tensor(np.round(t.detach().cpu().numpy(), 9), dtype=torch.float32)

    def linear(x, layer):
        w, b = rounded(layer.weight), rounded(layer.bias)
        acc = b[None, :].expand(len(x), len(b)).clone()
        for i in range(x.shape[1]):
            acc = acc + x[:, i:i + 1] * w[:, i][None, :]
        return acc

    def prelu(x, act):
        return x.clamp_min(0.0) + x.clamp_max(0.0) * rounded(act.weight)

    x16 = torch.cat((a[:, :12], a[:, F13_START:F13_END]), dim=1)
    xs = torch.cat((a[:, :9], a[:, F13_START:F13_START + 3]), dim=1) if model.sharp_13tap else a[:, :9]
    h = prelu(linear(xs, model.l1), model.a1)
    s = prelu(linear(h, model.l2), model.a2)
    r = linear(s, model.raw)[:, 0].clamp(-0.5, 0.5)
    p0 = linear(x16, model.prot0).clamp_min(0.0)
    p1 = linear(x16, model.prot1).clamp_min(0.0)
    p = torch.cat((p0, p1), dim=1)
    gi = linear(p, model.g_in)[:, 0].clamp(0.0, 1.0)
    go = linear(p, model.g_out)[:, 0].clamp(0.0, 1.0)

    raw, log_in, log_out = model.heads(a)
    cp = a[:, base.P]
    lo, hi = input_bounds_from_a(a)
    d15_hlsl = gi * torch.maximum(torch.minimum(r * 0.33, hi - cp), lo - cp) + go * (r * 0.33 - torch.maximum(torch.minimum(r * 0.33, hi - cp), lo - cp))
    d15_ref = log_in.clamp(0, 1) * torch.maximum(torch.minimum(raw.clamp(-0.5, 0.5) * 0.33, hi - cp), lo - cp) + log_out.clamp(0, 1) * (raw.clamp(-0.5, 0.5) * 0.33 - torch.maximum(torch.minimum(raw.clamp(-0.5, 0.5) * 0.33, hi - cp), lo - cp))
    return dict(
        raw=float((r - raw.clamp(-0.5, 0.5)).abs().max()),
        g_in=float((gi - log_in.clamp(0.0, 1.0)).abs().max()),
        g_out=float((go - log_out.clamp(0.0, 1.0)).abs().max()),
        delta_15x=float((d15_hlsl - d15_ref).abs().max()),
    )


def self_test():
    torch.manual_seed(42)
    f, t = base.FrozenFast9().eval(), base.FrozenRetention().eval()
    for sharp_13tap, wake in ((False, False), (True, True)):
        m = DualGate13Tap(sharp_13tap=sharp_13tap, wake_dead_sy=wake, init_seed=42)
        for i, scenario in enumerate(SCENARIOS):
            data = base.prev.synthetic_tiles(scenario, 3, TRAIN_SEED + 9000 + i)
            x, y = base.batch(data, slice(None), torch.device("cpu"))
            a = training_rows_13tap(f, t, x, y)
            if i == 0:
                with torch.no_grad():
                    # Verify exact spatial alignment with rows_for!
                    assert float((x[:, 2:-2, 2:-2].reshape(-1) - a[:, base.P]).abs().max()) < 1e-7
                    # Verify ZERO ground-truth leakage: zeroing y MUST produce identical inference output!
                    a_zero_y = training_rows_13tap(f, t, x, torch.zeros_like(y))
                    assert float((m.apply(a, 1.5) - m.apply(a_zero_y, 1.5)).abs().max()) < 1e-7
                    # Verify exact epoch-0 raw parity with Fast9 (even when wake_dead_sy=True)!
                    raw, li, lo_g = m.heads(a)
                    assert float((raw.clamp(-0.5, 0.5) - a[:, base.D] / 0.22).abs().max()) < 1e-6
                    # Verify g_in == g_out at epoch 0!
                    assert float((li.clamp(0, 1) - lo_g.clamp(0, 1)).abs().max()) < 1e-6
                    # Verify zero input-neighborhood excursion invariant when g_out == 0 even at 2.5x intensity!
                    lo_x, hi_x = input_bounds_from_a(a)
                    z_zero_out = apply_dualgate(a[:, base.P], lo_x, hi_x, raw, torch.ones_like(raw), torch.zeros_like(raw), 2.5)
                    ex_out = base.excursion(z_zero_out, lo_x, hi_x)
                    assert float(ex_out.max()) < 1e-6
                    # Verify exact D4 90-degree rotation + flip invariance!
                    xr, yr = torch.rot90(x, 1, (-2, -1)), torch.rot90(y, 1, (-2, -1))
                    ar = training_rows_13tap(f, t, xr, yr)
                    out0 = m.apply(a, 1.5).reshape(len(x), y.shape[-2] - 2, y.shape[-1] - 2)
                    outr = m.apply(ar, 1.5).reshape(len(x), y.shape[-2] - 2, y.shape[-1] - 2)
                    assert float((torch.rot90(out0, 1, (-2, -1)) - outr).abs().max()) < 1e-5
                    pe = parity(m, a)
                    assert max(pe.values()) < 3e-6, f"export parity failed: {pe}"
                    assert "RunNeuralSharpen13TapDualGate" in export(m)
            m.zero_grad(set_to_none=True)
            loss = dual_gate_loss(m, a, t, 0.05, synthetic=(i % 2 == 1)).mean()
            loss.backward()
            assert torch.isfinite(loss)
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
            if wake and i == 0:
                # Confirm awakened s.y receives a real non-zero gradient on step 1!
                assert float(m.raw.weight.grad[0, 1].abs()) > 1e-8, "s.y failed to wake up!"
    print("DualGate13Tap self-test: alignment, epoch-0 parity, zero-halo 2.5x invariant, D4 invariance, awakened s.y & HLSL parity passed.", flush=True)


def run_arm(arm_name, seeds, sharp_13tap, freeze_sharp, wake_dead_sy, pools, synth, val, t, args):
    shortlist = {}
    history = []
    ns = round(args.batch * args.synth_fraction)
    nr = args.batch - ns

    for seed in seeds:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        m = DualGate13Tap(sharp_13tap=sharp_13tap, wake_dead_sy=wake_dead_sy, init_seed=seed)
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
                    nr * dual_gate_loss(m, a, t, improve, False).mean()
                    + ns * dual_gate_loss(m, s, t, improve, True).mean()
                ) / args.batch
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.5)
                opt.step()
                total += float(loss.detach())
            scheduler.step()
            m.eval()
            with torch.no_grad():
                vl = float(dual_gate_loss(m, val, t, 0.0, False).mean())
            if not math.isfinite(vl):
                raise RuntimeError(f"nonfinite selection loss in {arm_name} seed {seed} epoch {ep + 1}")
            history.append(dict(arm=arm_name, seed=seed, epoch=ep + 1, train_loss=total / args.steps, selection_loss=vl))
            print(f"{NAME} [{arm_name}] seed {seed} epoch {ep + 1}/{args.epochs}: {total / args.steps:.6f} / {vl:.6f}", flush=True)
            state = {k: v.detach().clone() for k, v in m.state_dict().items()}
            rec = (vl, seed, ep + 1, arm_name, sharp_13tap, state)
            best.append(rec)
            best.sort(key=lambda q: q[0])
            best = best[:2]
            if (ep + 1) in milestones:
                shortlist[f"{arm_name}-s{seed}-e{ep + 1}"] = rec
        for rec in best:
            shortlist[f"{rec[3]}-s{rec[1]}-e{rec[2]}"] = rec
    return shortlist, history


def rank_refined(report, name):
    checks = base.checks_for(report, name)
    real = [c for c in checks if c["scenario"] == "real"]
    synth = [c for c in checks if c["scenario"] != "real"]
    real_q = [v for c in real for v in c["quality_regression"].values() if v is not None]
    synth_q = [c["quality_regression"]["pq_rmse"] for c in synth if c["quality_regression"].get("pq_rmse") is not None]
    qbad = max(0.0, max(real_q, default=0.0) - 0.005)
    hbad = max(c["halo_deficit"] for c in real)
    real_pass = all(c["safety"] for c in real) and qbad == 0.0
    sbad = float(np.mean([min(c["halo_deficit"], 10.0) for c in synth]))
    synth_pass = all(c["safety"] for c in synth)
    orig_pass = all(c["safety_vs_original"] for c in synth)
    return (
        not real_pass,
        qbad + hbad,
        not synth_pass,
        sbad,
        not orig_pass,
        float(np.mean(real_q)) + 0.5 * float(np.mean(synth_q)),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="dataset/consolidated_120")
    p.add_argument("--out", default="dataset/dual_gate_13tap_results")
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--prot-lr", type=float, default=5e-4)
    p.add_argument("--sharp-lr", type=float, default=8e-5)
    p.add_argument("--min-lr", type=float, default=2e-5)
    p.add_argument("--synth-fraction", type=float, default=0.20)
    p.add_argument("--max-improve", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        self_test()
        return
    if min(args.epochs, args.steps, args.batch) < 1:
        p.error("positive training parameters required")

    torch.set_num_threads(min(4, torch.get_num_threads()))
    directory = Path(args.data)
    manifest_bytes = (directory / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    if manifest_sha != CORPUS_MANIFEST:
        raise RuntimeError(f"Corpus manifest mismatch: {manifest_sha}")
    train, selection, test = ([x for x in manifest["sources"] if x["role"] == role] for role in ("train", "selection", "test"))
    assert (len(train), len(selection), len(test)) == (78, 18, 24)
    assert len({x["id"] for x in train + selection + test}) == 120

    f, t = base.FrozenFast9().eval(), base.FrozenRetention().eval()
    pools, stats = build_pools_13tap(directory, train, f, t, args.seed, 3200)
    valp, _ = build_pools_13tap(directory, selection, f, t, args.seed + 30000, 800)
    val = base.sample(valp, np.random.default_rng(args.seed + 32000), 65536)
    synth, synth_stats = build_synthetic_13tap(f, t)

    warm_base = DualGate13Tap(sharp_13tap=False, wake_dead_sy=False, init_seed=args.seed).eval()
    with torch.no_grad():
        warm_vl = float(dual_gate_loss(warm_base, val, t, 0.0, False).mean())

    shortlist = {
        "warmstart_108": (
            warm_vl, 0, 0, "warmstart_108", False,
            {k: v.detach().clone() for k, v in warm_base.state_dict().items()},
        )
    }
    history = []

    # Arm A: Frozen Fast9 (9->4->4->1) + 13-tap 16->8->2 dual-gate protection (200 MACs)
    s_prot, h_prot = run_arm("prot13_dualgate", [args.seed, args.seed + 1], False, True, False, pools, synth, val, t, args)
    shortlist.update(s_prot)
    history.extend(h_prot)

    # Arm B: Joint 13-tap sharpening (12->4->4->1 with awakened s.y) + 16->8->2 dual-gate protection (212 MACs)
    s_joint, h_joint = run_arm("joint13_dualgate", [args.seed + 2, args.seed + 3], True, False, True, pools, synth, val, t, args)
    shortlist.update(s_joint)
    history.extend(h_joint)

    candidates = {}
    for cname, (_, _, _, _, is_13s, state) in shortlist.items():
        cm = DualGate13Tap(sharp_13tap=is_13s, wake_dead_sy=False, init_seed=args.seed)
        cm.load_state_dict(state)
        candidates[cname] = cm.eval()

    selection_report = evaluate_13tap(directory, selection, f, t, candidates, args.seed + 30000, 24)
    ranking = {n: rank_refined(selection_report, n) for n in candidates}
    base_ranking = {n: base.rank(selection_report, n) for n in candidates}

    prot_names = [n for n in candidates if n.startswith("prot13_dualgate-")]
    joint_names = [n for n in candidates if n.startswith("joint13_dualgate-")]
    trained_names = prot_names + joint_names
    selected = min(trained_names, key=lambda n: ranking[n])
    best_prot = min(prot_names, key=lambda n: ranking[n])
    best_joint = min(joint_names, key=lambda n: ranking[n])

    eval_models = {
        NAME: candidates[selected],
        "best_prot13": candidates[best_prot],
        "best_joint13": candidates[best_joint],
    }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model_details = {}
    for label, key_name in ((NAME, selected), ("best_prot13", best_prot), ("best_joint13", best_joint)):
        cm = candidates[key_name]
        pe = parity(cm, val)
        if max(pe.values()) > 3e-6:
            raise RuntimeError(f"export parity failed for {label} ({key_name}): {pe}")
        vl, seed, epoch, arm_name, is_13s, _ = shortlist[key_name]
        with torch.no_grad():
            raw, li, lo_g = cm.heads(val)
            heads = dict(
                raw_rmse=float((raw.clamp(-0.5, 0.5) - val[:, base.D] / 0.22).square().mean().sqrt()),
                g_in_mean=float(li.clamp(0.0, 1.0).mean()),
                g_out_mean=float(lo_g.clamp(0.0, 1.0).mean()),
                gate_split_mae=float((li.clamp(0.0, 1.0) - lo_g.clamp(0.0, 1.0)).abs().mean()),
                sy_weight=float(cm.raw.weight[0, 1]),
            )
        model_details[label] = dict(
            parameters=sum(p.numel() for p in cm.parameters()),
            macs=cm.macs,
            sharp_13tap=is_13s,
            arm=arm_name,
            seed=seed,
            epoch=epoch,
            selected_checkpoint=key_name,
            selection_rank=list(ranking[key_name]),
            selection_loss=vl,
            export_max_abs_error=max(pe.values()),
            export_head_errors=pe,
            balanced_selection_stats=heads,
        )
        torch.save(
            dict(arch=NAME, sharp_13tap=is_13s, arm=arm_name, checkpoint=key_name, state_dict=cm.state_dict()),
            out / f"{label}.pt",
        )
        (out / f"{label}.hlsl").write_text(export(cm))

    report = evaluate_13tap(directory, test, f, t, eval_models, args.seed + 60000, 48)
    legacy = evaluate_13tap(directory, [e for e in test if e["corpus"] == "legacy_protection"], f, t, eval_models, args.seed + 60000, 48)
    audit = evaluate_13tap(directory, [], f, t, eval_models, AUDIT_SEED, 192)
    high_intensity_2x = evaluate_13tap(directory, test, f, t, eval_models, args.seed + 60000, 48, strengths=(2.0,))

    acceptance = {}
    for label, key_name in ((NAME, selected), ("best_prot13", best_prot), ("best_joint13", best_joint)):
        checks = base.checks_for(report, label)
        real = [c for c in checks if c["scenario"] == "real"]
        quality = [v for c in real for v in c["quality_regression"].values() if v is not None]
        audit_checks = base.checks_for(audit, label)
        checks_2x = base.checks_for(high_intensity_2x, label)
        acceptance[label] = dict(
            real_halo_parity=all(c["safety"] for c in real),
            strict_real_halo_parity=all(c["strict_safety"] for c in real),
            exact_real_quality_parity=all(v <= 0.0 for v in quality),
            near_real_quality_parity=all(v <= 0.005 for v in quality),
            all_stress_parity=all(c["safety"] for c in checks if c["scenario"] != "real"),
            independent_stress_parity=all(c["safety"] for c in audit_checks),
            high_intensity_2x_safety=all(c["safety"] for c in checks_2x),
            selection_real_near_parity=not ranking[key_name][0],
            checks=checks,
            audit_checks=audit_checks,
            checks_2x=checks_2x,
        )

    result = dict(
        teacher=base.TEACHER,
        prot_warmstart=dict(source_run=PROT_WARMSTART["source_run"], checkpoint=PROT_WARMSTART["checkpoint"]),
        frozen_shader_commit=base.WEIGHTS["shader_commit"],
        data_manifest_sha256=manifest_sha,
        training_sources=[e["id"] for e in train],
        selection_sources=[e["id"] for e in selection],
        test_sources=[e["id"] for e in test],
        training_classes=base.CLASSES,
        mining_counts=stats,
        synthetic_training_fraction=args.synth_fraction,
        synthetic_training_sources=synth_stats,
        models=model_details,
        selected_on_selection_only=selected,
        best_prot13=best_prot,
        best_joint13=best_joint,
        selection_ranking={n: list(k) for n, k in ranking.items()},
        base_selection_ranking={n: list(k) for n, k in base_ranking.items()},
        acceptance=acceptance,
        test=report,
        legacy_test=legacy,
        independent_stress_audit=audit,
        high_intensity_2x=high_intensity_2x,
        selection=selection_report,
        globally_teacher_unseen_verified=False,
        original_fast9_manifest_available=False,
        real_test_set_reused_for_experiment_comparison=True,
        config=dict(
            epochs=args.epochs,
            steps=args.steps,
            batch=args.batch,
            prot_lr=args.prot_lr,
            sharp_lr=args.sharp_lr,
            min_lr=args.min_lr,
            max_improve=args.max_improve,
            hard_fraction_real=0.5,
            synthetic_fraction=args.synth_fraction,
            synth_weights=SYNTH_WEIGHTS.tolist(),
            train_strengths=list(TRAIN_STRENGTHS),
            synthetic_seed=TRAIN_SEED,
            audit_seed=AUDIT_SEED,
        ),
        history=history,
    )
    (out / "validation.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ("history", "mining_counts", "selection", "synthetic_training_sources")},
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
