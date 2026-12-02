#!/usr/bin/env python3
"""True 13-tap end-to-end HDR sharpening + in-bounds/excursion dual-gate trainer.

Drops the Fast9 distillation handcuff completely: trains a true 13-tap 2-ring
deconvolution sharpener (Fast13: 12->4->4->1 [212 MACs] and 12->8->4->1 [276 MACs])
jointly with the 16->8->2 dual-gate protection branch directly on 2D spatial
HDRI ground-truth tiles (L1 + 4-direction 2D gradient acuity + SSIM + multi-strength
halo & flat-patch guards) plus 20% 2D synthetic stress tiles across 0.5x/1.0x/1.5x/2.0x.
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
import train_dual_gate_13tap_sharpen as dg13
from train_hdr_cnn import gradient_acuity_loss_2d, make_ssim_window, ssim_loss_2d

NAME = "fast13_dualgate"
TRAIN_SEED = 940000
AUDIT_SEED = dg13.AUDIT_SEED
SCENARIOS = dg13.SCENARIOS
SYNTH_WEIGHTS = np.array([0.28, 0.24, 0.24, 0.08, 0.08, 0.08])
CORPUS_MANIFEST = dg13.CORPUS_MANIFEST
TRAIN_STRENGTHS = (0.5, 1.0, 1.5, 2.0)
PROT13_WARMSTART = json.loads(Path(__file__).with_name("prot13_dualgate_warmstart.json").read_text())


def extract_16_2d(x):
    """Extract exact 16 D4-invariant 13-tap features in 2D aligned to x[:, 2:-2, 2:-2].
    Input x: (B, H+4, W+4) PQ blurred tiles.
    Returns: (feats16 (B, 16, H, W), p4 (B, 1, H, W), lo (B, 1, H, W), hi (B, 1, H, W)).
    """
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
    hi = torch.maximum(torch.maximum(max_c, max_d), p4)
    lo = torch.minimum(torch.minimum(min_c, min_d), p4)

    avg_c = (0.25 * ((p1 + p7) + (p3 + p5)) - p4) * 8.0
    avg_d = (0.25 * ((p0 + p8) + (p2 + p6)) - p4) * 8.0
    a_hv = (0.5 * ((p1 + p7) - (p3 + p5)).abs()) * 8.0
    a_dg = (0.5 * ((p0 + p8) - (p2 + p6)).abs()) * 8.0

    # Exact 4-cell diagonal directional basis matching adaptive_halo_runtime.py
    a = torch.stack((p4 - p0, p5 - p1, p7 - p3, p8 - p4), 1)
    b = torch.stack((p1 - p3, p2 - p4, p4 - p6, p5 - p7), 1)
    aa = (a * a).sum(1)
    bb = (b * b).sum(1)
    ab2 = 2.0 * (a * b).sum(1)
    coh = (((aa - bb).square() + ab2.square()) / (aa + bb).square().clamp_min(2.5e-13)).clamp(0.0, 1.0)
    agr = (
        torch.maximum(a.sum(1).abs(), b.sum(1).abs())
        / torch.maximum(a.abs(), b.abs()).sum(1).clamp_min(5e-7)
    ).clamp(0.0, 1.0)

    avg_out = (0.25 * ((pN2 + pS2) + (pW2 + pE2)) - p4) * 8.0
    max_out = torch.maximum(torch.maximum(pN2, pS2), torch.maximum(pW2, pE2))
    min_out = torch.minimum(torch.minimum(pN2, pS2), torch.minimum(pW2, pE2))
    out_range = (max_out - min_out) * 8.0
    out_shoulder = (
        0.25 * ((pN2 - p1).abs() + (pS2 - p7).abs() + (pW2 - p3).abs() + (pE2 - p5).abs())
    ) * 8.0
    center_pos = (((p4 - lo) + 0.5e-4) / ((hi - lo) + 1e-4)).clamp(0.0, 1.0)

    feats16 = torch.stack(
        (
            p4, avg_c, avg_d,
            (max_c - p4) * 8.0, (min_c - p4) * 8.0,
            (max_d - p4) * 8.0, (min_d - p4) * 8.0,
            a_hv, a_dg,
            hi, coh, agr,
            avg_out, out_range, out_shoulder, center_pos,
        ),
        dim=1,
    )
    return feats16, p4.unsqueeze(1), lo.unsqueeze(1), hi.unsqueeze(1)


class Fast13DualGate(nn.Module):
    """True 13-tap sharpener (12->H1->4->1) + 16->8->2 dual-gate protection."""

    def __init__(self, hidden1=4, init_seed=42, pure_prot13_baseline=False):
        super().__init__()
        assert hidden1 in (4, 8)
        self.hidden1 = hidden1
        self.macs = (12 * hidden1 + hidden1 * 4 + 4) + (16 * 8 + 8 * 2)

        self.l1 = nn.Linear(12, hidden1)
        self.a1 = nn.PReLU(hidden1)
        self.l2 = nn.Linear(hidden1, 4)
        self.a2 = nn.PReLU(4)
        self.raw = nn.Linear(4, 1)

        self.prot0 = nn.Linear(16, 4)
        self.prot1 = nn.Linear(16, 4)
        self.g_in = nn.Linear(8, 1)
        self.g_out = nn.Linear(8, 1)
        self.warm_start(init_seed=init_seed, pure_prot13_baseline=pure_prot13_baseline)

    def warm_start(self, init_seed=42, pure_prot13_baseline=False):
        gen = torch.Generator().manual_seed(init_seed + 1313)
        w = base.WEIGHTS
        pw = PROT13_WARMSTART
        with torch.no_grad():
            # Branch A: Fast13 sharpening.
            self.l1.weight.zero_()
            self.l1.bias.zero_()
            self.a1.weight.fill_(0.15)
            self.l1.weight[:4, :9].copy_(torch.tensor(w["w1"], dtype=torch.float32).T)
            self.l1.weight[:4, 1:9].div_(8.0)
            self.l1.bias[:4].copy_(torch.tensor(w["b1"], dtype=torch.float32))
            self.a1.weight[:4].copy_(torch.tensor(w["a1"], dtype=torch.float32))

            self.l2.weight.zero_()
            self.l2.weight[:, :4].copy_(torch.tensor(w["w2"], dtype=torch.float32).T)
            self.l2.bias.copy_(torch.tensor(w["b2"], dtype=torch.float32))
            self.a2.weight.copy_(torch.tensor(w["a2"], dtype=torch.float32))
            self.raw.weight.copy_(torch.tensor(w["w3"], dtype=torch.float32).reshape(1, 4))
            self.raw.bias.fill_(float(w["b3"]))

            if not pure_prot13_baseline:
                # Seed outer-ring weights gently & wake up dead s.y cleanly so Fast13 immediately explores 2-ring deconvolution!
                self.l1.weight[:4, 9:12].uniform_(-0.04, 0.04, generator=gen)
                if self.hidden1 == 8:
                    self.l1.weight[4:, :].uniform_(-0.18, 0.18, generator=gen)
                    self.l1.bias[4:].uniform_(-0.05, 0.05, generator=gen)
                    self.a1.weight[4:].fill_(0.15)
                    self.l2.weight[:, 4:].uniform_(-0.08, 0.08, generator=gen)
                # Wake dead s.y row with mixed weights while keeping raw.weight[0, 1] small!
                self.l2.weight[1, :4].uniform_(-0.35, 0.55, generator=gen)
                self.l2.bias[1].fill_(0.05)
                self.a2.weight[1].fill_(0.10)
                self.raw.weight[0, 1].fill_(0.0)

            # Branch B: exact warm start from prot13_dualgate-s42-e40 (run 46756515053)
            self.prot0.weight.copy_(torch.tensor(pw["w_p0"], dtype=torch.float32).T)
            self.prot0.bias.copy_(torch.tensor(pw["b_p0"], dtype=torch.float32))
            self.prot1.weight.copy_(torch.tensor(pw["w_p1"], dtype=torch.float32).T)
            self.prot1.bias.copy_(torch.tensor(pw["b_p1"], dtype=torch.float32))
            self.g_in.weight.copy_(torch.tensor(pw["w_gi"], dtype=torch.float32).reshape(1, 8))
            self.g_in.bias.fill_(float(pw["b_gi"]))
            self.g_out.weight.copy_(torch.tensor(pw["w_go"], dtype=torch.float32).reshape(1, 8))
            self.g_out.bias.fill_(float(pw["b_go"]))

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

    def _forward_flat16(self, x16):
        xs = torch.cat((x16[:, :9], x16[:, 12:15]), dim=1)
        h = self.a1(self.l1(xs))
        s = self.a2(self.l2(h))
        raw = self.raw(s).squeeze(-1)
        p0 = self.prot0(x16).relu()
        p1 = self.prot1(x16).relu()
        p = torch.cat((p0, p1), dim=1)
        log_in = self.g_in(p).squeeze(-1)
        log_out = self.g_out(p).squeeze(-1)
        return raw, log_in, log_out

    def heads(self, a):
        """Compatible with dg13.evaluate_13tap((N, 30))."""
        x16 = torch.cat((a[:, :12], a[:, dg13.F13_START:dg13.F13_END]), dim=1)
        return self._forward_flat16(x16)

    def heads_2d(self, feats16):
        """2D spatial forward for training on (B, 16, H, W) tiles."""
        B, C, H, W = feats16.shape
        x16 = feats16.permute(0, 2, 3, 1).reshape(-1, C)
        raw, log_in, log_out = self._forward_flat16(x16)
        return (
            raw.reshape(B, 1, H, W),
            log_in.reshape(B, 1, H, W),
            log_out.reshape(B, 1, H, W),
        )


def apply_dualgate_2d(p4, lo, hi, raw, log_in, log_out, strength):
    d_raw = raw.clamp(-0.5, 0.5) * (0.22 * strength)
    bounded = torch.maximum(torch.minimum(d_raw, hi - p4), lo - p4)
    exc = d_raw - bounded
    delta = log_in.clamp(0.0, 1.0) * bounded + log_out.clamp(0.0, 1.0) * exc
    guard = torch.where(delta > 0.0, (p4 * 32.0).clamp(0.0, 1.0), torch.ones_like(p4))
    return (p4 + delta * guard).clamp(0.0, 1.0)


def huber(x):
    return F.smooth_l1_loss(x, torch.zeros_like(x), reduction="none")


def load_2d_tiles(directory, entries):
    """Load cached uint16 HDRI tiles into RAM for fast 2D spatial batching."""
    blurs = []
    gts = []
    for e in entries:
        b, g = base.prev.source_data(directory, e)
        blurs.append(b)
        gts.append(g)
    return np.concatenate(blurs, axis=0), np.concatenate(gts, axis=0)


def build_synthetic_2d_pool():
    """Generate independent 2D procedural stress tiles in uint16 RAM."""
    pools = []
    stats = {}
    for i, scenario in enumerate(SCENARIOS):
        bs = []
        gs = []
        n_src = 4 if i < 3 else 2
        for j in range(n_src):
            seed = TRAIN_SEED + i * 1000 + j
            b, g = base.prev.synthetic_tiles(scenario, 64, seed)
            bs.append(b)
            gs.append(g)
        pools.append((np.concatenate(bs, axis=0), np.concatenate(gs, axis=0)))
        stats[scenario] = dict(tiles=int(sum(len(a) for a in bs)), seeds=[TRAIN_SEED + i * 1000 + j for j in range(n_src)])
    print("Synthetic 2D training pools:", json.dumps(stats), flush=True)
    return pools, stats


def sample_2d_batch(blur_u16, gt_u16, rng, batch_tiles, augment=True):
    idx = rng.integers(0, len(blur_u16), size=batch_tiles)
    x = torch.from_numpy(blur_u16[idx].astype(np.float32) * (1.0 / 65535.0))
    y = torch.from_numpy(gt_u16[idx].astype(np.float32) * (1.0 / 65535.0)).unsqueeze(1)
    if augment:
        k = int(rng.integers(0, 4))
        if k:
            x = torch.rot90(x, k, (-2, -1))
            y = torch.rot90(y, k, (-2, -1))
        if rng.random() < 0.5:
            x = torch.flip(x, (-1,))
            y = torch.flip(y, (-1,))
    # Align ground truth to x[:, 2:-2, 2:-2] (matching prev.rows_for inner crop 1:-1 of y!)
    gt = y[:, :, 1:-1, 1:-1]
    return x, gt


def spatial_fast13_loss(model, x, gt, ssim_win, synthetic=False):
    """True 2D ground-truth deconvolution + multi-strength zero-halo loss (NO Fast9 anchor!)."""
    feats16, p4, lo, hi = extract_16_2d(x)
    raw, log_in, log_out = model.heads_2d(feats16)
    r = raw.clamp(-0.5, 0.5)
    gi = log_in.clamp(0.0, 1.0)
    go = log_out.clamp(0.0, 1.0)

    e0 = (p4 - gt).abs()
    ex0 = base.excursion(p4, lo, hi)
    local_range = hi - lo
    coh = feats16[:, 10:11]
    agr = feats16[:, 11:12]

    # Bright/strong monotonic edges and flat patches (purely for loss weighting — NOT in inference!)
    strong_edge = ((hi > 0.55) & (local_range > 0.012) & (coh > 0.72) & (agr > 0.78)).float()
    flat_patch = (local_range < 0.0025).float()

    # Keep logits well-behaved without suppressing valid saturation
    clamp_reg = 0.02 * ((log_in - gi).square().mean() + (log_out - go).square().mean() + (raw - r).square().mean())

    if not synthetic:
        # 1.0x primary 2D ground-truth reconstruction: L1 + 4-dir gradient acuity + SSIM!
        z1 = apply_dualgate_2d(p4, lo, hi, raw, log_in, log_out, 1.0)
        recon_1x = (
            (z1 - gt).abs().mean()
            + 0.65 * gradient_acuity_loss_2d(z1, gt)
            + 0.08 * ssim_loss_2d(z1, gt, ssim_win)
        )

        # Gentle 0.5x & 1.5x clarity consistency + strict halo & flat-patch safety across 0.5x/1.0x/1.5x/2.0x!
        halo_loss = 0.0
        aux_recon = 0.0
        flat_loss = 0.0
        for s in TRAIN_STRENGTHS:
            zs = z1 if s == 1.0 else apply_dualgate_2d(p4, lo, hi, raw, log_in, log_out, s)
            added = (base.excursion(zs, lo, hi) - ex0).clamp_min(0.0)
            # Penalize overshoot halos heavily on bright monotonic edges and whenever overshoot worsens error!
            worsen = ((zs - gt).abs() - e0).clamp_min(0.0)
            harmful_exc = added * (worsen > 0.15 * base.CODE).float()
            halo_loss = halo_loss + (
                0.80 * (strong_edge * huber(added / (0.0018 * s))).mean()
                + 0.35 * huber(harmful_exc / (0.003 * s)).mean()
                + 0.25 * (strong_edge * huber((added - 0.5 * base.CODE).clamp_min(0.0) / base.CODE)).mean()
            )
            flat_loss = flat_loss + (flat_patch * (zs - p4).abs()).mean()
            if s in (0.5, 1.5):
                aux_recon = aux_recon + 0.18 * ((zs - gt).abs().mean() + 0.45 * gradient_acuity_loss_2d(zs, gt))

        # Push g_out below zero on unmistakable bright monotonic edges for clean high-intensity scaling
        zero_out_margin = 0.06 * (strong_edge * (log_out + 0.020).clamp_min(0.0).square()).mean()
        return recon_1x + aux_recon + 0.35 * (halo_loss / len(TRAIN_STRENGTHS)) + 1.5 * (flat_loss / len(TRAIN_STRENGTHS)) + zero_out_margin + clamp_reg

    # Synthetic 2D stress tiles (silhouettes, thin geometry, fireflies, smooth gradients, specular, fine texture):
    # Direct ground-truth fidelity + strong multi-strength anti-amplification & anti-excursion protection!
    total = 0.0
    for s in TRAIN_STRENGTHS:
        zs = apply_dualgate_2d(p4, lo, hi, raw, log_in, log_out, s)
        amp = ((zs - gt).abs() - e0).clamp_min(0.0)
        added = (base.excursion(zs, lo, hi) - ex0).clamp_min(0.0)
        tail = (added - 0.5 * base.CODE).clamp_min(0.0)

        step_loss = (
            0.35 * (zs - gt).abs().mean()
            + 0.20 * gradient_acuity_loss_2d(zs, gt)
            + 0.85 * huber(amp / (0.0035 * s)).mean()
            + 1.10 * huber(added / (0.0025 * s)).mean()
            + 0.45 * huber(tail / base.CODE).mean()
        )
        total = total + step_loss

    # Direct g_out zero-margin wherever un-gated excursion at 1.0x hurts ground truth
    with torch.no_grad():
        zu = apply_dualgate_2d(p4, lo, hi, raw, torch.ones_like(raw), torch.ones_like(raw), 1.0)
        exc_hurts = (((zu - gt).abs() - e0) > 0.25 * base.CODE) & ((base.excursion(zu, lo, hi) - ex0) > 0.25 * base.CODE)
    out_margin = 0.15 * (exc_hurts.float() * (log_out + 0.020).clamp_min(0.0).square()).mean()
    return total / len(TRAIN_STRENGTHS) + out_margin + clamp_reg


def export(model, fn_name="RunNeuralSharpenFast13DualGate"):
    def fl(v):
        return f"{float(v):.9f}"

    def vec4(v):
        return "float4(" + ", ".join(fl(x) for x in v) + ")"

    def values(x):
        return x.detach().cpu().numpy()

    lines = [
        f"// True 13-tap end-to-end HDR sharpener: 12->{model.hidden1}->4->1 + 16->8->2 dual-gate ({model.macs} total MACs).",
        "// Apply sharpenIntensity BEFORE bounded/excursion split -> guaranteed zero halo when g_out == 0.",
        f"float {fn_name}(" + ", ".join("float " + x for x in dg13.NAMES_16) + ", float loPQ, float hiPQ, float sharpenIntensity)",
        "{",
        "    float f1  = avgCrossDiff  * 8.0;",
        "    float f2  = avgDiagDiff   * 8.0;",
        "    float f3  = maxCrossDiff  * 8.0;",
        "    float f4  = minCrossDiff  * 8.0;",
        "    float f5  = maxDiagDiff   * 8.0;",
        "    float f6  = minDiagDiff   * 8.0;",
        "    float f7  = anisoHV       * 8.0;",
        "    float f8  = anisoDiag     * 8.0;",
        "    float f12 = avgOuterDiff  * 8.0;",
        "    float f13 = outerRange    * 8.0;",
        "    float f14 = outerShoulder * 8.0;",
    ]
    terms16 = [
        "centerPQ", "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8",
        "peakPQ", "coherence2", "agreement", "f12", "f13", "f14", "centerPos",
    ]
    terms12 = terms16[:9] + ["f12", "f13", "f14"]

    # Branch A: Fast13 sharpening (12->4->4->1 or 12->8->4->1)
    w1, b1, a1 = values(model.l1.weight), values(model.l1.bias), values(model.a1.weight)
    if model.hidden1 == 4:
        lines.append(f"    float4 h0 = {vec4(b1)};")
        lines.extend(f"    h0 += {term} * {vec4(w1[:, i])};" for i, term in enumerate(terms12))
        lines.append(f"    h0 = max(h0, 0.0.xxxx) + min(h0, 0.0.xxxx) * {vec4(a1)};")
        h_terms = ["h0.x", "h0.y", "h0.z", "h0.w"]
    else:
        lines.append(f"    float4 h0 = {vec4(b1[:4])};")
        lines.extend(f"    h0 += {term} * {vec4(w1[:4, i])};" for i, term in enumerate(terms12))
        lines.append(f"    h0 = max(h0, 0.0.xxxx) + min(h0, 0.0.xxxx) * {vec4(a1[:4])};")
        lines.append(f"    float4 h1 = {vec4(b1[4:])};")
        lines.extend(f"    h1 += {term} * {vec4(w1[4:, i])};" for i, term in enumerate(terms12))
        lines.append(f"    h1 = max(h1, 0.0.xxxx) + min(h1, 0.0.xxxx) * {vec4(a1[4:])};")
        h_terms = ["h0.x", "h0.y", "h0.z", "h0.w", "h1.x", "h1.y", "h1.z", "h1.w"]

    w2, b2, a2 = values(model.l2.weight), values(model.l2.bias), values(model.a2.weight)
    lines.append(f"    float4 s = {vec4(b2)};")
    lines.extend(f"    s += {term} * {vec4(w2[:, i])};" for i, term in enumerate(h_terms))
    lines.append(f"    s = max(s, 0.0.xxxx) + min(s, 0.0.xxxx) * {vec4(a2)};")
    lines.append(
        f"    float raw = clamp(dot(s, {vec4(values(model.raw.weight)[0])}) + ({fl(values(model.raw.bias)[0])}), -0.5, 0.5);"
    )

    # Branch B: 16->8->2 dual-gate protection
    for layer, name in ((model.prot0, "p0"), (model.prot1, "p1")):
        w, b = values(layer.weight), values(layer.bias)
        lines.append(f"    float4 {name} = {vec4(b)};")
        lines.extend(f"    {name} += {term} * {vec4(w[:, i])};" for i, term in enumerate(terms16))
        lines.append(f"    {name} = max({name}, 0.0.xxxx);")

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

    x16 = torch.cat((a[:, :12], a[:, dg13.F13_START:dg13.F13_END]), dim=1)
    xs = torch.cat((x16[:, :9], x16[:, 12:15]), dim=1)
    h = prelu(linear(xs, model.l1), model.a1)
    s = prelu(linear(h, model.l2), model.a2)
    r = linear(s, model.raw)[:, 0].clamp(-0.5, 0.5)
    p0 = linear(x16, model.prot0).clamp_min(0.0)
    p1 = linear(x16, model.prot1).clamp_min(0.0)
    p = torch.cat((p0, p1), dim=1)
    gi = linear(p, model.g_in)[:, 0].clamp(0.0, 1.0)
    go = linear(p, model.g_out)[:, 0].clamp(0.0, 1.0)

    raw, log_in, log_out = model.heads(a)
    cp, lo, hi = a[:, base.P], a[:, base.L], a[:, base.H]
    d15_hlsl = gi * torch.maximum(torch.minimum(r * 0.33, hi - cp), lo - cp) + go * (
        r * 0.33 - torch.maximum(torch.minimum(r * 0.33, hi - cp), lo - cp)
    )
    d15_ref = log_in.clamp(0, 1) * torch.maximum(
        torch.minimum(raw.clamp(-0.5, 0.5) * 0.33, hi - cp), lo - cp
    ) + log_out.clamp(0, 1) * (
        raw.clamp(-0.5, 0.5) * 0.33 - torch.maximum(torch.minimum(raw.clamp(-0.5, 0.5) * 0.33, hi - cp), lo - cp)
    )
    return dict(
        raw=float((r - raw.clamp(-0.5, 0.5)).abs().max()),
        g_in=float((gi - log_in.clamp(0.0, 1.0)).abs().max()),
        g_out=float((go - log_out.clamp(0.0, 1.0)).abs().max()),
        delta_15x=float((d15_hlsl - d15_ref).abs().max()),
    )


def rank_fast13(report, name):
    """Rank strictly by halo safety first, then TRUE 2D ground-truth HDRI quality (pq_rmse + gradient_rmse + useful_mae)."""
    checks = base.checks_for(report, name)
    real = [c for c in checks if c["scenario"] == "real"]
    synth = [c for c in checks if c["scenario"] != "real"]
    real_q = [
        c["quality_regression"][k]
        for c in real
        for k in ("pq_rmse", "gradient_rmse", "useful_mae")
        if c["quality_regression"].get(k) is not None
    ]
    synth_q = [c["quality_regression"]["pq_rmse"] for c in synth if c["quality_regression"].get("pq_rmse") is not None]
    hbad = max(c["halo_deficit"] for c in real)
    real_safe = all(c["safety"] for c in real)
    sbad = float(np.mean([min(c["halo_deficit"], 10.0) for c in synth]))
    synth_safe = all(c["safety"] for c in synth)
    orig_safe = all(c["safety_vs_original"] for c in synth)
    return (
        not real_safe,
        hbad,
        not synth_safe,
        sbad,
        not orig_safe,
        float(np.mean(real_q)) + 0.25 * float(np.mean(synth_q)),
    )


def self_test():
    torch.manual_seed(42)
    f, t = base.FrozenFast9().eval(), base.FrozenRetention().eval()
    ssim_win = make_ssim_window(torch.device("cpu"))
    for hidden1 in (4, 8):
        m = Fast13DualGate(hidden1=hidden1, init_seed=42)
        for i, scenario in enumerate(SCENARIOS):
            data = base.prev.synthetic_tiles(scenario, 3, TRAIN_SEED + 9000 + i)
            x, y = base.batch(data, slice(None), torch.device("cpu"))
            gt = y[:, :, 1:-1, 1:-1]
            a = dg13.training_rows_13tap(f, t, x, y)
            if i == 0:
                with torch.no_grad():
                    # Verify exact 2D <-> flat feature alignment!
                    f16_2d, p4_2d, lo_2d, hi_2d = extract_16_2d(x)
                    f16_flat = torch.cat((a[:, :12], a[:, dg13.F13_START:dg13.F13_END]), dim=1)
                    assert float((f16_2d.permute(0, 2, 3, 1).reshape(-1, 16) - f16_flat).abs().max()) < 1e-5
                    assert float((p4_2d.reshape(-1) - a[:, base.P]).abs().max()) < 1e-7
                    # Verify 2D heads == flat heads!
                    r2, gi2, go2 = m.heads_2d(f16_2d)
                    rf, gif, gof = m.heads(a)
                    assert float((r2.reshape(-1) - rf).abs().max()) < 1e-5
                    assert float((gi2.reshape(-1) - gif).abs().max()) < 1e-5
                    assert float((go2.reshape(-1) - gof).abs().max()) < 1e-5
                    # Verify exact D4 90-degree rotation invariance!
                    xr = torch.rot90(x, 1, (-2, -1))
                    f16_r, p4_r, lo_r, hi_r = extract_16_2d(xr)
                    rr, gir, gor = m.heads_2d(f16_r)
                    z0 = apply_dualgate_2d(p4_2d, lo_2d, hi_2d, r2, gi2, go2, 1.5)
                    zr = apply_dualgate_2d(p4_r, lo_r, hi_r, rr, gir, gor, 1.5)
                    assert float((torch.rot90(z0, 1, (-2, -1)) - zr).abs().max()) < 1e-5
                    pe = parity(m, a)
                    assert max(pe.values()) < 3e-6, f"export parity failed (H1={hidden1}): {pe}"
                    assert "RunNeuralSharpenFast13DualGate" in export(m)
            m.zero_grad(set_to_none=True)
            loss = spatial_fast13_loss(m, x, gt, ssim_win, synthetic=(i % 2 == 1))
            loss.backward()
            assert torch.isfinite(loss)
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
            if i == 0:
                assert float(m.raw.weight.grad[0, 1].abs()) > 1e-8, f"s.y dead in H1={hidden1}!"
    print("Fast13DualGate self-test: 2D<->flat parity, D4 invariance, awakened s.y, HLSL export parity & gradients passed.", flush=True)


def run_arm(arm_name, hidden1, seeds, train_b, train_g, val_b, val_g, synth_pools, ssim_win, args):
    shortlist = {}
    history = []
    # Fixed deterministic selection 2D subset for fast per-epoch tracking
    val_rng = np.random.default_rng(args.seed + 55000)
    val_idx = val_rng.choice(len(val_b), size=min(64, len(val_b)), replace=False)
    vx = torch.from_numpy(val_b[val_idx].astype(np.float32) * (1.0 / 65535.0))
    vgt = torch.from_numpy(val_g[val_idx].astype(np.float32) * (1.0 / 65535.0)).unsqueeze(1)[:, :, 1:-1, 1:-1]

    for seed in seeds:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        m = Fast13DualGate(hidden1=hidden1, init_seed=seed)
        opt = torch.optim.AdamW(
            [
                {"params": m.sharp_params(), "lr": args.sharp_lr},
                {"params": m.prot_params(), "lr": args.prot_lr},
            ],
            weight_decay=1e-6,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=args.min_lr)
        best = []
        milestones = {max(1, args.epochs // 3), max(1, (2 * args.epochs) // 3), args.epochs}

        for ep in range(args.epochs):
            total = 0.0
            m.train()
            for _ in range(args.steps):
                rx, rgt = sample_2d_batch(train_b, train_g, rng, args.real_tiles, augment=True)
                sc_i = int(rng.choice(len(SCENARIOS), p=SYNTH_WEIGHTS))
                sx, sgt = sample_2d_batch(synth_pools[sc_i][0], synth_pools[sc_i][1], rng, args.synth_tiles, augment=True)
                loss = (1.0 - args.synth_weight) * spatial_fast13_loss(m, rx, rgt, ssim_win, False) + \
                       args.synth_weight * spatial_fast13_loss(m, sx, sgt, ssim_win, True)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.5)
                opt.step()
                total += float(loss.detach())
            scheduler.step()
            m.eval()
            with torch.no_grad():
                vl = float(spatial_fast13_loss(m, vx, vgt, ssim_win, False))
            if not math.isfinite(vl):
                raise RuntimeError(f"nonfinite val loss in {arm_name} seed {seed} epoch {ep + 1}")
            history.append(dict(arm=arm_name, hidden1=hidden1, seed=seed, epoch=ep + 1, train_loss=total / args.steps, selection_loss=vl))
            print(f"{NAME} [{arm_name}] seed {seed} epoch {ep + 1}/{args.epochs}: {total / args.steps:.6f} / {vl:.6f}", flush=True)
            state = {k: v.detach().clone() for k, v in m.state_dict().items()}
            rec = (vl, seed, ep + 1, arm_name, hidden1, state)
            best.append(rec)
            best.sort(key=lambda q: q[0])
            best = best[:2]
            if (ep + 1) in milestones:
                shortlist[f"{arm_name}-s{seed}-e{ep + 1}"] = rec
        for rec in best:
            shortlist[f"{rec[3]}-s{rec[1]}-e{rec[2]}"] = rec
    return shortlist, history


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="dataset/consolidated_120")
    p.add_argument("--out", default="dataset/fast13_dualgate_results")
    p.add_argument("--epochs", type=int, default=90)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--real-tiles", type=int, default=6)
    p.add_argument("--synth-tiles", type=int, default=6)
    p.add_argument("--sharp-lr", type=float, default=1.2e-3)
    p.add_argument("--prot-lr", type=float, default=4e-4)
    p.add_argument("--min-lr", type=float, default=3e-5)
    p.add_argument("--synth-weight", type=float, default=0.22)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        self_test()
        return
    if min(args.epochs, args.steps, args.real_tiles, args.synth_tiles) < 1:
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
    ssim_win = make_ssim_window(torch.device("cpu"))
    train_b, train_g = load_2d_tiles(directory, train)
    val_b, val_g = load_2d_tiles(directory, selection)
    print(f"Loaded 2D tiles: train={train_b.shape}, selection={val_b.shape}", flush=True)
    synth_pools, synth_stats = build_synthetic_2d_pool()

    # Exact prot13_dualgate-s42-e40 baseline (frozen Fast9 + 13-tap dual-gate) for direct comparison!
    prot13_base = Fast13DualGate(hidden1=4, init_seed=args.seed, pure_prot13_baseline=True).eval()
    shortlist = {
        "prot13_baseline": (
            0.0, 0, 0, "prot13_baseline", 4,
            {k: v.detach().clone() for k, v in prot13_base.state_dict().items()},
        )
    }
    history = []

    # Arm A: True Fast13 12->4->4->1 + 16->8->2 dual-gate (212 MACs)
    s4, h4 = run_arm("fast13_4x4", 4, [args.seed, args.seed + 1], train_b, train_g, val_b, val_g, synth_pools, ssim_win, args)
    shortlist.update(s4)
    history.extend(h4)

    # Arm B: Wider Fast13 12->8->4->1 + 16->8->2 dual-gate (276 MACs)
    s8, h8 = run_arm("fast13_8x4", 8, [args.seed + 2, args.seed + 3], train_b, train_g, val_b, val_g, synth_pools, ssim_win, args)
    shortlist.update(s8)
    history.extend(h8)

    candidates = {}
    for cname, (_, _, _, _, h1, state) in shortlist.items():
        cm = Fast13DualGate(hidden1=h1, init_seed=args.seed, pure_prot13_baseline=True)
        cm.load_state_dict(state)
        candidates[cname] = cm.eval()

    selection_report = dg13.evaluate_13tap(directory, selection, f, t, candidates, args.seed + 30000, 24)
    ranking = {n: rank_fast13(selection_report, n) for n in candidates}
    base_ranking = {n: base.rank(selection_report, n) for n in candidates}

    names_4 = [n for n in candidates if n.startswith("fast13_4x4-")]
    names_8 = [n for n in candidates if n.startswith("fast13_8x4-")]
    trained_names = names_4 + names_8
    selected = min(trained_names, key=lambda n: ranking[n])
    best_4 = min(names_4, key=lambda n: ranking[n])
    best_8 = min(names_8, key=lambda n: ranking[n])

    eval_models = {
        NAME: candidates[selected],
        "best_fast13_4x4": candidates[best_4],
        "best_fast13_8x4": candidates[best_8],
        "prot13_baseline": candidates["prot13_baseline"],
    }

    # Build a small matched flat parity batch from selection tiles
    n_par = min(8, len(val_b))
    px_t = torch.from_numpy(val_b[:n_par].astype(np.float32) * (1.0 / 65535.0))
    py_t = torch.from_numpy(val_g[:n_par].astype(np.float32) * (1.0 / 65535.0)).unsqueeze(1)
    parity_a = dg13.training_rows_13tap(f, t, px_t, py_t)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model_details = {}
    for label, key_name in (
        (NAME, selected),
        ("best_fast13_4x4", best_4),
        ("best_fast13_8x4", best_8),
        ("prot13_baseline", "prot13_baseline"),
    ):
        cm = candidates[key_name]
        pe = parity(cm, parity_a)
        if max(pe.values()) > 3e-6:
            raise RuntimeError(f"export parity failed for {label} ({key_name}): {pe}")
        vl, seed, epoch, arm_name, h1, _ = shortlist[key_name]
        with torch.no_grad():
            raw, li, lo_g = cm.heads(parity_a)
            outer_l1_norm = float(cm.l1.weight[:, 9:12].abs().mean())
            stats = dict(
                raw_rmse_vs_fast9=float((raw.clamp(-0.5, 0.5) - parity_a[:, base.D] / 0.22).square().mean().sqrt()),
                outer_l1_weight_mean=outer_l1_norm,
                sy_weight=float(cm.raw.weight[0, 1]),
                g_in_mean=float(li.clamp(0.0, 1.0).mean()),
                g_out_mean=float(lo_g.clamp(0.0, 1.0).mean()),
            )
        model_details[label] = dict(
            parameters=sum(p.numel() for p in cm.parameters()),
            macs=cm.macs,
            hidden1=h1,
            arm=arm_name,
            seed=seed,
            epoch=epoch,
            selected_checkpoint=key_name,
            selection_rank=list(ranking[key_name]),
            selection_loss=vl,
            export_max_abs_error=max(pe.values()),
            export_head_errors=pe,
            stats=stats,
        )
        torch.save(
            dict(arch=NAME, hidden1=h1, arm=arm_name, checkpoint=key_name, state_dict=cm.state_dict()),
            out / f"{label}.pt",
        )
        (out / f"{label}.hlsl").write_text(export(cm))

    report = dg13.evaluate_13tap(directory, test, f, t, eval_models, args.seed + 60000, 48)
    legacy = dg13.evaluate_13tap(directory, [e for e in test if e["corpus"] == "legacy_protection"], f, t, eval_models, args.seed + 60000, 48)
    audit = dg13.evaluate_13tap(directory, [], f, t, eval_models, AUDIT_SEED, 192)
    high_intensity_2x = dg13.evaluate_13tap(directory, test, f, t, eval_models, args.seed + 60000, 48, strengths=(2.0,))

    acceptance = {}
    for label, key_name in (
        (NAME, selected),
        ("best_fast13_4x4", best_4),
        ("best_fast13_8x4", best_8),
        ("prot13_baseline", "prot13_baseline"),
    ):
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
            checks=checks,
            audit_checks=audit_checks,
            checks_2x=checks_2x,
        )

    result = dict(
        teacher=base.TEACHER,
        prot13_warmstart=dict(source_run=PROT13_WARMSTART["source_run"], checkpoint=PROT13_WARMSTART["checkpoint"]),
        frozen_shader_commit=base.WEIGHTS["shader_commit"],
        data_manifest_sha256=manifest_sha,
        training_sources=[e["id"] for e in train],
        selection_sources=[e["id"] for e in selection],
        test_sources=[e["id"] for e in test],
        synthetic_training_sources=synth_stats,
        models=model_details,
        selected_on_selection_only=selected,
        best_fast13_4x4=best_4,
        best_fast13_8x4=best_8,
        selection_ranking={n: list(k) for n, k in ranking.items()},
        base_selection_ranking={n: list(k) for n, k in base_ranking.items()},
        acceptance=acceptance,
        test=report,
        legacy_test=legacy,
        independent_stress_audit=audit,
        high_intensity_2x=high_intensity_2x,
        selection=selection_report,
        real_test_set_reused_for_experiment_comparison=True,
        config=dict(
            epochs=args.epochs,
            steps=args.steps,
            real_tiles=args.real_tiles,
            synth_tiles=args.synth_tiles,
            sharp_lr=args.sharp_lr,
            prot_lr=args.prot_lr,
            min_lr=args.min_lr,
            synth_weight=args.synth_weight,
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
            {k: v for k, v in result.items() if k not in ("history", "selection", "synthetic_training_sources")},
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
