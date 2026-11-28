#!/usr/bin/env python3
"""
2D Spatial-Crop HDR-Native D4-Invariant CNN Trainer & Direct HLSL Exporter.

Supports two drop-in architectures (both use the exact same 9-argument signature as RunModelA_Fast9 /
RunModelB_Fast9 in Shaders/Neural_Sharpen_HDR.fx — paste directly over either function with zero PS_Apply edits!):
  --arch hq9   : 9 -> 8 -> 8 -> 1 (161 params, 144 FMAs, 2 float4 regs/layer, ~0.085-0.095 ms on RTX 4080) [default]
  --arch fast9 : 9 -> 4 -> 4 -> 1 ( 73 params,  56 FMAs, 1 float4 reg/layer,  ~0.075 ms on RTX 4080)

5-Part 2D Spatial HDR Perceptual Loss:
  1. Charbonnier PQ accuracy loss
  2. 2D multi-direction spatial gradient acuity loss (H, V, Diag1, Diag2 -> crisp separated foliage & edges)
  3. 5x5 Gaussian-windowed 2D SSIM structural loss
  4. Asymmetric OLED bright-halo penalty (2.5x stricter on bright overshoot than dark undershoot)
  5. Linear-nit per-tile energy conservation + explicit zero-DC OLED-black & specular firefly suppression

Examples:
    # Maximum quality (9->8->8->1, 3 seeds, paste into Model B to A/B against Barbatos Model A)
    python train_hdr_cnn.py --arch hq9 --seeds 3 --epochs 80 --fn-name RunModelB_Fast9 --out exported_hq9_hlsl.txt

    # Ultra-fast 56-FMA (9->4->4->1)
    python train_hdr_cnn.py --arch fast9 --seeds 3 --epochs 80 --fn-name RunModelB_Fast9 --out exported_fast9_hlsl.txt
"""
import argparse
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RESIDUAL_SCALE = 0.22  # Matches `clamp(rawResidual, -0.5, 0.5) * 0.22` in Neural_Sharpen_HDR.fx


def fast_pq_to_linear_torch(pq: torch.Tensor) -> torch.Tensor:
    """Differentiable 0-pow ST.2084 PQ -> Linear [0, 1] rational fit (matches shader math)."""
    v = torch.clamp(pq, 0.0, 1.0)
    num = v * (1.811813 + v * (8.965278 + v * 1.185166))
    den = 1.0 + v * (27.571310 - v * 16.625550)
    u = F.relu(num / den)
    u2 = u * u
    return u2 * u2


def extract_d4_features_2d(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Extract exact 9 D4-invariant 3x3 features across 2D tiles.
    Input x: (B, H+2, W+2) PQ blurred tiles.
    Returns: (feats (B, 9, H, W), p4 (B, 1, H, W), max3 (B, 1, H, W), min3 (B, 1, H, W)).
    """
    p0 = x[:, 0:-2, 0:-2]
    p1 = x[:, 0:-2, 1:-1]
    p2 = x[:, 0:-2, 2:]
    p3 = x[:, 1:-1, 0:-2]
    p4 = x[:, 1:-1, 1:-1]
    p5 = x[:, 1:-1, 2:]
    p6 = x[:, 2:,   0:-2]
    p7 = x[:, 2:,   1:-1]
    p8 = x[:, 2:,   2:]

    max_cross = torch.maximum(torch.maximum(p1, p7), torch.maximum(p3, p5))
    min_cross = torch.minimum(torch.minimum(p1, p7), torch.minimum(p3, p5))
    max_diag  = torch.maximum(torch.maximum(p0, p2), torch.maximum(p6, p8))
    min_diag  = torch.minimum(torch.minimum(p0, p2), torch.minimum(p6, p8))

    max3 = torch.maximum(torch.maximum(max_cross, max_diag), p4)
    min3 = torch.minimum(torch.minimum(min_cross, min_diag), p4)

    avg_cross_diff = 0.25 * ((p1 + p7) + (p3 + p5)) - p4
    avg_diag_diff  = 0.25 * ((p0 + p8) + (p2 + p6)) - p4
    aniso_hv       = 0.5  * torch.abs((p1 + p7) - (p3 + p5))
    aniso_diag     = 0.5  * torch.abs((p0 + p8) - (p2 + p6))

    feats = torch.stack([
        p4,
        avg_cross_diff, avg_diag_diff,
        max_cross - p4, min_cross - p4,
        max_diag  - p4, min_diag  - p4,
        aniso_hv,       aniso_diag,
    ], dim=1)
    return feats, p4.unsqueeze(1), max3.unsqueeze(1), min3.unsqueeze(1)


def extract_d4_features_flat(x: torch.Tensor) -> torch.Tensor:
    """Exact same 9 D4 features for 1D batch of (N, 9) synthetic guard patches."""
    p0, p1, p2 = x[:, 0], x[:, 1], x[:, 2]
    p3, p4, p5 = x[:, 3], x[:, 4], x[:, 5]
    p6, p7, p8 = x[:, 6], x[:, 7], x[:, 8]

    max_cross = torch.maximum(torch.maximum(p1, p7), torch.maximum(p3, p5))
    min_cross = torch.minimum(torch.minimum(p1, p7), torch.minimum(p3, p5))
    max_diag  = torch.maximum(torch.maximum(p0, p2), torch.maximum(p6, p8))
    min_diag  = torch.minimum(torch.minimum(p0, p2), torch.minimum(p6, p8))

    avg_cross_diff = 0.25 * ((p1 + p7) + (p3 + p5)) - p4
    avg_diag_diff  = 0.25 * ((p0 + p8) + (p2 + p6)) - p4
    aniso_hv       = 0.5  * torch.abs((p1 + p7) - (p3 + p5))
    aniso_diag     = 0.5  * torch.abs((p0 + p8) - (p2 + p6))

    return torch.stack([
        p4,
        avg_cross_diff, avg_diag_diff,
        max_cross - p4, min_cross - p4,
        max_diag  - p4, min_diag  - p4,
        aniso_hv,       aniso_diag,
    ], dim=1)


class D4ConvNet(nn.Module):
    """
    Fully-convolutional 1x1 D4-invariant network (9 -> H -> H -> 1 with PReLU).
    H = 4 -> Fast9 (73 params, 56 FMAs, 1 float4 reg/layer)
    H = 8 -> HQ9   (161 params, 144 FMAs, 2 float4 regs/layer)
    """
    def __init__(self, hidden: int = 8) -> None:
        super().__init__()
        assert hidden in (4, 8)
        self.hidden = hidden
        self.conv1 = nn.Conv2d(9, hidden, kernel_size=1)
        self.a1    = nn.Parameter(torch.full((1, hidden, 1, 1), -0.25))
        self.conv2 = nn.Conv2d(hidden, hidden, kernel_size=1)
        self.a2    = nn.Parameter(torch.full((1, hidden, 1, 1), -0.25))
        self.conv3 = nn.Conv2d(hidden, 1, kernel_size=1)

        nn.init.kaiming_uniform_(self.conv1.weight, a=0.25)
        nn.init.zeros_(self.conv1.bias)
        nn.init.kaiming_uniform_(self.conv2.weight, a=0.25)
        nn.init.zeros_(self.conv2.bias)
        nn.init.uniform_(self.conv3.weight, -0.08, 0.08)
        nn.init.zeros_(self.conv3.bias)

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        h1 = self.conv1(f)
        h1 = torch.where(h1 >= 0.0, h1, h1 * self.a1)
        h2 = self.conv2(h1)
        h2 = torch.where(h2 >= 0.0, h2, h2 * self.a2)
        return self.conv3(h2)

    def forward_flat(self, f: torch.Tensor) -> torch.Tensor:
        """Evaluate on (N, 9) synthetic flat/firefly guard patches."""
        out = self.forward(f.unsqueeze(-1).unsqueeze(-1))
        return out.squeeze(-1).squeeze(-1).squeeze(-1)


def make_ssim_window(device: torch.device) -> torch.Tensor:
    coords = torch.arange(5, dtype=torch.float32, device=device) - 2.0
    g1d = torch.exp(-(coords * coords) / (2.0 * 1.0 * 1.0))
    g1d = g1d / g1d.sum()
    g2d = torch.outer(g1d, g1d)
    return g2d.view(1, 1, 5, 5)


def ssim_loss_2d(pred: torch.Tensor, gt: torch.Tensor, window: torch.Tensor) -> torch.Tensor:
    mu_p = F.conv2d(pred, window, padding=2)
    mu_g = F.conv2d(gt,   window, padding=2)
    mu_p2 = mu_p * mu_p
    mu_g2 = mu_g * mu_g
    mu_pg = mu_p * mu_g
    sig_p2 = torch.clamp(F.conv2d(pred * pred, window, padding=2) - mu_p2, min=0.0)
    sig_g2 = torch.clamp(F.conv2d(gt   * gt,   window, padding=2) - mu_g2, min=0.0)
    sig_pg = F.conv2d(pred * gt, window, padding=2) - mu_pg

    c1 = 0.01 * 0.01
    c2 = 0.03 * 0.03
    ssim = ((2.0 * mu_pg + c1) * (2.0 * sig_pg + c2)) / ((mu_p2 + mu_g2 + c1) * (sig_p2 + sig_g2 + c2) + 1e-8)
    return 1.0 - ssim.mean()


def gradient_acuity_loss_2d(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Multi-directional 1-px spatial gradient loss (H, V, Diag1, Diag2) -> crisp foliage & clean edges."""
    dx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    dx_g = gt[:, :, :, 1:]   - gt[:, :, :, :-1]
    dy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    dy_g = gt[:, :, 1:, :]   - gt[:, :, :-1, :]
    d1_p = pred[:, :, 1:, 1:] - pred[:, :, :-1, :-1]
    d1_g = gt[:, :, 1:, 1:]   - gt[:, :, :-1, :-1]
    d2_p = pred[:, :, 1:, :-1] - pred[:, :, :-1, 1:]
    d2_g = gt[:, :, 1:, :-1]   - gt[:, :, :-1, 1:]

    loss_hv = torch.abs(dx_p - dx_g).mean() + torch.abs(dy_p - dy_g).mean()
    loss_dg = torch.abs(d1_p - d1_g).mean() + torch.abs(d2_p - d2_g).mean()
    return 0.5 * loss_hv + 0.25 * loss_dg


def sample_synthetic_guards(
    n: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate fresh synthetic 3x3 guard patches on device:
    1) Flat & pure OLED black surfaces (zero-DC)
    2) Isolated 1-px HDR specular fireflies / film grain
    3) Extreme OLED black-to-bright step edges (cardinal & diagonal, dark & bright sides)
    4) 1-px thin lines / HUD strokes (cardinal & diagonal, dark & bright)
    """
    half = n // 2

    # 1. Half exact 0.0 OLED black, half uniform 0..0.95 PQ flat surfaces
    flat_v = torch.cat([
        torch.zeros(half, device=device),
        torch.rand(n - half, device=device) * 0.95,
    ])
    x_flat = flat_v.unsqueeze(1).repeat(1, 9)

    # 2. Isolated 1-px specular firefly / grain spikes
    bg = 0.05 + torch.rand(n, device=device) * 0.50
    spike = 0.09 + torch.rand(n, device=device) * 0.42
    sign = torch.where(torch.rand(n, device=device) > 0.25, 1.0, -1.0)
    x_ff = bg.unsqueeze(1).repeat(1, 9)
    x_ff[:, 4] = torch.clamp(bg + sign * spike, 0.0, 0.98)

    # 3. Extreme OLED high-contrast step edges (lo in 0.0..0.08 vs hi in 0.40..0.95)
    # Cardinal step: left col {0,3,6} vs center+right {1,2,4,5,7,8}
    # Diagonal step: corner {0,1,3} vs rest {2,4,5,6,7,8}
    lo = torch.where(
        torch.rand(n, device=device) < 0.65,
        torch.zeros(n, device=device),
        torch.rand(n, device=device) * 0.08,
    )
    hi = 0.40 + torch.rand(n, device=device) * 0.55

    x_oled_dark = lo.unsqueeze(1).repeat(1, 9)
    x_oled_dark[:half, 0] = hi[:half]
    x_oled_dark[:half, 3] = hi[:half]
    x_oled_dark[:half, 6] = hi[:half]
    x_oled_dark[half:, 0] = hi[half:]
    x_oled_dark[half:, 1] = hi[half:]
    x_oled_dark[half:, 3] = hi[half:]

    x_oled_bright = hi.unsqueeze(1).repeat(1, 9)
    x_oled_bright[:half, 0] = lo[:half]
    x_oled_bright[:half, 3] = lo[:half]
    x_oled_bright[:half, 6] = lo[:half]
    x_oled_bright[half:, 0] = lo[half:]
    x_oled_bright[half:, 1] = lo[half:]
    x_oled_bright[half:, 3] = lo[half:]

    # 4. 1-px thin lines / HUD strokes (cardinal {1,4,7} and diagonal {0,4,8})
    lbg = 0.12 + torch.rand(n, device=device) * 0.65
    lcon = 0.06 + torch.rand(n, device=device) * 0.38
    dark_val = torch.clamp(lbg - lcon, 0.0, 1.0)
    bright_val = torch.clamp(lbg + lcon, 0.0, 1.0)

    x_line_dark = lbg.unsqueeze(1).repeat(1, 9)
    x_line_dark[:half, 1] = dark_val[:half]
    x_line_dark[:half, 4] = dark_val[:half]
    x_line_dark[:half, 7] = dark_val[:half]
    x_line_dark[half:, 0] = dark_val[half:]
    x_line_dark[half:, 4] = dark_val[half:]
    x_line_dark[half:, 8] = dark_val[half:]

    x_line_bright = lbg.unsqueeze(1).repeat(1, 9)
    x_line_bright[:half, 1] = bright_val[:half]
    x_line_bright[:half, 4] = bright_val[:half]
    x_line_bright[:half, 7] = bright_val[:half]
    x_line_bright[half:, 0] = bright_val[half:]
    x_line_bright[half:, 4] = bright_val[half:]
    x_line_bright[half:, 8] = bright_val[half:]

    return (
        extract_d4_features_flat(x_flat),
        extract_d4_features_flat(x_ff),
        extract_d4_features_flat(x_oled_dark),
        extract_d4_features_flat(x_oled_bright),
        extract_d4_features_flat(x_line_dark),
        extract_d4_features_flat(x_line_bright),
    )


def spatial_hdr_loss(
    model: D4ConvNet,
    feats: torch.Tensor,
    p4: torch.Tensor,
    gt: torch.Tensor,
    max3: torch.Tensor,
    min3: torch.Tensor,
    ssim_win: torch.Tensor,
    grad_w: float,
    ssim_w: float,
    halo_w: float,
    energy_w: float,
    guard_n: int = 512,
) -> tuple[torch.Tensor, dict[str, float]]:
    raw = model(feats)
    delta = torch.clamp(raw, -0.5, 0.5) * RESIDUAL_SCALE
    pred  = torch.clamp(p4 + delta, 0.0, 1.0)
    rng3  = max3 - min3

    # 1. Charbonnier PQ pixel accuracy
    diff = pred - gt
    loss_charb = torch.sqrt(diff * diff + 1e-6).mean()

    # 2. 2D spatial gradient acuity (H/V/Diag 1-px leaf separation & edge crispness)
    loss_grad = gradient_acuity_loss_2d(pred, gt)

    # 3. 2D local structural SSIM
    loss_ssim = ssim_loss_2d(pred, gt, ssim_win)

    # 4. Asymmetric OLED bright-halo penalty (2.5x stricter on excess bright overshoot than dark undershoot)
    edge_w = 0.35 + 2.5 * torch.clamp((rng3 - 0.06) / 0.18, 0.0, 1.0)
    gt_pos_ov = F.relu(gt - max3)
    gt_neg_ov = F.relu(min3 - gt)
    excess_pos = F.relu(F.relu(pred - max3) - gt_pos_ov)
    excess_neg = F.relu(F.relu(min3 - pred) - gt_neg_ov)
    loss_halo = ((2.5 * excess_pos + 1.0 * excess_neg) * edge_w).mean()

    # 5. Per-tile linear-nit energy conservation (prevents foliage from brightening artificially)
    lin_pred = fast_pq_to_linear_torch(pred)
    lin_gt   = fast_pq_to_linear_torch(gt)
    tile_drift = torch.abs(lin_pred.mean(dim=(1, 2, 3)) - lin_gt.mean(dim=(1, 2, 3))).mean()

    # 6. Synthetic optical safety guards (penalized on unclamped raw so gradients never stall)
    f_flat, f_ff, f_od, f_ob, f_ld, f_lb = sample_synthetic_guards(guard_n, feats.device)
    r_flat = model.forward_flat(f_flat)
    r_ff   = model.forward_flat(f_ff)
    r_od   = model.forward_flat(f_od)
    r_ob   = model.forward_flat(f_ob)
    r_ld   = model.forward_flat(f_ld)
    r_lb   = model.forward_flat(f_lb)

    d_flat = r_flat * RESIDUAL_SCALE
    d_ff   = r_ff   * RESIDUAL_SCALE
    loss_flat = torch.abs(d_flat).mean()
    loss_ff   = torch.abs(d_ff).mean()

    # Extreme OLED step edge: dark side must NEVER lift (>0) or explode (<-0.18);
    # bright side must NEVER invert (<0) or halo (>+0.18).
    loss_oled = (
        2.5 * F.relu(r_od).mean() + F.relu(-r_od - 0.18).mean()
        + 2.5 * F.relu(-r_ob).mean() + F.relu(r_ob - 0.18).mean()
    ) * RESIDUAL_SCALE

    # 1-px thin lines / HUD strokes: dark lines must NEVER brighten (>0),
    # bright lines must NEVER darken (<0), and neither should ring excessively (>0.25).
    loss_line = (
        2.0 * F.relu(r_ld).mean() + F.relu(-r_ld - 0.25).mean()
        + 2.0 * F.relu(-r_lb).mean() + F.relu(r_lb - 0.25).mean()
    ) * RESIDUAL_SCALE

    total = (
        loss_charb
        + grad_w * loss_grad
        + ssim_w * loss_ssim
        + halo_w * loss_halo
        + energy_w * tile_drift
        + 4.0 * loss_flat
        + 1.5 * loss_ff
        + 2.0 * loss_oled
        + 1.2 * loss_line
    )
    metrics = {
        "in_mae":   float(torch.abs(p4 - gt).mean().item()),
        "pred_mae": float(torch.abs(pred - gt).mean().item()),
        "ssim":     float((1.0 - loss_ssim).item()),
        "bright_ov": float(F.relu(pred - max3).mean().item()),
        "flat_max": float(torch.abs(d_flat).max().item()),
        "ff_mae":   float(loss_ff.item()),
        "oled_err": float((loss_oled + loss_line).item()),
    }
    return total, metrics


def fmt_f4(vec: np.ndarray) -> str:
    return f"NS_F4({vec[0]:.9f}, {vec[1]:.9f}, {vec[2]:.9f}, {vec[3]:.9f})"


def export_hlsl(model: D4ConvNet, fn_name: str) -> str:
    """Export drop-in HLSL function matching Neural_Sharpen_HDR.fx for H=4 (Fast9) or H=8 (HQ9)."""
    h = model.hidden
    w1 = model.conv1.weight.detach().cpu().numpy().reshape(h, 9)   # (H, 9)
    b1 = model.conv1.bias.detach().cpu().numpy().reshape(h)        # (H,)
    a1 = model.a1.detach().cpu().numpy().reshape(h)                # (H,)
    w2 = model.conv2.weight.detach().cpu().numpy().reshape(h, h)   # (H, H)
    b2 = model.conv2.bias.detach().cpu().numpy().reshape(h)        # (H,)
    a2 = model.a2.detach().cpu().numpy().reshape(h)                # (H,)
    w3 = model.conv3.weight.detach().cpu().numpy().reshape(h)      # (H,)
    b3 = float(model.conv3.bias.detach().cpu().numpy().reshape(1)[0])

    lines = [
        f"NS_F1 {fn_name}(",
        "    NS_F1 f0, NS_F1 f1, NS_F1 f2, NS_F1 f3, NS_F1 f4,",
        "    NS_F1 f5, NS_F1 f6, NS_F1 f7, NS_F1 f8)",
        "{",
    ]
    comps = ("x", "y", "z", "w")

    if h == 4:
        lines.append("    // Layer 1: 9 D4-invariant features -> 4 (9 float4 FMAs, 1 float4 register)")
        lines.append(f"    NS_F4 L1 = {fmt_f4(b1)};")
        for i in range(9):
            lines.append(f"    L1 += f{i} * {fmt_f4(w1[:, i])};")
        lines.append(f"    L1 = PReLU4(L1, {fmt_f4(a1)});")
        lines.append("")
        lines.append("    // Layer 2: 4 -> 4 (4 float4 FMAs, 1 float4 register)")
        lines.append(f"    NS_F4 L2 = {fmt_f4(b2)};")
        for i, c in enumerate(comps):
            lines.append(f"    L2 += L1.{c} * {fmt_f4(w2[:, i])};")
        lines.append(f"    L2 = PReLU4(L2, {fmt_f4(a2)});")
        lines.append("")
        lines.append("    // Layer 3: 4 -> 1 (1 float4 mul + sum)")
        lines.append(f"    NS_F4 outAcc = L2 * {fmt_f4(w3)};")
        lines.append(f"    return (NS_F1){b3:.9f} + (outAcc.x + outAcc.y) + (outAcc.z + outAcc.w);")
    else:
        lines.append("    // Layer 1: 9 D4-invariant features -> 8 (18 float4 FMAs, 2 float4 registers)")
        lines.append(f"    NS_F4 L1_0 = {fmt_f4(b1[0:4])};")
        lines.append(f"    NS_F4 L1_1 = {fmt_f4(b1[4:8])};")
        for i in range(9):
            lines.append(f"    L1_0 += f{i} * {fmt_f4(w1[0:4, i])};")
            lines.append(f"    L1_1 += f{i} * {fmt_f4(w1[4:8, i])};")
        lines.append(f"    L1_0 = PReLU4(L1_0, {fmt_f4(a1[0:4])});")
        lines.append(f"    L1_1 = PReLU4(L1_1, {fmt_f4(a1[4:8])});")
        lines.append("")
        lines.append("    // Layer 2: 8 -> 8 (16 float4 FMAs, 2 float4 registers)")
        lines.append(f"    NS_F4 L2_0 = {fmt_f4(b2[0:4])};")
        lines.append(f"    NS_F4 L2_1 = {fmt_f4(b2[4:8])};")
        for i in range(8):
            reg = "L1_0" if i < 4 else "L1_1"
            c = comps[i % 4]
            lines.append(f"    L2_0 += {reg}.{c} * {fmt_f4(w2[0:4, i])};")
            lines.append(f"    L2_1 += {reg}.{c} * {fmt_f4(w2[4:8, i])};")
        lines.append(f"    L2_0 = PReLU4(L2_0, {fmt_f4(a2[0:4])});")
        lines.append(f"    L2_1 = PReLU4(L2_1, {fmt_f4(a2[4:8])});")
        lines.append("")
        lines.append("    // Layer 3: 8 -> 1 (2 float4 muls + sum)")
        lines.append(f"    NS_F4 outAcc = L2_0 * {fmt_f4(w3[0:4])};")
        lines.append(f"    outAcc += L2_1 * {fmt_f4(w3[4:8])};")
        lines.append(f"    return (NS_F1){b3:.9f} + (outAcc.x + outAcc.y) + (outAcc.z + outAcc.w);")

    lines.append("}")
    return "\n".join(lines) + "\n"


def verify_export_exact(model: D4ConvNet) -> float:
    """Verify NumPy column-major vector math matches PyTorch Conv2d to < 1e-5."""
    model.eval()
    h = model.hidden
    w1 = model.conv1.weight.detach().cpu().numpy().reshape(h, 9)
    b1 = model.conv1.bias.detach().cpu().numpy().reshape(h)
    a1 = model.a1.detach().cpu().numpy().reshape(h)
    w2 = model.conv2.weight.detach().cpu().numpy().reshape(h, h)
    b2 = model.conv2.bias.detach().cpu().numpy().reshape(h)
    a2 = model.a2.detach().cpu().numpy().reshape(h)
    w3 = model.conv3.weight.detach().cpu().numpy().reshape(h)
    b3 = float(model.conv3.bias.detach().cpu().numpy().reshape(1)[0])

    rng = np.random.default_rng(123)
    f_np = rng.uniform(-0.2, 0.8, size=(64, 9)).astype(np.float32)
    with torch.no_grad():
        dev = next(model.parameters()).device
        ref = model.forward_flat(torch.from_numpy(f_np).to(dev)).cpu().numpy()

    l1 = np.repeat(b1[None, :], 64, axis=0)
    for i in range(9):
        l1 = l1 + f_np[:, i:i + 1] * w1[:, i][None, :]
    l1 = np.where(l1 >= 0.0, l1, l1 * a1[None, :])
    l2 = np.repeat(b2[None, :], 64, axis=0)
    for i in range(h):
        l2 = l2 + l1[:, i:i + 1] * w2[:, i][None, :]
    l2 = np.where(l2 >= 0.0, l2, l2 * a2[None, :])
    pred = b3 + (l2 * w3[None, :]).sum(axis=1)
    max_err = float(np.max(np.abs(pred - ref)))
    assert max_err < 1e-5, f"HLSL export parity check failed: max_err={max_err}"
    return max_err


def print_optical_probe(model: D4ConvNet, label: str) -> None:
    """Print quick optical stress-test responses (raw CNN output before x0.22)."""
    model.eval()
    dev = next(model.parameters()).device
    patches = [
        # 0..3: flat fields across OLED black -> 10k nits
        [0.0] * 9,
        [0.25] * 9,
        [0.50] * 9,
        [0.95] * 9,
        # 4..5: blurred step edge (bright / dark side)
        [0.35, 0.43, 0.45, 0.35, 0.43, 0.45, 0.35, 0.43, 0.45],
        [0.45, 0.37, 0.35, 0.45, 0.37, 0.35, 0.45, 0.37, 0.35],
        # 6..7: extreme OLED 0.0 <-> 0.85 step edge (bright / dark side)
        [0.0, 0.85, 0.85, 0.0, 0.85, 0.85, 0.0, 0.85, 0.85],
        [0.85, 0.0, 0.0, 0.85, 0.0, 0.0, 0.85, 0.0, 0.0],
        # 8..9: isolated 1-px bright / dark firefly spike (±0.15)
        [0.30, 0.30, 0.30, 0.30, 0.45, 0.30, 0.30, 0.30, 0.30],
        [0.30, 0.30, 0.30, 0.30, 0.15, 0.30, 0.30, 0.30, 0.30],
        # 10..11: 1-px bright / dark thin line (±0.10)
        [0.35, 0.45, 0.35, 0.35, 0.45, 0.35, 0.35, 0.45, 0.35],
        [0.45, 0.35, 0.45, 0.45, 0.35, 0.45, 0.45, 0.35, 0.45],
    ]
    with torch.no_grad():
        x = torch.tensor(patches, dtype=torch.float32, device=dev)
        out = model.forward_flat(extract_d4_features_flat(x)).cpu().numpy()
    ratio = abs(out[4]) / max(abs(out[5]), 1e-6)
    print(f"  [{label} Optical Probe (raw CNN)]")
    print(f"    Flat (0.0/0.25/0.5/0.95): {out[0]:+.5f} / {out[1]:+.5f} / {out[2]:+.5f} / {out[3]:+.5f}")
    print(f"    Blurred edge (b/d):       {out[4]:+.5f} / {out[5]:+.5f} (|b|/|d|={ratio:.2f}x)")
    print(f"    OLED 0<->0.85 (b/d):      {out[6]:+.5f} / {out[7]:+.5f}")
    print(f"    1px spike (b/d):          {out[8]:+.5f} / {out[9]:+.5f}")
    print(f"    1px thin line (b/d):      {out[10]:+.5f} / {out[11]:+.5f}")


def train_architecture(
    arch: str,
    blur_tr: torch.Tensor,
    gt_tr: torch.Tensor,
    f_va: torch.Tensor,
    p4_va: torch.Tensor,
    gt_va: torch.Tensor,
    max_va: torch.Tensor,
    min_va: torch.Tensor,
    ssim_win: torch.Tensor,
    device: torch.device,
    args: argparse.Namespace,
    out_path: str,
) -> dict:
    hidden = 4 if arch == "fast9" else 8
    fmas   = 56 if hidden == 4 else 144
    n_tr   = blur_tr.shape[0]
    n_val  = gt_va.shape[0]

    print(f"\n======================================================================")
    print(f"Training {arch.upper()} (9 -> {hidden} -> {hidden} -> 1 | {fmas} FMAs) -> {out_path}")
    print(f"======================================================================")

    global_best_loss = 1e9
    global_best_state = None
    global_best_metrics: dict[str, float] = {}

    for s_idx in range(args.seeds):
        seed = args.base_seed + s_idx * 101 + (0 if hidden == 4 else 17)
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = D4ConvNet(hidden=hidden).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-4)

        print(f"\n--- [{arch}] Seed {s_idx + 1}/{args.seeds} (seed={seed}, {sum(p.numel() for p in model.parameters())} params) ---")
        t0 = time.time()

        for epoch in range(1, args.epochs + 1):
            model.train()
            perm = torch.randperm(n_tr, device=blur_tr.device)
            for i in range(0, n_tr, args.batch_size):
                idx = perm[i:i + args.batch_size]
                bx = blur_tr[idx]
                by = gt_tr[idx]
                if bx.device != device:
                    bx = bx.to(device, non_blocking=True)
                    by = by.to(device, non_blocking=True)
                f_b, p4_b, max_b, min_b = extract_d4_features_2d(bx)

                opt.zero_grad(set_to_none=True)
                loss, _ = spatial_hdr_loss(
                    model, f_b, p4_b, by, max_b, min_b, ssim_win,
                    args.grad_weight, args.ssim_weight, args.halo_weight, args.energy_weight,
                )
                loss.backward()
                opt.step()
            sched.step()

            if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
                model.eval()
                with torch.no_grad():
                    va_losses = []
                    agg = {"in_mae": 0.0, "pred_mae": 0.0, "ssim": 0.0, "bright_ov": 0.0, "flat_max": 0.0, "ff_mae": 0.0, "oled_err": 0.0}
                    chunks = 0
                    for vi in range(0, n_val, args.batch_size * 2):
                        vl, m = spatial_hdr_loss(
                            model,
                            f_va[vi:vi + args.batch_size * 2],
                            p4_va[vi:vi + args.batch_size * 2],
                            gt_va[vi:vi + args.batch_size * 2],
                            max_va[vi:vi + args.batch_size * 2],
                            min_va[vi:vi + args.batch_size * 2],
                            ssim_win,
                            args.grad_weight, args.ssim_weight, args.halo_weight, args.energy_weight,
                        )
                        va_losses.append(float(vl.item()))
                        for k in agg:
                            agg[k] = max(agg[k], m[k]) if k == "flat_max" else (agg[k] + m[k])
                        chunks += 1
                    va_loss = sum(va_losses) / max(chunks, 1)
                    for k in agg:
                        if k != "flat_max":
                            agg[k] /= max(chunks, 1)

                if va_loss < global_best_loss:
                    global_best_loss = va_loss
                    global_best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    global_best_metrics = dict(agg)

                gain_pct = (1.0 - agg["pred_mae"] / max(agg["in_mae"], 1e-9)) * 100.0
                print(
                    f"  Epoch {epoch:3d}/{args.epochs} ({time.time() - t0:5.1f}s) | "
                    f"val={va_loss:.5f} | MAE: {agg['in_mae']:.5f}->{agg['pred_mae']:.5f} ({gain_pct:+.1f}%) | "
                    f"SSIM={agg['ssim']:.4f} | bright_ov={agg['bright_ov']:.5f} | "
                    f"flat={agg['flat_max']:.5f} | ff={agg['ff_mae']:.5f} | oled={agg['oled_err']:.5f}"
                )

    best_model = D4ConvNet(hidden=hidden).to(device)
    assert global_best_state is not None
    best_model.load_state_dict(global_best_state)
    max_parity_err = verify_export_exact(best_model)

    hlsl_code = export_hlsl(best_model, args.fn_name)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(hlsl_code)

    gain_pct = (1.0 - global_best_metrics["pred_mae"] / max(global_best_metrics["in_mae"], 1e-9)) * 100.0
    print(f"\n[{arch.upper()}] Saved {out_path} (parity max_err={max_parity_err:.2e}, val={global_best_loss:.5f}, MAE {gain_pct:+.1f}%, SSIM={global_best_metrics['ssim']:.4f})")
    print_optical_probe(best_model, arch.upper())
    return {
        "arch": arch,
        "hidden": hidden,
        "params": sum(p.numel() for p in best_model.parameters()),
        "fmas": fmas,
        "val_loss": global_best_loss,
        "gain_pct": gain_pct,
        "metrics": global_best_metrics,
        "out": out_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 2D spatial HDR D4-invariant CNN (Fast9 & HQ9) & export HLSL.")
    parser.add_argument("--data", default="dataset/tiles_stationary.npz", help="Input 2D tile .npz from prepare_hdr_dataset.py")
    parser.add_argument("--arch", default="both", choices=["both", "fast9", "hq9"], help="both (default), fast9 (9->4->4->1, 56 FMAs), or hq9 (9->8->8->1, 144 FMAs)")
    parser.add_argument("--seeds", type=int, default=3, help="Independent random seeds per model (keeps best; default: 3)")
    parser.add_argument("--epochs", type=int, default=80, help="Epochs per seed (default: 80)")
    parser.add_argument("--batch-size", type=int, default=64, help="2D tiles per batch (default: 64)")
    parser.add_argument("--lr", type=float, default=4e-3, help="Initial AdamW learning rate (default: 4e-3)")
    parser.add_argument("--grad-weight", type=float, default=0.65, help="2D spatial gradient acuity weight (default: 0.65)")
    parser.add_argument("--ssim-weight", type=float, default=0.15, help="2D SSIM structural weight (default: 0.15)")
    parser.add_argument("--halo-weight", type=float, default=0.45, help="Asymmetric OLED bright-halo penalty weight (default: 0.45)")
    parser.add_argument("--energy-weight", type=float, default=1.25, help="Linear-nit per-tile energy conservation weight (default: 1.25)")
    parser.add_argument("--fn-name", default="RunModelB_Fast9", help="Exported HLSL function name (RunModelA_Fast9 or RunModelB_Fast9)")
    parser.add_argument("--out", default="", help="Output HLSL file (only for single --arch; default: exported_<arch>_hlsl.txt)")
    parser.add_argument("--base-seed", type=int, default=42, help="Base random seed")
    args = parser.parse_args()

    if not os.path.exists(args.data):
        print(f"Dataset not found: {args.data}\nRun `python prepare_hdr_dataset.py` first.", file=sys.stderr)
        sys.exit(1)

    data = np.load(args.data)
    if "blur_u16" not in data:
        print(
            f"ERROR: {args.data} is an older 1D patch file. Re-run the updated `python prepare_hdr_dataset.py` "
            "to generate 2D spatial tiles (`dataset/tiles_stationary.npz`).",
            file=sys.stderr,
        )
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        # Disable 10-bit TF32 so CUDA Conv2d matches exact FP32 HLSL shader math (<1e-6 parity).
        if hasattr(torch.backends.cudnn, "conv") and hasattr(torch.backends.cudnn.conv, "fp32_precision"):
            torch.backends.cudnn.conv.fp32_precision = "ieee"
        else:
            torch.backends.cudnn.allow_tf32 = False
        if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
            torch.backends.cuda.matmul.fp32_precision = "ieee"
        else:
            torch.backends.cuda.matmul.allow_tf32 = False
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else " (tip: install CUDA PyTorch for ~10x speedup)"))

    blur_all = data["blur_u16"].astype(np.float32) * (1.0 / 65535.0)
    gt_all   = data["gt_u16"].astype(np.float32)   * (1.0 / 65535.0)
    n_total  = blur_all.shape[0]
    tile_sz  = gt_all.shape[1]
    n_val    = max(128, n_total // 10)
    n_tr     = n_total - n_val

    print(f"Loaded {n_total:,} 2D HDR tiles ({tile_sz}x{tile_sz} -> {n_total * tile_sz * tile_sz:,} pixels; {n_tr:,} train / {n_val:,} val)")

    blur_tr = torch.from_numpy(blur_all[:n_tr])
    gt_tr   = torch.from_numpy(gt_all[:n_tr]).unsqueeze(1)
    # Pre-stage training tiles directly in VRAM when under 2 GB (eliminates PCIe copies every epoch!)
    tr_bytes = blur_tr.element_size() * blur_tr.nelement() + gt_tr.element_size() * gt_tr.nelement()
    if device.type == "cuda" and tr_bytes < 2 * 1024 * 1024 * 1024:
        blur_tr = blur_tr.to(device)
        gt_tr   = gt_tr.to(device)

    blur_va = torch.from_numpy(blur_all[n_tr:]).to(device)
    gt_va   = torch.from_numpy(gt_all[n_tr:]).unsqueeze(1).to(device)

    with torch.no_grad():
        f_va, p4_va, max_va, min_va = extract_d4_features_2d(blur_va)
    del blur_va

    ssim_win = make_ssim_window(device)
    archs = ["fast9", "hq9"] if args.arch == "both" else [args.arch]

    results = []
    for arch in archs:
        out_path = args.out if (args.out and len(archs) == 1) else f"exported_{arch}_hlsl.txt"
        res = train_architecture(
            arch, blur_tr, gt_tr, f_va, p4_va, gt_va, max_va, min_va, ssim_win, device, args, out_path
        )
        results.append(res)

    print("\n======================= Final Summary =======================")
    for r in results:
        m = r["metrics"]
        print(
            f"  {r['arch']:5s} (9->{r['hidden']}->{r['hidden']}->1, {r['fmas']:3d} FMAs) | "
            f"val={r['val_loss']:.5f} | MAE {r['gain_pct']:+5.1f}% | SSIM={m['ssim']:.4f} | "
            f"bright_ov={m['bright_ov']:.5f} | flat={m['flat_max']:.5f} | -> {r['out']}"
        )
    print(f"\nDrop-in usage: Paste {args.fn_name}() from either file over the matching function in Shaders/Neural_Sharpen_HDR.fx!")
    print("               (Set NEURAL_SHARPEN_MODEL=0 in ReShade to toggle live vs Barbatos Model A!)")


if __name__ == "__main__":
    main()
