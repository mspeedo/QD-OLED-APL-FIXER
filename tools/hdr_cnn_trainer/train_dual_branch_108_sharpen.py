#!/usr/bin/env python3
"""Refinement of the decoupled 108-MAC dual-branch HDR sharpening network.
Preserves the exact 9->4->4->1 Fast9 sharpening and 12->4->1 protection graph
(zero runtime cost increase vs. two-network teacher), warm-started at exact
0.000 teacher parity. Compares protection-only vs. joint end-to-end refinement
on the verified 120-HDRI corpus plus 20% targeted procedural stress tiles with
teacher-harm masking so synthetic firefly/thin-wire/silhouette fixes do not
fight real-only teacher mistakes.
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

NAME = "dual_branch_108"
MACS = 108
TRAIN_SEED = 920000
AUDIT_SEED = 1810000
SCENARIOS = ("silhouette", "thin_geometry_alias", "firefly", "fine_texture", "smooth_gradient", "specular")
SYNTH_WEIGHTS = np.array([0.28, 0.24, 0.24, 0.08, 0.08, 0.08])
CORPUS_MANIFEST = "595dd13c4f3daaf97471a479b534b69454b0aa89bacc04cabe47bb7d3e9426f9"


class DualBranch108(nn.Module):
    """Decoupled 108-MAC dual-branch model: 9->4->4->1 (56 MACs) + 12->4->1 (52 MACs)."""

    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(9, 4)
        self.a1 = nn.PReLU(4)
        self.l2 = nn.Linear(4, 4)
        self.a2 = nn.PReLU(4)
        self.raw = nn.Linear(4, 1)
        self.prot = nn.Linear(12, 4)
        self.gain = nn.Linear(4, 1)
        self.load_exact_teacher()

    def load_exact_teacher(self):
        w = base.WEIGHTS
        t = base.TEACHER
        with torch.no_grad():
            self.l1.weight.copy_(torch.tensor(w["w1"], dtype=torch.float32).T)
            self.l1.weight[:, 1:9].div_(8.0)  # Undo consolidation x8 feature scaling.
            self.l1.bias.copy_(torch.tensor(w["b1"], dtype=torch.float32))
            self.a1.weight.copy_(torch.tensor(w["a1"], dtype=torch.float32))
            self.l2.weight.copy_(torch.tensor(w["w2"], dtype=torch.float32).T)
            self.l2.bias.copy_(torch.tensor(w["b2"], dtype=torch.float32))
            self.a2.weight.copy_(torch.tensor(w["a2"], dtype=torch.float32))
            self.raw.weight.copy_(torch.tensor(w["w3"], dtype=torch.float32).reshape(1, 4))
            self.raw.bias.fill_(float(w["b3"]))

            self.prot.weight.copy_(torch.tensor(t["w1"], dtype=torch.float32).T)
            self.prot.bias.copy_(torch.tensor(t["b1"], dtype=torch.float32))
            self.gain.weight.copy_(torch.tensor(t["w2"], dtype=torch.float32).reshape(1, 4))
            self.gain.bias.fill_(float(t["b2"]))

    def sharp_params(self):
        return list(self.l1.parameters()) + list(self.a1.parameters()) + \
               list(self.l2.parameters()) + list(self.a2.parameters()) + list(self.raw.parameters())

    def prot_params(self):
        return list(self.prot.parameters()) + list(self.gain.parameters())

    def heads(self, a):
        h = self.a1(self.l1(a[:, :9]))
        s = self.a2(self.l2(h))
        raw = self.raw(s).squeeze(-1)
        p = self.prot(a[:, :12]).relu()
        gain = self.gain(p).squeeze(-1)
        return raw, gain

    def forward(self, a):
        raw, gain = self.heads(a)
        return raw.clamp(-0.5, 0.5) * gain.clamp(0.0, 1.0)


def build_synthetic(f, t):
    groups = []
    stats = {}
    for i, scenario in enumerate(SCENARIOS):
        sources = []
        counts = []
        for j in range(4 if i < 3 else 2):
            seed = TRAIN_SEED + i * 1000 + j
            data = base.prev.synthetic_tiles(scenario, 64, seed)
            rows, n = base.mine_source(data, f, t, np.random.default_rng(seed + 100), 4096)
            sources.append(rows)
            counts.append(n)
        groups.append([[r[c] for r in sources if r[c] is not None] for c in range(len(base.CLASSES))])
        stats[scenario] = dict(
            seeds=[TRAIN_SEED + i * 1000 + j for j in range(len(sources))],
            tiles=64 * len(sources),
            counts=np.sum(counts, axis=0).tolist(),
        )
    print("Synthetic training sources:", json.dumps(stats), flush=True)
    return groups, stats


def sample_synthetic(groups, rng, n):
    return torch.cat([base.sample(group, rng, int(k)) for group, k in zip(groups, rng.multinomial(n, SYNTH_WEIGHTS)) if k])


def huber(x):
    return F.smooth_l1_loss(x, torch.zeros_like(x), reduction="none")


def dual_branch_loss(m, a, t, improve, synthetic=False):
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

    if not synthetic:
        head = 0.65 * raw_loss + 1.5 * gain_loss * (0.25 + relevant + 2.0 * edge)
        zero = edge & (g_teacher < 1e-5)
        margin = 0.5 * zero * (log_gain + 0.015).clamp_min(0.0).square()
        return base.loss_rows(a, r * g, improve) + head + 0.25 * gain_out + 0.10 * raw_out + margin

    # Synthetic stress scenes have clean ground-truth references.
    # Mask teacher-gain imitation wherever the frozen real-only teacher itself
    # causes harmful amplification or neighborhood excursion so protection is
    # free to beat the teacher on fireflies, thin geometry, and silhouettes.
    p, y, lo, hi = [a[:, i] for i in (base.P, base.Y, base.L, base.H)]
    target = a[:, base.T]
    e0 = (p - y).abs()
    ex0 = base.excursion(p, lo, hi)
    with torch.no_grad():
        zt1 = base.output(p, target, 1.0)
        tamp1 = ((zt1 - y).abs() - e0).clamp_min(0.0)
        tadded1 = (base.excursion(zt1, lo, hi) - ex0).clamp_min(0.0)
        teacher_harm = (tamp1 > 0.25 * base.CODE) | (tadded1 > 0.25 * base.CODE)
    safe_mask = (~teacher_harm).float()
    harm_mask = teacher_harm.float()

    base_term = safe_mask * (
        base.loss_rows(a, r * g, 0.0)
        + 1.5 * gain_loss * (0.25 + relevant + 2.0 * edge)
    )
    zero_clean = edge & (g_teacher < 1e-5)
    harm_zero = 1.2 * harm_mask * (log_gain + 0.015).clamp_min(0.0).square()
    clean_zero = 0.5 * safe_mask * zero_clean.float() * (log_gain + 0.015).clamp_min(0.0).square()

    extra = 0.0
    for strength in base.STRENGTHS:
        z = base.output(p, r * g, strength)
        teacher = base.output(p, target, strength)
        amp = ((z - y).abs() - e0).clamp_min(0.0)
        tamp = ((teacher - y).abs() - e0).clamp_min(0.0)
        added = (base.excursion(z, lo, hi) - ex0).clamp_min(0.0)
        tadded = (base.excursion(teacher, lo, hi) - ex0).clamp_min(0.0)

        ae = (amp - tamp).clamp_min(0.0)
        xe = (added - tadded).clamp_min(0.0)
        tail = (added - torch.maximum(tadded, torch.full_like(tadded, base.CODE * 0.5))).clamp_min(0.0)
        extra = extra + 2.0 * huber(ae / (0.004 * strength)) + 2.0 * huber(xe / (0.003 * strength)) + huber(tail / base.CODE)
        # Direct anti-harm incentive: gentle everywhere, strong where frozen teacher leaked.
        direct_w = 0.15 + 0.55 * harm_mask
        extra = extra + direct_w * (huber(amp / (0.004 * strength)) + huber(added / (0.003 * strength)))

    return base_term + 0.65 * raw_loss + 0.25 * gain_out + 0.10 * raw_out + clean_zero + harm_zero + extra / len(base.STRENGTHS)


@torch.no_grad()
def hard_pools(pools, m, t, improve):
    return [[a[torch.topk(dual_branch_loss(m, a, t, improve), max(1, len(a) // 4), sorted=False).indices]
             for a in group] for group in pools]


def export(model, fn_name="RunUnifiedNeuralSharpen"):
    def fl(v):
        return f"{float(v):.9f}"

    def vec4(v):
        return "float4(" + ", ".join(fl(x) for x in v) + ")"

    def values(x):
        return x.detach().cpu().numpy()

    lines = [
        "// Decoupled 108-MAC dual-branch HDR sharpening: 9->4->4->1 (56 MACs) + 12->4->1 (52 MACs).",
        "// Shared x8 normalized difference features; zero extra texture fetches.",
        f"float {fn_name}(" + ", ".join("float " + x for x in base.NAMES) + ")",
        "{",
        "    float f1 = avgCrossDiff * 8.0;",
        "    float f2 = avgDiagDiff * 8.0;",
        "    float f3 = maxCrossDiff * 8.0;",
        "    float f4 = minCrossDiff * 8.0;",
        "    float f5 = maxDiagDiff * 8.0;",
        "    float f6 = minDiagDiff * 8.0;",
        "    float f7 = anisoHV * 8.0;",
        "    float f8 = anisoDiag * 8.0;",
    ]
    terms12 = ["centerPQ", "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "peakPQ", "coherence2", "agreement"]
    terms9 = terms12[:9]

    # Branch A: 9->4->4->1 sharpening residual
    for layer, act, name, src_terms in (
        (model.l1, model.a1, "h", terms9),
        (model.l2, model.a2, "s", ["h.x", "h.y", "h.z", "h.w"]),
    ):
        w, b = values(layer.weight), values(layer.bias)
        lines.append(f"    float4 {name} = {vec4(b)};")
        lines.extend(f"    {name} += {term} * {vec4(w[:, i])};" for i, term in enumerate(src_terms))
        lines.append(f"    {name} = max({name}, 0.0) + min({name}, 0.0) * {vec4(values(act.weight))};")
    lines.append(
        f"    float raw = clamp(dot(s, {vec4(values(model.raw.weight)[0])}) + ({fl(values(model.raw.bias)[0])}), -0.5, 0.5);"
    )

    # Branch B: 12->4->1 retention gate
    pw, pb = values(model.prot.weight), values(model.prot.bias)
    lines.append(f"    float4 p = {vec4(pb)};")
    lines.extend(f"    p += {term} * {vec4(pw[:, i])};" for i, term in enumerate(terms12))
    lines.append("    p = max(p, 0.0);")
    lines.append(
        f"    float gain = saturate(dot(p, {vec4(values(model.gain.weight)[0])}) + ({fl(values(model.gain.bias)[0])}));"
    )
    lines.append("    return raw * gain;")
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

    h = prelu(linear(a[:, :9], model.l1), model.a1)
    s = prelu(linear(h, model.l2), model.a2)
    r = linear(s, model.raw)[:, 0].clamp(-0.5, 0.5)
    p = linear(a[:, :12], model.prot).clamp_min(0.0)
    g = linear(p, model.gain)[:, 0].clamp(0.0, 1.0)
    raw, gain = model.heads(a)
    return dict(
        raw=float((r - raw.clamp(-0.5, 0.5)).abs().max()),
        gain=float((g - gain.clamp(0.0, 1.0)).abs().max()),
        output=float((r * g - model(a)).abs().max()),
    )


def self_test():
    torch.manual_seed(42)
    f, t = base.FrozenFast9().eval(), base.FrozenRetention().eval()
    m = DualBranch108()
    for i, scenario in enumerate(SCENARIOS):
        data = base.prev.synthetic_tiles(scenario, 3, TRAIN_SEED + 9000 + i)
        x, y = base.batch(data, slice(None), torch.device("cpu"))
        a = base.training_rows(f, t, x, y)
        if i == 0:
            # Verify exact 0.000 teacher parity at initialization!
            with torch.no_grad():
                raw, gain = m.heads(a)
                assert float((raw.clamp(-0.5, 0.5) - a[:, base.D] / 0.22).abs().max()) < 1e-6
                assert float((gain.clamp(0.0, 1.0) - t(a)).abs().max()) < 1e-6
                assert float((m(a) - a[:, base.T]).abs().max()) < 1e-6
                pe = parity(m, a)
                assert max(pe.values()) < 3e-6, f"export parity failed: {pe}"
                hlsl = export(m)
                assert "RunUnifiedNeuralSharpen" in hlsl
        m.zero_grad(set_to_none=True)
        loss = dual_branch_loss(m, a, t, 0.05, synthetic=(i % 2 == 1)).mean()
        loss.backward()
        assert torch.isfinite(loss)
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    print("DualBranch108 self-test: exact epoch-0 teacher parity, export parity, synthetic teacher-harm masking & gradients passed.", flush=True)


def run_arm(arm_name, seeds, freeze_sharp, pools, synth, val, t, args):
    shortlist = {}
    history = []
    ns = round(args.batch * args.synth_fraction)
    nr = args.batch - ns

    for seed in seeds:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        m = DualBranch108()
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
                loss = (nr * dual_branch_loss(m, a, t, improve, False).mean()
                        + ns * dual_branch_loss(m, s, t, improve, True).mean()) / args.batch
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.5)
                opt.step()
                total += float(loss.detach())
            scheduler.step()
            m.eval()
            with torch.no_grad():
                vl = float(dual_branch_loss(m, val, t, 0.0, False).mean())
            if not math.isfinite(vl):
                raise RuntimeError(f"nonfinite selection loss in {arm_name} seed {seed} epoch {ep + 1}")
            history.append(dict(arm=arm_name, seed=seed, epoch=ep + 1, train_loss=total / args.steps, selection_loss=vl))
            print(f"{NAME} [{arm_name}] seed {seed} epoch {ep + 1}/{args.epochs}: {total / args.steps:.6f} / {vl:.6f}", flush=True)
            state = {k: v.detach().clone() for k, v in m.state_dict().items()}
            rec = (vl, seed, ep + 1, arm_name, state)
            best.append(rec)
            best.sort(key=lambda q: q[0])
            best = best[:2]
            if (ep + 1) in milestones:
                shortlist[f"{arm_name}-s{seed}-e{ep + 1}"] = rec
        for rec in best:
            shortlist[f"{rec[3]}-s{rec[1]}-e{rec[2]}"] = rec
    return shortlist, history


def rank_refined(report, name):
    # First 4 keys match base.rank exactly (real parity, real deficit, synth parity, synth deficit).
    # Among passing models, prefer passing safety_vs_original (analytical baseline) on stress scenes
    # and better combined real + synthetic error reduction instead of minimizing distance to teacher.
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
    p.add_argument("--out", default="dataset/dual_branch_108_results")
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--prot-lr", type=float, default=6e-4)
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
    pools, stats = base.build_pools(directory, train, f, t, args.seed, 3200)
    valp, _ = base.build_pools(directory, selection, f, t, args.seed + 30000, 800)
    val = base.sample(valp, np.random.default_rng(args.seed + 32000), 65536)
    synth, synth_stats = build_synthetic(f, t)

    teacher_model = DualBranch108().eval()
    with torch.no_grad():
        teacher_vl = float(dual_branch_loss(teacher_model, val, t, 0.0, False).mean())

    shortlist = {
        "teacher_baseline": (teacher_vl, 0, 0, "teacher_baseline", {k: v.detach().clone() for k, v in teacher_model.state_dict().items()})
    }
    history = []

    # Arm A: Frozen Fast9 + refined 12->4->1 protection (guaranteed 0.000 raw_rmse)
    s_prot, h_prot = run_arm("prot_only", [args.seed, args.seed + 1], True, pools, synth, val, t, args)
    shortlist.update(s_prot)
    history.extend(h_prot)

    # Arm B: Jointly refined 108-MAC dual-branch (Fast9 low LR + 12->4->1 protection)
    s_joint, h_joint = run_arm("joint_108", [args.seed + 2, args.seed + 3], False, pools, synth, val, t, args)
    shortlist.update(s_joint)
    history.extend(h_joint)

    candidates = {}
    for cname, (_, _, _, _, state) in shortlist.items():
        cm = DualBranch108()
        cm.load_state_dict(state)
        candidates[cname] = cm.eval()

    selection_report = base.evaluate(directory, selection, f, t, candidates, args.seed + 30000, 24)
    ranking = {n: rank_refined(selection_report, n) for n in candidates}
    base_ranking = {n: base.rank(selection_report, n) for n in candidates}

    prot_names = [n for n in candidates if n.startswith("prot_only-")]
    joint_names = [n for n in candidates if n.startswith("joint_108-")]
    trained_names = prot_names + joint_names
    selected = min(trained_names, key=lambda n: ranking[n])
    best_prot = min(prot_names, key=lambda n: ranking[n])
    best_joint = min(joint_names, key=lambda n: ranking[n])

    eval_models = {
        NAME: candidates[selected],
        "best_prot_only": candidates[best_prot],
        "best_joint_108": candidates[best_joint],
    }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model_details = {}
    for label, key_name in ((NAME, selected), ("best_prot_only", best_prot), ("best_joint_108", best_joint)):
        cm = candidates[key_name]
        pe = parity(cm, val)
        if max(pe.values()) > 3e-6:
            raise RuntimeError(f"export parity failed for {label} ({key_name}): {pe}")
        vl, seed, epoch, arm_name, _ = shortlist[key_name]
        with torch.no_grad():
            raw, gain = cm.heads(val)
            heads = dict(
                raw_rmse=float((raw.clamp(-0.5, 0.5) - val[:, base.D] / 0.22).square().mean().sqrt()),
                gain_rmse=float((gain.clamp(0.0, 1.0) - t(val)).square().mean().sqrt()),
            )
        model_details[label] = dict(
            parameters=sum(p.numel() for p in cm.parameters()),
            macs=MACS,
            arm=arm_name,
            seed=seed,
            epoch=epoch,
            selected_checkpoint=key_name,
            selection_rank=list(ranking[key_name]),
            selection_loss=vl,
            export_max_abs_error=max(pe.values()),
            export_head_errors=pe,
            balanced_selection_head_rmse=heads,
        )
        torch.save(dict(arch=NAME, arm=arm_name, checkpoint=key_name, state_dict=cm.state_dict()), out / f"{label}.pt")
        (out / f"{label}.hlsl").write_text(export(cm))

    report = base.evaluate(directory, test, f, t, eval_models, args.seed + 60000, 48)
    legacy = base.evaluate(directory, [e for e in test if e["corpus"] == "legacy_protection"], f, t, eval_models, args.seed + 60000, 48)
    audit = base.evaluate(directory, [], f, t, eval_models, AUDIT_SEED, 192)

    acceptance = {}
    for label, key_name in ((NAME, selected), ("best_prot_only", best_prot), ("best_joint_108", best_joint)):
        checks = base.checks_for(report, label)
        real = [c for c in checks if c["scenario"] == "real"]
        quality = [v for c in real for v in c["quality_regression"].values() if v is not None]
        audit_checks = base.checks_for(audit, label)
        acceptance[label] = dict(
            real_halo_parity=all(c["safety"] for c in real),
            strict_real_halo_parity=all(c["strict_safety"] for c in real),
            exact_real_quality_parity=all(v <= 0.0 for v in quality),
            near_real_quality_parity=all(v <= 0.005 for v in quality),
            all_stress_parity=all(c["safety"] for c in checks if c["scenario"] != "real"),
            independent_stress_parity=all(c["safety"] for c in audit_checks),
            selection_real_near_parity=not ranking[key_name][0],
            checks=checks,
            audit_checks=audit_checks,
        )

    result = dict(
        teacher=base.TEACHER,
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
        best_prot_only=best_prot,
        best_joint_108=best_joint,
        selection_ranking={n: list(k) for n, k in ranking.items()},
        base_selection_ranking={n: list(k) for n, k in base_ranking.items()},
        acceptance=acceptance,
        test=report,
        legacy_test=legacy,
        independent_stress_audit=audit,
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
