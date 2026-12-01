#!/usr/bin/env python3
"""Single-seed feasibility test of partially shared dual-head HDR sharpening.
Same source split, frozen teachers, evaluator and acceptance gates as V2.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
import train_consolidated_sharpen as base
from train_dual_head_sharpen import DualHead as OriginalDualHead

NAME = "partial_dual_head_12x4p2"
MACS = 98

class PartialDualHead(OriginalDualHead):
    def __init__(self):
        # Reproduce original pilot initialization of shared/raw pathway and
        # first four retention weights with the same seed. Add dedicated
        # protection-only units without modifying the original sharpening path.
        super().__init__()
        previous_gain = self.gain
        self.protection = nn.Linear(12, 2)
        self.gain = nn.Linear(6, 1)
        # Seed the two new ReLU units from the frozen retention teacher.
        # Select its largest positive and negative output coefficients.
        # Small initial contributions avoid excessive initial saturation;
        # all weights, including these two units, remain trainable.
        teacher=base.TEACHER
        w2=torch.tensor(teacher["w2"])
        indices=torch.tensor([int(w2.argmax()),int(w2.argmin())])
        with torch.no_grad():
            self.protection.weight.copy_(torch.tensor(teacher["w1"]).T[indices])
            self.protection.bias.copy_(torch.tensor(teacher["b1"])[indices])
            self.gain.weight[:,:4].copy_(previous_gain.weight)
            self.gain.weight[:,4:].copy_(.25*w2[indices].reshape(1,2))
            self.gain.bias.copy_(previous_gain.bias)

    def heads(self,a):
        x=a[:,:12]
        h=self.shared_act(self.shared(x))
        p=self.protection(x).relu()
        return self.raw(self.sharp_act(self.sharp(h))).squeeze(-1),self.gain(torch.cat((h,p),dim=1)).squeeze(-1)


def losses(model, a, retention, improve):
    raw, gain = model.heads(a)
    r,g = raw.clamp(-.5,.5),gain.clamp(0,1)
    target_raw = a[:,base.D]/.22
    with torch.no_grad(): target_gain = retention(a)
    # Supervise both factors explicitly, including near-zero protected edges.
    # Do not let the combined-output loss trade arbitrary gains against residuals.
    raw_loss = ((r-target_raw)/.08).square()
    gain_loss = (g-target_gain).square()
    edge = (a[:,base.CLASS]==6)
    relevant = target_raw.abs().clamp(max=.1)/.1
    head = .65*raw_loss + 1.5*gain_loss*(.25+relevant+2*edge)
    # Penalize saturated logits only when they are outside the target side
    # of the clamp, avoiding dead gain/raw heads without penalizing valid
    # exact teacher saturation or large original Fast9 raw logits.
    gain_out = (gain-g).square()
    raw_out = (raw-r).square()*(target_raw.abs()<.499)
    return base.loss_rows(a,r*g,improve) + head + .25*gain_out + .1*raw_out

@torch.no_grad()
def hard_pools(pools, model, retention, improve):
    return [[a[torch.topk(losses(model,a,retention,improve),max(1,len(a)//4),sorted=False).indices]
             for a in group] for group in pools]

def export(model):
    def fl(v): return f"{float(v):.9f}"
    def vec(v): return "float4("+", ".join(fl(x) for x in v)+")"
    def values(x): return x.detach().cpu().numpy()
    terms=[base.NAMES[0]]+[f"({n} * 8.0)" for n in base.NAMES[1:9]]+base.NAMES[9:]
    lines=["// Shared 12->4 trunk, 4->4->1 sharpening, parallel 12->2 protection, 6->1 retention.",
           "// 98 dense MACs plus activations and one output multiply.",
           "float RunUnifiedNeuralSharpen("+", ".join("float "+x for x in base.NAMES)+")","{"]
    # Compute protection directly from the same 12 normalized input features.
    def vec2(v): return "float2("+", ".join(fl(x) for x in v)+")"
    pw,pb=values(model.protection.weight),values(model.protection.bias)
    lines.append(f"    float2 p = {vec2(pb)};")
    lines.extend(f"    p += {term} * {vec2(pw[:,i])};" for i,term in enumerate(terms))
    lines.append("    p = max(p, 0.0);")
    for layer, act, name in ((model.shared,model.shared_act,"h"),(model.sharp,model.sharp_act,"s")):
        w,b=values(layer.weight),values(layer.bias)
        lines.append(f"    float4 {name} = {vec(b)};")
        lines.extend(f"    {name} += {term} * {vec(w[:,i])};" for i,term in enumerate(terms))
        lines.append(f"    {name} = max({name}, 0.0) + min({name}, 0.0) * {vec(values(act.weight))};")
        terms=[name+"."+c for c in "xyzw"]
    lines.append(f"    float raw = clamp(dot(s, {vec(values(model.raw.weight)[0])}) + ({fl(values(model.raw.bias)[0])}), -0.5, 0.5);")
    gw=values(model.gain.weight)[0]
    lines.append(f"    float gain = saturate(dot(h, {vec(gw[:4])}) + dot(p, {vec2(gw[4:])}) + ({fl(values(model.gain.bias)[0])}));")
    return "\n".join(lines+["    return raw * gain;","}"])+"\n"

@torch.no_grad()
def parity(model,a):
    def rounded(t):
        return torch.from_numpy(np.round(t.detach().numpy().astype(np.float64),9).astype(np.float32))
    def linear(x,l):
        w,b=rounded(l.weight),rounded(l.bias)
        h=b[None,:].expand(len(x),len(b)).clone()
        for i in range(x.shape[1]): h=h+x[:,i:i+1]*w[:,i][None,:]
        return h
    def prelu(x,act):
        return x.clamp_min(0)+x.clamp_max(0)*rounded(act.weight)
    h=prelu(linear(a[:,:12],model.shared),model.shared_act)
    s=prelu(linear(h,model.sharp),model.sharp_act)
    r=linear(s,model.raw)[:,0].clamp(-.5,.5)
    p=linear(a[:,:12],model.protection).relu()
    # HLSL uses separate float4 and float2 dot products.
    gw,gb=rounded(model.gain.weight)[0],rounded(model.gain.bias)[0]
    gh=(h*gw[:4]).sum(1)
    gp=(p*gw[4:]).sum(1)
    g=(gh+gp+gb).clamp(0,1)
    raw,gain=model.heads(a)
    return dict(raw=float((r-raw.clamp(-.5,.5)).abs().max()),
                gain=float((g-gain.clamp(0,1)).abs().max()),
                output=float((r*g-model(a)).abs().max()))

def self_test():
    base.self_test()
    torch.manual_seed(42)
    f,t=base.FrozenFast9(),base.FrozenRetention()
    x=torch.rand(3,18,18)*.65+.15
    y=(x[:,1:-1,1:-1]+.015*torch.randn(3,16,16)).clamp(0,1).unsqueeze(1)
    a=base.training_rows(f,t,x,y)
    m=PartialDualHead()
    assert sum(p.numel() for p in m.parameters())==118
    raw,_=m.heads(a)
    assert torch.allclose(raw.clamp(-.5,.5),a[:,base.D]/.22,atol=3e-6,rtol=0), "Fast9 warm-start mismatch"
    ar=base.training_rows(f,t,x.rot90(1,(-2,-1)),y.rot90(1,(-2,-1)))
    assert torch.allclose(m(a).reshape(3,14,14).rot90(1,(-2,-1)),m(ar).reshape(3,14,14),atol=2e-5,rtol=1e-5)
    loss=losses(m,a,t,.0).mean(); loss.backward()
    assert torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    assert max(parity(m,a).values())<3e-6 and "raw * gain" in export(m)
    # Verify both dedicated units receive gradients and do not alter the raw pathway.
    assert m.protection.weight.grad is not None
    with torch.no_grad():
        raw0,gain0=m.heads(a)
        m.protection.bias.add_(1.)
        raw1,gain1=m.heads(a)
        assert torch.equal(raw0,raw1) and not torch.equal(gain0,gain1)
    print("Partial dual-head self-test: Fast9 warm start, D4, gradients, dedicated path, export passed.",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",default="dataset/consolidated_120")
    p.add_argument("--out",default="dataset/partial_dual_head_results")
    p.add_argument("--epochs",type=int,default=80)
    p.add_argument("--steps",type=int,default=64)
    p.add_argument("--batch",type=int,default=4096)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if args.self_test: self_test(); return
    if min(args.epochs,args.steps,args.batch)<=0: p.error("positive parameters required")
    torch.set_num_threads(min(4,torch.get_num_threads()))
    torch.manual_seed(args.seed); rng=np.random.default_rng(args.seed)
    directory=Path(args.data)
    manifest=json.loads((directory/"manifest.json").read_text())
    train,selection,test=([x for x in manifest["sources"] if x["role"]==role] for role in ("train","selection","test"))
    assert (len(train),len(selection),len(test))==(78,18,24)
    assert len({x["id"] for x in train+selection+test})==120
    f,t=base.FrozenFast9().eval(),base.FrozenRetention().eval()
    pools,stats=base.build_pools(directory,train,f,t,args.seed,3200)
    valp,_=base.build_pools(directory,selection,f,t,args.seed+30000,800)
    val=base.sample(valp,np.random.default_rng(args.seed+32000),65536)
    m=PartialDualHead()
    # Protect the exact Fast9 warm start with a smaller LR for shared/raw layers;
    # the new retention head learns faster, but all parameters are trainable.
    opt=torch.optim.AdamW([{"params":[p for n,p in m.named_parameters() if not n.startswith(("gain.","protection."))],"lr":.001},
                           {"params":list(m.gain.parameters())+list(m.protection.parameters()),"lr":.003}],weight_decay=1e-6)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs,eta_min=.0001)
    history=[]; best=[]; shortlist=[]; hard=None
    for ep in range(args.epochs):
        improve=.20*max(0.,(ep+1-.60*args.epochs)/(.40*args.epochs))
        if ep>=10 and (ep-10)%10==0: hard=hard_pools(pools,m,t,improve)
        total=0.; m.train()
        for _ in range(args.steps):
            hn=args.batch//2 if hard is not None else 0
            a=base.sample(pools,rng,args.batch-hn)
            if hn: a=torch.cat((a,base.sample(hard,rng,hn)))
            loss=losses(m,a,t,improve).mean()
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),2.); opt.step(); total+=float(loss.detach())
        scheduler.step(); m.eval()
        with torch.no_grad(): vl=float(losses(m,val,t,0.).mean())
        if not math.isfinite(vl): raise RuntimeError("nonfinite selection loss")
        history.append(dict(epoch=ep+1,train_loss=total/args.steps,selection_loss=vl))
        print(f"{NAME} seed {args.seed} epoch {ep+1}/{args.epochs}: {total/args.steps:.6f} / {vl:.6f}",flush=True)
        state={k:v.detach().clone() for k,v in m.state_dict().items()}
        best.append((vl,ep+1,state)); best.sort(key=lambda q:q[0]); best=best[:2]
        if ep+1 in (max(1,int(.60*args.epochs)),args.epochs): shortlist.append((vl,ep+1,state))
    unique={ep:(vl,state) for vl,ep,state in best+shortlist}
    candidates={}
    for ep,(vl,state) in unique.items():
        candidate=PartialDualHead(); candidate.load_state_dict(state); candidates[str(ep)]=candidate.eval()
    selection_report=base.evaluate(directory,selection,f,t,candidates,args.seed+30000,24)
    ranking={ep:base.rank(selection_report,ep) for ep in candidates}
    selected=min(candidates,key=lambda ep:ranking[ep])
    m=candidates[selected]; pe=parity(m,val)
    if max(pe.values())>3e-6: raise RuntimeError(f"export parity {pe}")
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    torch.save(dict(arch=NAME,state_dict=m.state_dict()),out/(NAME+".pt"))
    (out/(NAME+".hlsl")).write_text(export(m))
    report=base.evaluate(directory,test,f,t,{NAME:m},args.seed+60000,48)
    legacy=base.evaluate(directory,[e for e in test if e["corpus"]=="legacy_protection"],f,t,{NAME:m},args.seed+60000,48)
    checks=base.checks_for(report,NAME); real=[c for c in checks if c["scenario"]=="real"]
    quality=[v for c in real for v in c["quality_regression"].values() if v is not None]
    acceptance=dict(real_halo_parity=all(c["safety"] for c in real),
        strict_real_halo_parity=all(c["strict_safety"] for c in real),
        exact_real_quality_parity=all(v<=0. for v in quality),
        near_real_quality_parity=all(v<=.005 for v in quality),
        all_stress_parity=all(c["safety"] for c in checks if c["scenario"]!="real"),
        selection_real_near_parity=not ranking[selected][0],checks=checks)
    with torch.no_grad():
        raw,gain=m.heads(val)
        heads=dict(raw_rmse=float((raw.clamp(-.5,.5)-val[:,base.D]/.22).square().mean().sqrt()),
                   gain_rmse=float((gain.clamp(0,1)-t(val)).square().mean().sqrt()))
    details=dict(parameters=sum(p.numel() for p in m.parameters()),macs=MACS,seed=args.seed,epoch=int(selected),
        selection_rank=list(ranking[selected]),selection_loss=unique[int(selected)][0],
        export_max_abs_error=max(pe.values()),export_head_errors=pe,balanced_selection_head_rmse=heads)
    result=dict(teacher=base.TEACHER,frozen_shader_commit=base.WEIGHTS["shader_commit"],
        data_manifest_sha256=hashlib.sha256((directory/"manifest.json").read_bytes()).hexdigest(),
        training_sources=[e["id"] for e in train],selection_sources=[e["id"] for e in selection],
        test_sources=[e["id"] for e in test],training_classes=base.CLASSES,mining_counts=stats,
        synthetic_training_fraction=0.,models={NAME:details},selected_on_selection_only=NAME,
        acceptance={NAME:acceptance},test=report,legacy_test=legacy,selection=selection_report,
        globally_teacher_unseen_verified=False,original_fast9_manifest_available=False,
        config=dict(epochs=args.epochs,seeds=1,steps=args.steps,batch=args.batch,hard_fraction=.5),history=history)
    (out/"validation.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps({k:v for k,v in result.items() if k not in ("history","mining_counts","selection")},indent=2),flush=True)

if __name__=="__main__": main()
