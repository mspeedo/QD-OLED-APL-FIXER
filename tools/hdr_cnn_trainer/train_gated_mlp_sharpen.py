#!/usr/bin/env python3
"""Single-seed feasibility test of three-channel gated MLP HDR sharpening.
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

NAME = "gated_mlp_12x3"
MACS = 75

class GatedMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.signal = nn.Linear(12, 3)
        self.signal_act = nn.PReLU(3)
        self.gate = nn.Linear(12, 3)
        # Bias-free projection: all gates closed means exactly zero correction.
        self.proj = nn.Linear(3, 1, bias=False)
        with torch.no_grad():
            self.signal.weight.mul_(.5)
            self.signal.bias.zero_()
            self.gate.weight.uniform_(-.05,.05)
            self.gate.bias.fill_(.75)
            self.proj.weight.uniform_(-.5,.5)

    def channels(self,a):
        x=a[:,:12]
        return self.signal_act(self.signal(x)),self.gate(x)

    def logits(self,a):
        signal,gate=self.channels(a)
        return self.proj(signal*gate.clamp(0,1)).squeeze(-1)

    def forward(self,a):
        return self.logits(a).clamp(-.5,.5)

def losses(model,a,retention,improve):
    signal,gate=model.channels(a)
    g=gate.clamp(0,1)
    logits=model.proj(signal*g).squeeze(-1)
    # Identical V2 output-space loss. Modest auxiliary raw supervision anchors
    # the ungated sum to Fast9, without forcing individual gates to agree.
    raw=model.proj(signal).squeeze(-1).clamp(-.5,.5)
    raw_loss=((raw-a[:,base.D]/.22)/.08).square()
    return base.loss_rows(a,logits,improve)+.25*raw_loss+.10*(gate-g).square().mean(1)

@torch.no_grad()
def hard_pools(pools, model, retention, improve):
    return [[a[torch.topk(losses(model,a,retention,improve),max(1,len(a)//4),sorted=False).indices]
             for a in group] for group in pools]

def export(model):
    def fl(v): return f"{float(v):.9f}"
    def vec(v): return "float3("+", ".join(fl(x) for x in v)+")"
    def values(x): return x.detach().cpu().numpy()
    terms=[base.NAMES[0]]+[f"({n} * 8.0)" for n in base.NAMES[1:9]]+base.NAMES[9:]
    lines=["// Three independent learned gated channels; no extra texture taps.",
           "// 75 dense MACs plus PReLU, three multiplies and clamps.",
           "float RunUnifiedNeuralSharpen("+", ".join("float "+x for x in base.NAMES)+")","{"]
    for layer,name in ((model.signal,"s"),(model.gate,"g")):
        w,b=values(layer.weight),values(layer.bias)
        lines.append(f"    float3 {name} = {vec(b)};")
        lines.extend(f"    {name} += {term} * {vec(w[:,i])};" for i,term in enumerate(terms))
    lines.append(f"    s = max(s, 0.0) + min(s, 0.0) * {vec(values(model.signal_act.weight))};")
    lines.append("    g = saturate(g);")
    lines.append(f"    return clamp(dot(s * g, {vec(values(model.proj.weight)[0])}), -0.5, 0.5);")
    return "\n".join(lines+["}"])+"\n"

@torch.no_grad()
def parity(model,a):
    def rounded(t):
        return torch.from_numpy(np.round(t.detach().numpy().astype(np.float64),9).astype(np.float32))
    def linear(x,l):
        w=rounded(l.weight)
        h=rounded(l.bias)[None,:].expand(len(x),len(w)).clone() if l.bias is not None else x.new_zeros((len(x),len(w)))
        for i in range(x.shape[1]): h=h+x[:,i:i+1]*w[:,i][None,:]
        return h
    s=linear(a[:,:12],model.signal)
    s=s.clamp_min(0)+s.clamp_max(0)*rounded(model.signal_act.weight)
    g=linear(a[:,:12],model.gate).clamp(0,1)
    r=linear(s*g,model.proj)[:,0].clamp(-.5,.5)
    signal,gate=model.channels(a)
    return dict(signal=float((s-signal).abs().max()),gate=float((g-gate.clamp(0,1)).abs().max()),
                output=float((r-model(a)).abs().max()))

def self_test():
    base.self_test()
    torch.manual_seed(42)
    f,t=base.FrozenFast9(),base.FrozenRetention()
    x=torch.rand(3,18,18)*.65+.15
    y=(x[:,1:-1,1:-1]+.015*torch.randn(3,16,16)).clamp(0,1).unsqueeze(1)
    a=base.training_rows(f,t,x,y)
    m=GatedMLP()
    assert sum(p.numel() for p in m.parameters())==84
    ar=base.training_rows(f,t,x.rot90(1,(-2,-1)),y.rot90(1,(-2,-1)))
    assert torch.allclose(m(a).reshape(3,14,14).rot90(1,(-2,-1)),m(ar).reshape(3,14,14),atol=2e-5,rtol=1e-5)
    loss=losses(m,a,t,.0).mean(); loss.backward()
    assert torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    assert max(parity(m,a).values())<3e-6 and "dot(s * g" in export(m)
    with torch.no_grad():
        m.gate.weight.zero_(); m.gate.bias.fill_(-1.)
        assert torch.count_nonzero(m(a))==0
    print("Gated MLP self-test: D4, gradients, closed-gate zero, export passed.",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",default="dataset/consolidated_120")
    p.add_argument("--out",default="dataset/gated_mlp_results")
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
    m=GatedMLP()
    opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=1e-6)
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
        candidate=GatedMLP(); candidate.load_state_dict(state); candidates[str(ep)]=candidate.eval()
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
        signal,gate=m.channels(val); g=gate.clamp(0,1)
        raw=m.proj(signal).squeeze(-1).clamp(-.5,.5)
        diagnostics=dict(raw_rmse=float((raw-val[:,base.D]/.22).square().mean().sqrt()),
            gate_mean=g.mean(0).tolist(),gate_std=g.std(0).tolist(),
            gate_closed_fraction=(g==0).float().mean(0).tolist(),
            gate_open_fraction=(g==1).float().mean(0).tolist())
    details=dict(parameters=sum(p.numel() for p in m.parameters()),macs=MACS,seed=args.seed,epoch=int(selected),
        selection_rank=list(ranking[selected]),selection_loss=unique[int(selected)][0],
        export_max_abs_error=max(pe.values()),export_channel_errors=pe,balanced_selection_channel_diagnostics=diagnostics)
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
