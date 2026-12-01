#!/usr/bin/env python3
"""Quality-first refinement of the 98-MAC partial dual-head network.
Unchanged inference; independent procedural training scenes plus real HDRIs.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import train_consolidated_sharpen as base
import train_partial_dual_head_sharpen as pilot

NAME=pilot.NAME
TRAIN_SEED=910000
AUDIT_SEED=1810000
SCENARIOS=("silhouette","thin_geometry_alias","firefly","fine_texture","smooth_gradient","specular")
SYNTH_WEIGHTS=np.array([.24,.24,.24,.10,.09,.09])
PILOT_MANIFEST="595dd13c4f3daaf97471a479b534b69454b0aa89bacc04cabe47bb7d3e9426f9"

def build_synthetic(f,t):
    groups=[]; stats={}
    for i,scenario in enumerate(SCENARIOS):
        sources=[]; counts=[]
        for j in range(4 if i<3 else 2):
            seed=TRAIN_SEED+i*1000+j
            data=base.prev.synthetic_tiles(scenario,64,seed)
            rows,n=base.mine_source(data,f,t,np.random.default_rng(seed+100),4096)
            sources.append(rows); counts.append(n)
        groups.append([[r[c] for r in sources if r[c] is not None] for c in range(len(base.CLASSES))])
        stats[scenario]=dict(seeds=[TRAIN_SEED+i*1000+j for j in range(len(sources))],tiles=64*len(sources),counts=np.sum(counts,axis=0).tolist())
    print("Synthetic training sources:",json.dumps(stats),flush=True)
    return groups,stats

def sample_synthetic(groups,rng,n):
    return torch.cat([base.sample(group,rng,int(k)) for group,k in zip(groups,rng.multinomial(n,SYNTH_WEIGHTS)) if k])

def huber(x):
    return F.smooth_l1_loss(x,torch.zeros_like(x),reduction="none")

def refined_loss(m,a,t,improve,synthetic=False):
    # Preserve the successful pilot objective and teacher factor supervision.
    loss=pilot.losses(m,a,t,improve)
    raw,log_gain=m.heads(a)
    r=raw.clamp(-.5,.5)*log_gain.clamp(0,1)
    target=a[:,base.T]
    with torch.no_grad(): g_teacher=t(a)
    # Exact teacher-suppressed strong edges: give the learned gain a tiny
    # zero-side margin so rounding cannot leak a correction.
    zero=(a[:,base.CLASS]==6)&(g_teacher<1e-5)
    loss=loss+.5*zero*(log_gain+.015).clamp_min(0).square()
    if not synthetic: return loss
    # Synthetic scenes have known clean references. Penalize both increased
    # reference error and extra neighborhood excursions, independently of
    # the mining class; this includes rare bright impulses and thin wires.
    p,y,lo,hi=[a[:,i] for i in (base.P,base.Y,base.L,base.H)]
    e0=(p-y).abs(); ex0=base.excursion(p,lo,hi)
    extra=0.
    for strength in base.STRENGTHS:
        z=base.output(p,r,strength)
        teacher=base.output(p,target,strength)
        amp=((z-y).abs()-e0).clamp_min(0)
        tamp=((teacher-y).abs()-e0).clamp_min(0)
        added=(base.excursion(z,lo,hi)-ex0).clamp_min(0)
        tadded=(base.excursion(teacher,lo,hi)-ex0).clamp_min(0)
        # Robust penalties in PQ units, plus code-scale tails. Do not
        # sacrifice useful detail just to reduce global RMSE.
        ae=(amp-tamp).clamp_min(0)
        xe=(added-tadded).clamp_min(0)
        tail=(added-torch.maximum(tadded,torch.full_like(tadded,base.CODE*.5))).clamp_min(0)
        extra=extra+2*huber(ae/(.004*strength))+2*huber(xe/(.003*strength))+huber(tail/base.CODE)
        # Small reference-aware incentive to reduce teacher's existing
        # harmful amplification, rather than slavishly imitating it.
        extra=extra+.15*huber(amp/(.004*strength))
    return loss+extra/len(base.STRENGTHS)

@torch.no_grad()
def hard_pools(pools,m,t,improve):
    return [[a[torch.topk(refined_loss(m,a,t,improve),max(1,len(a)//4),sorted=False).indices]
             for a in group] for group in pools]

def self_test():
    pilot.self_test()
    torch.manual_seed(42)
    f,t=base.FrozenFast9(),base.FrozenRetention()
    m=pilot.PartialDualHead()
    for i,scenario in enumerate(SCENARIOS):
        data=base.prev.synthetic_tiles(scenario,3,TRAIN_SEED+9000+i)
        x,y=base.batch(data,slice(None),torch.device("cpu"))
        a=base.training_rows(f,t,x,y)
        m.zero_grad(set_to_none=True)
        loss=refined_loss(m,a,t,0.,True).mean(); loss.backward()
        assert torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    print("Refinement self-test: all six synthetic scenarios, losses and gradients passed.",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",default="dataset/consolidated_120")
    p.add_argument("--out",default="dataset/partial_dual_refined_results")
    p.add_argument("--pilot",type=Path)
    p.add_argument("--epochs",type=int,default=240)
    p.add_argument("--steps",type=int,default=128)
    p.add_argument("--batch",type=int,default=4096)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if args.self_test: self_test(); return
    if not args.pilot or min(args.epochs,args.steps,args.batch)<1: p.error("pilot and positive training parameters required")
    torch.set_num_threads(min(4,torch.get_num_threads()))
    directory=Path(args.data)
    manifest_bytes=(directory/"manifest.json").read_bytes()
    manifest=json.loads(manifest_bytes)
    manifest_sha=hashlib.sha256(manifest_bytes).hexdigest()
    if manifest_sha!=PILOT_MANIFEST: raise RuntimeError("Pilot corpus manifest mismatch")
    train,selection,test=([x for x in manifest["sources"] if x["role"]==role] for role in ("train","selection","test"))
    assert (len(train),len(selection),len(test))==(78,18,24)
    assert len({x["id"] for x in train+selection+test})==120
    checkpoint=torch.load(args.pilot,map_location="cpu",weights_only=True)
    assert checkpoint["arch"]==NAME
    pilot_state=checkpoint["state_dict"]
    f,t=base.FrozenFast9().eval(),base.FrozenRetention().eval()
    pools,stats=base.build_pools(directory,train,f,t,args.seed,3200)
    valp,_=base.build_pools(directory,selection,f,t,args.seed+30000,800)
    val=base.sample(valp,np.random.default_rng(args.seed+32000),65536)
    synth,synth_stats=build_synthetic(f,t)
    history=[]; shortlist={}
    orig=pilot.PartialDualHead(); orig.load_state_dict(pilot_state); orig.eval()
    with torch.no_grad(): orig_v=float(refined_loss(orig,val,t,0.).mean())
    shortlist["pilot"]=(orig_v,42,80,"unchanged_pilot",pilot_state)
    ns=round(args.batch*.20); nr=args.batch-ns
    for si in range(3):
        seed=args.seed+si; torch.manual_seed(seed); rng=np.random.default_rng(seed)
        m=pilot.PartialDualHead()
        warm=si<2
        if warm: m.load_state_dict(pilot_state)
        init="pilot_warm_start" if warm else "teacher_initialization"
        lr=.0004 if warm else .001
        opt=torch.optim.AdamW([{"params":[p for n,p in m.named_parameters() if not n.startswith(("gain.","protection."))],"lr":lr},
                               {"params":list(m.gain.parameters())+list(m.protection.parameters()),"lr":3*lr}],weight_decay=1e-6)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs,eta_min=.00005)
        hard=None; best=[]
        for ep in range(args.epochs):
            # Smaller reference fine-tuning than the pilot; quality parity first.
            improve=.10*max(0.,(ep+1-.60*args.epochs)/(.40*args.epochs))
            if ep>=10 and (ep-10)%10==0: hard=hard_pools(pools,m,t,improve)
            total=0.; m.train()
            for _ in range(args.steps):
                hn=nr//2 if hard is not None else 0
                a=base.sample(pools,rng,nr-hn)
                if hn: a=torch.cat((a,base.sample(hard,rng,hn)))
                s=sample_synthetic(synth,rng,ns)
                # Same total batch size; independently weighted real/synthetic
                # terms so the targeted stress loss cannot replace real HDRIs.
                loss=(nr*refined_loss(m,a,t,improve).mean()+ns*refined_loss(m,s,t,improve,True).mean())/args.batch
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),2.); opt.step(); total+=float(loss.detach())
            scheduler.step(); m.eval()
            with torch.no_grad(): vl=float(refined_loss(m,val,t,0.).mean())
            if not math.isfinite(vl): raise RuntimeError("nonfinite selection loss")
            history.append(dict(seed=seed,initialization=init,epoch=ep+1,train_loss=total/args.steps,selection_loss=vl))
            print(f"{NAME} {init} seed {seed} epoch {ep+1}/{args.epochs}: {total/args.steps:.6f} / {vl:.6f}",flush=True)
            state={k:v.detach().clone() for k,v in m.state_dict().items()}
            rec=(vl,seed,ep+1,init,state)
            best.append(rec); best.sort(key=lambda q:q[0]); best=best[:2]
            if ep+1 in (max(1,args.epochs//3),max(1,2*args.epochs//3),args.epochs):
                shortlist[f"{seed}-{ep+1}"]=rec
        for rec in best: shortlist[f"{rec[1]}-{rec[2]}"]=rec
    # Full natural-distribution and stress selection. The unchanged pilot
    # competes using the same gates; if it wins, report no improvement.
    candidates={}
    for name,(_,_,_,_,state) in shortlist.items():
        m=pilot.PartialDualHead(); m.load_state_dict(state); candidates[name]=m.eval()
    selection_report=base.evaluate(directory,selection,f,t,candidates,args.seed+30000,24)
    ranking={n:base.rank(selection_report,n) for n in candidates}
    selected=min(candidates,key=lambda n:ranking[n])
    m=candidates[selected]; vl,seed,epoch,init,_=shortlist[selected]
    pe=pilot.parity(m,val)
    if max(pe.values())>3e-6: raise RuntimeError(f"export parity {pe}")
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    torch.save(dict(arch=NAME,state_dict=m.state_dict()),out/(NAME+".pt"))
    (out/(NAME+".hlsl")).write_text(pilot.export(m))
    report=base.evaluate(directory,test,f,t,{NAME:m,"pilot":orig},args.seed+60000,48)
    legacy=base.evaluate(directory,[e for e in test if e["corpus"]=="legacy_protection"],f,t,{NAME:m,"pilot":orig},args.seed+60000,48)
    # Additional independently seeded audit, never used for training or ranking.
    audit=base.evaluate(directory,[],f,t,{NAME:m,"pilot":orig},AUDIT_SEED,192)
    checks=base.checks_for(report,NAME); real=[c for c in checks if c["scenario"]=="real"]
    quality=[v for c in real for v in c["quality_regression"].values() if v is not None]
    audit_checks=base.checks_for(audit,NAME)
    acceptance=dict(real_halo_parity=all(c["safety"] for c in real),
        strict_real_halo_parity=all(c["strict_safety"] for c in real),
        exact_real_quality_parity=all(v<=0. for v in quality),
        near_real_quality_parity=all(v<=.005 for v in quality),
        all_stress_parity=all(c["safety"] for c in checks if c["scenario"]!="real"),
        independent_stress_parity=all(c["safety"] for c in audit_checks),
        selection_real_near_parity=not ranking[selected][0],checks=checks,audit_checks=audit_checks)
    with torch.no_grad():
        raw,gain=m.heads(val)
        heads=dict(raw_rmse=float((raw.clamp(-.5,.5)-val[:,base.D]/.22).square().mean().sqrt()),
                   gain_rmse=float((gain.clamp(0,1)-t(val)).square().mean().sqrt()))
    details=dict(parameters=sum(p.numel() for p in m.parameters()),macs=pilot.MACS,seed=seed,epoch=epoch,
        initialization=init,selected_checkpoint=selected,selection_rank=list(ranking[selected]),selection_loss=vl,
        export_max_abs_error=max(pe.values()),export_head_errors=pe,balanced_selection_head_rmse=heads)
    result=dict(teacher=base.TEACHER,frozen_shader_commit=base.WEIGHTS["shader_commit"],
        data_manifest_sha256=manifest_sha,pilot_run=46728118547,
        pilot_checkpoint_sha256=hashlib.sha256(args.pilot.read_bytes()).hexdigest(),
        training_sources=[e["id"] for e in train],selection_sources=[e["id"] for e in selection],
        test_sources=[e["id"] for e in test],training_classes=base.CLASSES,mining_counts=stats,
        synthetic_training_fraction=ns/args.batch,synthetic_training_sources=synth_stats,
        models={NAME:details},selected_on_selection_only=selected,selection_ranking={n:list(k) for n,k in ranking.items()},
        acceptance={NAME:acceptance},test=report,legacy_test=legacy,independent_stress_audit=audit,selection=selection_report,
        globally_teacher_unseen_verified=False,original_fast9_manifest_available=False,
        real_test_set_reused_for_experiment_comparison=True,
        config=dict(epochs=args.epochs,seeds=3,steps=args.steps,batch=args.batch,hard_fraction_real=.5,
                    synthetic_fraction=ns/args.batch,synthetic_seed=TRAIN_SEED,audit_seed=AUDIT_SEED),history=history)
    (out/"validation.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps({k:v for k,v in result.items() if k not in ("history","mining_counts","selection","synthetic_training_sources")},indent=2),flush=True)

if __name__=="__main__": main()
