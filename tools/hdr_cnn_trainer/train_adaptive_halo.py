#!/usr/bin/env python3
"""Train only the 15-parameter HDR anti-halo mask; never update Fast9."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from adaptive_halo_runtime import (AdaptiveMask,FrozenFast9,WEIGHTS,prepare,mask_for,output,
                                   export_hlsl,export_parity,smoothstep)

def read_split(directory,manifest,split):
    xs,ys=[],[]
    seen=set()
    tile=int(manifest["config"]["tile_size"])
    for entry in manifest["sources"]:
        if entry["split"]!=split: continue
        key=entry["id"]
        if key in seen: raise ValueError(f"Duplicate source {key}")
        seen.add(key)
        with np.load(directory/entry["shard"],allow_pickle=False) as d:
            if str(d["source_id"])!=key or str(d["split"])!=split:
                raise ValueError("Shard source/split mismatch")
            x,y=d["blur_u16"],d["gt_u16"]
            if x.dtype!=np.uint16 or y.dtype!=np.uint16 or x.shape!=(entry["tiles"],tile+2,tile+2) or y.shape!=(entry["tiles"],tile,tile):
                raise ValueError("Shard shape or type mismatch")
            xs.append(x); ys.append(y)
    if not xs: raise ValueError(f"No {split} tiles")
    return np.concatenate(xs),np.concatenate(ys),seen

def batch(dataset,idx,device):
    x,y=dataset
    a=torch.from_numpy(x[idx].astype(np.float32)).to(device).mul_(1/65535)
    b=torch.from_numpy(y[idx].astype(np.float32)).to(device).mul_(1/65535).unsqueeze(1)
    return a,b

def gt_bounds(y):
    pad=F.pad(y,(1,1,1,1),mode="replicate")
    return -F.max_pool2d(-pad,3,1),F.max_pool2d(pad,3,1)

def excursion(z,lo,hi):
    return (lo-z).clamp_min(0)+(z-hi).clamp_min(0)

def grad_error(z,y):
    err=z-y
    return (err[:,:,:,1:]-err[:,:,:,:-1]).square().mean()+(err[:,:,1:,:]-err[:,:,:-1,:]).square().mean()

def loss_fn(q,y,z):
    # Evaluate reconstruction, not mask imitation. Active bright edges
    # are weighted more than unaffected dark/flat samples.
    active=q["gate"]>0
    weight=1+3*q["gate"]
    pixel=((z-y).square()*weight).mean()
    grad=grad_error(z,y)
    lo,hi=gt_bounds(y)
    bright=smoothstep(.45,.65,q["hi"])
    directional=q["coh"]*q["agr"]
    # Ground-truth neighborhood bounds; ignore padded outer tile pixels.
    halo=(excursion(z,lo,hi).square()*bright*directional)[:,:,1:-1,1:-1].mean()
    # Do not reward simply suppressing a correction which is genuinely
    # useful. A soft hinge only where the unprotected residual reduces
    # reference error and stays within the ground-truth neighborhood.
    unprotected=output(q,torch.zeros_like(q["gate"]))
    beneficial=((unprotected-y).abs()<(q["p"]-y).abs())&(excursion(unprotected,lo,hi)<.001)&active
    need=(unprotected-y).abs()
    preserve=(((z-y).abs()-need).clamp_min(0).square()*beneficial)[:,:,1:-1,1:-1].mean()
    return (pixel+.35*grad+1.5*halo+.5*preserve)*2500

@torch.no_grad()
def evaluate(model,frozen,dataset,device,batch_size,intensities,extra_models=None,mask_builders=None):
    n=len(dataset[0]); reports={}; extra_models=extra_models or {}; mask_builders=mask_builders or {}
    for intensity in intensities:
        acc={k:dict(n=0,sse=0.,grad=0.,gradn=0,halo=0.,halon=0,benefit_error=0.,benefit_n=0,mask=0.,active_n=0,
                    bright_sse=0.,bright_n=0,edge_sse=0.,edge_n=0,added_halo=0.,added_tail=0,halo_tail=0,broad_added=0.,broad_tail=0,broad_n=0) for k in dict.fromkeys(("input","unprotected","fixed","adaptive",*extra_models,*mask_builders))}
        total_loss=0.
        for start in range(0,n,batch_size):
            x,y=batch(dataset,slice(start,min(n,start+batch_size)),device)
            q=prepare(frozen,x,intensity)
            zero=torch.zeros_like(q["gate"])
            masks={"input":zero,"unprotected":zero,"fixed":q["baseline"]}
            if "adaptive" not in mask_builders: masks["adaptive"]=mask_for(model,q)
            masks.update({k:mask_for(m,q) for k,m in extra_models.items()})
            masks.update({k:builder(q) for k,builder in mask_builders.items()})
            outputs={k:output(q,m) for k,m in masks.items()}
            outputs["input"]=q["p"]
            lo,hi=gt_bounds(y)
            active=q["gate"]>0
            bright=(q["hi"]>.65)&(q["r"]>.008)
            edges=bright&(q["coh"]>.85)&(q["agr"]>.90)
            interior=(slice(None),slice(None),slice(1,-1),slice(1,-1))
            broad=((q["hi"]>.45)&(q["r"]>.008)&(q["coh"]>.65)&(q["agr"]>.70))[interior]
            safe=(outputs["unprotected"]-y).abs()<(q["p"]-y).abs()
            useful=safe&(excursion(outputs["unprotected"],lo,hi)<.001)&active
            total_loss+=float(loss_fn(q,y,outputs["adaptive"]))*len(x)
            for k,z in outputs.items():
                a=acc[k]; e=z-y; ex=excursion(z,lo,hi)[interior]; ed=edges[interior]
                a["n"]+=e.numel(); a["sse"]+=float(e.square().sum())
                dx=e[:,:,:,1:]-e[:,:,:,:-1]; dy=e[:,:,1:,:]-e[:,:,:-1,:]
                a["grad"]+=float(dx.square().sum()+dy.square().sum()); a["gradn"]+=dx.numel()+dy.numel()
                a["halo"]+=float((ex*ed).sum()); a["halon"]+=int(ed.sum())
                added=(ex-excursion(q["p"],lo,hi)[interior]).clamp_min(0)
                a["added_halo"]+=float((added*ed).sum()); a["added_tail"]+=int(((added>1/1023)&ed).sum()); a["halo_tail"]+=int(((ex>1/1023)&ed).sum())
                a["broad_added"]+=float((added*broad).sum()); a["broad_tail"]+=int(((added>1/1023)&broad).sum()); a["broad_n"]+=int(broad.sum())
                u=useful[interior]; a["benefit_error"]+=float((e[interior].abs()*u).sum()); a["benefit_n"]+=int(u.sum())
                a["mask"]+=float(masks[k].sum()); a["active_n"]+=int(active.sum())
                a["bright_sse"]+=float((e.square()*bright).sum()); a["bright_n"]+=int(bright.sum())
                a["edge_sse"]+=float((e.square()*edges).sum()); a["edge_n"]+=int(edges.sum())
        report={}
        def mean(v,n): return v/n if n else None
        def rmse(v,n): return math.sqrt(v/n) if n else None
        for k,a in acc.items():
            report[k]={"pq_rmse":rmse(a["sse"],a["n"]),"gradient_rmse":rmse(a["grad"],a["gradn"]),
                "bright_pq_rmse":rmse(a["bright_sse"],a["bright_n"]),"bright_edge_pq_rmse":rmse(a["edge_sse"],a["edge_n"]),
                "bright_edge_excursion_mean":mean(a["halo"],a["halon"]),"bright_edge_count":a["halon"],
                "added_bright_edge_excursion_mean":mean(a["added_halo"],a["halon"]),
                "added_bright_edge_excursion_fraction_gt_1code":mean(a["added_tail"],a["halon"]),
                "bright_edge_excursion_fraction_gt_1code":mean(a["halo_tail"],a["halon"]),
                "broad_edge_count":a["broad_n"],"added_broad_edge_excursion_mean":mean(a["broad_added"],a["broad_n"]),
                "added_broad_edge_excursion_fraction_gt_1code":mean(a["broad_tail"],a["broad_n"]),
                "useful_correction_mae":mean(a["benefit_error"],a["benefit_n"]),"useful_pixel_count":a["benefit_n"],
                "mean_active_mask":mean(a["mask"],a["active_n"])}
        reports[str(intensity)]={"loss":total_loss/n,"pixels":acc["fixed"]["n"],"models":report}
    return reports

def print_report(report):
    for strength,r in report.items():
        print(f"\nIntensity {strength} | {r['pixels']:,} held-out pixels")
        for k,m in r["models"].items():
            def fmt(v): return "n/a" if v is None else f"{v:.7f}"
            print(f"  {k:12s} PQ RMSE={fmt(m['pq_rmse'])} gradient={fmt(m['gradient_rmse'])} bright-edge excursion={fmt(m['bright_edge_excursion_mean'])} useful MAE={fmt(m['useful_correction_mae'])} mask={fmt(m['mean_active_mask'])}")

def self_test():
    torch.manual_seed(7)
    frozen=FrozenFast9()
    x=torch.rand(3,18,18)*.55+.25
    # Independent ordered Fast9 HLSL expression, compare before protection.
    from train_hdr_cnn import extract_d4_features_2d
    f,*_=extract_d4_features_2d(x)
    h=frozen.b1[None,:,None,None].expand(len(x),4,16,16).clone()
    for i in range(9): h=h+f[:,i:i+1]*frozen.w1[i][None,:,None,None]
    h=torch.where(h>=0,h,h*frozen.a1[None,:,None,None])
    l=frozen.b2[None,:,None,None].expand_as(h).clone()
    for i in range(4): l=l+h[:,i:i+1]*frozen.w2[i][None,:,None,None]
    l=torch.where(l>=0,l,l*frozen.a2[None,:,None,None])
    v=l*frozen.w3[None,:,None,None]
    independent=frozen.b3+(v[:,0:1]+v[:,1:2])+(v[:,2:3]+v[:,3:4])
    assert torch.allclose(independent,frozen(f),atol=2e-6,rtol=1e-5)
    assert sum(p.numel() for p in frozen.parameters())==0
    q=prepare(frozen,x,1.)
    rot=prepare(frozen,x.rot90(1,(-2,-1)),1.)
    for k in ("coh","agr","gate","baseline","d","features"):
        assert torch.allclose(q[k].rot90(1,(-2,-1)),rot[k],atol=2e-5,rtol=1e-5),k
    model=AdaptiveMask()
    assert sum(p.numel() for p in model.parameters())==15
    assert export_parity(model,q["features"])<2e-6
    m=mask_for(model,q)
    assert (m>=0).all() and (m<=1).all()
    assert (m>=q["floor"]*q["gate"]-1e-7).all()
    z=output(q,m)
    assert torch.isfinite(z).all() and (z>=0).all() and (z<=1).all()
    assert ((z-q["p"]).abs() <= (output(q,torch.zeros_like(m))-q["p"]).abs()+1e-6).all()
    y=x[:,1:-1,1:-1].unsqueeze(1)
    loss=loss_fn(q,y,z); loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    black=prepare(frozen,torch.zeros(1,18,18),1.)
    assert output(black,mask_for(model,black)).abs().max()==0
    # Clear neutral bright step must retain full fixed protection where gate=1.
    step=torch.full((1,18,18),.35); step[:,:,9:]=.78
    edge=prepare(frozen,step,1.)
    assert (edge["floor"]>0.999).any()
    assert torch.allclose(mask_for(model,edge)[edge["floor"]>.999],edge["baseline"][edge["floor"]>.999],atol=1e-6)
    # End-to-end optimization/export/report on tiny synthetic data is only a smoke test.
    data=(np.rint(x.numpy()*65535).astype(np.uint16),np.rint(y[:,0].numpy()*65535).astype(np.uint16))
    report=evaluate(model,frozen,data,torch.device("cpu"),2,(1.,))
    assert math.isfinite(report["1.0"]["loss"])
    assert "RunAdaptiveAntiHaloMask" in export_hlsl(model)
    print("Frozen Fast9 parity, D4 symmetry, safety bounds, gradients, export and evaluator self-tests passed.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",default="dataset/adaptive_halo")
    p.add_argument("--out",default="dataset/adaptive_halo_results")
    p.add_argument("--epochs",type=int,default=30)
    p.add_argument("--seeds",type=int,default=3)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--tiles-per-epoch",type=int,default=1024)
    p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--lr",type=float,default=.003)
    p.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if args.self_test: self_test(); return
    if min(args.epochs,args.seeds,args.tiles_per_epoch,args.batch_size)<=0 or args.lr<=0: p.error("Positive training parameters required")
    device=torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device=="auto" else args.device)
    if device.type=="cuda":
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    else: torch.set_num_threads(min(8,torch.get_num_threads()))
    print("Device:",device,torch.cuda.get_device_name(0) if device.type=="cuda" else "")
    directory=Path(args.data); manifest=json.loads((directory/"manifest.json").read_text())
    tr_x,tr_y,tr_ids=read_split(directory,manifest,"train")
    va_x,va_y,va_ids=read_split(directory,manifest,"val")
    if tr_ids&va_ids: raise ValueError("HDRI source leakage")
    train=(tr_x,tr_y); val=(va_x,va_y)
    print(f"{len(tr_ids)} training / {len(va_ids)} validation HDRIs | {len(tr_x):,}/{len(va_x):,} tiles")
    frozen=FrozenFast9().to(device).eval()
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    best=float("inf"); best_state=None; history=[]
    # Validation subset for seed/epoch selection, deterministic and separate
    # by source; final evaluation covers every held-out tile.
    sel=np.random.default_rng(args.seed+1000).choice(len(va_x),min(512,len(va_x)),replace=False)
    subset=(va_x[sel],va_y[sel])
    for si in range(args.seeds):
        seed=args.seed+si; torch.manual_seed(seed); rng=np.random.default_rng(seed)
        model=AdaptiveMask().to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs,eta_min=args.lr*.1)
        for ep in range(args.epochs):
            model.train(); perm=rng.permutation(len(tr_x))[:min(len(tr_x),args.tiles_per_epoch)]
            run=0.
            for start in range(0,len(perm),args.batch_size):
                idx=perm[start:start+args.batch_size]; x,y=batch(train,idx,device)
                # Strength variation makes the risk feature useful; nominal 1.0 remains common.
                intensity=float(rng.choice([.5,.75,1.,1.,1.,1.25,1.5]))
                q=prepare(frozen,x,intensity); z=output(q,mask_for(model,q))
                loss=loss_fn(q,y,z)
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
                opt.step(); run+=float(loss.detach())*len(idx)
            scheduler.step(); model.eval()
            report=evaluate(model,frozen,subset,device,args.batch_size,(1.,))
            score=report["1.0"]["loss"]
            history.append({"seed":seed,"epoch":ep+1,"train_loss":run/len(perm),"validation_loss":score})
            print(f"seed {seed} epoch {ep+1:02d}/{args.epochs} train={run/len(perm):.6f} val={score:.6f}",flush=True)
            if score<best:
                best=score; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                torch.save(best_state,out/"adaptive_mask.pt")
    if best_state is None: raise RuntimeError("No finite checkpoint selected")
    model=AdaptiveMask().to(device); model.load_state_dict(best_state); model.eval()
    report=evaluate(model,frozen,val,device,args.batch_size,(.5,1.,1.5))
    with torch.no_grad():
        x,_=batch(val,slice(0,min(len(va_x),args.batch_size)),device)
        parity=export_parity(model,prepare(frozen,x,1.)["features"])
    if parity>2e-6: raise RuntimeError(f"HLSL decimal export parity failed: {parity}")
    hlsl=export_hlsl(model)
    (out/"exported_adaptive_mask_hlsl.txt").write_text(hlsl,encoding="utf-8")
    (out/"validation.json").write_text(json.dumps({"frozen_shader_commit":WEIGHTS["shader_commit"],"frozen_shader_blob":WEIGHTS["shader_blob"],
        "train_sources":sorted(tr_ids),"validation_sources":sorted(va_ids),
        "data_manifest_sha256":hashlib.sha256((directory/"manifest.json").read_bytes()).hexdigest(),
        "parameters":15,"macs":12,"export_max_abs_error":parity,"history":history,"validation":report},indent=2,allow_nan=False),encoding="utf-8")
    print_report(report)
    print(f"\nExport parity max abs error: {parity:.3g}")
    print(f"Outputs: {out} (weights, HLSL and held-out validation report)")
if __name__=="__main__":
    main()
