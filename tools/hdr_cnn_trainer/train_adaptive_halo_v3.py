#!/usr/bin/env python3
"""V3: safe correction intervals, source-balanced mining, 7->2->1 controller."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from adaptive_halo_runtime import FrozenFast9,AdaptiveMask,WEIGHTS,prepare,output,smoothstep
from train_adaptive_halo import read_split,batch,gt_bounds,excursion,evaluate,print_report
from train_adaptive_halo_v2 import v1_model

# Features: existing five + residual magnitude + center position measured
# toward the sign of the proposed correction (1 = already at outward bound).
# Flat row layout: seven features plus runtime values/teacher labels.
P,D,B,G,S,Y,L,H,FIX,SAFE,LOW,HIGH,OPT,SPAN,CLASS=range(7,22)
NAMES=("unsafe_edge","unsafe_texture","safe_useful_edge","safe_useful_texture",
       "safe_partial","harmful_correction","near_safety_boundary")
WEIGHT=np.array([.25,.12,.17,.17,.12,.10,.07])
CODE=1/1023
# Strict limits relative to fixed protection on the complete held-out set.
# Numerical tolerance only, not a percent of potentially large baseline error.
MEAN_TOL=1e-8
TAIL_TOL=1e-12

def features_and_floor(q):
    position=((q["p"]-(q["hi"]-q["r"]))/q["r"].clamp_min(1e-7)).clamp(0,1)
    outward=torch.where(q["d"]>=0,position,1-position)
    magnitude=(q["d"].abs()*32).clamp(0,1)
    f=torch.cat((q["features"],magnitude,outward),1)
    # Continuous guard reaches exact current directional protection
    # throughout the established strong-edge evaluation category.
    # Unlike V1/V2, the network cannot weaken these unmistakable edges.
    fixed_direction=smoothstep(.45,.85,q["coh"])*smoothstep(.65,.90,q["agr"])
    preserve=smoothstep(.72,.85,q["coh"])*smoothstep(.80,.90,q["agr"])
    floor=torch.maximum(q["floor"],fixed_direction*preserve)
    return f,floor

class MaskV3(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1=nn.Conv2d(7,2,1); self.fc2=nn.Conv2d(2,1,1)
        nn.init.uniform_(self.fc1.weight,-.35,.35)
        nn.init.constant_(self.fc1.bias,.4)
        nn.init.uniform_(self.fc2.weight,-.2,.2)
        nn.init.constant_(self.fc2.bias,.7)
    def forward(self,f):
        return self.fc2(self.fc1(f).relu()).clamp(0,1)

def predict(model,x):
    return F.linear(F.relu(F.linear(x,model.fc1.weight[:,:,0,0],model.fc1.bias)),
                    model.fc2.weight[:,:,0,0],model.fc2.bias).squeeze(1).clamp(0,1)

def runtime_mask(model,q,offset=0.):
    f,floor=features_and_floor(q)
    return torch.maximum((model(f)+offset).clamp(0,1),floor)*q["gate"]

def constant_mask(value,q):
    _,floor=features_and_floor(q)
    return torch.maximum(torch.full_like(floor,value),floor)*q["gate"]

def flat_output(a,m):
    delta=(a[:,D]+m*(a[:,B]-a[:,D]))*(1-m)
    guard=torch.where(delta>0,(a[:,P]*32).clamp(0,1),torch.ones_like(delta))
    return (a[:,P]+delta*guard).clamp(0,1)

def effective(a,raw):
    return torch.maximum(raw.clamp(0,1),a[:,S])

def flat_predict(a,raw):
    return flat_output(a,effective(a,raw)*a[:,G])

@torch.no_grad()
def teacher(a,steps=32):
    """Minimum safe mask and near-optimal acceptable interval.
    Safety is defined relative to the larger of input and fixed excursions.
    Never introduce a new excursion beyond that envelope (+0.10 PQ code).
    If no feasible mask exists due to fixed gate, mark it unattainable.
    """
    base=excursion(a[:,P],a[:,L],a[:,H])
    fixed=excursion(flat_output(a,a[:,FIX]),a[:,L],a[:,H])
    ceiling=torch.maximum(base,fixed)+.10*CODE
    least=a[:,S]
    # The residual moves monotonically toward the input as protection rises.
    # The safety envelope contains the input, so feasible masks form an
    # interval ending at maximum protection if the gate allows it.
    def safe(m):
        return excursion(flat_output(a,m*a[:,G]),a[:,L],a[:,H])<=ceiling
    feasible=safe(torch.ones_like(least))
    lo=least.clone(); hi=torch.ones_like(lo)
    for _ in range(13):
        mid=(lo+hi)*.5
        ok=safe(mid)
        hi=torch.where(ok,mid,hi); lo=torch.where(ok,lo,mid)
    minimum=torch.where(safe(least),least,hi)
    minimum=torch.where(feasible,minimum,torch.ones_like(minimum))
    # Search only feasible interval; optimize absolute pixel error, not
    # absolute error / tiny achievable residual (the V2 failure mode).
    best=torch.full_like(lo,float("inf")); target=minimum.clone()
    for i in range(steps+1):
        m=minimum+(1-minimum)*(i/steps)
        e=(flat_output(a,m*a[:,G])-a[:,Y]).abs()
        better=e<best
        target=torch.where(better,m,target); best=torch.minimum(e,best)
    tol=torch.maximum(torch.full_like(best,.20*CODE),a[:,SPAN]*.035)
    low=target.clone(); high=target.clone()
    for i in range(steps+1):
        m=minimum+(1-minimum)*(i/steps)
        e=(flat_output(a,m*a[:,G])-a[:,Y]).abs()
        ok=e<=best+tol
        low=torch.where(ok,torch.minimum(low,m),low)
        high=torch.where(ok,torch.maximum(high,m),high)
    return minimum,low,high,target,feasible

@torch.no_grad()
def mine_batch(frozen,x,y,intensity):
    q=prepare(frozen,x,intensity); f,floor=features_and_floor(q)
    lo,hi=gt_bounds(y)
    zmin=output(q,floor*q["gate"]); zmax=output(q,q["gate"])
    span=(zmin-zmax).abs()
    active=(q["gate"]>.08)&(floor<.985)&(span>.0015)
    active[:,:,:1,:]=False; active[:,:,-1:,:]=False
    active[:,:,:,:1]=False; active[:,:,:,-1:]=False
    active=active[:,0]
    def pick(t): return t[:,0][active]
    feat=f.permute(0,2,3,1)[active]
    if not len(feat): return torch.empty((0,22),device=x.device),{"actionable":0,"infeasible":0,"ambiguous":0}
    zeros=torch.zeros(len(feat),device=x.device)
    a=torch.column_stack((feat,pick(q["p"]),pick(q["d"]),pick(q["bounded"]),pick(q["gate"]),
        pick(floor),pick(y),pick(lo),pick(hi),pick(q["baseline"]),zeros,zeros,zeros,zeros,pick(span),zeros))
    minimum,low,high,target,feasible=teacher(a)
    a[:,SAFE]=minimum; a[:,LOW]=low; a[:,HIGH]=high; a[:,OPT]=target
    initial=flat_output(a,a[:,S]*a[:,G]); final=flat_output(a,a[:,G])
    best=flat_output(a,target*a[:,G])
    useful=(final-a[:,Y]).abs()-(best-a[:,Y]).abs()
    edge=(a[:,0]>.65)&(a[:,1]>.70)
    # Map teacher constraints to the available [floor,1] control interval.
    relative=(target-a[:,S])/(1-a[:,S]).clamp_min(.015)
    needed=(minimum-a[:,S])/(1-a[:,S]).clamp_min(.015)
    # Strong labels must have a meaningful output effect. Do not balance
    # mask bins by injecting contradictory low/high targets into a class.
    unsafe=needed>.12
    harmful=((initial-a[:,Y]).abs()-(final-a[:,Y]).abs()>.0005)&(relative>.70)
    useful_low=(useful>.0005)&(relative<.30)&(~unsafe)
    partial=(relative>=.30)&(relative<=.70)&(useful>.00035)&(~unsafe)
    near=(needed>.025)&(~unsafe)
    label=torch.full_like(relative,-1,dtype=torch.long)
    label[near]=6
    label[partial]=4
    label[useful_low&~edge]=3; label[useful_low&edge]=2
    label[harmful&~unsafe]=5
    label[unsafe&~edge]=1; label[unsafe&edge]=0
    # Wide target interval means virtually no actionable supervision.
    # Retain only confident constraints or meaningful reconstruction gains.
    uncertain=((high-low)/(1-a[:,S]).clamp_min(.015)>.80)&(~unsafe)
    keep=feasible&(label>=0)&(~uncertain)
    a[:,CLASS]=label.float()
    stats={"actionable":len(a),"infeasible":int((~feasible).sum()),"ambiguous":int((feasible&~keep).sum())}
    return a[keep],stats

def source_data(directory,entry):
    with np.load(directory/entry["shard"],allow_pickle=False) as d:
        if str(d["source_id"])!=entry["id"] or str(d["split"])!=entry["split"]:
            raise ValueError("Source mismatch")
        return d["blur_u16"],d["gt_u16"]

@torch.no_grad()
def build_pool(directory,entries,frozen,device,seed,tile_batch,per_source):
    # Per-source, per-class reservoirs; split by severity within a class
    # so a handful of very bright locations cannot dominate training.
    all_pools=[]; report={}
    for entry in entries:
        rng=np.random.default_rng(int.from_bytes(hashlib.sha256(f"{seed}:{entry['id']}".encode()).digest()[:8],"little"))
        dataset=source_data(directory,entry)
        rows=[None]*21; keys=[None]*21
        counts=np.zeros((7,3),dtype=np.int64)
        totals={"actionable":0,"infeasible":0,"ambiguous":0}
        cap=max(32,per_source//21)
        for intensity in (.5,1.,1.5):
            for start in range(0,len(dataset[0]),tile_batch):
                x,y=batch(dataset,slice(start,start+tile_batch),device)
                a,stats=mine_batch(frozen,x,y,intensity)
                for k,v in stats.items(): totals[k]+=v
                if not len(a): continue
                a=a.cpu().numpy()
                labels=a[:,CLASS].astype(np.int32)
                # Balance physically significant correction magnitudes, not
                # arbitrary oracle mask ranges within a labeled category.
                severity=np.digitize(a[:,SPAN],[.004,.012])
                for i in range(7):
                    for j in range(3):
                        idx=np.flatnonzero((labels==i)&(severity==j)); n=len(idx)
                        counts[i,j]+=n
                        if not n: continue
                        k=i*3+j; rand=rng.random(n)
                        if n>cap:
                            ix=np.argpartition(rand,-cap)[-cap:]; idx=idx[ix]; rand=rand[ix]
                        ar=a[idx]
                        if rows[k] is not None:
                            ar=np.concatenate((rows[k],ar)); rand=np.concatenate((keys[k],rand))
                        if len(rand)>cap:
                            ix=np.argpartition(rand,-cap)[-cap:]; ar=ar[ix]; rand=rand[ix]
                        rows[k]=ar; keys[k]=rand
        pools=[torch.as_tensor(np.concatenate([rows[i*3+j] for j in range(3) if rows[i*3+j] is not None]),device=device)
               if any(rows[i*3+j] is not None for j in range(3)) else None for i in range(7)]
        all_pools.append(pools)
        report[entry["id"]]={**totals,"eligible_by_class_severity":counts.tolist(),
                             "retained_by_class":[len(p) if p is not None else 0 for p in pools]}
        print(f"{entry['split']} {entry['id']}: {totals}, retained={sum(len(p) for p in pools if p is not None):,}",flush=True)
    byclass=[[p[i] for p in all_pools if p[i] is not None] for i in range(7)]
    if not all(any(p is not None for p in row) for row in all_pools): print("Some sources contain no actionable samples.",flush=True)
    if not any(byclass): raise RuntimeError("No actionable samples")
    return byclass,report

def balanced(pools,rng,n):
    weights=WEIGHT*np.array([bool(x) for x in pools]); weights/=weights.sum()
    counts=rng.multinomial(n,weights); out=[]
    for group,ct in zip(pools,counts):
        if not ct: continue
        # First choose sources uniformly, then sample from that source.
        per=rng.multinomial(ct,np.ones(len(group))/len(group))
        for pool,k in zip(group,per):
            if k:
                ids=torch.as_tensor(rng.integers(len(pool),size=k),device=pool.device)
                out.append(pool[ids])
    return torch.cat(out)

def objective(a,raw):
    m=effective(a,raw)
    z=flat_output(a,m*a[:,G])
    # Ignore irreducible error shared by all masks. Train toward an
    # acceptable *output interval*, with asymmetric extra safety penalty.
    safe_z=flat_output(a,a[:,SAFE]*a[:,G])
    z1=flat_output(a,a[:,LOW]*a[:,G]); z2=flat_output(a,a[:,HIGH]*a[:,G])
    lo=torch.minimum(z1,z2); hi=torch.maximum(z1,z2)
    span=a[:,SPAN].clamp_min(.003)
    interval=(excursion(z,lo,hi)/span).clamp_max(2)
    unsafe=(m<a[:,SAFE])
    excess=torch.where(unsafe,(z-safe_z).abs()/span,torch.zeros_like(z)).clamp_max(2)
    # A bounded regret term distinguishes equally safe corrections
    # without letting large irreducible errors dominate the batch.
    optimum=flat_output(a,a[:,OPT]*a[:,G])
    regret=(((z-a[:,Y]).abs()-(optimum-a[:,Y]).abs()).clamp_min(0)/span).clamp_max(2)
    return (interval.square()+8*excess.square()+.25*regret.square()).mean()

def v2_model(device):
    m=AdaptiveMask().to(device)
    with torch.no_grad():
        m.fc1.weight.copy_(torch.tensor([[.050906610,.290966213,.097108059,-1.764059901,.209199175],
            [.330106467,.236991107,.277364582,.940290451,.004359442]],device=device)[:,:,None,None])
        m.fc1.bias.copy_(torch.tensor([.633143067,-.211488143],device=device))
        m.fc2.weight.copy_(torch.tensor([2.171154737,-.441599339],device=device)[None,:,None,None])
        m.fc2.bias.fill_(.834972858)
    return m.eval()

@torch.no_grad()
def collect_safety(dataset,frozen,device,tile_batch):
    # All broad-edge interior pixels, including those excluded from training.
    # Keep exact full-set denominators and compare per intensity.
    result={}
    for intensity in (.5,1.,1.5):
        rows=[]
        for start in range(0,len(dataset[0]),tile_batch):
            x,y=batch(dataset,slice(start,start+tile_batch),device)
            q=prepare(frozen,x,intensity); f,floor=features_and_floor(q); lo,hi=gt_bounds(y)
            broad=(q["hi"]>.45)&(q["r"]>.008)&(q["coh"]>.65)&(q["agr"]>.70)
            broad[:,:,:1,:]=False; broad[:,:,-1:,:]=False; broad[:,:,:,:1]=False; broad[:,:,:,-1:]=False
            active=broad[:,0]
            def pick(t): return t[:,0][active]
            feat=f.permute(0,2,3,1)[active]
            if not len(feat): continue
            zeros=torch.zeros(len(feat),device=device)
            a=torch.column_stack((feat,pick(q["p"]),pick(q["d"]),pick(q["bounded"]),pick(q["gate"]),
                pick(floor),pick(y),pick(lo),pick(hi),pick(q["baseline"]),zeros,zeros,zeros,zeros,zeros,zeros))
            # Strong is subset of broad. It is still evaluated independently.
            strong=(a[:,3]>.65)&(a[:,0]>.85)&(a[:,1]>.90)
            rows.append((a.cpu(),strong.cpu()))
        if not rows: raise RuntimeError("No broad validation edges")
        a=torch.cat([v[0] for v in rows]).to(device)
        strong=torch.cat([v[1] for v in rows]).to(device)
        if not strong.any(): raise RuntimeError("No strict validation edges")
        result[str(intensity)]=(a,strong)
    return result

def safety_stats(a,strong,z):
    added=(excursion(z,a[:,L],a[:,H])-excursion(a[:,P],a[:,L],a[:,H])).clamp_min(0)
    n=len(a); ns=int(strong.sum())
    return {"broad_mean":float(added.double().sum())/n,"broad_tail":int((added>CODE).sum())/n,
            "strong_mean":float(added[strong].double().sum())/ns,"strong_tail":int((added[strong]>CODE).sum())/ns,
            "broad_n":n,"strong_n":ns}

def passes(stats,baseline):
    return all(stats[k][m]<=baseline[k][m]+(TAIL_TOL if m.endswith("tail") else MEAN_TOL)
               for k in baseline for m in ("broad_mean","broad_tail","strong_mean","strong_tail"))

@torch.no_grad()
def safety_report(safety,model=None,offset=0.,constant=None,fixed=False):
    report={}
    for k,(a,strong) in safety.items():
        if fixed: z=flat_output(a,a[:,FIX])
        else:
            raw=torch.full_like(a[:,P],constant) if constant is not None else predict(model,a[:,:7])+offset
            z=flat_predict(a,raw)
        report[k]=safety_stats(a,strong,z)
    return report

@torch.no_grad()
def calibrate(safety,baseline,model=None,constant=False):
    # Search smallest safe offset / constant. Because added excursions
    # decrease toward the input, this is a monotone safety search.
    lo,hi=0.,1.
    def check(v):
        return safety_report(safety,model,offset=v,constant=v if constant else None)
    if passes(check(0.),baseline): return 0.
    if not passes(check(1.),baseline): return None
    for _ in range(12):
        mid=(lo+hi)*.5
        if passes(check(mid),baseline): hi=mid
        else: lo=mid
    return hi

def export(model,offset):
    w=model.fc1.weight.detach().cpu().numpy()[:,:,0,0]
    b=model.fc1.bias.detach().cpu().numpy()
    v=model.fc2.weight.detach().cpu().numpy().reshape(-1)
    c=float(model.fc2.bias.detach().cpu()[0])
    def f(x): return f"{float(x):.9f}"
    def v2(x): return "float2("+", ".join(f(y) for y in x)+")"
    names=["coherence2","agreement","contrast","peakPQ","risk","magnitude","outward"]
    lines=["// V3 7 -> 2 -> 1, 19 weights/biases, 16 MACs. Retain all runtime guards.",
      "float RunAdaptiveAntiHaloMaskV3(float coherence2, float agreement, float localRange, float peakPQ, float risk, float delta, float centerPQ, float localMin)",
      "{","    float contrast = saturate(localRange * 8.0);",
      "    float magnitude = saturate(abs(delta) * 32.0);",
      "    float position = saturate((centerPQ - localMin) / max(localRange, 1e-7));",
      "    float outward = delta >= 0.0 ? position : 1.0 - position;",
      f"    float2 h = {v2(b)};"]
    lines.extend(f"    h += {name} * {v2(w[:,i])};" for i,name in enumerate(names))
    lines += ["    h = max(h, 0.0.xx);",f"    float learned = saturate(dot(h, {v2(v)}) + ({f(c)}));",
        f"    learned = saturate(learned + {f(offset)});",
        "    float fixedDirection = smoothstep(0.45, 0.85, coherence2) * smoothstep(0.65, 0.90, agreement);",
        "    float preserve = smoothstep(0.72, 0.85, coherence2) * smoothstep(0.80, 0.90, agreement);",
        "    float floorMask = max(smoothstep(0.85, 0.95, coherence2) * smoothstep(0.90, 0.98, agreement), fixedDirection * preserve);",
        "    return max(learned, floorMask) * smoothstep(0.008, 0.016, localRange) * smoothstep(0.45, 0.65, peakPQ);","}"]
    return "\n".join(lines)+"\n"

@torch.no_grad()
def parity(model,features):
    def rounded(a): return torch.tensor(np.round(a.detach().cpu().numpy().astype(np.float64),9),device=features.device,dtype=torch.float32)
    w=rounded(model.fc1.weight[:,:,0,0]); b=rounded(model.fc1.bias)
    v=rounded(model.fc2.weight.reshape(-1)); c=rounded(model.fc2.bias)[0]
    h=b[None,:].expand(len(features),2).clone()
    for i in range(7): h=h+features[:,i:i+1]*w[:,i][None,:]
    return float(((h.relu()*v).sum(1).add(c).clamp(0,1)-predict(model,features)).abs().max())

def self_test():
    torch.set_num_threads(2); torch.manual_seed(9); frozen=FrozenFast9()
    x=torch.rand(4,18,18)*.4+.35; y=x[:,1:-1,1:-1].unsqueeze(1).clone()
    x=(x+.02*torch.randn_like(x)).clamp(0,1)
    q=prepare(frozen,x,1.); f,floor=features_and_floor(q)
    rot=prepare(frozen,x.rot90(1,(-2,-1)),1.); fr,sr=features_and_floor(rot)
    assert torch.allclose(f.rot90(1,(-2,-1)),fr,atol=2e-5,rtol=1e-5)
    assert torch.allclose(floor.rot90(1,(-2,-1)),sr,atol=2e-5,rtol=1e-5)
    a,stats=mine_batch(frozen,x,y,1.)
    assert len(a)>0 and a.shape[1]==22 and torch.isfinite(a).all()
    assert ((a[:,SAFE]>=a[:,S]-1e-6)&(a[:,LOW]>=a[:,SAFE]-1e-6)&(a[:,HIGH]>=a[:,LOW])&(a[:,HIGH]<=1)).all()
    base=excursion(a[:,P],a[:,L],a[:,H])
    fixed=excursion(flat_output(a,a[:,FIX]),a[:,L],a[:,H])
    actual=excursion(flat_output(a,a[:,SAFE]*a[:,G]),a[:,L],a[:,H])
    assert (actual<=torch.maximum(base,fixed)+.10*CODE+1e-6).all()
    m=MaskV3(); assert sum(p.numel() for p in m.parameters())==19
    raw=predict(m,a[:,:7]); assert parity(m,a[:,:7])<2e-6
    loss=objective(a,raw); loss.backward(); assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    assert torch.allclose(raw,m(a[:,:7].T[None,:,None,:]).flatten(),atol=2e-6)
    strong=(q["coh"]>=.85)&(q["agr"]>=.90)
    assert torch.allclose(floor[strong],torch.ones_like(floor[strong]),atol=1e-6)
    assert "RunAdaptiveAntiHaloMaskV3" in export(m,0.)
    print("V3: feature symmetry, safe teacher bounds, 19 parameters, gradients and HLSL decimal parity passed.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",default="dataset/adaptive_halo"); p.add_argument("--out",default="dataset/adaptive_halo_v3_results")
    p.add_argument("--epochs",type=int,default=30); p.add_argument("--seeds",type=int,default=3); p.add_argument("--seed",type=int,default=42)
    p.add_argument("--steps-per-epoch",type=int,default=48); p.add_argument("--pixel-batch",type=int,default=4096)
    p.add_argument("--tile-batch",type=int,default=16); p.add_argument("--per-source",type=int,default=12000)
    p.add_argument("--device",choices=("auto","cpu","cuda"),default="auto"); p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if args.self_test: self_test(); return
    if min(args.epochs,args.seeds,args.steps_per_epoch,args.pixel_batch,args.tile_batch,args.per_source)<=0: p.error("Positive arguments required")
    device=torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device=="auto" else args.device)
    torch.set_num_threads(min(4,torch.get_num_threads()))
    if device.type=="cuda":
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    directory=Path(args.data); manifest=json.loads((directory/"manifest.json").read_text())
    tr=[x for x in manifest["sources"] if x["split"]=="train"]; va=[x for x in manifest["sources"] if x["split"]=="val"]
    ti={x["id"] for x in tr}; vi={x["id"] for x in va}
    if not ti or not vi or ti&vi: raise RuntimeError("Invalid source split")
    frozen=FrozenFast9().to(device).eval()
    train,trstats=build_pool(directory,tr,frozen,device,args.seed,args.tile_batch,args.per_source)
    val,vastats=build_pool(directory,va,frozen,device,args.seed+1000,args.tile_batch,args.per_source)
    validation=balanced(val,np.random.default_rng(args.seed+2000),65536)
    vx,vy,_=read_split(directory,manifest,"val")
    safety=collect_safety((vx,vy),frozen,device,args.tile_batch)
    baseline=safety_report(safety,fixed=True)
    print("Fixed full validation safety:",json.dumps(baseline),flush=True)
    const_min=calibrate(safety,baseline,constant=True)
    # Tune constant subject to same exact full-set constraint.
    constants=[]
    if const_min is not None:
        for v in np.linspace(const_min,1,21):
            score=float(objective(validation,torch.full_like(validation[:,P],float(v))))
            constants.append((score,float(v)))
    const_loss,const=min(constants) if constants else (None,None)
    print(f"Safe constant: {const}; loss={const_loss}",flush=True)
    # Shortlist per seed by balanced learning objective, then choose only
    # among checkpoints which satisfy full, natural-distribution safety.
    shortlist=[]; history=[]
    for si in range(args.seeds):
        seed=args.seed+si; torch.manual_seed(seed); rng=np.random.default_rng(seed)
        model=MaskV3().to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=1e-5)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs,eta_min=.0004)
        candidates=[]
        for ep in range(args.epochs):
            model.train(); total=0.
            for _ in range(args.steps_per_epoch):
                a=balanced(train,rng,args.pixel_batch)
                loss=objective(a,predict(model,a[:,:7]))
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),2.); opt.step(); total+=float(loss.detach())
            scheduler.step(); model.eval()
            with torch.no_grad(): score=float(objective(validation,predict(model,validation[:,:7])))
            history.append({"seed":seed,"epoch":ep+1,"train_loss":total/args.steps_per_epoch,"validation_loss":score})
            print(f"seed {seed} epoch {ep+1:02d}/{args.epochs} train={total/args.steps_per_epoch:.6f} balanced_val={score:.6f}",flush=True)
            if np.isfinite(score):
                candidates.append((score,seed,ep+1,{k:v.detach().cpu().clone() for k,v in model.state_dict().items()}))
                candidates.sort(key=lambda t:t[0]); candidates=candidates[:3]
        shortlist.extend(candidates)
    if not shortlist: raise RuntimeError("No finite checkpoint")
    chosen=None; unconstrained=min(shortlist,key=lambda t:t[0]); selections=[]
    for score,seed,epoch,state in shortlist:
        model=MaskV3().to(device); model.load_state_dict(state); model.eval()
        offset=calibrate(safety,baseline,model=model)
        if offset is None:
            selections.append({"seed":seed,"epoch":epoch,"offset":None,"safe":False}); continue
        with torch.no_grad():
            calibrated=float(objective(validation,(predict(model,validation[:,:7])+offset).clamp(0,1)))
        checked=safety_report(safety,model,offset)
        ok=passes(checked,baseline)
        selections.append({"seed":seed,"epoch":epoch,"offset":offset,"safe":ok,"loss":calibrated})
        if ok and (chosen is None or calibrated<chosen[0]):
            chosen=(calibrated,seed,epoch,state,offset)
    safe_candidate=chosen is not None
    if chosen is None:
        score,seed,epoch,state=unconstrained
        chosen=(score,seed,epoch,state,0.)
    score,seed,epoch,state,offset=chosen
    model=MaskV3().to(device); model.load_state_dict(state); model.eval()
    err=parity(model,validation[:,:7])
    if err>3e-6: raise RuntimeError(f"HLSL decimal parity failed: {err}")
    builders={"adaptive":lambda q:runtime_mask(model,q,offset)}
    if const is not None: builders["safe_constant"]=lambda q:constant_mask(const,q)
    full=evaluate(model,frozen,(vx,vy),device,args.tile_batch,(.5,1.,1.5),
        extra_models={"adaptive_v1":v1_model(device),"adaptive_v2":v2_model(device)},mask_builders=builders)
    # Validate selected model on the evaluator independently of calibration.
    final_safety={}
    for k,r in full.items():
        x=r["models"]["adaptive"]
        final_safety[k]={"strong_mean":x["added_bright_edge_excursion_mean"],"strong_tail":x["added_bright_edge_excursion_fraction_gt_1code"],
            "broad_mean":x["added_broad_edge_excursion_mean"],"broad_tail":x["added_broad_edge_excursion_fraction_gt_1code"]}
    safe_candidate=safe_candidate and passes(final_safety,baseline)
    beats_constant=const_loss is not None and score<const_loss
    with torch.no_grad():
        raw=(predict(model,validation[:,:7])+offset).clamp(0,1)
        eff=effective(validation,raw)
        strata={}
        for i,name in enumerate(NAMES):
            mask=validation[:,CLASS]==i
            if mask.any():
                a=validation[mask]; z=flat_predict(a,raw[mask])
                strata[name]={"n":len(a),"safe_floor_mean":float(a[:,SAFE].mean()),
                    "oracle_mean":float(a[:,OPT].mean()),"effective_pred_mean":float(eff[mask].mean()),
                    "unsafe_fraction":float((eff[mask]+1e-5<a[:,SAFE]).float().mean()),
                    "interval_hit_fraction":float(((eff[mask]>=a[:,LOW]-1e-5)&(eff[mask]<=a[:,HIGH]+1e-5)).float().mean()),
                    "objective":float(objective(a,raw[mask]))}
    report={"frozen_shader_commit":WEIGHTS["shader_commit"],"train_sources":sorted(ti),"validation_sources":sorted(vi),
        "data_manifest_sha256":hashlib.sha256((directory/"manifest.json").read_bytes()).hexdigest(),
        "parameters":19,"macs":16,"export_max_abs_error":err,"history":history,"selection":selections,
        "train_sampling":trstats,"validation_sampling":vastats,"categories":NAMES,
        "safe_constant":const,"safe_constant_objective":const_loss,"adaptive_objective":score,"safety_offset":offset,
        "fixed_safety":baseline,"final_safety":final_safety,"passes_safety":safe_candidate,"beats_safe_constant":beats_constant,
        "recommended_for_independent_validation":safe_candidate and beats_constant,
        "raw_mask_quantiles":torch.quantile(raw,torch.tensor([0.,.1,.5,.9,1.],device=device)).cpu().tolist(),
        "balanced_strata":strata,"validation":full}
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    torch.save({"state_dict":state,"offset":offset,"passes_safety":safe_candidate},out/"adaptive_mask.pt")
    (out/"exported_adaptive_mask_hlsl.txt").write_text(export(model,offset),encoding="utf-8")
    (out/"validation.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print_report(full)
    print(json.dumps({k:v for k,v in report.items() if k not in ("history","train_sampling","validation_sampling","validation")},indent=2))
if __name__=="__main__":
    main()
