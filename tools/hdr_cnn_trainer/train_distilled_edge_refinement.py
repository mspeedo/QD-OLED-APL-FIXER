#!/usr/bin/env python3
"""Distill the existing X36 protection into one neural residual-retention controller.
Then fine-tune toward reference-safe recovery. Frozen Fast9, no runtime protection masks.
Real-only targeted edge mining, bounded halo tolerance and direct metric checkpoint selection.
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
from adaptive_halo_runtime import FrozenFast9, WEIGHTS, prepare, output
from train_hdr_cnn import extract_d4_features_2d
from train_adaptive_halo import batch, gt_bounds, excursion
from prepare_hdr_dataset import cv2, linear_to_pq, pq_to_linear

CODE=1/1023
# [14 features, center, delta, reference, reference min/max, fixed output,
#  safe maximum retention, oracle, lower/upper acceptable, class]
P,D,Y,L,H,FIX,SAFE,OPT,LOW,HIGH,CLASS=range(14,25)
CLASSES=("recover_safe_detail","dangerous_excursion","harmful_correction",
         "useful_already_preserved","partial_correction","flat_or_noise",
         "strong_edge_near_zero","directional_edge_leakage")
SCENARIOS=("silhouette","fine_texture","thin_geometry_alias","firefly","smooth_gradient","specular")
ARCHS={"12x4-real":(12,4,0)}
WEIGHTS_CLASS=np.array([.24,.12,.08,.23,.09,.04,.12,.08])
# Offline acceptance only; never used in shader inference.
HALO_MEAN_REL=.20
HALO_MEAN_ABS=1e-7
HALO_TAIL_ABS=.00005
BROAD_REL=.02
BROAD_TAIL_ABS=.0001
STRENGTHS=(.5,1.,1.5)

def configure_features(f,p,hi,lo,d,q):
    # All features come from the original nine taps. Directional coherence
    # and agreement are inputs, not hardcoded protection masks.
    r=hi-lo
    pos=((p-lo)/r.clamp_min(1e-7)).clamp(0,1)
    outward=torch.where(d>=0,pos,1-pos)
    return torch.cat((f[:,:1],f[:,1:]*8,hi,q["coh"],q["agr"],d*32,outward),1)

def raw_output(p,d,g):
    guard=torch.where(d>0,(p*32).clamp(0,1),torch.ones_like(p))
    return (p+d*g*guard).clamp(0,1)

@torch.no_grad()
def quantities(frozen,x,y,intensity):
    f,p,hi,lo=extract_d4_features_2d(x)
    d=frozen(f).clamp(-.5,.5)*.22*intensity
    q=prepare(frozen,x,intensity)
    fixed=output(q,q["baseline"])
    lo_ref,hi_ref=gt_bounds(y)
    return configure_features(f,p,hi,lo,d,q),p,d,fixed,lo_ref,hi_ref,q

class Controller(nn.Module):
    def __init__(self,arch):
        super().__init__()
        self.arch=arch; n,h,h2=ARCHS[arch]
        self.n=n
        layers=[nn.Linear(n,h),nn.ReLU()]
        if h2: layers.extend((nn.Linear(h,h2),nn.ReLU()))
        layers.append(nn.Linear(h2 or h,1))
        self.net=nn.Sequential(*layers)
        nn.init.uniform_(self.net[-1].weight,-.2,.2)
        nn.init.constant_(self.net[-1].bias,.65)
    def logits(self,f): return self.net(f[:,:self.n]).squeeze(-1)
    def forward(self,f,offset=0.): return (self.logits(f)-offset).clamp(0,1)

def retained(a,g):
    return raw_output(a[:,P],a[:,D],g)

@torch.no_grad()
def teacher(a,synthetic=None):
    """Output-space teacher; exact allowable gain interval along frozen residual.

    Bound added reference-neighborhood excursion by fixed shader, with a tiny
    tolerance. On synthetic artifact examples also bound absolute reference
    error by the worse of input/fixed (so no new artifact amplification).
    The optimum is projection of ground truth onto reachable safe outputs.
    """
    p,d,y,lo,hi,zfix=[a[:,i] for i in (P,D,Y,L,H,FIX)]
    g1=torch.ones_like(p)
    full=retained(a,g1)
    base_ex=excursion(p,lo,hi)
    fix_ex=excursion(zfix,lo,hi)
    allowed=torch.maximum(base_ex,fix_ex)+.05*CODE
    lower=lo-allowed; upper=hi+allowed
    if synthetic in ("thin_geometry_alias","firefly","smooth_gradient"):
        err=torch.maximum((p-y).abs(),(zfix-y).abs())+.05*CODE
        lower=torch.maximum(lower,y-err); upper=torch.minimum(upper,y+err)
    # The safety interval includes the original input. Use exact
    # pre-clamp slope to invert output, accounting for saturated endpoints.
    slope=d*torch.where(d>0,(p*32).clamp(0,1),torch.ones_like(p))
    safe_den=torch.where(slope.abs()>1e-10,slope,torch.ones_like(slope))
    limit=torch.where(slope>=0,(upper-p)/safe_den,(lower-p)/safe_den)
    safe=torch.where(slope.abs()>1e-10,limit.clamp(0,1),g1)
    # If saturation makes the full output safe, the full gain is valid.
    safe=torch.where((full>=lower)&(full<=upper),g1,safe)
    zsafe=retained(a,safe)
    zopt=torch.maximum(torch.minimum(y,torch.maximum(p,zsafe)),torch.minimum(p,zsafe))
    opt=torch.where(slope.abs()>1e-10,((zopt-p)/safe_den).clamp(0,1),torch.zeros_like(p))
    opt=torch.minimum(opt,safe)
    # Label an interval in output space; do not force arbitrary gains
    # where multiple gains give the same visible result.
    tol=torch.full_like(p,.15*CODE)
    e1=(zopt-tol-p)/safe_den; e2=(zopt+tol-p)/safe_den
    low=torch.minimum(e1,e2).clamp(0,1); high=torch.maximum(e1,e2).clamp(0,1)
    low=torch.minimum(low,safe); high=torch.minimum(high,safe)
    low=torch.where(slope.abs()>1e-10,low,torch.zeros_like(low))
    high=torch.where(slope.abs()>1e-10,high,g1)
    # Robustly include the exact optimal gain.
    return safe,opt,torch.minimum(low,opt),torch.maximum(high,opt)

@torch.no_grad()
def rows_for(frozen,x,y,intensity,synthetic=None):
    f,p,d,zfix,lo,hi,q=quantities(frozen,x,y,intensity)
    # Reference neighborhood at tile border is incomplete.
    def inner(t): return t[:,:,1:-1,1:-1]
    def flat(t): return inner(t).permute(0,2,3,1).reshape(-1,t.shape[1])
    v=flat(p)[:,0]; zeros=torch.zeros_like(v)
    a=torch.column_stack((flat(f),flat(p),flat(d),flat(y),flat(lo),flat(hi),flat(zfix),
                          zeros,zeros,zeros,zeros,zeros))
    safe,opt,low,high=teacher(a,synthetic)
    a[:,SAFE]=safe; a[:,OPT]=opt; a[:,LOW]=low; a[:,HIGH]=high
    full=retained(a,torch.ones_like(v)); target=retained(a,opt)
    efix=(a[:,FIX]-a[:,Y]).abs(); eo=(target-a[:,Y]).abs()
    eu=(full-a[:,Y]).abs(); ep=(a[:,P]-a[:,Y]).abs()
    # Mine the controller's actual opportunities and hard negatives.
    # Require meaningful improvement over *fixed*, not just over input.
    recovery=(efix-eo>.35*CODE)&((target-a[:,P]).abs()>(a[:,FIX]-a[:,P]).abs()+.25*CODE)
    danger=(safe<.65)&((full-target).abs()>.5*CODE)
    harmful=(eu>ep+.35*CODE)&(opt<.2)
    useful=(ep-eo>.35*CODE)&(opt>.8)
    partial=(opt>.15)&(opt<.85)&(eu-eo>.20*CODE)
    small=(full-a[:,P]).abs()<.5*CODE
    # Include teacher-preserved corrections even when the reference is
    # ambiguous; distillation is defined by the old shader output.
    b=baseline_gain(a)
    preserve=(b>.85)&(~small)
    suppress=(b<.15)&(~small)
    transition=(b>=.15)&(b<=.85)&(~small)
    label=torch.full_like(v,-1,dtype=torch.long)
    label[small]=5
    label[transition|partial]=4; label[preserve|useful]=3; label[harmful]=2
    label[suppress|danger]=1; label[recovery&~danger]=0
    bright=inner((q["hi"]>.65)&(q["r"]>.008)&(q["coh"]>.85)&(q["agr"]>.90)).reshape(-1)
    broad=inner((q["hi"]>.45)&(q["r"]>.008)&(q["coh"]>.65)&(q["agr"]>.70)).reshape(-1)
    # Rare strong edges have their own reservoir. Include low-but-nonzero
    # baseline gains and cases where actual raw correction is material.
    raw_exc=excursion(full,a[:,L],a[:,H])
    fixed_exc=excursion(a[:,FIX],a[:,L],a[:,H])
    input_exc=excursion(a[:,P],a[:,L],a[:,H])
    leaks=(raw_exc-torch.maximum(fixed_exc,input_exc))>.25*CODE
    label[broad&leaks&(~small)]=7
    label[bright&(b<.10)&((full-a[:,P]).abs()>.20*CODE)]=6
    a[:,CLASS]=label.float()
    return a,bright,broad,recovery

def source_data(directory,entry):
    with np.load(directory/entry["shard"],allow_pickle=False) as d:
        if str(d["source_id"])!=entry["id"] or str(d["split"])!=entry["split"]:
            raise ValueError("Source mismatch")
        return d["blur_u16"],d["gt_u16"]

def synthetic_tiles(scenario,count,seed,size=48):
    """Independent high-resolution procedural scenes, rendered in linear light.
    Native-area reference vs blur/point sampling/noise/impulse corruption.
    Each sample has randomized angle, scale, phase, exposure and contrast.
    """
    rng=np.random.default_rng(seed); S=4; n=size+2
    yy,xx=np.mgrid[:n*S,:n*S].astype(np.float32)/S
    xx-=n*.5; yy-=n*.5
    xs=[]; ys=[]
    for i in range(count):
        theta=rng.uniform(0,2*np.pi); u=xx*np.cos(theta)+yy*np.sin(theta)
        v=-xx*np.sin(theta)+yy*np.cos(theta)
        phase=rng.uniform(-2,2); base=float(rng.uniform(.08,.72))
        low=float(rng.uniform(.06,.50)); high=float(rng.uniform(max(low+.08,.45),.91))
        if scenario=="silhouette":
            # Curved and straight isolated boundaries, low contrast and HDR.
            edge=u+phase+rng.uniform(-.02,.02)*v*v
            pq=np.where(edge>0,high,low)
        elif scenario=="fine_texture":
            # Vary spatial frequency, not just high-contrast checkerboards.
            freq=rng.uniform(.06,.42); amp=rng.uniform(.008,.11)
            pq=base+amp*(np.sin(2*np.pi*(freq*u+phase))*.6+
                np.cos(2*np.pi*(freq*.73*v-phase))*.4)
        elif scenario=="thin_geometry_alias":
            width=rng.uniform(.14,1.3); period=rng.uniform(2,7)
            distance=np.abs((u+phase+period/2)%period-period/2)
            pq=np.where(distance<width/2,high,low)
        elif scenario=="firefly":
            pq=base+.008*np.sin(u*.18)*np.cos(v*.17)
        elif scenario=="smooth_gradient":
            pq=base+rng.uniform(-.002,.002)*u+rng.uniform(-.002,.002)*v
        elif scenario=="specular":
            sig=rng.uniform(.35,3.8)
            pq=low+(high-low)*np.exp(-((u-phase)**2+v*v)/(2*sig*sig))
            pq+=.015*np.sin(v*rng.uniform(.4,1.9))
        else: raise ValueError(scenario)
        pq=np.clip(np.broadcast_to(pq,(n*S,n*S)),0,1).astype(np.float32)
        lin=pq_to_linear(pq)
        ref=cv2.resize(lin,(n,n),interpolation=cv2.INTER_AREA)
        if scenario=="thin_geometry_alias":
            ox,oy=rng.integers(0,S,size=2)
            point=lin[oy::S,ox::S]
            mix=rng.uniform(.35,1)
            inp=ref*(1-mix)+point*mix
        elif scenario in ("firefly","smooth_gradient"):
            inp=ref.copy()
        else:
            inp=cv2.GaussianBlur(ref,(0,0),sigmaX=float(rng.uniform(.25,1.05)),borderType=cv2.BORDER_REPLICATE)
            if i%5==0: inp=ref.copy() # Already sharp samples.
        ip=linear_to_pq(inp)
        if scenario=="firefly":
            for _ in range(int(rng.integers(4,20))):
                y,x=rng.integers(2,n-2,size=2)
                ip[y,x]=np.clip(ip[y,x]+rng.choice([-1,1])*rng.uniform(.06,.40),0,1)
        if scenario=="smooth_gradient":
            ip=np.clip(ip+rng.normal(0,rng.uniform(.00015,.002),ip.shape),0,1)
        ip=np.round(ip*1023)/1023
        target=linear_to_pq(ref)[1:-1,1:-1]
        xs.append(np.rint(np.clip(ip,0,1)*65535).astype(np.uint16))
        ys.append(np.rint(np.clip(target,0,1)*65535).astype(np.uint16))
    return np.stack(xs),np.stack(ys)

@torch.no_grad()
def mine_source(dataset,frozen,device,rng,cap,scenario=None):
    rows=[None]*len(CLASSES); keys=[None]*len(CLASSES)
    counts=np.zeros(len(CLASSES),dtype=np.int64)
    for strength in STRENGTHS:
        for start in range(0,len(dataset[0]),16):
            x,y=batch(dataset,slice(start,start+16),device)
            a,*_=rows_for(frozen,x,y,strength,scenario)
            a=a.cpu().numpy()
            # Per-class random reservoir, oversampling is across distinct
            # sources/scenarios rather than repeated adjacent high-detail tiles.
            for c in range(len(CLASSES)):
                ix=np.flatnonzero(a[:,CLASS]==c); n=len(ix); counts[c]+=n
                if not n: continue
                rank=rng.random(n)
                if n>cap:
                    k=np.argpartition(rank,-cap)[-cap:]; ix=ix[k]; rank=rank[k]
                z=a[ix]
                if rows[c] is not None:
                    z=np.concatenate((rows[c],z)); rank=np.concatenate((keys[c],rank))
                if len(rank)>cap:
                    k=np.argpartition(rank,-cap)[-cap:]; z=z[k]; rank=rank[k]
                rows[c]=z; keys[c]=rank
    return [torch.as_tensor(z,device=device) if z is not None else None for z in rows],counts.tolist()

def build_training(directory,entries,frozen,device,seed):
    real=[]; synthetic=[]; stats={}
    for i,e in enumerate(entries):
        pools,counts=mine_source(source_data(directory,e),frozen,device,np.random.default_rng(seed+i),3200)
        real.append(pools); stats[e["id"]]=counts
        print("train",e["id"],counts,flush=True)
    # Procedural scenes are evaluation-only in this experiment.
    def regroup(rows): return [[r[c] for r in rows if r[c] is not None] for c in range(len(CLASSES))]
    return regroup(real),regroup(synthetic),stats

def balanced(pools,rng,n):
    weights=WEIGHTS_CLASS*np.array([bool(g) for g in pools]); weights/=weights.sum()
    out=[]
    for group,ct in zip(pools,rng.multinomial(n,weights)):
        if not ct: continue
        for pool,k in zip(group,rng.multinomial(ct,np.ones(len(group))/len(group))):
            if k:
                ids=torch.as_tensor(rng.integers(len(pool),size=k),device=pool.device)
                out.append(pool[ids])
    return torch.cat(out)

def baseline_gain(a):
    p,d=a[:,P],a[:,D]
    slope=d*torch.where(d>0,(p*32).clamp(0,1),torch.ones_like(p))
    den=torch.where(slope.abs()>1e-10,slope,torch.ones_like(slope))
    return torch.where(slope.abs()>1e-10,((a[:,FIX]-p)/den).clamp(0,1),torch.zeros_like(p))

def objective_rows(a,g,improve=0.,logits=None):
    """Distill exact protected correction before cautiously pursuing safe detail.
    No global teacher mask at inference. The old mask exists only in training.
    """
    base=baseline_gain(a)
    p=a[:,P]
    full=retained(a,torch.ones_like(g))
    span=(full-p).abs().clamp_min(.002)
    z=retained(a,g)
    # Strong/near-directional samples need exact baseline-equivalent behavior.
    # Work in output space; weight safety violations separately, including
    # sub-code excursions which aggregate into visible directional halos.
    directional=(a[:,10]*a[:,11]).clamp(0,1)
    bright=((a[:,9]-.35)/.30).clamp(0,1)
    old_ex=excursion(a[:,FIX],a[:,L],a[:,H])
    input_ex=excursion(p,a[:,L],a[:,H])
    limit=torch.maximum(old_ex,input_ex)
    ex=excursion(z,a[:,L],a[:,H])
    excess=(ex-limit).clamp_min(0)/span
    # Only blend toward a reference optimum if the proposed output is
    # better than baseline and obeys the *exact* baseline safety envelope.
    optimal=retained(a,a[:,OPT])
    # Compute the largest truly safe correction along the frozen residual
    # instead of discarding the oracle if its 0.05-code tolerance is exceeded.
    slope=a[:,D]*torch.where(a[:,D]>0,(p*32).clamp(0,1),torch.ones_like(p))
    den=torch.where(slope.abs()>1e-10,slope,torch.ones_like(slope))
    ceiling=torch.where(slope>=0,(a[:,H]+limit-p)/den,(a[:,L]-limit-p)/den).clamp(0,1)
    ceiling=torch.where(slope.abs()>1e-10,ceiling,torch.ones_like(ceiling))
    exact_opt=torch.minimum(a[:,OPT],ceiling)
    optimal=retained(a,exact_opt)
    recover=(a[:,CLASS]==0)&((optimal-a[:,Y]).abs()<(a[:,FIX]-a[:,Y]).abs())&(exact_opt>base)
    target=torch.where(recover,base+improve*(exact_opt-base).clamp_min(0),base)
    target_z=retained(a,target)
    output_err=(z-target_z)/span
    gain_err=g-target
    # Train saturated zero and one distinctly. A tiny gain error in an
    # already-suppressed bright edge can cause a large halo regression.
    zero=(base<1e-4)&(directional>.45)&(bright>.25)
    leak=torch.where(zero,g,torch.zeros_like(g))
    # Do not suppress legitimate sharpening elsewhere to meet edge goals.
    # Use measured benefit, not just class assignment: class 3 also
    # contains baseline-preserved samples with ambiguous references.
    useful=((a[:,FIX]-a[:,Y]).abs()<(p-a[:,Y]).abs()-.15*CODE)
    # Penalize deterioration of actual reference error on useful pixels,
    # even if a different mining class was assigned to the same pixel.
    useful_regret=(((z-a[:,Y]).abs()-(a[:,FIX]-a[:,Y]).abs()).clamp_min(0)/span)*useful
    under=(target-g).clamp_min(0)*(useful|recover)
    # A finite normalized output loss avoids V2's tiny-span instability.
    # Dedicated strong-edge loss in PQ-code units. It is not diluted by
    # a large raw residual. Give true zero targets a modest negative logit
    # margin so FP32/clamp jitter cannot create a spurious correction.
    rare=(a[:,CLASS]==6)|(a[:,CLASS]==7)
    excess_code=((ex-limit).clamp_min(0)/CODE).clamp_max(8)
    margin=torch.zeros_like(g) if logits is None else torch.where(
        (a[:,CLASS]==6)&(base<1e-4),F.relu(logits+.015),torch.zeros_like(g))
    return (output_err.square()+.35*gain_err.square()+16*(.25+bright*directional)*excess.square()
            +5*leak.square()+3*under.square()+5*useful_regret.square()
            +.5*rare*excess_code.square()+2*margin.square())

def objective(a,g,improve=0.,logits=None):
    return objective_rows(a,g,improve,logits).mean()

@torch.no_grad()
def hard_pools(pools,model,improve):
    """Refresh hard samples within each original source/class reservoir.
    No validation/test samples enter optimization. Keep source balance,
    select top quartile by current output-space error and leakage.
    """
    result=[]; counts=[]
    model.eval()
    for group in pools:
        picked=[]
        for a in group:
            logits=model.logits(a[:,:14])
            errors=objective_rows(a,logits.clamp(0,1),improve,logits)
            k=max(1,len(a)//4)
            idx=torch.topk(errors,k,sorted=False).indices
            picked.append(a[idx])
        result.append(picked)
        counts.append(sum(len(x) for x in picked))
    return result,counts


@torch.no_grad()
def collect_selection(directory,entries,frozen,device,seed):
    # Keep natural distribution in final evaluation; calibration uses all
    # edge pixels, all synthetic stress pixels, and a random ordinary subset.
    groups={}
    rng=np.random.default_rng(seed)
    def add(key,dataset,scenario=None):
        for strength in STRENGTHS:
            rows=[]; flags=[]
            for start in range(0,len(dataset[0]),16):
                x,y=batch(dataset,slice(start,start+16),device)
                a,strong,broad,recover=rows_for(frozen,x,y,strength,scenario)
                # Full natural-distribution selection metrics, not the old
                # edge/recovery-biased subset. No test source enters selection.
                keep=torch.ones_like(broad)
                rows.append(a[keep].cpu())
                flags.append(torch.stack((strong[keep],broad[keep],recover[keep]),1).cpu())
            groups.setdefault((key,str(strength)),[]).append((torch.cat(rows),torch.cat(flags)))
    for e in entries: add("real",source_data(directory,e))
    for i,name in enumerate(SCENARIOS): add(name,synthetic_tiles(name,24,seed+10000+i),name)
    return {k:(torch.cat([x[0] for x in v]).to(device),torch.cat([x[1] for x in v]).to(device)) for k,v in groups.items()}

def metric_values(a,flags,z):
    err=(z-a[:,Y]).abs()
    base=(a[:,P]-a[:,Y]).abs()
    added=(excursion(z,a[:,L],a[:,H])-excursion(a[:,P],a[:,L],a[:,H])).clamp_min(0)
    amp=(err-base).clamp_min(0)
    full=retained(a,torch.ones_like(a[:,P]))
    useful=((full-a[:,Y]).abs()<(a[:,P]-a[:,Y]).abs()-.15*CODE)&(excursion(full,a[:,L],a[:,H])<=excursion(a[:,P],a[:,L],a[:,H])+.05*CODE)
    result={"n":len(a),"mae":float(err.double().sum()),"sse":float(err.double().square().sum()),
            "useful_n":int(useful.sum()),"useful_error":float(err[useful].double().sum()),
            "amp":float(amp.double().sum()),"amp_tail":int((amp>CODE).sum())}
    for i,name in enumerate(("strong","broad","recovery")):
        m=flags[:,i]; result[name+"_n"]=int(m.sum())
        if name=="recovery":
            result["recovery_error"]=float(err[m].double().sum())
        else:
            result[name+"_added"]=float(added[m].double().sum())
            result[name+"_tail"]=int((added[m]>CODE).sum())
    return result

def summarize(acc):
    def mean(k,n): return acc[k]/acc[n] if acc[n] else None
    return {"pixels":acc["n"],"pq_mae":mean("mae","n"),"pq_rmse":math.sqrt(mean("sse","n")),
            "amplification_mean":mean("amp","n"),"amplification_tail":mean("amp_tail","n"),
            "strong_pixels":acc["strong_n"],"strong_added":mean("strong_added","strong_n"),
            "strong_tail":mean("strong_tail","strong_n"),
            "broad_pixels":acc["broad_n"],"broad_added":mean("broad_added","broad_n"),
            "broad_tail":mean("broad_tail","broad_n"),
            "recoverable_pixels":acc["recovery_n"],"recoverable_mae":mean("recovery_error","recovery_n"),
            "useful_pixels":acc["useful_n"],"useful_mae":mean("useful_error","useful_n")}

def safety_metrics(scenario):
    metrics=("strong_added","strong_tail","broad_added","broad_tail") if scenario in ("real","silhouette") else ("amplification_mean","amplification_tail")
    if scenario=="silhouette": metrics+=("amplification_mean","amplification_tail")
    return metrics

def safety_limit(value,key,relaxed=True):
    # Small, pre-declared tolerance for HALO metrics only.
    if relaxed:
        if key=="strong_added": return value+max(value*HALO_MEAN_REL,HALO_MEAN_ABS)
        if key=="strong_tail": return value+max(value*HALO_MEAN_REL,HALO_TAIL_ABS)
        if key=="broad_added": return value+max(value*BROAD_REL,1e-8)
        if key=="broad_tail": return value+max(value*BROAD_REL,BROAD_TAIL_ABS)
    return value+(1e-8 if key.endswith("added") or key.endswith("mean") else 1e-12)

def safety_ok(candidate,fixed,scenario,relaxed=True):
    return all(fixed[k] is None or (candidate[k] is not None and candidate[k]<=safety_limit(fixed[k],k,relaxed))
               for k in safety_metrics(scenario))

@torch.no_grad()
def selection_predictions(groups,model):
    return {key:model.logits(a[:,:14]) for key,(a,_) in groups.items()}

@torch.no_grad()
def selection_report(groups,preds=None,offset=0.,constant=None,fixed=False):
    result={}
    for key,(a,flags) in groups.items():
        z=a[:,FIX] if fixed else retained(a,torch.full_like(a[:,P],constant) if constant is not None else (preds[key]-offset).clamp(0,1))
        result[key]=summarize(metric_values(a,flags,z))
    return result

def all_safe(report,baseline):
    return all(safety_ok(report[k],baseline[k],k[0]) for k in baseline)

def safety_violation(report,baseline):
    values=[]
    for key,b in baseline.items():
        a=report[key]
        for k in safety_metrics(key[0]):
            if b[k] is None or a[k] is None: continue
            denom=max(b[k],.0001 if k.endswith("tail") else 1e-6)
            values.append(max(0.,a[k]-safety_limit(b[k],k))/denom)
    return float(np.mean(values)) if values else 0.

def score(report,baseline):
    real=[k for k in report if k[0]=="real"]
    def ratios(metric):
        return [report[k][metric]/max(baseline[k][metric],1e-8) for k in real if baseline[k][metric] is not None]
    return .45*float(np.mean(ratios("useful_mae")))+.35*float(np.mean(ratios("recoverable_mae")))+.20*float(np.mean(ratios("pq_rmse")))

def selection_rank(report,baseline):
    real={k:v for k,v in report.items() if k[0]=="real"}
    rb={k:baseline[k] for k in real}
    real_safe=all_safe(real,rb)
    all_stress_safe=all_safe(report,baseline)
    quality_excess=[]
    for k,m in real.items():
        for metric in ("useful_mae","recoverable_mae","pq_rmse"):
            if rb[k][metric] is not None:
                quality_excess.append(max(0.,m[metric]/max(rb[k][metric],1e-8)-1.))
    quality_pass=all(v<=1e-7 for v in quality_excess)
    # Prioritize actual real-image parity and bounded halo safety.
    # Among qualifying real candidates, prefer all stress tests passing;
    # if none qualify, prefer smallest measured quality/safety deficit.
    real_violation=safety_violation(real,rb)
    stress_violation=safety_violation(report,baseline)
    return (not(real_safe and quality_pass),real_violation+float(np.mean(quality_excess)),
            not all_stress_safe,stress_violation,score(report,baseline))

def warm_start(model):
    # Previous real-only epoch-40 HLSL, exact exported decimal weights.
    # The 0.025 bias calibration is already folded into the last bias.
    w=torch.tensor([
      [.504196346,.296122909,-.273257852,.253490508],
      [.108631201,-.239700839,.137854800,.598170817],
      [.190443531,.434704751,-.019728828,-.629146695],
      [-.631356239,.012260833,-.107277602,.435353935],
      [.584726036,-.644400179,.254859447,.020675879],
      [.029267190,-.337482512,-.185066581,.259777963],
      [-.132279381,-.002156395,.071152441,.136088505],
      [.231437251,.146628693,-.158050418,-.180335477],
      [-.022976836,.147978202,.041913245,-.057189126],
      [.641402423,.417479694,.057305682,.440976083],
      [.697961926,.138135046,.178705841,.476302207],
      [.546849072,.403570771,-.207973465,.395916849]])
    with torch.no_grad():
        model.net[0].weight.copy_(w.T)
        model.net[0].bias.copy_(torch.tensor([-.954586148,-.887055457,-.092419095,-1.236775517]))
        model.net[-1].weight.copy_(torch.tensor([[-1.152715087,-1.086618066,-.111280784,-1.538775563]]))
        model.net[-1].bias.fill_(1.468481398)
    return model

@torch.no_grad()
def calibrate(groups,preds,baseline):
    # One scalar offset folded into final-layer bias at export. No new
    # runtime protection stage. Reject rather than declare success if a
    # safe candidate sacrifices detail.
    initial=selection_report(groups,preds,0.)
    if all_safe(initial,baseline): return 0.,initial
    lo=0.; hi=max(1.,max(float(p.max()) for p in preds.values()))
    end=selection_report(groups,preds,hi)
    if not all_safe(end,baseline): raise RuntimeError("Zero correction must be safe")
    for _ in range(12):
        mid=(lo+hi)/2
        if all_safe(selection_report(groups,preds,mid),baseline): hi=mid
        else: lo=mid
    return hi,selection_report(groups,preds,hi)

@torch.no_grad()
def full_evaluate(directory,entries,frozen,device,seed,models):
    # Completely untouched final test HDRIs and independent synthetic seeds.
    accum={}
    def add(key,dataset,scenario=None):
        for strength in STRENGTHS:
            for start in range(0,len(dataset[0]),16):
                x,y=batch(dataset,slice(start,start+16),device)
                a,strong,broad,recover=rows_for(frozen,x,y,strength,scenario)
                flags=torch.stack((strong,broad,recover),1)
                results={"input":a[:,P],"unprotected":retained(a,torch.ones_like(a[:,P])),"fixed":a[:,FIX],
                         "oracle":retained(a,a[:,OPT])}
                results.update({name:retained(a,model(a[:,:14],off)) if model is not None else retained(a,torch.full_like(a[:,P],off))
                                for name,(model,off) in models.items()})
                for name,z in results.items():
                    k=(key,str(strength),name); values=metric_values(a,flags,z)
                    # Gradient error on the same 62x62 / 46x46 interior.
                    er=(z-a[:,Y]).reshape(len(x),y.shape[-2]-2,y.shape[-1]-2)
                    dx=er[:,:,1:]-er[:,:,:-1]; dy=er[:,1:,:]-er[:,:-1,:]
                    values["grad_sse"]=float(dx.double().square().sum()+dy.double().square().sum())
                    values["grad_n"]=dx.numel()+dy.numel()
                    if k not in accum: accum[k]=values
                    else:
                        for m,v in values.items(): accum[k][m]+=v
    for e in entries: add("real",source_data(directory,e))
    for i,name in enumerate(SCENARIOS): add(name,synthetic_tiles(name,48,seed+10000+i),name)
    report={}
    for (scenario,strength,model),a in accum.items():
        r=summarize(a); r["gradient_rmse"]=math.sqrt(a["grad_sse"]/a["grad_n"])
        report.setdefault(scenario,{}).setdefault(strength,{})[model]=r
    return report

def export(model,offset):
    n,h,h2=ARCHS[model.arch]
    names=["centerPQ","avgCrossDiff","avgDiagDiff","maxCrossDiff","minCrossDiff",
           "maxDiagDiff","minDiagDiff","anisoHV","anisoDiag","peakPQ","coherence2","agreement","delta","outward"]
    args=names[:12]+(["delta","localMin"] if n==14 else [])
    def fl(v): return f"{float(v):.9f}"
    def vec(a): return "float4("+", ".join(fl(v) for v in a)+")"
    layers=[l for l in model.net if isinstance(l,nn.Linear)]
    lines=[f"// Unified controller {model.arch}; returns retained raw Fast9 residual fraction.",
           "// Inputs: unscaled D4 features, peak PQ, coherence/ agreement; optional delta, localMin.",
           "float UnifiedSharpenRetention("+", ".join("float "+x for x in args)+")","{"]
    if n==14:
        lines+=["    float pos = saturate((centerPQ - localMin) / max(peakPQ-localMin, 1e-7));",
                "    float outward = delta >= 0.0 ? pos : 1.0 - pos;"]
    terms=["centerPQ"]+[f"({x} * 8.0)" for x in names[1:9]]+names[9:12]
    if n==14: terms+=["(delta * 32.0)","outward"]
    w=layers[0].weight.detach().cpu().numpy(); b=layers[0].bias.detach().cpu().numpy()
    lines+=[f"    float4 h = {vec(b)};"]
    lines.extend(f"    h += {term} * {vec(w[:,i])};" for i,term in enumerate(terms))
    lines+=["    h = max(h, 0.0.xxxx);"]
    if h2:
        w=layers[1].weight.detach().cpu().numpy(); b=layers[1].bias.detach().cpu().numpy()
        lines+=[f"    float4 h2 = {vec(b)};"]
        lines.extend(f"    h2 += h.{c} * {vec(w[:,i])};" for i,c in enumerate("xyzw"))
        lines+=["    h = max(h2, 0.0.xxxx);"]
    w=layers[-1].weight.detach().cpu().numpy()[0]; b=float(layers[-1].bias.detach().cpu()[0])-offset
    lines+=[f"    return saturate(dot(h, {vec(w)}) + ({fl(b)}));","}"]
    return "\n".join(lines)+"\n"

@torch.no_grad()
def parity(model,features,offset):
    def rounded(a): return torch.tensor(np.round(a.detach().cpu().numpy().astype(np.float64),9),device=features.device,dtype=torch.float32)
    x=features[:,:model.n]
    layers=[l for l in model.net if isinstance(l,nn.Linear)]
    for i,l in enumerate(layers):
        w=rounded(l.weight); b=rounded(l.bias)
        if i==len(layers)-1:
            b=torch.tensor([float(f"{float(l.bias[0])-offset:.9f}")],device=x.device)
        h=b[None,:].expand(len(x),len(b)).clone()
        for j in range(x.shape[1]): h=h+x[:,j:j+1]*w[:,j][None,:]
        x=h.relu() if i<len(layers)-1 else h.clamp(0,1)
    return float((x[:,0]-model(features,offset)).abs().max())

def self_test():
    torch.set_num_threads(2); torch.manual_seed(3); frozen=FrozenFast9()
    x=torch.rand(3,18,18)*.65+.15; y=(x[:,1:-1,1:-1]+.015*torch.randn(3,16,16)).clamp(0,1).unsqueeze(1)
    a,strong,broad,recover=rows_for(frozen,x,y,1.)
    assert a.shape==(3*14*14,25) and torch.isfinite(a).all()
    assert torch.allclose(retained(a,baseline_gain(a)),a[:,FIX],atol=2e-6,rtol=0)
    assert ((a[:,LOW]<=a[:,OPT])&(a[:,OPT]<=a[:,HIGH])&(a[:,HIGH]<=a[:,SAFE]+1e-6)).all()
    z=retained(a,a[:,SAFE]); allowed=torch.maximum(excursion(a[:,P],a[:,L],a[:,H]),excursion(a[:,FIX],a[:,L],a[:,H]))+.05*CODE
    assert (excursion(z,a[:,L],a[:,H])<=allowed+2e-6).all()
    f,p,d,zfix,lo,hi,q=quantities(frozen,x,y,1.)
    r=quantities(frozen,x.rot90(1,(-2,-1)),y.rot90(1,(-2,-1)),1.)
    assert torch.allclose(f.rot90(1,(-2,-1)),r[0],atol=3e-5,rtol=1e-5)
    for name in SCENARIOS:
        data=synthetic_tiles(name,2,19); assert data[0].shape==(2,50,50) and data[1].shape==(2,48,48)
        sx,sy=batch(data,slice(None),torch.device("cpu"))
        sa,*_=rows_for(frozen,sx,sy,1.,name)
        assert torch.isfinite(sa).all()
    for arch,(n,h,h2) in ARCHS.items():
        model=Controller(arch); g=model(a[:,:14])
        loss=objective(a,g); loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        assert parity(model,a[:,:14],.12345)<3e-6
        assert sum(p.numel() for p in model.parameters())==n*h+h+(h*h2+h2 if h2 else 0)+(h2 or h)+1
        assert "UnifiedSharpenRetention" in export(model,.12345)
    groups=[[a[a[:,CLASS]==i]] if (a[:,CLASS]==i).any() else [] for i in range(len(CLASSES))]
    hard,counts=hard_pools(groups,model,.45)
    assert sum(counts)>0 and sum(counts)<=sum(len(t) for g in groups for t in g)
    assert torch.isfinite(objective(a,model(a[:,:14]),.45))
    wm=warm_start(Controller("12x4-real"))
    assert parity(wm,a[:,:14],0.)<3e-6
    assert safety_limit(.00001,"strong_tail")>.00001 and safety_limit(.00001,"strong_tail",False)<.000011
    assert safety_limit(.00001,"amplification_tail")==safety_limit(.00001,"amplification_tail",False)
    print("Edge refinement: teacher, D4 symmetry, warm start, mining, tolerance and export parity passed.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",default="dataset/adaptive_halo"); p.add_argument("--out",default="dataset/distilled_edge_refinement_results")
    p.add_argument("--epochs",type=int,default=80); p.add_argument("--seeds",type=int,default=3)
    p.add_argument("--steps",type=int,default=64); p.add_argument("--batch",type=int,default=4096)
    p.add_argument("--seed",type=int,default=42); p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if args.self_test: self_test(); return
    if min(args.epochs,args.seeds,args.steps,args.batch)<=0: p.error("Positive parameters required")
    torch.set_num_threads(min(4,torch.get_num_threads())); device=torch.device("cpu")
    directory=Path(args.data); manifest=json.loads((directory/"manifest.json").read_text())
    original_train=sorted([x for x in manifest["sources"] if x["split"]=="train"],key=lambda x:x["id"])
    test=sorted([x for x in manifest["sources"] if x["split"]=="val"],key=lambda x:x["id"])
    rng=np.random.default_rng(args.seed)
    selection_ids=set(rng.choice([x["id"] for x in original_train],6,replace=False).tolist())
    train=[x for x in original_train if x["id"] not in selection_ids]; selection=[x for x in original_train if x["id"] in selection_ids]
    assert len(train)>=20 and len(test)>=6 and len({x["id"] for x in train+selection+test})==len(train+selection+test)
    print("Sources:",len(train),"train",len(selection),"selection",len(test),"test",flush=True)
    frozen=FrozenFast9().eval()
    real,synth,stats=build_training(directory,train,frozen,device,args.seed)
    groups=collect_selection(directory,selection,frozen,device,args.seed+30000)
    baseline=selection_report(groups,fixed=True)
    # Separate balanced checkpoint selection set from the natural-distribution
    # calibration metrics. Both are drawn only from the selection sources.
    combined=torch.cat([a for key,(a,_) in groups.items() if key[0]=="real"])
    vp=[]
    rng=np.random.default_rng(args.seed+32000)
    for c in range(len(CLASSES)):
        ids=torch.where(combined[:,CLASS]==c)[0]
        if len(ids):
            take=rng.choice(len(ids),min(len(ids),12000),replace=False)
            vp.append(combined[ids[torch.as_tensor(take)]])
    validation=torch.cat(vp); del combined
    print("Balanced selection rows",len(validation),flush=True)
    # Find best simple constant gain with identical safety rules.
    lo=0.; hi=1.
    for _ in range(12):
        mid=(lo+hi)/2
        if all_safe(selection_report(groups,constant=mid),baseline): lo=mid
        else: hi=mid
    constant=min([(score(selection_report(groups,constant=float(g)),baseline),float(g))
                  for g in np.linspace(0,lo,9)])[1]
    print("Safe constant retention",constant,flush=True)
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    models={"safe_constant":(None,constant),"previous_real":(warm_start(Controller("12x4-real")).eval(),0.)}; details={}; history=[]
    for arch,(n,h,h2) in ARCHS.items():
        candidates=[]
        # Include the previous model as a selection comparator. Its weights
        # are not chosen using the new evaluation results.
        for si in range(args.seeds):
            seed=args.seed+si; torch.manual_seed(seed); rng=np.random.default_rng(seed)
            m=Controller(arch)
            if si==0: warm_start(m)
            opt=torch.optim.AdamW(m.parameters(),lr=.0015 if si==0 else .004,weight_decay=1e-5)
            scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs,eta_min=.0002)
            hard=None; hard_stats=[]
            for ep in range(args.epochs):
                improve=.60*max(0.,(ep+1-.30*args.epochs)/(.70*args.epochs))
                if ep>=5 and (ep-5)%5==0:
                    hard,counts=hard_pools(real,m,improve)
                    hard_stats.append({"epoch":ep+1,"counts":counts})
                    print(f"{arch} seed {seed} hard refresh {ep+1}: {counts}",flush=True)
                m.train(); total=0.
                for _ in range(args.steps):
                    hard_n=args.batch//3 if hard is not None else 0
                    a=balanced(real,rng,args.batch-hard_n)
                    if hard_n: a=torch.cat((a,balanced(hard,rng,hard_n)))
                    logits=m.logits(a[:,:14])
                    loss=objective(a,logits.clamp(0,1),improve,logits)
                    opt.zero_grad(set_to_none=True); loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(),2); opt.step(); total+=float(loss.detach())
                scheduler.step(); m.eval()
                with torch.no_grad():
                    logits=m.logits(validation[:,:14])
                    val=float(objective(validation,logits.clamp(0,1),.60,logits))
                history.append({"arch":arch,"seed":seed,"epoch":ep+1,"train_loss":total/args.steps,"selection_loss":val})
                print(f"{arch} seed {seed} epoch {ep+1:02d}/{args.epochs} train={total/args.steps:.6f} selection={val:.6f}",flush=True)
                # Select on actual quality and protection metrics at regular
                # checkpoints, not the lowest aggregate training loss.
                if (ep+1)%10==0 or ep+1==args.epochs:
                    preds=selection_predictions(groups,m)
                    state={k:v.detach().clone() for k,v in m.state_dict().items()}
                    for offset in (0.,.005,.015,.025):
                        report=selection_report(groups,preds,offset)
                        rank=selection_rank(report,baseline)
                        candidates.append((rank,val,seed,ep+1,state,offset))
                        history.append({"arch":arch,"seed":seed,"epoch":ep+1,"offset":offset,"metric_rank":list(rank)})
                        print(f"{arch} candidate {seed}/{ep+1} offset={offset:.3f} rank={rank}",flush=True)
            history.append({"arch":arch,"seed":seed,"hard_mining_refreshes":hard_stats})
        if not candidates: raise RuntimeError("No checkpoint")
        rank,val,seed,ep,state,offset=min(candidates,key=lambda x:x[0])
        m=Controller(arch); m.load_state_dict(state); m.eval()
        error=parity(m,validation[:,:14],offset)
        if error>3e-6: raise RuntimeError(f"Export parity failed {arch}: {error}")
        models[arch]=(m,offset)
        selected_report=selection_report(groups,selection_predictions(groups,m),offset)
        details[arch]={"parameters":sum(p.numel() for p in m.parameters()),"macs":n*h+(h*h2 if h2 else 0)+(h2 or h),
                       "seed":seed,"epoch":ep,"offset":offset,"selection_loss":val,"selection_score":rank[-1],
                       "selection_safety_passed":all_safe(selected_report,baseline),
                       "selection_safety_violation":safety_violation(selected_report,baseline),
                       "selection_rank":list(rank),"synthetic_fraction":0.,"export_max_abs_error":error}
        torch.save({"arch":arch,"state_dict":state,"offset":offset},out/(arch+".pt"))
        (out/(arch+".hlsl")).write_text(export(m,offset))
    # Fix ranking BEFORE looking at test results; test is an acceptance
    # gate, not another hyperparameter selection loop.
    selected=min(details,key=lambda a:(not details[a]["selection_safety_passed"],details[a]["selection_safety_violation"],details[a]["selection_score"]))
    report=full_evaluate(directory,test,frozen,device,args.seed+60000,models)
    acceptance={}
    for arch in details:
        checks=[]
        for scenario,by_strength in report.items():
            for strength,by_model in by_strength.items():
                a=by_model[arch]; f=by_model["fixed"]
                checks.append({"scenario":scenario,"strength":strength,"safety":safety_ok(a,f,scenario),"strict_safety":safety_ok(a,f,scenario,False),
                   "reconstruction":a["pq_rmse"]<=f["pq_rmse"]+1e-8,
                   "gradient":a["gradient_rmse"]<=f["gradient_rmse"]+1e-8,
                   "useful_improvement":(1-a["useful_mae"]/f["useful_mae"]) if f["useful_mae"] and a["useful_mae"] is not None else None,
                   "recovery_improvement":(1-a["recoverable_mae"]/f["recoverable_mae"]) if f["recoverable_mae"] and a["recoverable_mae"] is not None else None})
        real_checks=[x for x in checks if x["scenario"]=="real"]
        # Parity is the immediate goal; 5% nominal recoverable improvement
        # is a stretch goal. Also evaluate all synthetic safety.
        nominal=next(x for x in real_checks if x["strength"]=="1.0")
        safety=all(x["safety"] for x in checks)
        reconstruction=all(x["reconstruction"] and x["gradient"] for x in real_checks)
        detail=all(x["recovery_improvement"] is not None and x["recovery_improvement"]>=0 and x["useful_improvement"] is not None and x["useful_improvement"]>=0 for x in real_checks) and nominal["recovery_improvement"]>=0
        acceptance[arch]={"passes_safety":safety,"passes_strict_safety":all(x["strict_safety"] for x in checks),
                          "passes_real_safety":all(x["safety"] for x in real_checks),"passes_real_reconstruction":reconstruction,"passes_detail":detail,
                          "recommended_for_visual_testing":safety and reconstruction and detail and details[arch]["selection_safety_passed"],"recovery_stretch_goal_met":nominal["recovery_improvement"] is not None and nominal["recovery_improvement"]>=.05,"checks":checks}
    result={"frozen_shader_commit":WEIGHTS["shader_commit"],"data_manifest_sha256":hashlib.sha256((directory/"manifest.json").read_bytes()).hexdigest(),
            "training_sources":[e["id"] for e in train],"selection_sources":[e["id"] for e in selection],"test_sources":[e["id"] for e in test],
            "synthetic_scenarios":SCENARIOS,"classes":CLASSES,"mining_counts":stats,
            "hard_mining":{"warmup_epochs":5,"refresh_every":5,"top_fraction":.25,"real_batch_fraction":1/3},"max_calibration_offset":.025,
            "halo_tolerance":{"strong_mean_relative":HALO_MEAN_REL,"strong_mean_absolute":HALO_MEAN_ABS,"strong_tail_absolute":HALO_TAIL_ABS,"broad_relative":BROAD_REL,"broad_tail_absolute":BROAD_TAIL_ABS},"warm_start_run":46688350227,
            "models":details,"safe_constant":constant,"selected_on_selection_only":selected,
            "acceptance":acceptance,"test":report,"history":history}
    (out/"validation.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps({k:v for k,v in result.items() if k not in ("history","mining_counts")},indent=2),flush=True)

if __name__=="__main__": main()
