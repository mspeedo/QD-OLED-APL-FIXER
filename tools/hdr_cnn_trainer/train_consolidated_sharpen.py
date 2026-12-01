#!/usr/bin/env python3
"""Distill the tested two-network X36 shader into one signed residual MLP.
Real HDRI training only; compare three compact architectures to the exact teacher.
"""
import argparse, hashlib, json, math
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import train_distilled_edge_refinement as prev
from adaptive_halo_runtime import FrozenFast9, WEIGHTS
from train_adaptive_halo import batch, excursion

P,D,Y,L,H,FIX,SAFE,OPT,LOW,HIGH,CLASS=range(14,25)
T=25
CODE=prev.CODE
STRENGTHS=prev.STRENGTHS
SCENARIOS=prev.SCENARIOS
ARCHS={"12x4x4":(12,4,4,1),"12x6":(12,6,1),"12x6x4":(12,6,4,1)}
CLASSES=("teacher_useful","teacher_suppressed","isolated_spike","ordinary_detail",
         "partial_retention","flat_or_small","strong_edge","directional_leakage")
QUOTAS=np.array([.20,.12,.12,.14,.08,.04,.22,.08])
TEACHER=json.loads(Path(__file__).with_name("consolidation_teacher.json").read_text())

class FrozenRetention(nn.Module):
    def __init__(self):
        super().__init__()
        for k in ("w1","b1","w2","b2"):
            self.register_buffer(k,torch.tensor(TEACHER[k],dtype=torch.float32))
    def forward(self,f):
        return ((f[:,:12]@self.w1+self.b1).relu()@self.w2+self.b2).clamp(0,1)

class Student(nn.Module):
    def __init__(self,arch):
        super().__init__()
        self.arch=arch
        widths=ARCHS[arch]
        layers=[]
        for i,(a,b) in enumerate(zip(widths,widths[1:])):
            layers.append(nn.Linear(a,b))
            if i<len(widths)-2:
                layers.append(nn.ReLU())
        self.net=nn.Sequential(*layers)
        nn.init.uniform_(self.net[-1].weight,-.05,.05)
        nn.init.zeros_(self.net[-1].bias)
    def logits(self,f): return self.net(f[:,:12]).squeeze(-1)
    def forward(self,f): return self.logits(f).clamp(-.5,.5)

def output(p,r,strength):
    d=r*.22*strength
    guard=torch.where(d>0,(p*32).clamp(0,1),torch.ones_like(p))
    return (p+d*guard).clamp(0,1)

@torch.no_grad()
def training_rows(frozen,retention,x,y):
    a,strong,broad,_=prev.rows_for(frozen,x,y,1.)
    g=retention(a)
    raw=a[:,D]/.22
    target=raw*g
    a=torch.column_stack((a,target))
    p=a[:,P]
    z=output(p,target,1.)
    useful=(p-a[:,Y]).abs()>(z-a[:,Y]).abs()+.15*CODE
    label=torch.full_like(p,3,dtype=torch.long)
    label[(g>.15)&(g<.85)]=4
    label[useful]=0
    label[(g<.15)&(raw.abs()>.005)]=1
    # Training categories only. No thresholds in the inference path.
    spike=torch.maximum(-a[:,3],a[:,4])/8
    label[(spike>.055)&(raw.abs()>.005)]=2
    label[(raw.abs()<.005)|(a[:,3:7].abs().amax(1)<.008)]=5
    leak=excursion(output(p,raw,1.),a[:,L],a[:,H])-torch.maximum(
        excursion(z,a[:,L],a[:,H]),excursion(p,a[:,L],a[:,H]))
    label[broad&(leak>.25*CODE)]=7
    label[strong]=6  # Include even small/zero teacher corrections to learn the safety boundary.
    a[:,CLASS]=label.float()
    return a

@torch.no_grad()
def mine_source(dataset,frozen,retention,rng,cap):
    rows=[None]*len(CLASSES); keys=[None]*len(CLASSES)
    counts=np.zeros(len(CLASSES),dtype=np.int64)
    for start in range(0,len(dataset[0]),16):
        x,y=batch(dataset,slice(start,start+16),torch.device("cpu"))
        a=training_rows(frozen,retention,x,y).numpy()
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
    return [torch.from_numpy(z) if z is not None else None for z in rows],counts.tolist()

def build_pools(directory,entries,frozen,retention,seed,cap):
    pools=[]; stats={}
    for i,e in enumerate(entries):
        rows,counts=mine_source(prev.source_data(directory,e),frozen,retention,np.random.default_rng(seed+i),cap)
        pools.append(rows); stats[e["id"]]=counts
        print("mined",e["id"],counts,flush=True)
    return [[r[c] for r in pools if r[c] is not None] for c in range(len(CLASSES))],stats

def sample(pools,rng,n):
    weights=QUOTAS*np.array([bool(g) for g in pools]); weights/=weights.sum()
    out=[]
    for group,ct in zip(pools,rng.multinomial(n,weights)):
        if not ct: continue
        for pool,k in zip(group,rng.multinomial(ct,np.ones(len(group))/len(group))):
            if k: out.append(pool[torch.as_tensor(rng.integers(len(pool),size=k))])
    return torch.cat(out)

def loss_rows(a,logits,improve):
    r=logits.clamp(-.5,.5); t=a[:,T]
    p,y,lo,hi=[a[:,i] for i in (P,Y,L,H)]
    zt=output(p,t,1.)
    allowed=torch.maximum(excursion(p,lo,hi),excursion(zt,lo,hi))
    # Optional modest reference-aware fine-tuning, never abandoning the
    # teacher or changing its correction sign. Intersect safe output and
    # residual intervals; skip if the teacher is not itself feasible.
    g=torch.where(t>=0,(p*32).clamp_min(1e-8).clamp_max(1),torch.ones_like(p))
    desired=(y-p)/(.22*g)
    lower=(lo-allowed-p)/(.22*g); upper=(hi+allowed-p)/(.22*g)
    rlo=torch.minimum(t*.75,t*1.25).clamp(-.5,.5)
    rhi=torch.maximum(t*.75,t*1.25).clamp(-.5,.5)
    low=torch.maximum(rlo,lower); high=torch.minimum(rhi,upper)
    best=torch.maximum(low,torch.minimum(desired,high))
    best=torch.where((low<=high)&((output(p,best,1.)-y).abs()<(zt-y).abs()),best,t)
    target=t+(best-t)*improve
    scale=t.abs().clamp_min(.035)
    residual=((r-target)/.08).square()+.20*((r-target)/scale).square()
    # Absolute output-space protection, useful correction retention, and
    # direct teacher imitation at all three supported intensities.
    protect=0.; preserve=0.; imitate=0.
    rare=(a[:,CLASS]==6)|(a[:,CLASS]==7)
    spike=(a[:,CLASS]==2)
    for strength in STRENGTHS:
        z=output(p,r,strength); teacher=output(p,t,strength)
        allowed=torch.maximum(excursion(p,lo,hi),excursion(teacher,lo,hi))
        extra=(excursion(z,lo,hi)-allowed).clamp_min(0)
        protect=protect+(extra/(.006*strength)).square()*(1+3*rare+2*spike)
        # Strong-edge excursions were the dominant V1 failure. Match the teacher's
        # added-excursion mean and penalize new >1-code tails at every intensity.
        edge=(a[:,CLASS]==6)
        base_exc=excursion(p,lo,hi)
        added=(excursion(z,lo,hi)-base_exc).clamp_min(0)
        teacher_added=(excursion(teacher,lo,hi)-base_exc).clamp_min(0)
        edge_extra=(added-teacher_added).clamp_min(0)
        tail_extra=(added-torch.maximum(teacher_added,torch.full_like(added,CODE*.5))).clamp_min(0)
        protect=protect+edge*(4*(edge_extra/(.002*strength)).square()+2*(tail_extra/CODE).square())
        useful=(p-y).abs()>(teacher-y).abs()+.15*CODE
        regret=((z-y).abs()-(teacher-y).abs()).clamp_min(0)
        preserve=preserve+(regret/(.008*strength)).square()*useful
        # Explicit amplification penalty for isolated real-image spikes.
        protect=protect+spike*(regret/(.008*strength)).square()
        imitate=imitate+((z-teacher)/(.02*strength)).square()
    return residual+2*protect/3+1.5*preserve/3+.25*imitate/3+4*(logits-r).square()

@torch.no_grad()
def hard_pools(pools,model,improve):
    out=[]
    for group in pools:
        picked=[]
        for a in group:
            k=max(1,len(a)//4)
            idx=torch.topk(loss_rows(a,model.logits(a),improve),k,sorted=False).indices
            picked.append(a[idx])
        out.append(picked)
    return out

@torch.no_grad()
def evaluate(directory,entries,frozen,retention,models,seed,synthetic_count):
    acc={}
    def add(key,dataset,scenario=None):
        for start in range(0,len(dataset[0]),16):
            x,y=batch(dataset,slice(start,start+16),torch.device("cpu"))
            a0,*_=prev.rows_for(frozen,x,y,1.,scenario)
            rteacher=a0[:,D]/.22*retention(a0)
            rstudents={name:m(a0) for name,m in models.items()}
            for strength in STRENGTHS:
                a,strong,broad,recover=prev.rows_for(frozen,x,y,strength,scenario)
                flags=torch.stack((strong,broad,recover),1)
                p=a[:,P]; zt=output(p,rteacher,strength)
                # Same original useful/recoverable subsets as prior experiments;
                # additionally report teacher-distillation RMSE on all pixels.
                results={"input":p,"fixed":a[:,FIX],"two_network":zt}
                results.update({name:output(p,r,strength) for name,r in rstudents.items()})
                for name,z in results.items():
                    v=prev.metric_values(a,flags,z)
                    er=(z-a[:,Y]).reshape(len(x),y.shape[-2]-2,y.shape[-1]-2)
                    dx=er[:,:,1:]-er[:,:,:-1]; dy=er[:,1:,:]-er[:,:-1,:]
                    v["grad_sse"]=float(dx.double().square().sum()+dy.double().square().sum())
                    v["grad_n"]=dx.numel()+dy.numel()
                    v["teacher_sse"]=float((z-zt).double().square().sum())
                    k=(key,str(strength),name)
                    if k not in acc: acc[k]=v
                    else:
                        for m,val in v.items(): acc[k][m]+=val
    for e in entries: add("real",prev.source_data(directory,e))
    for i,name in enumerate(SCENARIOS): add(name,prev.synthetic_tiles(name,synthetic_count,seed+10000+i),name)
    report={}
    for (scenario,strength,model),a in acc.items():
        r=prev.summarize(a)
        r["gradient_rmse"]=math.sqrt(a["grad_sse"]/a["grad_n"])
        r["teacher_rmse"]=math.sqrt(a["teacher_sse"]/a["n"])
        report.setdefault(scenario,{}).setdefault(strength,{})[model]=r
    return report

QUALITY=("pq_rmse","gradient_rmse","useful_mae","recoverable_mae")
def checks_for(report,name):
    checks=[]
    for scenario,by_strength in report.items():
        for strength,m in by_strength.items():
            a,t=m[name],m["two_network"]
            ratios={k:(a[k]/t[k]-1) if t[k] not in (None,0) and a[k] is not None else None for k in QUALITY}
            excess=[]
            for k in prev.safety_metrics(scenario):
                if t[k] is None: continue
                floor=.0001 if k.endswith("tail") else 1e-6
                limit=prev.safety_limit(t[k],k,True)
                excess.append(max(0.,a[k]-limit)/max(t[k],floor))
            checks.append(dict(scenario=scenario,strength=strength,
                safety=prev.safety_ok(a,t,scenario,True),strict_safety=prev.safety_ok(a,t,scenario,False),
                safety_vs_original=prev.safety_ok(a,m["fixed"],scenario,True),
                quality_regression=ratios,halo_deficit=max(excess,default=0.),
                teacher_rmse=a["teacher_rmse"]))
    return checks

def rank(report,name):
    checks=checks_for(report,name)
    real=[c for c in checks if c["scenario"]=="real"]
    synth=[c for c in checks if c["scenario"]!="real"]
    quality=[v for c in real for v in c["quality_regression"].values() if v is not None]
    # Predeclared 0.5% near-parity band is an experimental visual-test gate;
    # exact no-regression is reported separately. Do not rank only by RMSE.
    qbad=max(0.,max(quality,default=0.)-.005)
    hbad=max(c["halo_deficit"] for c in real)
    real_pass=all(c["safety"] for c in real) and qbad==0.
    sbad=float(np.mean([min(c["halo_deficit"],10.) for c in synth]))
    return (not real_pass,qbad+hbad,not all(c["safety"] for c in synth),sbad,
            float(np.mean(quality)),float(np.mean([c["teacher_rmse"] for c in real])))

NAMES=["centerPQ","avgCrossDiff","avgDiagDiff","maxCrossDiff","minCrossDiff",
       "maxDiagDiff","minDiagDiff","anisoHV","anisoDiag","peakPQ","coherence2","agreement"]

def export(model):
    # Split wide layers into native float4 / float2 groups; no texture loads,
    # arrays, dynamic loops or new runtime protection gates.
    def fl(v): return f"{float(v):.9f}"
    def vec(v): return ("float"+str(len(v))+"("+", ".join(fl(x) for x in v)+")") if len(v)>1 else fl(v[0])
    terms=[NAMES[0]]+[f"({n} * 8.0)" for n in NAMES[1:9]]+NAMES[9:]
    lines=["// Direct signed protected residual (before user intensity and output guard).",
           "float RunUnifiedNeuralSharpen("+", ".join("float "+x for x in NAMES)+")","{"]
    layers=[l for l in model.net if isinstance(l,nn.Linear)]
    for i,l in enumerate(layers):
        w=l.weight.detach().numpy(); b=l.bias.detach().numpy()
        if i==len(layers)-1:
            parts=[f"({fl(b[0])})"]+[f"{term} * ({fl(w[0,j])})" for j,term in enumerate(terms)]
            lines.append("    return clamp("+" + ".join(parts)+", -0.5, 0.5);")
            break
        next_terms=[]
        for start in range(0,len(b),4):
            stop=min(start+4,len(b)); n=stop-start; name=f"h{i}_{start//4}"
            ty="float"+str(n) if n>1 else "float"
            lines.append(f"    {ty} {name} = {vec(b[start:stop])};")
            for j,term in enumerate(terms):
                lines.append(f"    {name} += {term} * {vec(w[start:stop,j])};")
            lines.append(f"    {name} = max({name}, 0.0);")
            next_terms.extend([name+"."+c for c in "xyzw"[:n]] if n>1 else [name])
        terms=next_terms
    return "\n".join(lines+["}"])+"\n"

@torch.no_grad()
def parity(model,a):
    x=a[:,:12]
    layers=[l for l in model.net if isinstance(l,nn.Linear)]
    for i,l in enumerate(layers):
        w=torch.from_numpy(np.round(l.weight.detach().numpy().astype(np.float64),9).astype(np.float32))
        b=torch.from_numpy(np.round(l.bias.detach().numpy().astype(np.float64),9).astype(np.float32))
        h=b[None,:].expand(len(x),len(b)).clone()
        for j in range(x.shape[1]): h=h+x[:,j:j+1]*w[:,j][None,:]
        x=h.relu() if i<len(layers)-1 else h.clamp(-.5,.5)
    return float((x[:,0]-model(a)).abs().max())

def self_test():
    torch.set_num_threads(2); torch.manual_seed(3)
    f=FrozenFast9(); t=FrozenRetention()
    x=torch.rand(3,18,18)*.65+.15
    y=(x[:,1:-1,1:-1]+.015*torch.randn(3,16,16)).clamp(0,1).unsqueeze(1)
    a=training_rows(f,t,x,y)
    assert a.shape==(3*14*14,26) and torch.isfinite(a).all()
    assert (a[:,T].abs()<=.5).all()
    b,*_=prev.rows_for(f,x,y,1.)
    assert torch.allclose(output(a[:,P],a[:,T],1.),prev.retained(b,t(b)),atol=2e-7,rtol=0)
    for strength in STRENGTHS:
        bs,*_=prev.rows_for(f,x,y,strength)
        assert torch.allclose(output(a[:,P],a[:,T],strength),prev.retained(bs,t(bs)),atol=2e-7,rtol=0)
    # Verify D4 symmetry and independent teacher output parity.
    r=training_rows(f,t,x.rot90(1,(-2,-1)),y.rot90(1,(-2,-1)))
    assert torch.allclose(a[:,T].reshape(3,14,14).rot90(1,(-2,-1)),r[:,T].reshape(3,14,14),atol=2e-5,rtol=1e-5)
    for arch in ARCHS:
        m=Student(arch)
        loss=loss_rows(a,m.logits(a),.2).mean(); loss.backward()
        assert torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
        assert parity(m,a)<3e-6 and "RunUnifiedNeuralSharpen" in export(m)
    print("Consolidation self-test: exact teacher, D4, output parity, gradients, export passed.",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",default="dataset/consolidated_120"); p.add_argument("--out",default="dataset/consolidated_results")
    p.add_argument("--epochs",type=int,default=160); p.add_argument("--seeds",type=int,default=3)
    p.add_argument("--steps",type=int,default=128); p.add_argument("--batch",type=int,default=4096)
    p.add_argument("--seed",type=int,default=42); p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if args.self_test: self_test(); return
    if min(args.epochs,args.seeds,args.steps,args.batch)<=0: p.error("positive parameters required")
    torch.set_num_threads(min(4,torch.get_num_threads()))
    directory=Path(args.data); manifest=json.loads((directory/"manifest.json").read_text())
    train,selection,test=([x for x in manifest["sources"] if x["role"]==role]
                          for role in ("train","selection","test"))
    if (len(train),len(selection),len(test))!=(78,18,24):
        raise RuntimeError("Expanded experiment requires exact 78/18/24 source split")
    assert len({x["id"] for x in train+selection+test})==120
    f=FrozenFast9().eval(); t=FrozenRetention().eval()
    pools,stats=build_pools(directory,train,f,t,args.seed,3200)
    valp,_=build_pools(directory,selection,f,t,args.seed+30000,800)
    val=sample(valp,np.random.default_rng(args.seed+32000),65536)
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    models={}; details={}; history=[]
    # Screen every epoch on balanced selection loss, then evaluate a small
    # fixed shortlist on full natural-distribution images and stress cases.
    for arch,widths in ARCHS.items():
        shortlist=[]
        for si in range(args.seeds):
            seed=args.seed+si; torch.manual_seed(seed); rng=np.random.default_rng(seed)
            m=Student(arch); opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=1e-6)
            scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs,eta_min=.00015)
            best=[]; hard=None
            for ep in range(args.epochs):
                improve=.20*max(0.,(ep+1-.60*args.epochs)/(.40*args.epochs))
                if ep>=10 and (ep-10)%10==0: hard=hard_pools(pools,m,improve)
                total=0.; m.train()
                for _ in range(args.steps):
                    hn=args.batch//2 if hard is not None else 0
                    a=sample(pools,rng,args.batch-hn)
                    if hn: a=torch.cat((a,sample(hard,rng,hn)))
                    loss=loss_rows(a,m.logits(a),improve).mean()
                    opt.zero_grad(set_to_none=True); loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(),2.); opt.step(); total+=float(loss.detach())
                scheduler.step(); m.eval()
                with torch.no_grad(): vl=float(loss_rows(val,m.logits(val),.0).mean())
                history.append(dict(arch=arch,seed=seed,epoch=ep+1,train_loss=total/args.steps,selection_loss=vl))
                print(f"{arch} seed {seed} epoch {ep+1}/{args.epochs}: {total/args.steps:.6f} / {vl:.6f}",flush=True)
                if math.isfinite(vl):
                    state={k:v.detach().clone() for k,v in m.state_dict().items()}
                    best.append((vl,seed,ep+1,state)); best.sort(key=lambda q:q[0]); best=best[:2]
                    if ep+1 in (max(1,int(.60*args.epochs)),args.epochs): shortlist.append((vl,seed,ep+1,state))
            shortlist.extend(best)
        unique={(seed,ep):(vl,seed,ep,state) for vl,seed,ep,state in shortlist}
        if not unique: raise RuntimeError("no finite checkpoint")
        candidates={}
        for vl,seed,ep,state in unique.values():
            m=Student(arch); m.load_state_dict(state); m.eval()
            candidates[f"{seed}-{ep}"]=m
        # One shared full evaluation per architecture, reuse teacher/features.
        rep=evaluate(directory,selection,f,t,candidates,args.seed+30000,24)
        ranked=[]
        for name,m in candidates.items():
            seed,ep=map(int,name.split("-")); vl,_,_,state=unique[(seed,ep)]
            key=rank(rep,name); ranked.append((key,vl,seed,ep,state))
            print(f"{arch} candidate {name}: {key}",flush=True)
            history.append(dict(arch=arch,seed=seed,epoch=ep,metric_rank=list(key)))
        key,vl,seed,ep,state=min(ranked,key=lambda q:q[0])
        m=Student(arch); m.load_state_dict(state); m.eval()
        pe=parity(m,val)
        if pe>3e-6: raise RuntimeError(f"export parity {arch}: {pe}")
        details[arch]=dict(parameters=sum(p.numel() for p in m.parameters()),
            macs=sum(a*b for a,b in zip(widths,widths[1:])),seed=seed,epoch=ep,
            selection_rank=list(key),selection_loss=vl,export_max_abs_error=pe)
        models[arch]=m
        torch.save(dict(arch=arch,state_dict=state),out/(arch+".pt"))
        (out/(arch+".hlsl")).write_text(export(m))
    # Pick based on selection only, not the reused final HDRI test set.
    selected=min(details,key=lambda n:(tuple(details[n]["selection_rank"]),details[n]["macs"]))
    report=evaluate(directory,test,f,t,models,args.seed+60000,48)
    # Separate legacy test subset for apples-to-apples comparison to V1.
    legacy_test=evaluate(directory,[e for e in test if e['corpus']=='legacy_protection'],f,t,models,args.seed+60000,48)
    acceptance={}
    for name in models:
        checks=checks_for(report,name); real=[c for c in checks if c["scenario"]=="real"]
        quality=[v for c in real for v in c["quality_regression"].values() if v is not None]
        acceptance[name]=dict(real_halo_parity=all(c["safety"] for c in real),
            strict_real_halo_parity=all(c["strict_safety"] for c in real),
            exact_real_quality_parity=all(v<=0. for v in quality),
            near_real_quality_parity=all(v<=.005 for v in quality),
            all_stress_parity=all(c["safety"] for c in checks if c["scenario"]!="real"),
            selection_real_near_parity=not details[name]["selection_rank"][0],
            checks=checks)
    result=dict(teacher=TEACHER,frozen_shader_commit=WEIGHTS["shader_commit"],
        data_manifest_sha256=hashlib.sha256((directory/"manifest.json").read_bytes()).hexdigest(),
        training_sources=[e["id"] for e in train],selection_sources=[e["id"] for e in selection],
        test_sources=[e["id"] for e in test],training_classes=CLASSES,mining_counts=stats,
        synthetic_training_fraction=0.,models=details,selected_on_selection_only=selected,
        acceptance=acceptance,test=report,legacy_test=legacy_test,
        globally_teacher_unseen_verified=False,original_fast9_manifest_available=False,
        config=dict(epochs=args.epochs,seeds=args.seeds,steps=args.steps,batch=args.batch,hard_fraction=.5,quotas=QUOTAS.tolist()),history=history)
    (out/"validation.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps({k:v for k,v in result.items() if k not in ("history","mining_counts")},indent=2),flush=True)

if __name__=="__main__": main()
