#!/usr/bin/env python3
"""V2: artifact-aware pixel mining + oracle supervision for the same 15 weights."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from adaptive_halo_runtime import AdaptiveMask,FrozenFast9,WEIGHTS,prepare,output,export_hlsl,export_parity
from train_adaptive_halo import read_split,batch,gt_bounds,excursion,evaluate,print_report

NAMES=("halo_proxy","useful_texture","useful_edge","excessive","fine_bright","ambiguous")
PROPORTIONS=np.array([.25,.25,.20,.15,.10,.05])
# Matrix layout: five features, p,d,bounded,gate,floor,y,refLo,refHi,fixedMask,oracle,scale.
P,D,B,G,S,Y,L,H,FIX,TARGET,SCALE=range(5,16)

def predict(model,x):
    return F.linear(F.relu(F.linear(x,model.fc1.weight[:,:,0,0],model.fc1.bias)),
                    model.fc2.weight[:,:,0,0],model.fc2.bias).squeeze(-1).clamp(0,1)

def flat_output(a,m):
    delta=(a[:,D]+m*(a[:,B]-a[:,D]))*(1-m)
    guard=torch.where(delta>0,(a[:,P]*32).clamp(0,1),torch.ones_like(delta))
    return (a[:,P]+delta*guard).clamp(0,1)

def cost(a,z):
    # Penalize excursions introduced by sharpening, not an already
    # degraded input's excursion. Protect coherent edges especially.
    base=excursion(a[:,P],a[:,L],a[:,H])
    ex=excursion(z,a[:,L],a[:,H])
    fixed_ex=excursion(flat_output(a,a[:,FIX]),a[:,L],a[:,H])
    scale=a[:,SCALE]
    directional=a[:,0]*a[:,1]
    added=(ex-base).clamp_min(0)/scale
    regression=(ex-torch.maximum(base,fixed_ex)-.00025).clamp_min(0)/scale
    return ((z-a[:,Y])/scale).square()+4*(.25+.75*directional)*added.square()+12*directional*regression.square()

@torch.no_grad()
def oracle(a,steps=32):
    best=torch.full_like(a[:,P],float("inf"))
    target=a[:,S].clone()
    for j in range(steps+1):
        m=torch.maximum(a[:,S],torch.full_like(target,j/steps))
        z=flat_output(a,m*a[:,G])
        c=cost(a,z)
        better=c<best
        best=torch.where(better,c,best)
        target=torch.where(better,m,target)
    return target,best

@torch.no_grad()
def mine_batch(frozen,x,y,intensity):
    q=prepare(frozen,x,intensity)
    lo,hi=gt_bounds(y)
    # Exclude tile margins and pixels with no material opportunity to
    # change output (including pixels fully protected by safety floor).
    zero=output(q,torch.zeros_like(q["gate"]))
    most=output(q,q["gate"])
    least=output(q,q["floor"]*q["gate"])
    opportunity=(least-most).abs()
    active=(q["gate"]>.08)&(q["floor"]<.98)&(opportunity>.001)
    active[:,:,:1,:]=False; active[:,:,-1:,:]=False
    active[:,:,:,:1]=False; active[:,:,:,-1:]=False
    active=active[:,0]
    def pick(t): return t[:,0][active]
    feat=q["features"].permute(0,2,3,1)[active]
    if not len(feat): return torch.empty((0,16),device=x.device),torch.empty(0,dtype=torch.long,device=x.device)
    a=torch.column_stack((feat,pick(q["p"]),pick(q["d"]),pick(q["bounded"]),
                         pick(q["gate"]),pick(q["floor"]),pick(y),pick(lo),pick(hi),
                         pick(q["baseline"]),torch.zeros(len(feat),device=x.device),
                         pick(opportunity.clamp_min(.002))))
    u=pick(zero); original=a[:,P]
    added=excursion(u,a[:,L],a[:,H])-excursion(original,a[:,L],a[:,H])
    improve=(original-a[:,Y]).abs()-(u-a[:,Y]).abs()
    direction=(a[:,0]>.65)&(a[:,1]>.70)
    bright=a[:,3]>.65
    halo=(added>1/1023)&(direction|bright)
    useful=(improve>.0005)&(added<.0005)
    fine=bright&(~direction)&(a[:,2]<.65)
    labels=torch.full((len(a),),5,dtype=torch.long,device=x.device)
    # Disjoint, ordered classes. These are measurable proxies, not
    # human-annotated halo or specular labels.
    labels[improve<-.0005]=3
    labels[fine]=4
    labels[useful&~direction]=1
    labels[useful&direction]=2
    labels[halo]=0
    a[:,TARGET],_=oracle(a)
    return a,labels

@torch.no_grad()
def build_pool(dataset,frozen,device,rng,batch_size,tiles_per_chunk,limit):
    # Scan every tile exactly once at each of three strengths, then
    # retain a bounded uniform random reservoir per class/target bin.
    # Top random keys implement unbiased sampling without replacement.
    rows=[[] for _ in range(18)]; keys=[[] for _ in range(18)]
    capacity=max(256,limit//18)
    seen=np.zeros((6,3),dtype=np.int64)
    order=rng.permutation(len(dataset[0]))
    for strength in (.5,1.,1.5):
        for start in range(0,len(order),batch_size):
            x,y=batch(dataset,order[start:start+batch_size],device)
            a,labels=mine_batch(frozen,x,y,strength)
            if not len(a): continue
            a=a.cpu().numpy(); labels=labels.cpu().numpy()
            bins=np.digitize(a[:,TARGET],[.2,.8])
            for i in range(6):
                for j in range(3):
                    idx=np.flatnonzero((labels==i)&(bins==j)); n=len(idx)
                    seen[i,j]+=n
                    if not n: continue
                    k=i*3+j
                    r=rng.random(n)
                    if n>capacity:
                        ix=np.argpartition(r,-capacity)[-capacity:]; idx=idx[ix]; r=r[ix]
                    ar=a[idx]
                    if len(rows[k]):
                        ar=np.concatenate((rows[k],ar)); r=np.concatenate((keys[k],r))
                    if len(r)>capacity:
                        ix=np.argpartition(r,-capacity)[-capacity:]; ar=ar[ix]; r=r[ix]
                    rows[k]=ar; keys[k]=r
        print(f"Mined intensity {strength}: {int(seen.sum()):,} eligible pixels so far",flush=True)
    stats={NAMES[i]:{"eligible_by_target_bin":seen[i].tolist(),
                     "retained_by_target_bin":[len(rows[i*3+j]) for j in range(3)]} for i in range(6)}
    print(json.dumps(stats,indent=2),flush=True)
    pools=[torch.as_tensor(a,device=device,dtype=torch.float32) if len(a) else None for a in rows]
    if sum(len(a) for a in rows)<100: raise RuntimeError("Too few actionable pixels")
    return pools,stats

def balanced(pools,rng,n):
    # Allocate requested category proportions over available classes,
    # then equalize nonempty target bins within each class.
    weights=np.array([PROPORTIONS[i] if any(pools[i*3+j] is not None for j in range(3)) else 0 for i in range(6)])
    weights/=weights.sum()
    counts=rng.multinomial(n,weights)
    out=[]
    for i,ct in enumerate(counts):
        nonempty=[pools[i*3+j] for j in range(3) if pools[i*3+j] is not None]
        if not ct: continue
        for pool,k in zip(nonempty,rng.multinomial(ct,np.ones(len(nonempty))/len(nonempty))):
            if k:
                ids=torch.as_tensor(rng.integers(len(pool),size=k),device=pool.device)
                out.append(pool[ids])
    return torch.cat(out)

def objective(a,pred):
    effective=torch.maximum(pred,a[:,S])
    z=flat_output(a,effective*a[:,G])
    # Normalize supervision in the actionable interval. The raw network
    # has no meaningful label below the deterministic floor.
    mask_error=((effective-a[:,TARGET])/(1-a[:,S]).clamp_min(.1)).square()
    return (.8*mask_error+.2*cost(a,z)).mean()

class Constant(nn.Module):
    def __init__(self,value):
        super().__init__(); self.value=float(value)
    def forward(self,f):
        return torch.full_like(f[:,0:1],self.value)

def v1_model(device):
    # Exact exported weights of completed first experiment (run 46672160557).
    m=AdaptiveMask().to(device)
    with torch.no_grad():
        m.fc1.weight.copy_(torch.tensor([[-.001344001,-.127630025,-.194124043,.077964112,-.244796693],
            [-.114120536,.187034488,-.023593374,.267054230,-.109181456]],device=device)[:,:,None,None])
        m.fc1.bias.copy_(torch.tensor([.316656321,.468953848],device=device))
        m.fc2.weight.copy_(torch.tensor([.012526665,-.090536997],device=device)[None,:,None,None])
        m.fc2.bias.fill_(.396050721)
    return m.eval()

@torch.no_grad()
def pool_report(model,constant,pools):
    report={}
    for i,name in enumerate(NAMES):
        selected=[p for p in pools[i*3:i*3+3] if p is not None]
        if not selected: continue
        a=torch.cat(selected)
        raw=predict(model,a[:,:5])
        report[name]={"n":len(a),"oracle_mean":float(a[:,TARGET].mean()),
            "raw_mask_mean":float(raw.mean()),"raw_mask_std":float(raw.std(unbiased=False)),
            "learned_objective":float(objective(a,raw)),
            "constant_objective":float(objective(a,torch.full_like(raw,constant)))}
    return report

def self_test():
    torch.set_num_threads(2); torch.manual_seed(9)
    frozen=FrozenFast9()
    x=torch.rand(4,18,18)*.4+.35
    y=x[:,1:-1,1:-1].unsqueeze(1).clone()
    x=(x+.02*torch.randn_like(x)).clamp(0,1)
    a,labels=mine_batch(frozen,x,y,1.)
    assert len(a)>0 and a.shape[1]==16 and torch.isfinite(a).all()
    assert ((a[:,TARGET]>=a[:,S])&(a[:,TARGET]<=1)).all()
    opt=cost(a,flat_output(a,a[:,TARGET]*a[:,G]))
    for m in (a[:,S],torch.ones_like(a[:,S])):
        assert (opt<=cost(a,flat_output(a,m*a[:,G]))+1e-5).all()
    model=AdaptiveMask()
    pred=predict(model,a[:,:5])
    assert torch.allclose(pred,model(a[:,:5].T[None,:,None,:]).flatten(),atol=2e-6)
    loss=objective(a,pred); loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert export_parity(model,a[:,:5].T[None,:,None,:])<2e-6
    assert (labels>=0).all() and (labels<6).all()
    print("V2 oracle bounds, endpoint optimality, category labels, gradients and inference parity passed.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",default="dataset/adaptive_halo")
    p.add_argument("--out",default="dataset/adaptive_halo_v2_results")
    p.add_argument("--epochs",type=int,default=30)
    p.add_argument("--seeds",type=int,default=3)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--pool-size",type=int,default=360000)
    p.add_argument("--steps-per-epoch",type=int,default=64)
    p.add_argument("--pixel-batch",type=int,default=4096)
    p.add_argument("--tile-batch",type=int,default=16)
    p.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if args.self_test: self_test(); return
    if min(args.epochs,args.seeds,args.pool_size,args.steps_per_epoch,args.pixel_batch,args.tile_batch)<=0: p.error("Positive arguments required")
    device=torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device=="auto" else args.device)
    torch.set_num_threads(min(4,torch.get_num_threads()))
    if device.type=="cuda":
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    directory=Path(args.data)
    manifest=json.loads((directory/"manifest.json").read_text())
    tx,ty,ti=read_split(directory,manifest,"train"); vx,vy,vi=read_split(directory,manifest,"val")
    if ti&vi: raise RuntimeError("Source leakage")
    frozen=FrozenFast9().to(device).eval()
    rng=np.random.default_rng(args.seed)
    train,train_stats=build_pool((tx,ty),frozen,device,rng,args.tile_batch,0,args.pool_size)
    del tx,ty
    val,val_stats=build_pool((vx,vy),frozen,device,np.random.default_rng(args.seed+1000),args.tile_batch,0,args.pool_size//3)
    validation=balanced(val,np.random.default_rng(args.seed+2000),min(65536,args.pool_size//3))
    with torch.no_grad():
        constants=[(float(objective(validation,torch.full_like(validation[:,P],v))),float(v)) for v in np.linspace(0,1,41)]
        const_loss,const=min(constants)
    print(f"Tuned constant={const:.3f}, balanced validation objective={const_loss:.6f}",flush=True)
    best=float("inf"); state=None; history=[]
    for si in range(args.seeds):
        seed=args.seed+si; torch.manual_seed(seed); rng=np.random.default_rng(seed)
        model=AdaptiveMask().to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=1e-5)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs,eta_min=.0004)
        for ep in range(args.epochs):
            model.train(); total=0.
            for _ in range(args.steps_per_epoch):
                a=balanced(train,rng,args.pixel_batch)
                loss=objective(a,predict(model,a[:,:5]))
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),2)
                opt.step(); total+=float(loss.detach())
            scheduler.step(); model.eval()
            with torch.no_grad(): score=float(objective(validation,predict(model,validation[:,:5])))
            history.append({"seed":seed,"epoch":ep+1,"train_loss":total/args.steps_per_epoch,"validation_loss":score})
            print(f"seed {seed} epoch {ep+1:02d}/{args.epochs} train={total/args.steps_per_epoch:.6f} balanced_val={score:.6f}",flush=True)
            if score<best:
                best=score; state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    if state is None: raise RuntimeError("No finite checkpoint")
    model=AdaptiveMask().to(device); model.load_state_dict(state); model.eval()
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    parity=export_parity(model,validation[:,:5].T[None,:,None,:])
    if parity>2e-6: raise RuntimeError(f"Export parity failed: {parity}")
    full=evaluate(model,frozen,(vx,vy),device,args.tile_batch,(.5,1.,1.5),
                  extra_models={"constant":Constant(const).to(device),"adaptive_v1":v1_model(device)})
    strata=pool_report(model,const,val)
    with torch.no_grad(): raw=predict(model,validation[:,:5])
    report={"frozen_shader_commit":WEIGHTS["shader_commit"],"frozen_shader_blob":WEIGHTS["shader_blob"],
        "train_sources":sorted(ti),"validation_sources":sorted(vi),
        "data_manifest_sha256":hashlib.sha256((directory/"manifest.json").read_bytes()).hexdigest(),
        "parameters":15,"macs":12,"export_max_abs_error":parity,"history":history,
        "train_sampling":train_stats,"validation_sampling":val_stats,
        "constant_mask":const,"constant_objective":const_loss,"adaptive_objective":best,
        "balanced_raw_mask_std":float(raw.std(unbiased=False)),"balanced_raw_mask_quantiles":torch.quantile(raw,torch.tensor([0.,.1,.5,.9,1.],device=device)).cpu().tolist(),
        "balanced_strata":strata,"validation":full}
    torch.save(state,out/"adaptive_mask.pt")
    (out/"exported_adaptive_mask_hlsl.txt").write_text(export_hlsl(model),encoding="utf-8")
    (out/"validation.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print_report(full)
    print(json.dumps({k:v for k,v in report.items() if k not in ("history","validation")},indent=2))
if __name__=="__main__":
    main()
