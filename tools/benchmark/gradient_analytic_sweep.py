#!/usr/bin/env python3
"""Optimize against human-preferred Gradient Anchored (160), not Gaussian targets."""
import argparse,csv,json,time
from pathlib import Path
import numpy as np
from analyze_reference import read_hdrraw,Y2020
import sweep_cvvdp as sweep
import contrast_reconstruction as recon
import gradient_analytic_refine as mr

PD=(16,24,40,160)
PG=(4,8,16,32,64)
NAMES=["Balanced"]+[f"PD{n}" for n in PD]+list(mr.NAMES)

def primal_dual_checkpoints(c,checkpoints=PD):
    s,b=c["s"],c["base"]; lo,hi=recon.bounds(c)
    edges=recon.edge_data(s,b)
    dual=[np.zeros_like(e[3]) for e in edges]
    x=b.copy(); xbar=x.copy(); tau=sigma=np.float32(.24); anchor=np.float32(.08)
    result={}; start=time.perf_counter()
    for iteration in range(1,max(checkpoints)+1):
        adj=np.zeros_like(x)
        for i,(l,r,w,target,low,high) in enumerate(edges):
            q=dual[i]+sigma*(xbar[r]-xbar[l])
            prox=np.clip((q+w*target)/(sigma+w),low,high)
            dual[i]=q-sigma*prox
            adj[l]-=dual[i]; adj[r]+=dual[i]
        xn=np.clip((x-tau*adj+tau*anchor*b)/(1+tau*anchor),lo,hi)
        xbar=2*xn-x; x=xn
        if iteration in checkpoints:
            result[f"PD{iteration}"]=(x.copy(),time.perf_counter()-start)
    return result

def projected_checkpoints(c,checkpoints=PG):
    # Candidate only: remove pair-gradient constraints, retain luminance box
    # and identical objective. Optimize the offset d=x-s using projected
    # accelerated gradient. Each iteration has one neighbor stencil.
    # This is NOT mathematically equivalent to the reference.
    s,b=c["s"],c["base"]; lo,hi=recon.bounds(c); lo=lo-s; hi=hi-s
    d0=b-s; d=d0.copy(); z=d.copy()
    anchor=np.float32(.08); lipschitz=np.float32(8*(1+.25)+anchor)
    t=1.; result={}; start=time.perf_counter()
    for iteration in range(1,max(checkpoints)+1):
        grad=anchor*(z-d0)
        for step,w in ((1,1.),(4,.25)):
            for axis in (0,1):
                if z.shape[axis]<=step:continue
                l,r=recon.slices(axis,step)
                delta=np.float32(w)*(z[r]-z[l]); grad[l]-=delta; grad[r]+=delta
        dn=np.clip(z-grad/lipschitz,lo,hi)
        tn=(1+np.sqrt(1+4*t*t))/2
        z=dn+np.float32((t-1)/tn)*(dn-d); d=dn; t=tn
        if iteration in checkpoints:
            result[f"PG{iteration}"]=(s+d,time.perf_counter()-start)
    return result

def self_test():
    y=np.full((96,160),400,np.float32); y[:,80:]=1000
    y[24:72,12:62]+=25*np.sin(np.arange(50)*np.pi/2)[None,:]
    c=sweep.cache(y,1.5,1300,1.5)
    results=primal_dual_checkpoints(c)
    ref=recon.gradient(c,.08)
    assert np.array_equal(results["PD160"][0],ref),np.max(abs(results["PD160"][0]-ref))
    results.update(projected_checkpoints(c))
    for name,(x,elapsed) in results.items():
        assert np.isfinite(x).all()
        assert recon.diagnostics(c,x)["box_violation_max_pq"]<2e-6,name
    mr.self_test(sweep.cache)
    print(json.dumps({"reference_parity":True,"candidates":list(results)+list(mr.NAMES)}))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("images",nargs="*",type=Path)
    p.add_argument("--out",type=Path,default=Path("equivalence.csv"))
    p.add_argument("--device",default="cpu"); p.add_argument("--threads",type=int,default=2)
    p.add_argument("--display-peak",type=float,default=1300)
    p.add_argument("--contrast",type=float,default=1000000)
    p.add_argument("--distance",type=float,default=.75);p.add_argument("--diagonal",type=float,default=34)
    p.add_argument("--ambient",type=float,default=10)
    p.add_argument("--rolloff",type=float,default=1300);p.add_argument("--shape",type=float,default=1.5)
    p.add_argument("--gains",nargs="+",type=float,default=[1.5,2])
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if args.self_test:self_test();return
    if not args.images:p.error("Supply HDRRAW captures")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    metadata={k:v for k,v in vars(args).items() if k not in ("images","out")}
    metadata.update(reference="PD160, anchor=.08, same X36 fixed-gain approximation",inputs=[str(x) for x in args.images],upstream=sweep.UPSTREAM,candidates=NAMES)
    args.out.with_suffix(".json").write_text(json.dumps(metadata,indent=2))
    with args.out.open("w",newline="") as f:
        writer=None
        for path in args.images:
            rgb,_=read_hdrraw(path)
            y=np.maximum(rgb@Y2020,0);h,w=y.shape
            model=sweep.make_model(w,h,args)
            for gain in args.gains:
                c=sweep.cache(y,gain,args.rolloff,args.shape)
                results=primal_dual_checkpoints(c)
                ref=results["PD160"][0]
                rgbref=sweep.rgb_at_pq(rgb,y,ref)
                for name in mr.NAMES:
                    started=time.perf_counter()
                    x=mr.reconstruct(c,name)
                    results[name]=(x,time.perf_counter()-started)
                started=time.perf_counter()
                balanced=sweep.candidate(c,"Balanced",sweep.CONFIGS["Balanced"])
                results["Balanced"]=(balanced,time.perf_counter()-started)
                for name in NAMES:
                    x,elapsed=results[name]
                    d=x-ref
                    active=c["active"]
                    delta=d[active]
                    row=dict(scene=path.name,gain=gain,candidate=name,solve_seconds=elapsed,
                             jod_vs_PD160=sweep.score(model,sweep.rgb_at_pq(rgb,y,x),rgbref),
                             rms_vs_PD160_pq=float(np.sqrt(np.mean(d*d,dtype=np.float64))),
                             active_rms_vs_PD160_pq=float(np.sqrt(np.mean(delta*delta,dtype=np.float64))) if delta.size else None,
                             active_p99_abs_vs_PD160_pq=float(np.percentile(abs(delta),99)) if delta.size else None,
                             max_abs_vs_PD160_pq=float(np.max(abs(d))),
                             **recon.diagnostics(c,x))
                    if writer is None:writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader()
                    writer.writerow(row);f.flush();print(json.dumps(row,allow_nan=False),flush=True)

if __name__=="__main__":main()
