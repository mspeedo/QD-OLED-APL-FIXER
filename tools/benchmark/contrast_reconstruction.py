"""Experimental offline source-guided contrast reconstruction (PQ luminance).
Finite-iteration solver: pair-constraint residuals must be measured, not assumed zero.
"""
import numpy as np
from scipy.ndimage import gaussian_filter
NAMES=("Monotone","LocalGuided","Gradient_anchored","Gradient_strong")

def bounds(c):
    s,b=c["s"],c["base"]
    lo=np.where(c["active"],np.maximum(s,c["ks"]),b)
    hi=np.where(c["active"],np.maximum(s,c["peak"]),b)
    # Baseline is feasible; retain it if roundoff reaches the knee.
    return np.minimum(lo,b),np.maximum(hi,b)

def monotone(c):
    # Derive the source knee from the first active source values. The actual
    # analytic source knee is passed by the sweep; fallback is for unit tests.
    s,b=c["s"],c["base"]
    sk=c["sourcek"]
    p=c["peak"]; k=c["ks"]
    slope=np.clip((p-k)/max(p-sk,1e-6),0,1)
    target=k+slope*(s-sk)
    lo,hi=bounds(c)
    return np.clip(target,lo,hi)

def local_guided(c,sigma=8):
    # Guided regression on the *boost offset*, not on extracted luminance.
    # Within each local affine fit the output slope is between zero and one.
    # Spatially varying fits and clipping can still produce edge artifacts.
    s,b=c["s"],c["base"]; d=b-s
    g=lambda a: gaussian_filter(a,sigma,mode="nearest")
    ms,md=g(s),g(d)
    var=np.maximum(g(s*s)-ms*ms,0)
    cov=g(s*d)-ms*md
    a=np.clip(cov/(var+.003**2),-1,0)
    offset=g(a)*s+g(md-a*ms)
    lo,hi=bounds(c)
    return np.clip(s+offset,lo,hi)

def slices(axis,step):
    return ((slice(None),slice(None,-step)),(slice(None),slice(step,None))) if axis==1 else ((slice(None,-step),slice(None)),(slice(step,None),slice(None)))

def edge_data(s,b):
    edges=[]
    for step,weight in ((1,1.0),(4,.25)):
        for axis in (0,1):
            if s.shape[axis]<=step: continue
            left,right=slices(axis,step)
            ds=s[right]-s[left]; db=b[right]-b[left]
            # Both source and baseline are permitted. For a monotonic baseline
            # this forbids reversals, artificial gradients on equal source
            # values, and overshoot beyond the source/baseline gradient.
            low=np.minimum(np.minimum(ds,db),0)
            high=np.maximum(np.maximum(ds,db),0)
            edges.append((left,right,np.float32(weight),ds,low,high))
    return edges

def gradient(c,anchor,iterations=160):
    """Primal-dual solve:
       min sum_e w/2*(Dx-Ds)^2 + anchor/2*||x-b||^2,
       subject to lo<=x<=hi and low_e<=Dx<=high_e.
       Four forward-difference operators have ||K||^2 <= 16.
       tau*sigma*16 < 1. Baseline is a feasible starting point.
    """
    s,b=c["s"],c["base"]; lo,hi=bounds(c)
    edges=edge_data(s,b)
    dual=[np.zeros_like(e[3]) for e in edges]
    x=b.copy(); xbar=x.copy(); tau=np.float32(.24); sigma=np.float32(.24)
    anchor=np.float32(anchor)
    for _ in range(iterations):
        adj=np.zeros_like(x)
        for i,(l,r,w,target,low,high) in enumerate(edges):
            q=dual[i]+sigma*(xbar[r]-xbar[l])
            prox=np.clip((q+w*target)/(sigma+w),low,high)
            dual[i]=q-sigma*prox
            adj[l]-=dual[i]; adj[r]+=dual[i]
        xn=np.clip((x-tau*adj+tau*anchor*b)/(1+tau*anchor),lo,hi)
        xbar=2*xn-x; x=xn
    return x

def reconstruct(c,name):
    if name=="Monotone": return monotone(c)
    if name=="LocalGuided": return local_guided(c)
    if name=="Gradient_anchored": return gradient(c,.08)
    if name=="Gradient_strong": return gradient(c,.012)
    raise ValueError(name)

def diagnostics(c,x):
    s,b=c["s"],c["base"]; lo,hi=bounds(c)
    out={}
    for step in (1,4):
        base_err=err=overshoot=0.; count=violations=0
        for axis in (0,1):
            if s.shape[axis]<=step: continue
            l,r=slices(axis,step); ds=s[r]-s[l]; db=b[r]-b[l]; dx=x[r]-x[l]
            mask=c["active"][l]|c["active"][r]
            low=np.minimum(np.minimum(ds,db),0); high=np.maximum(np.maximum(ds,db),0)
            excess=np.maximum(np.maximum(low-dx,dx-high),0)[mask]
            base_err+=float(np.sum((db[mask]-ds[mask])**2,dtype=np.float64))
            err+=float(np.sum((dx[mask]-ds[mask])**2,dtype=np.float64))
            overshoot+=float(np.sum(excess**2,dtype=np.float64))
            violations+=int(np.sum(excess>1/1023)); count+=int(mask.sum())
        out[f"gradient_recovery_step{step}_pct"]=100*(1-np.sqrt(err/base_err)) if base_err>1e-12 else None
        out[f"gradient_excess_step{step}_rms_pq"]=float(np.sqrt(overshoot/count)) if count else None
        out[f"gradient_violation_step{step}_fraction"]=violations/count if count else None
    out["box_violation_max_pq"]=float(np.maximum(np.maximum(lo-x,x-hi),0).max())
    out["mean_offset_from_baseline_pq"]=float(np.mean(x-b,dtype=np.float64))
    return out

def self_test(cache,pq,nits):
    h,w=96,144
    y=np.full((h,w),400,np.float32); y[:,72:]=1000
    y[24:72,12:60]+=30*np.sin(np.arange(48)*np.pi/2)[None,:]
    c=cache(y,1.5,1300,1.5)
    results={}
    for name in NAMES:
        x=reconstruct(c,name); d=diagnostics(c,x)
        assert np.isfinite(x).all() and d["box_violation_max_pq"]<1e-6
        if name=="Monotone":
            # Purely pointwise curve: no spatial extrema or differences on
            # identical source plateaus, including next to a discontinuity.
            assert np.ptp(x[:20,:72])<1e-6 and np.ptp(x[:20,72:])<1e-6
        if name.startswith("Gradient"):
            assert d["gradient_recovery_step1_pct"]>0
        results[name]=d
    return results
