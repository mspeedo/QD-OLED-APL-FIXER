"""Round 2: broad-contour suppression and iteration-budget ablations.
PQ-domain, full-resolution, no learned model. Keep v1 solver untouched.
"""
import numpy as np
from scipy.ndimage import uniform_filter, maximum_filter, minimum_filter
import contrast_reconstruction as v1

# (anchor, iterations, [(odd box width, weight)], long-edge cap or None)
CONFIGS = {
    "Gradient_A20": (.20,160,(),None),
    "Gradient_A40": (.40,160,(),None),
    "Gradient_16": (.08,16,(),None),
    "Gradient_40": (.08,40,(),None),
    "Gradient_Mean": (.08,160,((9,.25),(33,.50)),None),
    "Gradient_Mean40": (.08,40,((9,.25),(33,.50)),None),
    "Gradient_Long": (.08,160,(),.25),
    "Gradient_MeanLong": (.08,160,((9,.25),(33,.50)),.25),
}
NAMES=tuple(CONFIGS)

def blur(d,size):
    # Odd centered box and reflect boundaries yield a symmetric operator.
    return uniform_filter(d,size=size,mode="reflect")

def solve(c,anchor,iterations,means=(),longcap=None):
    if not means and longcap is None:
        return v1.gradient(c,anchor,iterations)
    s,b=c["s"],c["base"]; lo,hi=v1.bounds(c)
    edges=v1.edge_data(s,b)
    if longcap is not None:
        # Long gradients are allowed to move at most a fraction of the
        # distance from baseline to source. Baseline remains feasible.
        # Their objective is baseline preservation, not extra recovery.
        for step in (8,16,32):
            for axis in (0,1):
                if s.shape[axis]<=step: continue
                l,r=v1.slices(axis,step)
                ds=s[r]-s[l]; db=b[r]-b[l]
                limit=db+np.float32(longcap)*(ds-db)
                edges.append((l,r,np.float32(.0625),db,np.minimum(db,limit),np.maximum(db,limit)))
    dual=[np.zeros_like(e[3]) for e in edges]
    x=b.copy(); xbar=x.copy()
    # Condat-Vu style split: smooth low-frequency penalty handled explicitly,
    # anchor and per-pixel bounds in the primal prox. Conservative step:
    # tau*sigma*4*len(edges) + tau*sum(mean weights)/2 < 1.
    L=sum(w for _,w in means)
    step=np.float32(.85/np.sqrt(4*len(edges))) if edges else np.float32(.1)
    if L: step=np.float32(min(step,.4/L))
    tau=sigma=step
    assert float(tau*sigma)*4*len(edges)+float(tau)*L/2<1
    anchor=np.float32(anchor)
    for _ in range(iterations):
        adj=np.zeros_like(x)
        for i,(l,r,w,target,low,high) in enumerate(edges):
            q=dual[i]+sigma*(xbar[r]-xbar[l])
            prox=np.clip((q+w*target)/(sigma+w),low,high)
            dual[i]=q-sigma*prox
            adj[l]-=dual[i]; adj[r]+=dual[i]
        if means:
            d=x-b
            for width,w in means:
                adj+=np.float32(w)*blur(blur(d,width),width)
        xn=np.clip((x-tau*adj+tau*anchor*b)/(1+tau*anchor),lo,hi)
        xbar=2*xn-x; x=xn
    return x

def reconstruct(c,name):
    return solve(c,*CONFIGS[name])

def extra_diagnostics(c,x):
    s,b=c["s"],c["base"]; d=x-b
    out={}
    for width in (9,33,65):
        m=blur(d,width)
        out[f"mean_drift_box{width}_rms_pq"]=float(np.sqrt(np.mean(m*m,dtype=np.float64)))
    # Source-defined flat side of a broad, high-contrast edge. No Gaussian
    # desired output in this metric; departures from baseline are reported
    # as a risk (legitimate plateau shifts also count).
    hi=maximum_filter(s,size=33,mode="nearest")
    lo=minimum_filter(s,size=33,mode="nearest")
    span=hi-lo
    flat=maximum_filter(s,size=5,mode="nearest")-minimum_filter(s,size=5,mode="nearest")
    plateau=(span>=.035)&(flat<=np.minimum(.004,span*.08))&c["active"]
    masks={"bright":plateau&(s>=hi-.1*span),"dark":plateau&(s<=lo+.1*span)}
    for side,mask in masks.items():
        out[f"plateau33_{side}_count"]=int(mask.sum())
        a=d[mask]
        out[f"plateau33_{side}_departure_rms_pq"]=float(np.sqrt(np.mean(a*a,dtype=np.float64))) if a.size else None
        a=np.maximum(a if side=="bright" else -a,0)
        out[f"plateau33_{side}_outward_rms_pq"]=float(np.sqrt(np.mean(a*a,dtype=np.float64))) if a.size else None
    for step in (8,16,32):
        err=base_err=excess2=0.; count=violations=0
        for axis in (0,1):
            if s.shape[axis]<=step: continue
            l,r=v1.slices(axis,step)
            mask=c["active"][l]|c["active"][r]
            ds=(s[r]-s[l])[mask]; db=(b[r]-b[l])[mask]; dx=(x[r]-x[l])[mask]
            excess=np.maximum(np.maximum(np.minimum(np.minimum(ds,db),0)-dx,dx-np.maximum(np.maximum(ds,db),0)),0)
            err+=float(np.sum((dx-ds)**2,dtype=np.float64))
            base_err+=float(np.sum((db-ds)**2,dtype=np.float64))
            excess2+=float(np.sum(excess**2,dtype=np.float64))
            violations+=int(np.sum(excess>1/1023)); count+=int(mask.sum())
        out[f"gradient_recovery_step{step}_pct"]=100*(1-np.sqrt(err/base_err)) if base_err>1e-12 else None
        out[f"gradient_excess_step{step}_rms_pq"]=float(np.sqrt(excess2/count)) if count else None
        out[f"gradient_violation_step{step}_fraction"]=violations/count if count else None
    return out

def self_test(cache):
    # Known piecewise-flat edge should be exactly unchanged: all lost edge
    # contrast cannot be reconstructed if it requires shifting whole plateaus.
    # Check bounds, finite values, and quantify localized edge excursions.
    y=np.full((96,160),400,np.float32); y[:,80:]=1000
    textured=y.copy()
    textured[20:76,12:62]+=25*np.sin(np.arange(50)*np.pi/2)[None,:]
    const=np.full_like(y,650)
    cflat=cache(const,1.5,1300,1.5)
    results={}
    for label in ("Gradient_anchored",)+NAMES:
        fn=(lambda c:v1.gradient(c,.08)) if label=="Gradient_anchored" else (lambda c:reconstruct(c,label))
        x=fn(cflat)
        assert np.max(np.abs(x-cflat["base"]))<2e-6, label
        for kind,im in (("step",y),("texture",textured)):
            c=cache(im,1.5,1300,1.5); x=fn(c)
            d=v1.diagnostics(c,x); assert np.isfinite(x).all() and d["box_violation_max_pq"]<1e-6, label
            # Compare plateau luminance near the edge to its own far-field
            # reference. This synthetic halo test does not use a blurred target.
            near=x[:,64:80]; far=x[:,8:24].mean()
            near2=x[:,80:96]; far2=x[:,136:152].mean()
            results[label+"_"+kind]={**d,"step_dark_departure_max":float(np.max(np.abs(near-far))),
                "step_bright_departure_max":float(np.max(np.abs(near2-far2)))}
    return results
