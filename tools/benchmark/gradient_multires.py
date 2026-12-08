"""Coarse constrained offset solve and full-resolution refinement experiment.
The coarse grid is an approximation, not a mathematically exact multigrid method.
"""
import numpy as np
from scipy.ndimage import zoom, uniform_filter
import contrast_reconstruction as recon

NAMES=("C4_32","C8_8","C8_32","C4_PD2","C4_PD8","C8_PD8","C4_Guided_PD8","C4_Project4","C8_Project2")

def coarse(c,factor,iterations,guided=False):
    s,b=c["s"],c["base"]; lo,hi=recon.bounds(c)
    h,w=s.shape
    # Edge-pad to cover arbitrary resolutions; crop after interpolation.
    hp=((h+factor-1)//factor)*factor; wp=((w+factor-1)//factor)*factor
    def reduce(x):
        return np.pad(x,((0,hp-h),(0,wp-w)),mode="edge").reshape(hp//factor,factor,wp//factor,factor).mean((1,3),dtype=np.float32)
    sc,bc,lc,hc=map(reduce,(s,b,lo,hi))
    d0=bc-sc; ld=lc-sc; hd=hc-sc
    weight=np.float32(5/factor**2)
    tau=sigma=np.float32(.34); anchor=np.float32(.08)
    edges=[]
    for axis in (0,1):
        if sc.shape[axis]<=1:continue
        l,r=recon.slices(axis,1)
        ds=sc[r]-sc[l];db=bc[r]-bc[l]
        edges.append((l,r,np.minimum(np.minimum(ds,db),0)-ds,np.maximum(np.maximum(ds,db),0)-ds))
    dual=[np.zeros_like(e[2]) for e in edges]
    d=d0.copy();z=d.copy()
    for _ in range(iterations):
        adj=np.zeros_like(d)
        for i,(l,r,mn,mx) in enumerate(edges):
            q=dual[i]+sigma*(z[r]-z[l])
            dual[i]=q-sigma*np.clip(q/(sigma+weight),mn,mx)
            adj[l]-=dual[i];adj[r]+=dual[i]
        dn=np.clip((d-tau*adj+tau*anchor*d0)/(1+tau*anchor),ld,hd)
        z=2*dn-d;d=dn
    if not guided:
        full=zoom(d,factor,order=1,grid_mode=True,mode="nearest",prefilter=False)[:h,:w]
    else:
        yy=(np.arange(h,dtype=np.float32)+.5)/factor-.5
        xx=(np.arange(w,dtype=np.float32)+.5)/factor-.5
        iy=np.floor(yy).astype(int);ix=np.floor(xx).astype(int)
        fy=(yy-iy).astype(np.float32);fx=(xx-ix).astype(np.float32)
        full=np.zeros_like(s);ws=np.zeros_like(s)
        for dy in (0,1):
            for dx in (0,1):
                p=(np.clip(iy+dy,0,sc.shape[0]-1)[:,None],np.clip(ix+dx,0,sc.shape[1]-1)[None,:])
                ww=(fy if dy else 1-fy)[:,None]*(fx if dx else 1-fx)[None,:]
                ww*=np.exp2(-((s-sc[p])/.08)**2)
                full+=ww*d[p];ws+=ww
        full=np.where(ws>1e-8,full/np.maximum(ws,1e-8),b-s)
    return np.clip(s+full,lo,hi)

def refine(c,x,iterations):
    s,b=c["s"],c["base"];lo,hi=recon.bounds(c)
    edges=recon.edge_data(s,b)
    # Warm-start the smooth part of the dual; constrained normal-cone
    # component is not known at coarse resolution.
    dual=[w*(x[r]-x[l]-target) for l,r,w,target,_,_ in edges]
    x=x.copy();xbar=x.copy();tau=sigma=np.float32(.24);anchor=np.float32(.08)
    for _ in range(iterations):
        adj=np.zeros_like(x)
        for i,(l,r,w,target,low,high) in enumerate(edges):
            q=dual[i]+sigma*(xbar[r]-xbar[l])
            prox=np.clip((q+w*target)/(sigma+w),low,high)
            dual[i]=q-sigma*prox
            adj[l]-=dual[i];adj[r]+=dual[i]
        xn=np.clip((x-tau*adj+tau*anchor*b)/(1+tau*anchor),lo,hi)
        xbar=2*xn-x;x=xn
    return x

def project(c,x,iterations):
    # Simultaneous local pair projection: reduce overshoot, not exact optimization.
    lo,hi=recon.bounds(c);edges=recon.edge_data(c["s"],c["base"])
    active=c["active"];x=x.copy()
    for _ in range(iterations):
        adj=np.zeros_like(x);norm=np.zeros_like(x)
        for l,r,_,_,mn,mx in edges:
            diff=x[r]-x[l];delta=diff-np.clip(diff,mn,mx)
            left=active[l];right=active[r]
            denom=np.maximum(left.astype(np.float32)+right.astype(np.float32),1)
            adj[l]+=delta*left/denom;adj[r]-=delta*right/denom
            norm[l]+=left;norm[r]+=right
        x=np.clip(x+np.float32(.9)*adj/np.maximum(norm,1),lo,hi)
    return x

def reconstruct(c,name):
    if name=="C4_32":return coarse(c,4,32)
    if name=="C8_8":return coarse(c,8,8)
    if name=="C8_32":return coarse(c,8,32)
    if name=="C4_PD2":return refine(c,coarse(c,4,32),2)
    if name=="C4_PD8":return refine(c,coarse(c,4,32),8)
    if name=="C8_PD8":return refine(c,coarse(c,8,32),8)
    if name=="C4_Guided_PD8":return refine(c,coarse(c,4,32,True),8)
    if name=="C4_Project4":return project(c,coarse(c,4,32),4)
    if name=="C8_Project2":return project(c,coarse(c,8,32),2)
    raise ValueError(name)

def self_test(cache):
    for y in (np.full((97,159),650,np.float32),np.pad(np.full((97,80),400,np.float32),((0,0),(0,79)),constant_values=1000)):
        c=cache(y,1.5,1300,1.5)
        for name in NAMES:
            x=reconstruct(c,name)
            assert x.shape==y.shape and np.isfinite(x).all()
            assert recon.diagnostics(c,x)["box_violation_max_pq"]<2e-6,name
            if np.ptp(y)==0:assert np.max(abs(x-c["base"]))<2e-6,name
