"""Coarse constrained offset solve and full-resolution refinement experiment.
The coarse grid is an approximation, not a mathematically exact multigrid method.
"""
import numpy as np
from scipy.ndimage import zoom, uniform_filter
import contrast_reconstruction as recon

NAMES=("C4_32","C4_PD2","C4_Fast1","C4_Fast2","C4_Hard1","C4_Hard2","C4_Accel16","C4_Accel16_Fast1","C4_Accel16_Fast2","C4_Accel16_Hard1","C8_Accel8_Fast1")

def coarse(c,factor,iterations,guided=False,tau=.34,sigma=.34,warm_dual=False):
    s,b=c["s"],c["base"]; lo,hi=recon.bounds(c)
    h,w=s.shape
    # Edge-pad to cover arbitrary resolutions; crop after interpolation.
    hp=((h+factor-1)//factor)*factor; wp=((w+factor-1)//factor)*factor
    def reduce(x):
        return np.pad(x,((0,hp-h),(0,wp-w)),mode="edge").reshape(hp//factor,factor,wp//factor,factor).mean((1,3),dtype=np.float32)
    sc,bc,lc,hc=map(reduce,(s,b,lo,hi))
    d0=bc-sc; ld=lc-sc; hd=hc-sc
    weight=np.float32(5/factor**2)
    tau,sigma=np.float32(tau),np.float32(sigma); anchor=np.float32(.08)
    assert float(tau*sigma)*8<1
    edges=[]
    for axis in (0,1):
        if sc.shape[axis]<=1:continue
        l,r=recon.slices(axis,1)
        ds=sc[r]-sc[l];db=bc[r]-bc[l]
        edges.append((l,r,np.minimum(np.minimum(ds,db),0)-ds,np.maximum(np.maximum(ds,db),0)-ds))
    dual=[weight*(d0[r]-d0[l]) if warm_dual else np.zeros_like(mn) for l,r,mn,mx in edges]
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

import gradient_multires as mr

def fast(c,x,penalty=1.,step=.24):
    # Explicit gradient step on source-relative offset objective plus
    # squared distance to permitted edge intervals. Unlike PD160, soft
    # penalties do not guarantee simultaneous pair feasibility.
    s,b=c["s"],c["base"];lo,hi=recon.bounds(c)
    adj=np.float32(.08)*(x-b)
    for l,r,w,ds,mn,mx in recon.edge_data(s,b):
        dx=x[r]-x[l]
        q=w*(dx-ds)+np.float32(penalty)*(dx-np.clip(dx,mn,mx))
        adj[l]-=q;adj[r]+=q
    return np.clip(x-np.float32(step)*adj,lo,hi)

def hard(c,x):
    # Exact coordinate solution when fixed-neighbor intervals intersect.
    # Otherwise use the midpoint of the incompatible interval endpoints,
    # clipped to the original luminance box. Simultaneous Jacobi update.
    s,b=c["s"],c["base"];lo,hi=recon.bounds(c);d=x-s
    den=np.full_like(s,.08);num=np.float32(.08)*(b-s)
    L=lo-s;H=hi-s
    for l,r,w,ds,mn,mx in recon.edge_data(s,b):
        ml=mn-ds;mh=mx-ds
        num[l]+=w*d[r];den[l]+=w;num[r]+=w*d[l];den[r]+=w
        L[l]=np.maximum(L[l],d[r]-mh);H[l]=np.minimum(H[l],d[r]-ml)
        L[r]=np.maximum(L[r],d[l]+ml);H[r]=np.minimum(H[r],d[l]+mh)
    z=np.clip(num/den,lo-s,hi-s)
    z=np.where(L<=H,np.clip(z,L,H),np.clip(.5*(L+H),lo-s,hi-s))
    return np.clip(s+z,lo,hi)

def reconstruct(c,name):
    if name.startswith("C4_Accel16"):
        x=coarse(c,4,16,tau=2.,sigma=.0578,warm_dual=True)
    elif name.startswith("C8_Accel8"):
        x=coarse(c,8,8,tau=4.,sigma=.0289,warm_dual=True)
    else:
        x=coarse(c,4,32)
    if name=="C4_PD2":return mr.refine(c,x,2)
    if name.endswith("Fast1"):return fast(c,x)
    if name.endswith("Fast2"):return fast(c,fast(c,x))
    if name.endswith("Hard1"):return hard(c,x)
    if name.endswith("Hard2"):return hard(c,hard(c,x))
    if name in ("C4_32","C4_Accel16"):return x
    raise ValueError(name)

def self_test(cache):
    for y in (np.full((97,159),650,np.float32),np.pad(np.full((97,80),400,np.float32),((0,0),(0,79)),constant_values=1000)):
        c=cache(y,1.5,1300,1.5)
        for name in NAMES:
            x=reconstruct(c,name)
            assert x.shape==y.shape and np.isfinite(x).all()
            assert recon.diagnostics(c,x)["box_violation_max_pq"]<2e-6,name
            if np.ptp(y)==0:assert np.max(abs(x-c["base"]))<2e-6,name
