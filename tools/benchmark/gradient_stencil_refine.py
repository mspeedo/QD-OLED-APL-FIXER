"""Single-stencil refinement ablations of accelerated Coarse8."""
import numpy as np
import contrast_reconstruction as recon
import gradient_analytic_refine as ar

NAMES=("C8_Raw","C8_Fast1","C8_FineFixed","C8_FineAdaptive",
       "C8_AllAdaptive","C8_FinePenalty2","C8_AllPenalty2","C8_LongFixed",
       "C4_Fast1")

def update(c,x,scale="all",penalty=1.,adaptive=False):
    """One simultaneous Jacobi step of the soft-constrained objective.
    Adaptive mode uses diagonal local curvature, capped at .24.
    The method does not guarantee simultaneous pair feasibility.
    """
    s,b=c["s"],c["base"];lo,hi=recon.bounds(c)
    adj=np.float32(.08)*(x-b)
    diag=np.full_like(x,.08) if adaptive else None
    for l,r,w,ds,mn,mx in recon.edge_data(s,b):
        if scale=="fine" and w!=1:continue
        if scale=="long" and w==1:continue
        dx=x[r]-x[l]
        excess=dx-np.clip(dx,mn,mx)
        q=w*(dx-ds)+np.float32(penalty)*excess
        adj[l]-=q;adj[r]+=q
        if adaptive:
            curvature=np.float32(w)+np.float32(penalty)*(excess!=0)
            diag[l]+=curvature;diag[r]+=curvature
    step=np.minimum(np.float32(.24),1/diag) if adaptive else np.float32(.24)
    return np.clip(x-step*adj,lo,hi)

def reconstruct(c,name):
    if name=="C4_Fast1":return ar.reconstruct(c,"C4_Fast1")
    x=ar.coarse(c,8,8,tau=4.,sigma=.0289,warm_dual=True)
    if name=="C8_Raw":return x
    if name=="C8_Fast1":return ar.fast(c,x)
    if name=="C8_FineFixed":return update(c,x,"fine")
    if name=="C8_FineAdaptive":return update(c,x,"fine",adaptive=True)
    if name=="C8_AllAdaptive":return update(c,x,adaptive=True)
    if name=="C8_FinePenalty2":return update(c,x,"fine",2.,True)
    if name=="C8_AllPenalty2":return update(c,x,"all",2.,True)
    if name=="C8_LongFixed":return update(c,x,"long")
    raise ValueError(name)

def self_test(cache):
    for y in (np.full((97,159),650,np.float32),np.pad(np.full((97,80),400,np.float32),((0,0),(0,79)),constant_values=1000)):
        c=cache(y,1.5,1300,1.5)
        x=ar.coarse(c,8,8,tau=4.,sigma=.0289,warm_dual=True)
        assert np.array_equal(update(c,x),ar.fast(c,x))
        for name in NAMES:
            z=reconstruct(c,name)
            assert z.shape==y.shape and np.isfinite(z).all(),name
            assert recon.diagnostics(c,z)["box_violation_max_pq"]<2e-6,name
            if np.ptp(y)==0:assert np.max(abs(z-c["base"]))<2e-6,name
