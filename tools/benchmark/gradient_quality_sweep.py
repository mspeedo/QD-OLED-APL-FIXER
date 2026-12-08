"""Quality-first coarse resolution and refinement sweep."""
import numpy as np
import contrast_reconstruction as recon
import gradient_analytic_refine as ar
import gradient_stencil_refine as st

# Grid scale, iteration count, primal/dual steps, stencil, explicit step, penalty.
# All candidates retain anchor .08 and the original per-pixel luminance box.
CONFIG={
 "C8_8_Fine":(8,8,4.,.0289,"fine",.24,1.),
 "C8_8_All":(8,8,4.,.0289,"all",.24,1.),
 "C8_16_Fine":(8,16,4.,.0289,"fine",.24,1.),
 "C8_32_Fine":(8,32,4.,.0289,"fine",.24,1.),
 "C6_8_Fine":(6,8,3.,.0385333333,"fine",.24,1.),
 "C6_16_Fine":(6,16,3.,.0385333333,"fine",.24,1.),
 "C4_8_Fine":(4,8,2.,.0578,"fine",.24,1.),
 "C4_16_Fine":(4,16,2.,.0578,"fine",.24,1.),
 "C6_8_All":(6,8,3.,.0385333333,"all",.24,1.),
 "C4_8_All":(4,8,2.,.0578,"all",.24,1.),
 "C8_8_FineStrong":(8,8,4.,.0289,"fine",.36,1.),
 "C8_8_FineSoft":(8,8,4.,.0289,"fine",.30,.25),
 "C6_8_FineStrong":(6,8,3.,.0385333333,"fine",.36,1.),
 "C4_8_FineStrong":(4,8,2.,.0578,"fine",.36,1.),
}
NAMES=tuple(CONFIG)
def refine(c,x,scale,step,penalty):
    s,b=c["s"],c["base"];lo,hi=recon.bounds(c)
    adj=np.float32(.08)*(x-b)
    for l,r,w,ds,mn,mx in recon.edge_data(s,b):
        if scale=="fine" and w!=1:continue
        dx=x[r]-x[l]
        q=w*(dx-ds)+np.float32(penalty)*(dx-np.clip(dx,mn,mx))
        adj[l]-=q;adj[r]+=q
    return np.clip(x-np.float32(step)*adj,lo,hi)

def reconstruct(c,name):
    f,n,tau,sigma,scale,step,penalty=CONFIG[name]
    x=ar.coarse(c,f,n,tau=tau,sigma=sigma,warm_dual=True)
    return refine(c,x,scale,step,penalty)

def self_test(cache):
    for y in (np.full((97,159),650,np.float32),np.pad(np.full((97,80),400,np.float32),((0,0),(0,79)),constant_values=1000)):
        c=cache(y,1.5,1300,1.5)
        assert np.array_equal(reconstruct(c,"C8_8_Fine"),st.reconstruct(c,"C8_FineFixed"))
        for name in NAMES:
            z=reconstruct(c,name)
            assert z.shape==y.shape and np.isfinite(z).all(),name
            assert recon.diagnostics(c,z)["box_violation_max_pq"]<2e-6,name
            if np.ptp(y)==0:assert np.max(abs(z-c["base"]))<2e-6,name
