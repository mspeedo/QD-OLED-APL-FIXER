#!/usr/bin/env python3
"""Object-interior reconstruction tests and global coarse ADMM seed."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter,zoom
from scipy.fft import dctn,idctn
import contrast_reconstruction as recon
import gradient_analytic_refine as ar
import gradient_stencil_refine as st
import gradient_compression_sweep as cs

F=np.float32
NAMES=("Off","PD160","C4_Fine","C4_PD8","C4_PD16","A4_8","A4_8_PD8","A4_16_PD8","A2_16","A2_16_PD8")

def admm(c,factor,iterations,rho=1.,boxrho=.08,alpha=1.6,linear_solver=None):
    """Same approximate coarse nearest-neighbor objective, global
    ADMM linear solve via orthonormal DCT-II (Neumann boundaries).
    Coarse box and pair intervals are averages, not exact fine constraints.
    """
    s,b=c["s"],c["base"];lo,hi=recon.bounds(c);h,w=s.shape
    hp=((h+factor-1)//factor)*factor;wp=((w+factor-1)//factor)*factor
    def reduce(x):
        return np.pad(x,((0,hp-h),(0,wp-w)),mode="edge").reshape(hp//factor,factor,wp//factor,factor).mean((1,3),dtype=F)
    sc,bc,lc,hc=map(reduce,(s,b,lo,hi))
    d0=bc-sc;ld=lc-sc;hd=hc-sc;H,W=sc.shape
    wt=F(5/factor**2);rho=F(rho);boxrho=F(boxrho);alpha=F(alpha)
    es=[];z=[];u=[]
    for axis in (0,1):
        if sc.shape[axis]<=1:continue
        l,r=recon.slices(axis,1);ds=sc[r]-sc[l];db=bc[r]-bc[l]
        es.append((l,r,np.minimum(np.minimum(ds,db),0)-ds,np.maximum(np.maximum(ds,db),0)-ds))
        z.append(d0[r]-d0[l]);u.append(np.zeros_like(ds))
    v=d0.copy();q=np.zeros_like(v);d=d0.copy()
    eig=F(.08)+boxrho+rho*(2*(1-np.cos(np.pi*np.arange(H)/H))[:,None]+2*(1-np.cos(np.pi*np.arange(W)/W))[None,:]).astype(F)
    for _ in range(iterations):
        rhs=F(.08)*d0+boxrho*(v-q)
        for (l,r,_,_),zz,uu in zip(es,z,u):
            t=rho*(zz-uu);rhs[l]-=t;rhs[r]+=t
        d=(idctn(dctn(rhs,type=2,norm="ortho")/eig,type=2,norm="ortho") if linear_solver is None else linear_solver(rhs,d))
        for j,(l,r,mn,mx) in enumerate(es):
            p=alpha*(d[r]-d[l])+(1-alpha)*z[j]
            z[j]=np.clip(rho*(p+u[j])/(rho+wt),mn,mx);u[j]+=p-z[j]
        p=alpha*d+(1-alpha)*v
        v=np.clip(p+q,ld,hd);q+=p-v
    x=s+zoom(v,factor,order=1,grid_mode=True,mode="nearest",prefilter=False)[:h,:w]
    return np.clip(x,lo,hi)

def candidates(c,ref):
    yield "Off",c["base"]
    yield "PD160",ref
    seed=ar.coarse(c,4,16,tau=2.,sigma=.0578,warm_dual=True)
    yield "C4_Fine",st.update(c,seed,"fine")
    for n,x in cs.checkpoints(c,seed,(8,16)):yield f"C4_PD{n}",x
    for f,n in ((4,8),(4,16),(2,16)):
        x=admm(c,f,n)
        if (f,n)!=(4,16):yield f"A{f}_{n}",x
        for _,z in cs.checkpoints(c,x,(8,)):yield f"A{f}_{n}_PD8",z

def metrics(c,x,ref):
    out=cs.metrics(c,x,ref);a=c["active"];b=c["base"]
    # Box-filtered correction residual on interior windows.
    # This includes object-scale luminance offsets as well as local gradients.
    for size in (33,65,129):
        mask=uniform_filter(a.astype(F),size=size,mode="nearest")>.9
        e=uniform_filter(x-ref,size=size,mode="nearest")[mask]
        d=uniform_filter(b-ref,size=size,mode="nearest")[mask]
        out.update({f"lf{size}_count":int(mask.sum()),f"lf{size}_error":float(np.sum(e*e,dtype=np.float64)),f"lf{size}_off_error":float(np.sum(d*d,dtype=np.float64))})
    return out

def synthetic():
    results=[]
    for width in (16,32,64,96,128):
        y=np.full((192,192),590,F);t=(192-width)//2
        y[t:t+width,t:t+width]=400
        c=cs.cache(y,6,600);ref=recon.gradient(c,.08)
        assert np.isfinite(ref).all()
        center=(96,96);bg=(10,10)
        target=float(ref[bg]-ref[center])
        assert target>0
        den=float(np.mean((c["base"]-ref)**2))
        for name,x in candidates(c,ref):
            ratio=float(x[bg]-x[center])/target
            err=float(np.sqrt(np.mean((x-ref)**2)/den))
            assert np.isfinite(x).all()
            assert recon.diagnostics(c,x)["box_violation_max_pq"]<2e-6
            results.append(dict(width=width,candidate=name,center_contrast_pct=100*ratio,relative_rms_pct=100*err))
    return results

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("images",nargs="*",type=Path);p.add_argument("--out",type=Path,default=Path("object.csv"));p.add_argument("--crop-size",type=int,default=0);p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if args.self_test:
        z=synthetic()
        assert len(z)==5*len(NAMES)
        # Regression: demonstrate the original failure, not require a
        # candidate to match PD160 before collecting its metrics.
        q={r["candidate"]:r for r in z if r["width"]==96}
        assert q["C4_Fine"]["center_contrast_pct"]<30
        assert q["A4_8"]["center_contrast_pct"]>60
        print(json.dumps({"synthetic":z},allow_nan=False));return
    if not args.images:p.error("Supply HDRRAW captures")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("w",newline="") as stream:
        writer=None
        for path in args.images:
            y=cs.load(path)
            for gain,peak in cs.CONFIGS:
                c,box=cs.select_crop(cs.cache(y,gain,peak),args.crop_size)
                ref=recon.gradient(c,.08)
                for name,x in candidates(c,ref):
                    row=dict(scene=path.name,gain=gain,peak=peak,candidate=name,crop_x=box[0],crop_y=box[1],width=box[2],height=box[3],**metrics(c,x,ref))
                    if writer is None:writer=csv.DictWriter(stream,fieldnames=list(row));writer.writeheader()
                    writer.writerow(row);stream.flush();print(json.dumps(row,allow_nan=False),flush=True)

if __name__=="__main__":main()
