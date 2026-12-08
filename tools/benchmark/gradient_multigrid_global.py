#!/usr/bin/env python3
"""Compact multigrid ADMM and object-preserving refinement validation."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter,zoom
from scipy.fft import dctn,idctn
import contrast_reconstruction as recon
import gradient_analytic_refine as ar
import gradient_compression_sweep as cs
import gradient_object_sweep as obj
F=np.float32
NAMES=("Off","PD160","C4_PD16","A2_16","A2_16_PD8","MG2_16","MG2_16_PD8","MG2_16_PD16","MG2_16_PD8_Preserve17","MG2_16_PD8_Preserve17Half")

def lap(x):
    r=np.zeros_like(x)
    d=x[:,1:]-x[:,:-1];r[:,:-1]-=d;r[:,1:]+=d
    d=x[1:,:]-x[:-1,:];r[:-1,:]-=d;r[1:,:]+=d
    return r

def diagonal(shape,mass,k):
    d=np.full(shape,mass+4*k,F)
    d[0,:]-=k;d[-1,:]-=k;d[:,0]-=k;d[:,-1]-=k
    return d

def compact(rhs,x,levels=2,steps=1,bottom=2,mass=F(.16),k=F(1)):
    """Rediscretized screened Laplacian: pre/post weighted Jacobi,
    exact 2x2 mean restriction, cell-centered bilinear prolongation.
    One V-cycle, warm-started by the prior ADMM linear solution.
    """
    h,w=rhs.shape;diag=diagonal(rhs.shape,mass,k)
    def smooth(x,n):
        for _ in range(n):
            x=x+F(.8)*(rhs-mass*x-k*lap(x))/diag
        return x
    if levels==0 or min(h,w)<=2:return smooth(x,bottom)
    x=smooth(x,steps);r=rhs-mass*x-k*lap(x)
    hp=(h+1)//2*2;wp=(w+1)//2*2
    rc=np.pad(r,((0,hp-h),(0,wp-w)),mode="edge").reshape(hp//2,2,wp//2,2).mean((1,3),dtype=F)
    e=compact(rc,np.zeros_like(rc),levels-1,steps,bottom,mass,k*F(.25))
    return smooth(x+zoom(e,2,order=1,grid_mode=True,mode="nearest",prefilter=False)[:h,:w],steps)

def preserve(c,seed,x,strength):
    lo,hi=recon.bounds(c)
    return np.clip(x+F(strength)*uniform_filter(seed-x,size=17,mode="nearest"),lo,hi)

def candidates(c,ref):
    yield "Off",c["base"]
    yield "PD160",ref
    seed=ar.coarse(c,4,16,tau=2.,sigma=.0578,warm_dual=True)
    for _,x in cs.checkpoints(c,seed,(16,)):yield "C4_PD16",x
    x=obj.admm(c,2,16)
    yield "A2_16",x
    for _,z in cs.checkpoints(c,x,(8,)):yield "A2_16_PD8",z
    seed=obj.admm(c,2,16,linear_solver=compact)
    yield "MG2_16",seed
    for n,z in cs.checkpoints(c,seed,(8,16)):
        yield f"MG2_16_PD{n}",z
        if n==8:
            yield "MG2_16_PD8_Preserve17",preserve(c,seed,z,1)
            yield "MG2_16_PD8_Preserve17Half",preserve(c,seed,z,.5)

def tiled(rhs,x,core=16,halo=16):
    """CPU emulation of independent shared-memory tiles; same true-grid
    boundary clamping, 2x2 restriction and half-pixel interpolation.
    For normal display grids (both dimensions >= 9)."""
    h,w=rhs.shape
    pre=x+F(.8)*(rhs-F(.16)*x-lap(x))/diagonal(x.shape,F(.16),F(1))
    out=np.zeros_like(x)
    for oy in range(0,h,core):
        for ox in range(0,w,core):
            origins=[(oy-halo,ox-halo),((oy-halo)//2,(ox-halo)//2),((oy-halo)//4,(ox-halo)//4)]
            shapes=[(h,w),((h+1)//2,(w+1)//2),((h+3)//4,(w+3)//4)]
            sizes=[core+2*halo,(core+2*halo)//2,(core+2*halo)//4]
            coords=[]
            for (y0,x0),(H,W),T in zip(origins,shapes,sizes):
                coords.append((np.clip(np.arange(y0,y0+T),0,H-1)[:,None],np.clip(np.arange(x0,x0+T),0,W-1)[None,:]))
            def fetch(a,l,y,x):
                H,W=shapes[l];y0,x0=origins[l];T=sizes[l]
                return a[np.clip(np.clip(y,0,H-1)-y0,0,T-1),np.clip(np.clip(x,0,W-1)-x0,0,T-1)]
            def degree(l,y,x):
                H,W=shapes[l]
                return (y>0).astype(F)+(y<H-1).astype(F)+(x>0).astype(F)+(x<W-1).astype(F)
            def resid(a,b,l,y,x,k):
                v=fetch(a,l,y,x)
                return fetch(b,l,y,x)-F(.16)*v-F(k)*(4*v-fetch(a,l,y-1,x)-fetch(a,l,y+1,x)-fetch(a,l,y,x-1)-fetch(a,l,y,x+1))
            def restrict(a,b,l,k):
                y,x=coords[l+1];v=0;H,W=shapes[l]
                for dy in (0,1):
                    for dx in (0,1):
                        v+=resid(a,b,l,np.clip(2*y+dy,0,H-1),np.clip(2*x+dx,0,W-1),k)
                return F(.25)*v
            def prolong(a,l):
                y,x=coords[l];yy=(y+.5)/2-.5;xx=(x+.5)/2-.5
                iy=np.floor(yy).astype(int);ix=np.floor(xx).astype(int);fy=(yy-iy).astype(F);fx=(xx-ix).astype(F)
                return (1-fy)*((1-fx)*fetch(a,l+1,iy,ix)+fx*fetch(a,l+1,iy,ix+1))+fy*((1-fx)*fetch(a,l+1,iy+1,ix)+fx*fetch(a,l+1,iy+1,ix+1))
            y,p=coords[0];b0=rhs[y,p];a0=pre[y,p]
            b1=restrict(a0,b0,0,1);y,p=coords[1]
            a1=F(.8)*b1/(F(.16)+F(.25)*degree(1,y,p))
            b2=restrict(a1,b1,1,.25);y,p=coords[2]
            den=F(.16)+F(.0625)*degree(2,y,p)
            a2=F(.8)*b2/den;a2=a2+F(.8)*resid(a2,b2,2,y,p,.0625)/den
            a1=a1+prolong(a2,1);y,p=coords[1]
            a1=a1+F(.8)*resid(a1,b1,1,y,p,.25)/(F(.16)+F(.25)*degree(1,y,p))
            a0=a0+prolong(a1,0);y,p=coords[0]
            a0=a0+F(.8)*resid(a0,b0,0,y,p,1)/(F(.16)+degree(0,y,p))
            hh=min(h-oy,core);ww=min(w-ox,core)
            out[oy:oy+hh,ox:ox+ww]=a0[halo:halo+hh,halo:halo+ww]
    return out

def self_test():
    rng=np.random.default_rng(42);errors=[]
    for shape in ((129,257),(180,430),(17,19),(31,16),(64,96)):
        rhs=rng.normal(size=shape).astype(F);x=rng.normal(size=shape).astype(F)
        e=float(np.max(abs(tiled(rhs,x)-compact(rhs,x))))
        assert e<2e-6,(shape,e)
        errors.append(dict(shape=shape,max_abs=e))
    synthetic=[]
    for width in (64,96,128):
        y=np.full((192,192),590,F);t=(192-width)//2;y[t:t+width,t:t+width]=400
        c=cs.cache(y,6,600);ref=recon.gradient(c,.08)
        target=float(ref[10,10]-ref[96,96])
        for name,x in candidates(c,ref):
            assert np.isfinite(x).all()
            assert recon.diagnostics(c,x)["box_violation_max_pq"]<2e-6,name
            synthetic.append(dict(width=width,candidate=name,center_contrast_pct=100*float(x[10,10]-x[96,96])/target))
    print(json.dumps({"tile_parity":errors,"synthetic":synthetic},allow_nan=False))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("images",nargs="*",type=Path);p.add_argument("--out",type=Path,default=Path("multigrid.csv"));p.add_argument("--crop-size",type=int,default=0);p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if args.self_test:self_test();return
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
                    row=dict(scene=path.name,gain=gain,peak=peak,candidate=name,crop_x=box[0],crop_y=box[1],width=box[2],height=box[3],**obj.metrics(c,x,ref))
                    if writer is None:writer=csv.DictWriter(stream,fieldnames=list(row));writer.writeheader()
                    writer.writerow(row);stream.flush();print(json.dumps(row,allow_nan=False),flush=True)

if __name__=="__main__":main()
