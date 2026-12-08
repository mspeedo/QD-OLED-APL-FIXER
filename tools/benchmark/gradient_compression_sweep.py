#!/usr/bin/env python3
"""Compression-stratified native constraint validation. No perceptual proxy."""
import argparse,csv,json,struct,time
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter
import contrast_reconstruction as recon
import gradient_analytic_refine as ar
import gradient_stencil_refine as st

F=np.float32
CONFIGS=((2.,1300.),(4.,1000.),(6.,600.))
SCALES=((8,8,4.,.0289,(4,8,16)),(4,16,2.,.0578,(2,4,8,16,24)),(2,32,1.,.1156,(4,8,16)))
NAMES=("Off","PD160")+tuple(n for f,_,_,_,steps in SCALES for n in (f"C{f}_Fine",*(f"C{f}_PD{k}" for k in steps)))
M1,M2,C1,C2,C3=2610/16384,2523/32,3424/4096,2413/128,2392/128

def pq(y):
    u=np.power(np.clip(np.asarray(y,dtype=F)/10000,0,1),M1)
    return np.power((C1+C2*u)/(1+C3*u),M2)

def load(path):
    with open(path,"rb") as f:
        magic,w,h,mode,bpp=struct.unpack("<8s4I",f.read(24))
        assert (magic,mode,bpp)==(b"HDRRAW1\0",2,4)
        x=np.fromfile(f,"<u4").reshape(h,w)
    u=(np.arange(1024,dtype=F)/1023)**(1/M2)
    lut=10000*np.power(np.maximum(u-C1,0)/np.maximum(C2-C3*u,1e-10),1/M1)
    return lut[x&1023]*F(.2627)+lut[(x>>10)&1023]*F(.6780)+lut[(x>>20)&1023]*F(.0593)

def cache(y,gain,peakn,shape=1.5):
    s=pq(y);black=float(pq(0));peak=float(pq(peakn))
    rng=float(pq(peakn*gain))-black;ml=(peak-black)/rng
    k=np.clip(1.5*ml-.5,0,1)*(1-.85*np.log2(shape)*.5)
    ks=k*rng+black;power=max((1-k)/(ml-k),1)
    boost=pq(y*gain);e=np.clip((boost-black)/rng,0,1)
    u=np.clip((e-k)/(1-k),0,1)
    roll=np.where(boost>ks,ks+(ml-k)*rng*(1-(1-u)**power),boost)
    b=np.maximum(roll,s);a=(boost>ks)&(roll>s)
    return dict(s=s,base=b,active=a,ks=ks,peak=peak)

def select_crop(c,size):
    # Reproduce the pilot's horizontal distance-4 compression selection.
    s,b,a=c["s"],c["base"],c["active"];h,w=s.shape
    if not size:return c,(0,0,w,h)
    if size%8 or min(h,w)<size:raise ValueError("Crop must be multiple of 8 and fit frame")
    score=np.zeros_like(s);l,r=recon.slices(1,4)
    ds=s[r]-s[l];db=b[r]-b[l]
    m=a[l]&a[r]&(abs(ds)>=2/1023)
    loss=1-abs(db)/np.maximum(abs(ds),1e-8)
    score[l]=m*((loss>=.5)+3*(loss>=.75)+10*(loss>=.9))
    z=uniform_filter(score,size=size,mode="constant")
    half=size//2;z[:half]=0;z[-half:]=0;z[:,:half]=0;z[:,-half:]=0
    cy,cx=np.unravel_index(np.argmax(z),z.shape)
    cy=int(np.clip(cy,half,h-half));cx=int(np.clip(cx,half,w-half))
    y0,x0=cy-half,cx-half
    out={k:(v[y0:y0+size,x0:x0+size].copy() if isinstance(v,np.ndarray) else v) for k,v in c.items()}
    return out,(x0,y0,size,size)

def checkpoints(c,x,steps):
    s,b=c["s"],c["base"];lo,hi=recon.bounds(c);edges=recon.edge_data(s,b)
    dual=[w*(x[r]-x[l]-ds) for l,r,w,ds,_,_ in edges]
    x=x.copy();z=x.copy()
    for i in range(1,max(steps)+1):
        adj=np.zeros_like(x)
        for j,(l,r,w,ds,mn,mx) in enumerate(edges):
            q=dual[j]+F(.24)*(z[r]-z[l])
            dual[j]=q-F(.24)*np.clip((q+w*ds)/(F(.24)+w),mn,mx)
            adj[l]-=dual[j];adj[r]+=dual[j]
        xn=np.clip((x-F(.24)*adj+F(.24*.08)*b)/F(1+.24*.08),lo,hi)
        z=2*xn-x;x=xn
        if i in steps:yield i,x

def metrics(c,x,ref):
    s,b,a=c["s"],c["base"],c["active"];lo,hi=recon.bounds(c)
    diff=x[a]-ref[a];den=b[a]-ref[a]
    result=dict(active_pixels=int(a.sum()),active_squared_error=float(np.sum(diff*diff,dtype=np.float64)),
                off_squared_error=float(np.sum(den*den,dtype=np.float64)),
                box_violation_max_pq=float(np.maximum(np.maximum(lo-x,x-hi),0).max()))
    # Both endpoints active; exclude quantization-scale source gradients.
    # Cumulative 50/75/90% loss strata, not disjoint bins. 16px is a
    # diagnostic scale only, not a constraint of the native solver.
    for step in (1,4,16):
        for threshold in (.5,.75,.9):
            count=viol=0;lost=reference=restored=err=0.
            for axis in (0,1):
                if s.shape[axis]<=step:continue
                l,r=recon.slices(axis,step)
                ds=s[r]-s[l];db=b[r]-b[l];dx=x[r]-x[l];dr=ref[r]-ref[l]
                m=a[l]&a[r]&(abs(ds)>=2/1023)&(abs(db)<=(1-threshold)*abs(ds))
                d=(ds-db)[m];refgain=(dr-db)[m];gain=(dx-db)[m]
                lower=np.minimum(np.minimum(ds,db),0)[m];upper=np.maximum(np.maximum(ds,db),0)[m]
                count+=int(m.sum());lost+=float(np.sum(d*d,dtype=np.float64))
                reference+=float(np.sum(refgain*d,dtype=np.float64));restored+=float(np.sum(gain*d,dtype=np.float64))
                err+=float(np.sum((dx[m]-dr[m])**2,dtype=np.float64))
                viol+=int(np.sum((dx[m]<lower-1/1023)|(dx[m]>upper+1/1023)))
            key=f"s{step}_{round(threshold*100)}"
            result.update({key+"_count":count,key+"_loss_energy":lost,key+"_ref_projection":reference,
                           key+"_candidate_projection":restored,key+"_error_energy":err,key+"_violations":viol,
                           key+"_retention_pct":100*restored/reference if reference>1e-12 else None,
                           key+"_reference_recovery_pct":100*reference/lost if lost>1e-12 else None})
    return result

def candidates(c):
    yield "Off",c["base"]
    ref=recon.gradient(c,.08)
    yield "PD160",ref
    for f,n,tau,sigma,steps in SCALES:
        seed=ar.coarse(c,f,n,tau=tau,sigma=sigma,warm_dual=True)
        yield f"C{f}_Fine",st.update(c,seed,"fine")
        for i,x in checkpoints(c,seed,steps):yield f"C{f}_PD{i}",x

def self_test():
    assert len(NAMES)==16 and len(set(NAMES))==16
    y=np.broadcast_to(np.linspace(460,590,96,dtype=F),(80,96)).copy()
    y[8:72,::2]+=10
    c=cache(y,6,600)
    ref=recon.gradient(c,.08)
    for name,x in candidates(c):
        assert np.isfinite(x).all()
        m=metrics(c,x,ref);assert m["box_violation_max_pq"]<2e-6,name
        if name=="PD160":assert m["active_squared_error"]==0
        if name=="Off":assert m["s4_75_candidate_projection"]==0
    print(json.dumps({"self_test":True,"candidates":NAMES}))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("images",nargs="*",type=Path);p.add_argument("--out",type=Path,default=Path("compression.csv"))
    p.add_argument("--crop-size",type=int,default=0);p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if args.self_test:self_test();return
    if not args.images:p.error("Supply HDRRAW captures")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("w",newline="") as stream:
        writer=None
        for path in args.images:
            y=load(path)
            for gain,peak in CONFIGS:
                c,box=select_crop(cache(y,gain,peak),args.crop_size)
                # Reuse PD160 rather than solve twice. Stream results to bound memory.
                ref=recon.gradient(c,.08)
                def run():
                    yield "Off",c["base"],0.
                    yield "PD160",ref,0.
                    for f,n,tau,sigma,steps in SCALES:
                        start=time.perf_counter()
                        seed=ar.coarse(c,f,n,tau=tau,sigma=sigma,warm_dual=True)
                        yield f"C{f}_Fine",st.update(c,seed,"fine"),time.perf_counter()-start
                        for i,x in checkpoints(c,seed,steps):
                            yield f"C{f}_PD{i}",x,time.perf_counter()-start
                for name,x,elapsed in run():
                    row=dict(scene=path.name,gain=gain,peak=peak,candidate=name,crop_x=box[0],crop_y=box[1],width=box[2],height=box[3],**metrics(c,x,ref))
                    if writer is None:writer=csv.DictWriter(stream,fieldnames=list(row));writer.writeheader()
                    writer.writerow(row);stream.flush();print(json.dumps(row,allow_nan=False),flush=True)

if __name__=="__main__":main()
