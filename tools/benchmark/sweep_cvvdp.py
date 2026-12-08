#!/usr/bin/env python3
"""Offline X36 recovery sweep with ColorVideoVDP (static HDR frames).
Approximate shader, fixed gain, provisional display model, proxy reference.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from analyze_reference import read_hdrraw, pq_encode as pq, pq_decode as nits, Y2020
from analyze_perceptual import prepare, evaluate
import contrast_reconstruction as recon
import contrast_reconstruction_v2 as recon2
RECON_NAMES=recon.NAMES+recon2.NAMES

UPSTREAM = "5dc1e27af6e8d2d21616e801afcf7c77b9dd1999"
CONFIGS = {
    "Off":(0,0,0,0), "Fast":(.75,.75,0,0),
    "Original":(1,1,.5,.5), "Asymmetric":(.75,1.25,0,1),
    "Balanced":(.75,1,0,.5), "Aggressive":(.5,1.25,0,.75),
    "DarkOnly":(0,1.25,0,1)
}
def shift(a,dy,dx):
    return a[np.clip(np.arange(a.shape[0])+dy,0,a.shape[0]-1)[:,None],
             np.clip(np.arange(a.shape[1])+dx,0,a.shape[1]-1)]
def half(a):
    return a.astype(np.float16).astype(np.float32)
def bilateral(a,axis,threshold):
    v=a.copy(); w=np.ones_like(a)
    for k in range(1,8):
        off=round(k*1.7)
        for sign in (-1,1):
            z=shift(a,sign*off if axis==0 else 0,sign*off if axis==1 else 0)
            weight=np.exp2(-k*k*.05888551-(z-a)**2*(.72134752/.065**2))
            v+=z*weight; w+=weight
    return half(np.where(a>=threshold,v/w,a))
def coarse(a):
    c=a[::2,::2].copy(); v=c.copy(); w=np.ones_like(c); h,l=c.shape
    for dy,dx,sw in [(0,4,.7),(4,0,.7),(3,3,.7),(-3,3,.7),(0,8,.3),(8,0,.3),(6,6,.3),(-6,6,.3)]:
        z=shift(c,dy,dx); q=shift(c,-dy,-dx)
        weight=sw*np.exp2(-np.maximum(abs(z-c),abs(q-c))**2*(.72134752/.0325**2))
        valid=(np.arange(h)[:,None]>=abs(dy))&(np.arange(h)[:,None]<h-abs(dy))&(np.arange(l)>=abs(dx))&(np.arange(l)<l-abs(dx))
        weight*=valid; v+=(z+q)*weight; w+=2*weight
    return half(v/w)
def up(a,guide,step,sigma):
    h,w=guide.shape; yy=np.arange(h)//step; xx=np.arange(w)//step
    fy=(np.arange(h)%step).astype(np.float32)/step; fx=(np.arange(w)%step).astype(np.float32)/step
    total=np.zeros_like(guide); weights=np.zeros_like(guide)
    for dy in (0,1):
        for dx in (0,1):
            v=a[np.minimum(yy+dy,a.shape[0]-1)[:,None],np.minimum(xx+dx,a.shape[1]-1)]
            weight=(fy if dy else 1-fy)[:,None]*(fx if dx else 1-fx)[None,:]*np.exp2(-(v-guide)**2*(.72134752/sigma**2))
            total+=v*weight; weights+=weight
    return np.where(weights>1e-6,total/np.maximum(weights,1e-6),guide)
def smooth(x,a,b):
    t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
def guard(a,base,peak):
    h,w=base.shape; yy=np.arange(h)//2; xx=np.arange(w)//2
    g=np.zeros_like(base); sig=.0325
    for dy,dx in [(0,4),(4,0),(0,12),(12,0)]:
        z=shift(a,dy,dx)[yy[:,None],xx]; q=shift(a,-dy,-dx)[yy[:,None],xx]
        da=z-base; db=q-base
        br=np.maximum(np.maximum(da,db),0); dk=np.maximum(-np.minimum(da,db),0)
        one=abs(da-db)/np.maximum(abs(da)+abs(db),1e-6)
        dom=np.clip((br-dk)/np.maximum(br,1e-6),0,1)
        g=np.maximum(g,one*dom*smooth(br,.1*sig,.5*sig)*smooth(np.maximum(z,q),peak-sig,peak))
    return (1-g)**2
def cache(y,gain,peak_nits,shape):
    s=pq(y); black=float(pq(0)); peak=float(pq(peak_nits))
    rng=float(pq(peak_nits*gain))-black; ml=(peak-black)/rng
    k=np.clip(1.5*ml-.5,0,1); bias=np.log2(shape)
    if bias>0: k*=1-.85*np.clip(bias*.5,0,1)
    elif bias<0: k=min(k+(ml-k)*.85*np.clip(-bias*.5,0,1),ml-1e-6)
    ks=k*rng+black; sourcek=float(pq(nits(ks)/gain))
    power=max((1-k)/(ml-k),1); boost=pq(y*gain)
    e=np.clip((boost-black)/rng,0,1); u=np.clip((e-k)/(1-k),0,1)
    slope=(1-u)**(power-1)
    roll=np.where(boost>ks,ks+(ml-k)*rng*(1-(1-u)*slope),boost)
    baseline=np.maximum(roll,s); active=(boost>ks)&(roll>s)
    a=bilateral(s[::2,::2],1,sourcek-3*.065); a=bilateral(a,0,sourcek-.015)
    b=up(a,s,2,.065); c=up(coarse(a),b,4,.0325)
    return dict(s=s,peak=peak,ks=ks,sourcek=sourcek,roll=roll,base=baseline,active=active,
                compression=(1-slope)*active,f=np.clip(s-b,-.06,.06),
                co=np.clip(b-c,-.06,.06)*np.exp2(-(s-b)**2*(.72134752/.0325**2)),
                guard=guard(a,b,peak))
def candidate(c,name,coeffs):
    if name=="Off": return c["base"]
    fp,fn,cp,cn=coeffs
    f,co=c["f"],c["co"]
    d=np.clip(c["compression"]*(np.where(f>=0,fp,fn)*f+np.where(co>=0,cp,cn)*co),-.06,.06)
    if name!="Fast": d=np.where(d<0,d*c["guard"],d)
    out=np.clip(c["roll"]+d,c["s"],np.maximum(c["s"],c["peak"]))
    if name!="Fast": out=np.maximum(out,c["ks"])
    return np.where(c["active"],out,c["base"])
def rgb_at_pq(rgb,y,p):
    # Approximation: retain input chromaticity; actual shader RGB path and
    # measured display gamut/EOTF not yet replicated. No SDR tone mapping.
    return (rgb*(nits(p)/np.maximum(y,1e-6))[...,None]).astype(np.float32)
def proxy(c,sigma):
    # Restore source local contrast on boosted low-frequency envelope only
    # where roll-off compresses. Smooth activation avoids a hard mask seam.
    s,b=c["s"],c["base"]
    missing=(s-gaussian_filter(s,sigma,mode="nearest"))-(b-gaussian_filter(b,sigma,mode="nearest"))
    # Smooth gate is a diagnostic assumption, not ground truth.
    weight=np.clip(gaussian_filter(c["active"].astype(np.float32),1,mode="nearest"),0,1)
    p=b+weight*missing
    return np.clip(p,s,np.maximum(s,c["peak"]))
def make_model(width,height,args):
    import torch,pycvvdp
    if args.device=="cpu": torch.set_num_threads(args.threads)
    photo=pycvvdp.vvdp_display_photo_eotf(Y_peak=args.display_peak,contrast=args.contrast,
                source_colorspace="BT.2020-PQ",E_ambient=args.ambient)
    geo=pycvvdp.vvdp_display_geometry(resolution=[width,height],distance_m=args.distance,diagonal_size_inches=args.diagonal)
    return pycvvdp.cvvdp(display_photometry=photo,display_geometry=geo,
                device=torch.device(args.device),heatmap=None,quiet=True)
def score(model,test,ref):
    import torch
    with torch.inference_mode():
        q,_=model.predict(pq(test),pq(ref),dim_order="HWC")
    value=float(q.item())
    if not np.isfinite(value): raise ValueError("Non-finite ColorVideoVDP score")
    return value
def self_test(args):
    h,w=128,192
    y=np.full((h,w),400,np.float32); y[:,96:]=850
    y[20:100,12:72]+=20*np.sin(np.arange(60)*np.pi/2)[None,:]
    rgb=np.repeat(y[...,None],3,axis=-1); model=make_model(w,h,args)
    q0=score(model,rgb,rgb); altered=rgb.copy(); altered[:,100:106]*=1.5
    q1=score(model,altered,rgb)
    assert abs(q0-10)<.05 and q1<q0, (q0,q1)
    c=cache(y,1.5,1300,1.5); target=rgb_at_pq(rgb,y,proxy(c,8))
    q2=score(model,rgb_at_pq(rgb,y,candidate(c,"Balanced",CONFIGS["Balanced"])),target)
    print(json.dumps({"identity_jod":q0,"injected_halo_jod":q1,"balanced_proxy_jod":q2,"reconstruction":recon.self_test(cache,pq,nits),"reconstruction_v2":recon2.self_test(cache)}))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("images",nargs="*",type=Path)
    p.add_argument("--out",type=Path,default=Path("cvvdp_sweep.csv"))
    p.add_argument("--device",default="cuda:0"); p.add_argument("--threads",type=int,default=4)
    p.add_argument("--display-peak",type=float,default=1300)
    p.add_argument("--contrast",type=float,default=1000000)
    p.add_argument("--distance",type=float,default=.75)
    p.add_argument("--diagonal",type=float,default=34)
    p.add_argument("--ambient",type=float,default=10)
    p.add_argument("--rolloff",type=float,default=1300); p.add_argument("--shape",type=float,default=1.5)
    p.add_argument("--gains",nargs="+",type=float,default=[1.5,2])
    p.add_argument("--sigmas",nargs="+",type=float,default=[8,24])
    p.add_argument("--candidates",nargs="+",choices=list(CONFIGS)+list(RECON_NAMES),default=list(CONFIGS))
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if args.self_test: self_test(args); return
    if not args.images: p.error("Supply native HDRRAW captures")
    if min(args.gains)<=1 or min(args.sigmas)<=0 or args.shape<=0 or not 0<args.rolloff<=10000: p.error("Invalid gain, sigma, shape or rolloff")
    import time
    rows=[]; models={}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    metadata={k:v for k,v in vars(args).items() if k not in ("images","out")}
    metadata.update(upstream=UPSTREAM,inputs=[str(x) for x in args.images],method="fixed-gain approximate X36; chromaticity-preserving RGB; provisional display and proxy references",coefficients={n:CONFIGS[n] for n in args.candidates if n in CONFIGS}, reconstruction_candidates=[n for n in args.candidates if n in RECON_NAMES])
    args.out.with_suffix(".json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    with args.out.open("w",newline="",encoding="utf-8") as file:
        writer=None
        for path in args.images:
            rgb,mode=read_hdrraw(path)
            y=np.maximum(rgb@Y2020,0); h,w=y.shape
            if (w,h) not in models: models[w,h]=make_model(w,h,args)
            model=models[w,h]
            for gain in args.gains:
                c=cache(y,gain,args.rolloff,args.shape)
                baseline=rgb_at_pq(rgb,y,c["base"]); ctx=prepare(rgb,baseline,args.rolloff)
                targets={s:rgb_at_pq(rgb,y,proxy(c,s)) for s in args.sigmas}
                for name in args.candidates:
                    started=time.perf_counter()
                    p_out=(recon2.reconstruct(c,name) if name in recon2.NAMES else
                           recon.reconstruct(c,name) if name in recon.NAMES else candidate(c,name,CONFIGS[name]))
                    solve_seconds=time.perf_counter()-started
                    out=rgb_at_pq(rgb,y,p_out)
                    metrics,_,_=evaluate(ctx,out)
                    row=dict(scene=path.name,gain=gain,candidate=name,solve_seconds=solve_seconds,**metrics,**recon.diagnostics(c,p_out),**recon2.extra_diagnostics(c,p_out))
                    for s,target in targets.items():
                        row[f"jod_proxy_sigma{s:g}"]=score(model,out,target)
                    if writer is None:
                        writer=csv.DictWriter(file,fieldnames=list(row)); writer.writeheader()
                    writer.writerow(row); file.flush(); print(json.dumps(row,allow_nan=False),flush=True)
                    rows.append(row)
    print(f"Completed {len(rows)} candidates; {args.out}")
if __name__=="__main__":
    main()
