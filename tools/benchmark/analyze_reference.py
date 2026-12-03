#!/usr/bin/env python3
"""Compare HDRRAW1 native HDR captures against a supersampled reference."""
import argparse
import csv
import json
import struct
import tempfile
from pathlib import Path
import numpy as np

M1,M2,C1,C2,C3=2610/16384,2523/32,3424/4096,2413/128,2392/128
Y2020=np.array([.2627,.6780,.0593],np.float32)
R709_TO_2020=np.array([[.627404,.329283,.043313],[.069097,.919540,.011362],[.016391,.088013,.895595]],np.float32)
RGB_TO_LMS=np.array([[1688,2146,262],[683,2951,462],[99,309,3688]],np.float32)/4096
LMS_TO_ICTCP=np.array([[2048,2048,0],[6610,-13613,7003],[17933,-17390,-543]],np.float32)/4096

def pq_encode(nits):
    u=np.power(np.clip(nits/10000.0,0,1),M1)
    return np.power((C1+C2*u)/(1+C3*u),M2)

def pq_decode(code):
    u=np.power(np.clip(code,0,1),1/M2)
    return 10000.0*np.power(np.maximum(u-C1,0)/np.maximum(C2-C3*u,1e-10),1/M1)

def read_hdrraw(path):
    path=Path(path)
    with path.open("rb") as f:
        header=f.read(24)
        if len(header)!=24: raise ValueError(f"{path}: truncated header")
        magic,w,h,mode,bpp=struct.unpack("<8s4I",header)
        if magic!=b"HDRRAW1\0" or not(1<=w<=16384 and 1<=h<=16384) or (mode,bpp) not in ((1,8),(2,4)):
            raise ValueError(f"{path}: invalid HDRRAW1 header")
        if path.stat().st_size!=24+w*h*bpp: raise ValueError(f"{path}: unexpected payload size")
        if mode==2:
            packed=np.fromfile(f,dtype="<u4",count=w*h).reshape(h,w)
            rgb=np.stack([(packed>>i)&1023 for i in (0,10,20)],axis=-1).astype(np.float32)/1023
            rgb=pq_decode(rgb)
        else:
            rgb=np.fromfile(f,dtype="<f2",count=w*h*4).reshape(h,w,4)[...,:3].astype(np.float32)
            rgb=(rgb*80.0)@R709_TO_2020.T
    if not np.isfinite(rgb).all(): raise ValueError(f"{path}: non-finite pixels")
    return rgb.astype(np.float32,copy=False),mode

def blur(y):
    k=np.exp(-.5*np.arange(-3,4,dtype=np.float32)**2); k/=k.sum()
    h,w=y.shape
    p=np.pad(y,((0,0),(3,3)),mode="edge")
    tmp=sum(k[i]*p[:,i:i+w] for i in range(7))
    p=np.pad(tmp,((3,3),(0,0)),mode="edge")
    return sum(k[i]*p[i:i+h,:] for i in range(7))

def bounds(y):
    h,w=y.shape; p=np.pad(y,1,mode="edge")
    lo=y.copy(); hi=y.copy()
    for j in range(3):
        for i in range(3):
            np.minimum(lo,p[j:j+h,i:i+w],out=lo)
            np.maximum(hi,p[j:j+h,i:i+w],out=hi)
    return lo,hi

def rms(x):
    return float(np.sqrt(np.mean(np.square(x,dtype=np.float64))))

def maps(rgb):
    y=rgb@Y2020
    p=pq_encode(y)
    return y,p,p-blur(p),pq_encode(rgb@RGB_TO_LMS.T)@LMS_TO_ICTCP.T

def measure(reference,candidate,lo,hi,sl):
    yr,pr,hr,cr=reference
    y,p,h,c=candidate
    d=(c[sl]-cr[sl]).copy(); d[...,1]*=.5
    eitp=720.0*np.sqrt(np.sum(d*d,axis=-1))
    over=np.maximum(p[sl]-hi[sl],0); under=np.maximum(lo[sl]-p[sl],0)
    excursion=over+under
    return dict(pq_rmse=rms(p[sl]-pr[sl]),highpass_rmse=rms(h[sl]-hr[sl]),
                delta_e_itp_mean=float(eitp.mean()),delta_e_itp_p95=float(np.percentile(eitp,95)),
                highpass_rms=rms(h[sl]),mean_nits=float(y[sl].mean()),peak_nits=float(y[sl].max()),
                luminance_rmse_nits=rms(y[sl]-yr[sl]),overshoot_pq_mean=float(over.mean()),
                undershoot_pq_mean=float(under.mean()),excursion_pq_p95=float(np.percentile(excursion,95)),
                excursion_fraction_gt_1code=float(np.mean(excursion>1/1023)))

def improvement(err,base):
    return 100*(1-err/base) if base>1e-12 else None

def analyze(directory,candidates,rois,export_npy,reference_file=None,baseline_file=None):
    directory=Path(directory)
    meta=json.loads((directory/"manifest.json").read_text(encoding="utf-8"))
    if (reference_file is None)!=(baseline_file is None):
        raise ValueError("Specify --reference and --baseline together for post-effect comparison")
    def resolve(filename):
        p=Path(filename)
        return p if p.is_absolute() else directory/p
    ref_path=resolve(reference_file or "reference.hdrraw")
    base_path=resolve(baseline_file or "taa.hdrraw")
    ref,mode=read_hdrraw(ref_path)
    expected={"pq":2,"scrgb":1}.get(meta["mode"])
    if mode!=expected or ref.shape[:2]!=(meta["height"],meta["width"]): raise ValueError("Reference/manifest mismatch")
    h,w=ref.shape[:2]
    regions={"full":(slice(None),slice(None))}
    for item in rois:
        name,x,y,rw,rh=item.split(",")
        x,y,rw,rh=map(int,(x,y,rw,rh))
        if not name or name in regions or min(x,y)<0 or min(rw,rh)<=0 or x+rw>w or y+rh>h: raise ValueError(f"Invalid ROI: {item}")
        regions[name]=(slice(y,y+rh),slice(x,x+rw))
    refmaps=maps(ref); lo,hi=bounds(refmaps[1])
    if export_npy: np.save(ref_path.with_name(ref_path.stem+"_bt2020_nits.npy"),ref)
    del ref
    inputs=[("TAA",base_path)]
    for item in candidates:
        name,filename=item.split("=",1) if "=" in item else (Path(item).stem,item)
        if not name or name in [n for n,_ in inputs]: raise ValueError(f"Duplicate/empty label: {name}")
        p=Path(filename)
        inputs.append((name,p if p.is_absolute() else directory/p))
    if not candidates:
        selected=sorted(set(directory.glob("result_taa_*.hdrraw")) | set(directory.glob("result_[0-9]*.hdrraw")))
        inputs.extend((p.stem,p) for p in selected if p.resolve() not in (base_path.resolve(),ref_path.resolve()))
    baselines={}; rows=[]
    for name,path in inputs:
        rgb,m=read_hdrraw(path)
        if m!=mode or rgb.shape[:2]!=(h,w): raise ValueError(f"{path}: mismatched size or native color format")
        if export_npy: np.save(path.with_name(path.stem+"_bt2020_nits.npy"),rgb)
        candidate=maps(rgb); del rgb
        for region,sl in regions.items():
            vals=measure(refmaps,candidate,lo,hi,sl)
            if name=="TAA": baselines[region]=vals
            base=baselines[region]
            for metric in ("pq_rmse","highpass_rmse","delta_e_itp_mean"):
                vals[metric+"_improvement_pct"]=improvement(vals[metric],base[metric])
            lost=rms(refmaps[2][sl])-base["highpass_rms"]
            vals["detail_contrast_restoration_pct"]=100*(vals["highpass_rms"]-base["highpass_rms"])/lost if lost>1e-8 else None
            rows.append({"filter":name,"region":region,**vals})
        del candidate
    out=directory/"metrics.csv"
    with out.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (directory/"metrics.json").write_text(json.dumps({"manifest":meta,"reference":str(ref_path),"baseline":str(base_path),"results":rows},indent=2,allow_nan=False),encoding="utf-8")
    print("Filter / ROI                    PQ RMSE    High-pass RMSE   mean DEITP   PQ improvement")
    for row in rows:
        imp=row["pq_rmse_improvement_pct"]; v="n/a" if imp is None else f"{imp:+.2f}%"
        print(f'{row["filter"]+"/"+row["region"]:30s} {row["pq_rmse"]:10.6f} {row["highpass_rmse"]:15.6f} {row["delta_e_itp_mean"]:11.4f} {v:>14s}')
    print(f"Reports: {out} and metrics.json")
    return rows

def self_test():
    with tempfile.TemporaryDirectory() as td:
        p=Path(td)
        rgb=np.array([[[0,0,0,1],[1,1,1,1]]],dtype="<f2")
        (p/"half.hdrraw").write_bytes(struct.pack("<8s4I",b"HDRRAW1\0",2,1,1,8)+rgb.tobytes())
        x,m=read_hdrraw(p/"half.hdrraw")
        assert m==1 and np.allclose(x[0,1],80,atol=.001) and np.all(x[0,0]==0)
        code=np.array([0,512,1023],dtype="<u4")
        packed=code|(code<<10)|(code<<20)|(3<<30)
        (p/"pq.hdrraw").write_bytes(struct.pack("<8s4I",b"HDRRAW1\0",3,1,2,4)+packed.tobytes())
        x,m=read_hdrraw(p/"pq.hdrraw")
        assert m==2 and np.allclose(x[0,:,0],pq_decode(code.astype(np.float32)/1023))
        assert np.allclose(pq_encode(np.array([80,100,1000],np.float64)),[.485856765,.508078422,.751827096],atol=2e-6)
        a=np.full((17,19,3),20,np.float32); a[:,9:]=500
        b=np.stack([blur(a[...,i]) for i in range(3)],axis=-1)
        ma=maps(a); mb=maps(b); lo,hi=bounds(ma[1]); sl=(slice(None),slice(None))
        exact=measure(ma,ma,lo,hi,sl); degraded=measure(ma,mb,lo,hi,sl)
        assert exact["pq_rmse"]==0 and exact["delta_e_itp_mean"]==0 and exact["highpass_rmse"]==0
        assert degraded["pq_rmse"]>0 and degraded["highpass_rmse"]>0 and degraded["delta_e_itp_mean"]>0
        assert improvement(exact["pq_rmse"],degraded["pq_rmse"])==100 and improvement(0,0) is None
        (p/"bad.hdrraw").write_bytes(b"bad")
        try: read_hdrraw(p/"bad.hdrraw")
        except ValueError: pass
        else: raise AssertionError("Invalid input accepted")
    print("Reference analyzer self-test passed.")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",nargs="?",help="Reference output folder containing manifest.json")
    parser.add_argument("captures",nargs="*",help="Optional label=filename.hdrraw entries (otherwise TAA captures only)")
    parser.add_argument("--reference",help="Post-effect reference capture (requires --baseline)")
    parser.add_argument("--baseline",help="Matching post-effect unsharpened TAA capture (requires --reference)")
    parser.add_argument("--roi",action="append",default=[],help="name,x,y,width,height; repeatable")
    parser.add_argument("--export-npy",action="store_true",help="Save decoded float32 BT.2020 nits arrays")
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    if args.self_test: self_test(); return
    if not args.directory: parser.error("Provide a reference output directory")
    analyze(args.directory,args.captures,args.roi,args.export_npy,args.reference,args.baseline)

if __name__=="__main__":
    main()
