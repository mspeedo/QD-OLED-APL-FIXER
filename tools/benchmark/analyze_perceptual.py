#!/usr/bin/env python3
"""Static HDR detail-recovery diagnostics; not a calibrated human preference score."""
import argparse
import csv
import json
from pathlib import Path
import tempfile
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter
from analyze_reference import read_hdrraw, pq_encode, pq_decode, Y2020

SCALES = (1, 2, 4, 8)
def bands(p):
    levels = [p] + [gaussian_filter(p, s, mode="nearest") for s in SCALES]
    return [a-b for a,b in zip(levels, levels[1:])]

def mean_mask(x, mask):
    return float(np.mean(x[mask], dtype=np.float64)) if np.any(mask) else None

def rms_mask(x, mask):
    v = mean_mask(x*x, mask)
    return None if v is None else float(np.sqrt(v))

def luminance(rgb):
    return np.maximum(rgb @ Y2020, 0)

def prepare(src, base, peak=1300, highlight=100):
    s, b = pq_encode(luminance(src)), pq_encode(luminance(base))
    # Preserve the baseline's broad brightness; substitute source PQ detail.
    # This is an explicit diagnostic proxy, not a physical ideal HDR transform.
    target = np.clip(gaussian_filter(b, 8, mode="nearest")
                     + s-gaussian_filter(s, 8, mode="nearest"), 0, pq_encode(peak))
    hi = maximum_filter(s, size=17, mode="nearest")
    lo = minimum_filter(s, size=17, mode="nearest")
    local = maximum_filter(s, size=3, mode="nearest")-minimum_filter(s, size=3, mode="nearest")
    span = hi-lo
    active = (luminance(base) >= highlight) & (luminance(base) > luminance(src)+1)
    # A plateau near a strong edge, not its transition or fine texture.
    plateau = (span >= .035) & (local <= np.minimum(.008, span*.12))
    bright = plateau & (s >= hi-.12*span) & active
    dark = plateau & (s <= lo+.12*span) & active
    # Contrast objective excludes halo-prone plateaus.
    texture = active & ~plateau
    # Preserve baseline chromaticity for the optional full-reference metric.
    y = luminance(base)
    ratio = pq_decode(target)/np.maximum(y, 1e-6)
    target_rgb = base*ratio[...,None]
    return dict(s=s,b=b,target=target,target_rgb=target_rgb,active=active,
                bright=bright,dark=dark,texture=texture,src_bands=bands(s),base_bands=bands(b))

def evaluate(ctx, candidate):
    p = pq_encode(luminance(candidate))
    d = p-ctx["b"]
    # Allow intended contrast restoration up to the proxy target. Penalize
    # extra excursions only, with one PQ10 code as a quantization deadband.
    pos = np.maximum(d-np.maximum(ctx["target"]-ctx["b"],0)-1/1023,0)
    neg = np.maximum(-d-np.maximum(ctx["b"]-ctx["target"],0)-1/1023,0)
    # Also report all signed changes on the edge plateaus; these can expose
    # artifacts that happen to fall within the proxy's imperfect allowance.
    out = {"bright_halo_rms_pq":rms_mask(pos,ctx["bright"]),
           "dark_halo_rms_pq":rms_mask(neg,ctx["dark"]),
           "bright_edge_lift_rms_pq":rms_mask(np.maximum(d,0),ctx["bright"]),
           "dark_edge_drop_rms_pq":rms_mask(np.maximum(-d,0),ctx["dark"]),
           "bright_halo_pixels":int(ctx["bright"].sum()),
           "dark_halo_pixels":int(ctx["dark"].sum()),
           "texture_pixels":int(ctx["texture"].sum()),
           "mean_nits":float(luminance(candidate).mean()),
           "mean_delta_pq":float(d.mean()),
           "low_frequency_change_rms_pq":float(np.sqrt(np.mean(gaussian_filter(d,8,mode="nearest")**2)))}
    cb=bands(p)
    for scale,ref,base,cur in zip(SCALES,ctx["src_bands"],ctx["base_bands"],cb):
        old=rms_mask(base-ref,ctx["texture"])
        new=rms_mask(cur-ref,ctx["texture"])
        out[f"detail_error_sigma{scale}_pq"]=new
        out[f"detail_restoration_sigma{scale}_pct"]=None if old is None or old<1e-7 else 100*(1-new/old)
    return out, np.where(ctx["bright"],pos,0),np.where(ctx["dark"],neg,0)

def cvvdp_metric(args):
    import pycvvdp
    import torch
    return pycvvdp.cvvdp(display_name="x36_pilot",config_paths=[str(Path(__file__).parent/"perceptual_config")],
                         device=torch.device(args.device),heatmap=None,quiet=True)

def pareto(rows):
    # No invented perceptual weighting. Missing diagnostic coverage means
    # no automatic ranking. Each objective is minimized.
    keys=["bright_halo_rms_pq","dark_halo_rms_pq","low_frequency_change_rms_pq"]+[
        f"detail_error_sigma{s}_pq" for s in SCALES]
    valid=[r for r in rows if all(r.get(k) is not None for k in keys)]
    return [a["label"] for a in valid if not any(
        all(b[k]<=a[k] for k in keys) and any(b[k]<a[k] for k in keys)
        for b in valid if b is not a)]

def self_test():
    h,w=128,192
    s=np.full((h,w),200,np.float32); s[:,96:]=650
    s[30:90,20:75]+=15*np.sin(np.arange(55)*np.pi/2)[None,:]
    b=gaussian_filter(s,1)*1.2
    rgb=lambda x: np.repeat(x[...,None],3,axis=-1).astype(np.float32)
    ctx=prepare(rgb(s),rgb(b))
    baseline,_,_=evaluate(ctx,rgb(b))
    assert baseline["bright_halo_rms_pq"]==0 and baseline["dark_halo_rms_pq"]==0
    assert min(baseline["bright_halo_pixels"],baseline["dark_halo_pixels"],baseline["texture_pixels"])>0
    a=b.copy(); a[:,100:104]+=170
    bright,_,_=evaluate(ctx,rgb(a))
    assert bright["bright_halo_rms_pq"]>0
    a=b.copy(); a[:,88:92]-=90
    dark,_,_=evaluate(ctx,rgb(a))
    assert dark["dark_halo_rms_pq"]>0
    a=pq_decode(ctx["target"])
    improved,_,_=evaluate(ctx,rgb(a))
    assert improved["detail_error_sigma1_pq"]<baseline["detail_error_sigma1_pq"]
    assert np.isfinite(list(v for v in improved.values() if v is not None)).all()
    print(json.dumps({"baseline":baseline,"bright_halo":bright,"dark_halo":dark,"proxy_target":improved},indent=2))
    print("Perceptual diagnostics self-test passed.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,help="Unprocessed source HDRRAW")
    p.add_argument("--baseline",type=Path,help="Same frame with boost on and recovery off")
    p.add_argument("--candidate",action="append",default=[],help="label=path; repeatable")
    p.add_argument("--ideal",type=Path,help="Optional aligned, independent desired-output HDRRAW for ColorVideoVDP")
    p.add_argument("--out",type=Path,default=Path("perceptual_results"))
    p.add_argument("--peak",type=float,default=1300,help="Proxy target luminance limit, nits")
    p.add_argument("--highlight",type=float,default=100,help="Diagnostic minimum baseline luminance, nits")
    p.add_argument("--cvvdp",action="store_true",help="Optional ColorVideoVDP JOD vs ideal or explicitly labelled proxy")
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--maps",action="store_true",help="Export local float32 PQ excursion maps")
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if args.self_test: self_test(); return
    if not args.source or not args.baseline or not args.candidate: p.error("source, baseline, and at least one candidate required")
    if not 0<args.peak<=10000 or not 0<=args.highlight<args.peak: p.error("invalid luminance limits")
    source,mode=read_hdrraw(args.source)
    def load(path):
        image,m=read_hdrraw(path)
        if image.shape!=source.shape or m!=mode: raise ValueError(f"{path}: different dimensions or native format")
        return image
    base=load(args.baseline); ctx=prepare(source,base,args.peak,args.highlight)
    ideal=load(args.ideal) if args.ideal else ctx["target_rgb"]
    model=cvvdp_metric(args) if args.cvvdp else None
    if model is not None:
        # The configured input transfer is BT.2020-PQ; no SDR tone mapping.
        ideal_codes=pq_encode(ideal)
    args.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    inputs=[("baseline",args.baseline)]
    for item in args.candidate:
        label,path=item.split("=",1)
        if not label or any(label==n for n,_ in inputs): raise ValueError("Duplicate or empty label")
        inputs.append((label,Path(path)))
    for i,(label,path) in enumerate(inputs):
        image=base if i==0 else load(path)
        r,bright,dark=evaluate(ctx,image)
        r={"label":label,"path":str(path),**r}
        if model is not None:
            q,_=model.predict(pq_encode(image),ideal_codes,dim_order="HWC")
            r["cvvdp_jod_vs_"+("ideal" if args.ideal else "proxy")]=float(q.item())
        if args.maps:
            np.savez_compressed(args.out/f"maps_{i:03}.npz",bright=bright,dark=dark)
        rows.append(r); print(json.dumps(r,allow_nan=False))
    result={"method":"static PQ diagnostic proxy v1, not a calibrated preference predictor",
            "source":str(args.source),"baseline":str(args.baseline),"ideal":str(args.ideal) if args.ideal else None,
            "peak_nits":args.peak,"highlight_nits":args.highlight,"pareto_labels":pareto(rows),"results":rows}
    (args.out/"metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    with (args.out/"metrics.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)

if __name__=="__main__":
    main()
