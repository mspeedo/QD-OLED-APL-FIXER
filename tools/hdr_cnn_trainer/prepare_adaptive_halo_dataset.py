#!/usr/bin/env python3
"""Build a source-disjoint adaptive-mask dataset from existing Poly Haven EXR/HDR files."""
import argparse
import hashlib
import json
import re
from pathlib import Path
import numpy as np
from prepare_hdr_dataset import (cv2, load_linear_exr_views, linear_to_pq,
                                 degrade_linear_hdr, extract_stratified_tiles)

def source_id(path):
    return re.sub(r"[_-](?:1|2|4|8|16|32)k$", "", path.stem.lower())

def save_json(path, data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2),encoding="utf-8")
    tmp.replace(path)

def make_tiles(view, rng, tile, count, variants):
    h,w=view.shape
    if min(h,w)<2*(tile+2): return [],[]
    gt=cv2.resize(view,(w//2,h//2),interpolation=cv2.INTER_AREA)
    inputs,targets=[],[]
    # Include near-native mild blur, normal TAA-like softness and resampling.
    for i in range(variants):
        lin=np.clip(gt*float(rng.uniform(.65,1.8)),0,1).astype(np.float32)
        target=linear_to_pq(lin)
        if i%3==0:
            blur=cv2.GaussianBlur(lin,(0,0),sigmaX=float(rng.uniform(.18,.48)),borderType=cv2.BORDER_REPLICATE)
            inp=np.round(linear_to_pq(blur)*1023)/1023
        else:
            inp=degrade_linear_hdr(lin,"stationary",rng)
        b,g=extract_stratified_tiles(inp,target,tile,count,rng)
        inputs.extend(b); targets.extend(g)
        # Additional bright edges and bright texture. Sample by local range,
        # not only tile-average detail (which misses isolated silhouettes).
        outer=tile+2; candidates=[]
        for _ in range(160):
            y=int(rng.integers(0,lin.shape[0]-outer+1)); x=int(rng.integers(0,lin.shape[1]-outer+1))
            p=inp[y:y+outer,x:x+outer]
            mx=cv2.dilate(p,np.ones((3,3),np.uint8))
            mn=cv2.erode(p,np.ones((3,3),np.uint8))
            active=(mx>.45)&((mx-mn)>.008)
            score=float(np.mean(active))
            if score>.015: candidates.append((score,y,x))
        candidates.sort(reverse=True)
        for _,y,x in candidates[:max(2,count//3)]:
            inputs.append(inp[y:y+outer,x:x+outer])
            targets.append(target[y+1:y+tile+1,x+1:x+tile+1])
    return inputs,targets

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exr-dir",default="dataset/raw_exr")
    p.add_argument("--out-dir",default="dataset/adaptive_halo")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--val-fraction",type=float,default=.2)
    p.add_argument("--tiles-per-view",type=int,default=18)
    p.add_argument("--variants",type=int,default=3)
    p.add_argument("--tile-size",type=int,default=64)
    args=p.parse_args()
    if not (0<args.val_fraction<.5 and args.tile_size>=16 and args.tiles_per_view>=3 and args.variants>=3):
        p.error("Invalid split, tile size, tile count or variant count (minimum 3 variants).")
    # Prefer the largest existing copy of each HDRI. Resolution suffixes
    # do not define independent sources.
    groups={}
    for path in sorted(Path(args.exr_dir).rglob("*")):
        if path.is_file() and path.suffix.lower() in (".exr",".hdr"):
            key=source_id(path)
            if key not in groups or path.stat().st_size>groups[key].stat().st_size:
                groups[key]=path
    if len(groups)<5: p.error("Need at least five distinct existing HDRIs in --exr-dir; no downloads are performed.")
    ids=sorted(groups); rng=np.random.default_rng(args.seed)
    nval=max(1,min(len(ids)-2,round(len(ids)*args.val_fraction)))
    val=set(rng.choice(ids,nval,replace=False).tolist())
    out=Path(args.out_dir); out.mkdir(parents=True,exist_ok=True)
    config={"seed":args.seed,"val_fraction":args.val_fraction,"tiles_per_view":args.tiles_per_view,
            "variants":args.variants,"tile_size":args.tile_size,"version":1}
    plan={"config":config,"sources":[{"id":k,"split":"val" if k in val else "train",
           "file":groups[k].name,"bytes":groups[k].stat().st_size,
           "mtime_ns":groups[k].stat().st_mtime_ns} for k in ids]}
    planpath=out/"plan.json"
    if planpath.exists() and json.loads(planpath.read_text())!=plan:
        p.error("Existing plan differs. Use a new --out-dir; existing shards are not mixed.")
    save_json(planpath,plan)
    entries=[]
    for i,item in enumerate(plan["sources"],1):
        key=item["id"]; token=hashlib.sha256(key.encode()).hexdigest()[:20]
        shard=out/(token+".npz")
        if shard.exists():
            with np.load(shard,allow_pickle=False) as d:
                if str(d["source_id"])!=key or str(d["split"])!=item["split"]: raise ValueError(f"Bad shard {shard}")
                count=len(d["gt_u16"])
        else:
            seed=int.from_bytes(hashlib.sha256(f"{args.seed}:{key}".encode()).digest()[:8],"little")
            srng=np.random.default_rng(seed)
            bs,gs=[],[]
            for view in load_linear_exr_views(str(groups[key]),srng,rectilinear=True):
                b,g=make_tiles(view,srng,args.tile_size,args.tiles_per_view,args.variants)
                bs.extend(b); gs.extend(g)
            count=len(bs)
            if count:
                tmp=shard.with_suffix(".tmp.npz")
                np.savez(tmp,blur_u16=np.rint(np.clip(np.stack(bs),0,1)*65535).astype(np.uint16),
                         gt_u16=np.rint(np.clip(np.stack(gs),0,1)*65535).astype(np.uint16),
                         source_id=np.array(key),split=np.array(item["split"]))
                tmp.replace(shard)
        print(f"[{i}/{len(ids)}] {item['split']:5s} {key}: {count} tiles",flush=True)
        if count: entries.append({**item,"shard":shard.name,"tiles":count})
    for split in ("train","val"):
        if not any(x["split"]==split for x in entries): raise RuntimeError(f"No usable {split} HDRIs")
    save_json(out/"manifest.json",{"config":config,"sources":entries})
    print(f"Dataset: {out} | {sum(x['tiles'] for x in entries):,} tiles")
if __name__=="__main__":
    main()
