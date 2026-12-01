#!/usr/bin/env python3
"""Extend the checksum-verified 40-source protection corpus by 80 real HDRIs.
The original local Fast9 80-source manifest is unavailable: the extension is
not claimed to reproduce it or to be globally unseen by either teacher.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
from download_polyhaven_hdr import (API_BASE, http_get_json, download_file,
                                    pick_balanced_assets, _location_prefix)
from prepare_adaptive_halo_dataset import source_id

LEGACY_SHA = "c68dab5a2c0e381b782fe4291f1f877146fc41e7beae640ca4a7faaee51fad7d"
LEGACY = Path("dataset/adaptive_halo")
EXTENSION = Path("dataset/consolidated_extension_80")
RAW = Path("dataset/consolidated_extension_raw")
OUT = Path("dataset/consolidated_120")
EXT_SEED = 1042
KNOWN_EMPTY = {"kloofendal_misty_morning_puresky"}
MAX_REPLACEMENT_ROUNDS = 5

def read_manifest(directory, count):
    path = directory / "manifest.json"
    d = json.loads(path.read_text())
    rows = d["sources"]
    if len(rows) != count or len({r["id"] for r in rows}) != count:
        raise RuntimeError(f"Expected {count} distinct usable sources in {directory}")
    for r in rows:
        if not (directory / r["shard"]).is_file() or r["tiles"] <= 0:
            raise RuntimeError(f"Missing/empty shard: {r['id']}")
    return d

def legacy():
    if hashlib.sha256((LEGACY / "manifest.json").read_bytes()).hexdigest() != LEGACY_SHA:
        raise RuntimeError("Legacy corpus manifest checksum mismatch")
    return read_manifest(LEGACY, 40)

def prepare():
    old = legacy()
    excluded = {_location_prefix(r["id"]) for r in old["sources"]}
    RAW.mkdir(parents=True, exist_ok=True)
    EXTENSION.mkdir(parents=True, exist_ok=True)
    plan_path = EXTENSION / "download_sources.json"
    assets = http_get_json(f"{API_BASE}/assets?t=hdris")
    assets = {k:v for k,v in assets.items() if _location_prefix(k) not in excluded}
    rejected_path = EXTENSION / "rejected_sources.json"
    rejected = json.loads(rejected_path.read_text()) if rejected_path.exists() else {}
    plan = json.loads(plan_path.read_text()) if plan_path.exists() else pick_balanced_assets(assets, 80, seed=EXT_SEED)

    def verify_plan():
        ids = [aid for aid, _ in plan]
        if len(ids) != 80 or len(set(ids)) != 80 or len({_location_prefix(x) for x in ids}) != 80:
            raise RuntimeError("Cannot establish 80 distinct extension locations")
        if {_location_prefix(x) for x in ids} & excluded:
            raise RuntimeError("Extension overlaps legacy locations")
        if set(ids) & set(rejected):
            raise RuntimeError("Rejected source remains in active plan")
        if set(source_id(p) for p in RAW.glob("*.exr")) - set(ids):
            raise RuntimeError("Unexpected raw HDRIs; refusing to mix corpora")
        plan_path.write_text(json.dumps(plan, indent=2))
        rejected_path.write_text(json.dumps(rejected, indent=2))

    def replace_missing(failed, reason):
        nonlocal plan
        if not failed: return
        previous = {_location_prefix(aid) for aid, _ in plan}
        for aid in sorted(failed):
            rejected[aid] = reason
            (RAW / f"{aid}_4k.exr").unlink(missing_ok=True)
        blocked = excluded | previous | {_location_prefix(aid) for aid in rejected}
        for i, (aid, bucket) in enumerate(plan):
            if aid not in failed: continue
            remaining = {k:v for k,v in assets.items() if _location_prefix(k) not in blocked}
            reserves = pick_balanced_assets(remaining, 80, seed=EXT_SEED + 1)
            if not reserves:
                raise RuntimeError("No distinct HDRI reserve available")
            new = next((r for r in reserves if r[1] == bucket), reserves[0])
            plan[i] = new
            blocked.add(_location_prefix(new[0]))
            print(f"Replacing {aid} -> {new[0]} ({reason})", flush=True)
        # Source roles are assigned only after the final 80-source set is known.
        # Existing shards encode the old split; regenerate them rather than mix.
        for shard in EXTENSION.glob("*.npz"):
            shard.unlink()
        for filename in ("plan.json", "manifest.json"):
            (EXTENSION / filename).unlink(missing_ok=True)
        verify_plan()

    replace_missing({aid for aid, _ in plan} & KNOWN_EMPTY, "zero usable tiles in previous run")
    verify_plan()

    def get(item):
        aid, bucket = item
        dst = RAW / f"{aid}_4k.exr"
        if dst.exists() and dst.stat().st_size > 1024:
            return
        for attempt in range(4):
            try:
                info = http_get_json(f"{API_BASE}/files/{aid}")["hdri"]["4k"]["exr"]
                download_file(info["url"], str(dst))
                if dst.stat().st_size <= 1024:
                    raise RuntimeError("Truncated download")
                print(f"Downloaded {aid} ({bucket})", flush=True)
                return
            except Exception:
                if dst.exists(): dst.unlink()
                if attempt == 3: raise
                time.sleep(2**attempt)
    for round_index in range(MAX_REPLACEMENT_ROUNDS + 1):
        with ThreadPoolExecutor(max_workers=4) as executor:
            list(executor.map(get, plan))
        subprocess.run([sys.executable, "prepare_adaptive_halo_dataset.py",
                        "--exr-dir", str(RAW), "--out-dir", str(EXTENSION),
                        "--seed", str(EXT_SEED)], check=True)
        prepared = json.loads((EXTENSION / "manifest.json").read_text())
        usable = {r["id"] for r in prepared["sources"] if r["tiles"] > 0}
        failed = {aid for aid, _ in plan} - usable
        if not failed:
            read_manifest(EXTENSION, 80)
            return
        if round_index == MAX_REPLACEMENT_ROUNDS:
            raise RuntimeError(f"Unable to obtain 80 usable sources: {sorted(failed)}")
        replace_missing(failed, "zero usable tiles during preparation")

def roles(rows, selection_count, seed):
    original = sorted((r for r in rows if r["split"] == "train"), key=lambda r:r["id"])
    test = sorted((r for r in rows if r["split"] == "val"), key=lambda r:r["id"])
    selected = set(np.random.default_rng(seed).choice(
        [r["id"] for r in original], selection_count, replace=False).tolist())
    return [(r, "selection" if r["id"] in selected else "train") for r in original] + [(r, "test") for r in test]

def merge():
    old = legacy()
    new = read_manifest(EXTENSION, 80)
    plan = json.loads((EXTENSION / "download_sources.json").read_text())
    if {r["id"] for r in new["sources"]} != {x[0] for x in plan}:
        raise RuntimeError("Prepared extension differs from download plan")
    all_ids = [r["id"] for r in old["sources"] + new["sources"]]
    if len(set(all_ids)) != 120 or len({_location_prefix(x) for x in all_ids}) != 120:
        raise RuntimeError("Source/location overlap")
    OUT.mkdir(parents=True, exist_ok=True)
    entries = []
    for directory, corpus, manifest, count, seed in (
        (LEGACY, "legacy_protection", old, 6, 42),
        (EXTENSION, "extension", new, 12, EXT_SEED + 1),
    ):
        for row, role in roles(manifest["sources"], count, seed):
            dst = OUT / row["shard"]
            if dst.exists(): dst.unlink()
            try: dst.hardlink_to(directory / row["shard"])
            except OSError: shutil.copy2(directory / row["shard"], dst)
            entries.append(dict(row, role=role, corpus=corpus))
    counts = {role:sum(r["role"] == role for r in entries) for role in ("train","selection","test")}
    if counts != {"train":78,"selection":18,"test":24}:
        raise RuntimeError(f"Unexpected split {counts}")
    manifest = dict(version=2, legacy_manifest_sha256=LEGACY_SHA,
                    extension_manifest_sha256=hashlib.sha256((EXTENSION/"manifest.json").read_bytes()).hexdigest(),
                    original_fast9_manifest_available=False,
                    globally_teacher_unseen_verified=False, sources=entries)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("Combined corpus:", counts, flush=True)
    for role in counts:
        print(role, [r["id"] for r in entries if r["role"] == role], flush=True)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare","merge"])
    args = p.parse_args()
    (prepare if args.action == "prepare" else merge)()
