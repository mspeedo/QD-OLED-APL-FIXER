#!/usr/bin/env python3
"""
Prepare an HDR-native training dataset from linear .exr/.hdr HDRIs and/or 16-bit HDR10 PQ .pngs:
  1. Projects 2:1 360-degree equirectangular HDRIs into 4 undistorted flat 90-deg FOV camera views
     in linear float32 HDR (eliminates panorama curvature; normal flat images pass through untouched).
  2. Downscales clean targets 2x in LINEAR HDR light (exact 4x SSAA optical ground truth).
  3. Simulates realistic DLSS/FSR upscale + TAA blur (+ optional motion-pan smear) in LINEAR light,
     then encodes to 10-bit ST.2084 PQ with subtle near-black denoiser noise.
  4. Saves flat side-by-side visual previews (dataset/preview/*_blur_vs_gt.png).
  5. Exports luminance- & contrast-stratified 2D spatial tiles (66x66 input -> 64x64 valid interior)
     stored compactly as uint16 PQ (16-bit precision) in dataset/tiles_<mode>.npz.

Examples:
    # Default: flat rectilinear crops -> 2x SSAA -> 2D 66x66 tiles for spatial-loss training
    python prepare_hdr_dataset.py

    # Motion-pan blur dataset
    python prepare_hdr_dataset.py --mode motion --out-dir dataset_motion

    # Also include flat 16-bit HDR10 PQ PNGs (HDRTV1K / Special K game captures)
    python prepare_hdr_dataset.py --exr-dir dataset/raw_exr --pq-dir dataset/raw_pq
"""
import argparse
import math
import os
import sys

# Must be set before importing cv2 so OpenCV's built-in OpenEXR fallback is enabled when available.
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

import cv2
import numpy as np

# ST.2084 PQ constants (normalized linear [0, 1] where 1.0 == 10,000 nits)
PQ_M1 = 2610.0 / 16384.0
PQ_M2 = (2523.0 / 4096.0) * 128.0
PQ_C1 = 3424.0 / 4096.0
PQ_C2 = (2413.0 / 4096.0) * 32.0
PQ_C3 = (2392.0 / 4096.0) * 32.0

LUMA_709  = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
LUMA_2020 = np.array([0.2627, 0.6780, 0.0593], dtype=np.float32)

_REMAP_CACHE: dict[tuple[int, int, int, int, int], tuple[np.ndarray, np.ndarray]] = {}


def linear_to_pq(lin: np.ndarray) -> np.ndarray:
    x = np.clip(lin, 0.0, 1.0).astype(np.float32)
    xm = np.power(x, PQ_M1)
    return np.power((PQ_C1 + PQ_C2 * xm) / (1.0 + PQ_C3 * xm), PQ_M2).astype(np.float32)


def pq_to_linear(pq: np.ndarray) -> np.ndarray:
    p = np.power(np.clip(pq, 0.0, 1.0).astype(np.float32), 1.0 / PQ_M2)
    num = np.maximum(p - PQ_C1, 0.0)
    den = np.maximum(PQ_C2 - PQ_C3 * p, 1e-12)
    return np.power(num / den, 1.0 / PQ_M1).astype(np.float32)


def _read_exr_rgb_openexr(path: str) -> np.ndarray | None:
    """Read any .exr (DWAA/PIZ/ZIP/half/float) via the official OpenEXR>=3.3 Python wheel."""
    try:
        import OpenEXR  # type: ignore
    except ImportError:
        return None

    with OpenEXR.File(path) as f:
        ch = f.channels()
        if "RGB" in ch:
            return ch["RGB"].pixels.astype(np.float32)
        if "RGBA" in ch:
            return ch["RGBA"].pixels[..., :3].astype(np.float32)
        if "R" in ch and "G" in ch and "B" in ch:
            r = ch["R"].pixels.astype(np.float32)
            g = ch["G"].pixels.astype(np.float32)
            b = ch["B"].pixels.astype(np.float32)
            return np.stack([r, g, b], axis=-1)
        if "Y" in ch:
            return ch["Y"].pixels.astype(np.float32)
    return None


def _equirect_to_rectilinear_maps(
    src_h: int, src_w: int, out_size: int, yaw_deg: int, pitch_deg: int, fov_deg: float = 90.0
) -> tuple[np.ndarray, np.ndarray]:
    """Build cached cv2.remap coordinate tables projecting a 360-deg panorama to a flat perspective camera."""
    key = (src_h, src_w, out_size, yaw_deg, pitch_deg)
    cached = _REMAP_CACHE.get(key)
    if cached is not None:
        return cached

    f = 0.5 * out_size / math.tan(math.radians(0.5 * fov_deg))
    u = (np.arange(out_size, dtype=np.float32) + 0.5 - 0.5 * out_size) / f
    v = (0.5 * out_size - (np.arange(out_size, dtype=np.float32) + 0.5)) / f
    uu, vv = np.meshgrid(u, v)

    # Local camera ray (x=right, y=up, z=forward)
    norm = np.sqrt(uu * uu + vv * vv + 1.0)
    x0 = uu / norm
    y0 = vv / norm
    z0 = 1.0 / norm

    # Apply pitch (around X) then yaw (around Y)
    cp, sp = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
    cy, sy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))

    y1 = y0 * cp + z0 * sp
    z1 = -y0 * sp + z0 * cp
    x2 = x0 * cy + z1 * sy
    z2 = -x0 * sy + z1 * cy

    lon = np.arctan2(x2, z2)                          # [-pi, pi]
    lat = np.arcsin(np.clip(y1, -1.0, 1.0))           # [-pi/2, pi/2]

    map_x = ((lon / math.pi + 1.0) * 0.5 * src_w - 0.5).astype(np.float32) % float(src_w)
    map_y = np.clip((0.5 - lat / math.pi) * src_h - 0.5, 0.0, float(src_h - 1)).astype(np.float32)

    _REMAP_CACHE[key] = (map_x, map_y)
    return map_x, map_y


def load_linear_exr_views(
    path: str, rng: np.random.Generator, rectilinear: bool = True
) -> list[np.ndarray]:
    """
    Load linear .exr/.hdr image, normalize exposure to realistic HDR nits, and (if 2:1 panorama
    and rectilinear=True) project into 4 flat undistorted 90-deg FOV camera views.
    """
    rgb = None
    if path.lower().endswith(".exr"):
        try:
            rgb = _read_exr_rgb_openexr(path)
        except Exception as e:
            print(f"  WARN: OpenEXR failed on {path}: {e}", file=sys.stderr)

    if rgb is None:
        img = cv2.imread(path, cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
        if img is None:
            print(f"  WARN: could not read {path}", file=sys.stderr)
            return []
        img = img.astype(np.float32)
        rgb = img if img.ndim == 2 else img[..., :3][..., ::-1]

    if rgb.ndim == 2:
        luma = np.maximum(rgb, 0.0)
    else:
        rgb = np.maximum(rgb[..., :3], 0.0)
        luma = rgb[..., 0] * LUMA_709[0] + rgb[..., 1] * LUMA_709[1] + rgb[..., 2] * LUMA_709[2]

    luma = np.nan_to_num(luma, nan=0.0, posinf=1.0, neginf=0.0).astype(np.float32)
    h, w = luma.shape
    pos = luma[luma > 1e-6]
    if pos.size < 1000:
        return []

    # Normalize scene-referred exposure: map 75th percentile to realistic HDR mid-bright (~35-115 nits)
    p75 = float(np.percentile(pos, 75))
    target_nits = float(rng.uniform(35.0, 115.0))
    scale = (target_nits / 10000.0) / max(p75, 1e-6)
    luma_norm = np.clip(luma * scale, 0.0, 1.0).astype(np.float32)

    is_pano = abs((w / max(h, 1)) - 2.0) < 0.15
    if is_pano and rectilinear:
        # Project 4 flat 90-deg FOV views (N/E/S/W) at ~src_w/3 resolution (e.g. 1280x1280 from 4K EXR)
        out_size = min(1536, max(512, int(round(w / 3.2)) & ~1))
        views = []
        pitch_choices = (-6, 0, 6)
        for yaw in (0, 90, 180, 270):
            pitch = int(pitch_choices[int(rng.integers(0, len(pitch_choices)))])
            mx, my = _equirect_to_rectilinear_maps(h, w, out_size, yaw, pitch, fov_deg=88.0)
            view = cv2.remap(luma_norm, mx, my, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP)
            views.append(np.clip(view, 0.0, 1.0).astype(np.float32))
        return views

    if is_pano:
        luma_norm = luma_norm[int(h * 0.18):int(h * 0.82), :]
    return [luma_norm]


def load_pq_image_views(path: str) -> list[np.ndarray]:
    """Load flat 16-bit (or 8-bit) HDR10 PQ image (.png/.tif) and convert to linear [0, 1] luminance."""
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        print(f"  WARN: could not read {path}", file=sys.stderr)
        return []
    if img.dtype == np.uint16:
        pq = img.astype(np.float32) / 65535.0
    elif img.dtype == np.uint8:
        pq = img.astype(np.float32) / 255.0
    else:
        pq = np.clip(img.astype(np.float32), 0.0, 1.0)

    if pq.ndim == 2:
        return [pq_to_linear(pq)]
    rgb_pq = pq[..., :3][..., ::-1]
    rgb_lin = pq_to_linear(rgb_pq)
    luma_lin = rgb_lin[..., 0] * LUMA_2020[0] + rgb_lin[..., 1] * LUMA_2020[1] + rgb_lin[..., 2] * LUMA_2020[2]
    return [np.clip(luma_lin, 0.0, 1.0).astype(np.float32)]


def make_motion_kernel(length: float, angle_deg: float) -> np.ndarray:
    ksize = max(3, int(math.ceil(length * 2.0)) | 1)
    k = np.zeros((ksize, ksize), dtype=np.float32)
    c = ksize // 2
    rad = math.radians(angle_deg)
    dx, dy = math.cos(rad), math.sin(rad)
    steps = max(16, ksize * 6)
    for t in np.linspace(-0.5 * length, 0.5 * length, steps):
        x = c + t * dx
        y = c + t * dy
        ix, iy = int(math.floor(x)), int(math.floor(y))
        fx, fy = x - ix, y - iy
        for ox, wx in ((0, 1.0 - fx), (1, fx)):
            for oy, wy in ((0, 1.0 - fy), (1, fy)):
                px, py = ix + ox, iy + oy
                if 0 <= px < ksize and 0 <= py < ksize:
                    k[py, px] += wx * wy
    return k / max(float(k.sum()), 1e-6)


def degrade_linear_hdr(gt_lin: np.ndarray, mode: str, rng: np.random.Generator) -> np.ndarray:
    """
    Simulate realistic modern game TAA + DLSS/FSR (+ optional camera-pan motion) blur
    strictly in LINEAR HDR light, then encode to 10-bit-quantized ST.2084 PQ.
    """
    h, w = gt_lin.shape
    blur = gt_lin.copy()

    # 1. DLSS / FSR upscaling softness (downscale 0.58x..0.82x -> bicubic/bilinear back to 1.0x)
    if rng.random() < 0.72:
        scale = float(rng.uniform(0.58, 0.82))
        sw = max(32, int(round(w * scale)))
        sh = max(32, int(round(h * scale)))
        small = cv2.resize(blur, (sw, sh), interpolation=cv2.INTER_AREA)
        up_interp = cv2.INTER_CUBIC if rng.random() < 0.75 else cv2.INTER_LINEAR
        blur = np.clip(cv2.resize(small, (w, h), interpolation=up_interp), 0.0, 1.0)

    # 2. TAA temporal accumulation blur in linear HDR
    sigma = float(rng.uniform(0.32, 0.82)) if mode == "stationary" else float(rng.uniform(0.50, 1.05))
    blur = cv2.GaussianBlur(blur, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)

    # 3. Directional motion-pan smear (for motion mode, or mild pan in 12% of stationary variants)
    if mode == "motion" or rng.random() < 0.12:
        length = float(rng.uniform(1.3, 2.5)) if mode == "motion" else float(rng.uniform(0.7, 1.2))
        angle = float(rng.uniform(0.0, 180.0))
        blur = cv2.filter2D(blur, -1, make_motion_kernel(length, angle), borderType=cv2.BORDER_REPLICATE)

    blur = np.clip(blur, 0.0, 1.0)

    # Encode to ST.2084 PQ + 10-bit quantization + subtle shadow denoiser noise
    blur_pq = linear_to_pq(blur)
    if rng.random() < 0.80:
        blur_pq = np.round(blur_pq * 1023.0) / 1023.0
    shadow_weight = np.clip((0.22 - blur_pq) * 5.0, 0.0, 1.0)
    noise = rng.normal(0.0, 0.00040, size=blur_pq.shape).astype(np.float32) * shadow_weight
    return np.clip(blur_pq + noise, 0.0, 1.0).astype(np.float32)


def save_preview(gt_pq: np.ndarray, blur_pq: np.ndarray, out_path: str) -> None:
    """Save a flat 512x512 side-by-side preview (Left=Blurred Input, Right=Clean GT)."""
    h, w = gt_pq.shape
    ch, cw = min(512, h), min(512, w)
    y0 = (h - ch) // 2
    x0 = (w - cw) // 2

    def to_u8(pq_crop: np.ndarray) -> np.ndarray:
        lin = pq_to_linear(pq_crop) * (10000.0 / 250.0)
        tm = lin / (1.0 + lin)
        srgb = np.power(np.clip(tm, 0.0, 1.0), 1.0 / 2.2)
        return np.round(srgb * 255.0).astype(np.uint8)

    left = to_u8(blur_pq[y0:y0 + ch, x0:x0 + cw])
    right = to_u8(gt_pq[y0:y0 + ch, x0:x0 + cw])
    sep = np.full((ch, 4), 220, dtype=np.uint8)
    cv2.imwrite(out_path, np.concatenate([left, sep, right], axis=1))


def extract_stratified_tiles(
    blur_pq: np.ndarray,
    gt_pq: np.ndarray,
    tile_inner: int,
    max_tiles: int,
    rng: np.random.Generator,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """
    Extract 2D spatial tiles: (tile_inner+2, tile_inner+2) blurred input -> (tile_inner, tile_inner) valid GT.
    Rejects empty flat-sky tiles and prioritizes textured, foliage, shadow, and high-contrast HDR regions.
    """
    h, w = blur_pq.shape
    outer = tile_inner + 2
    if h < outer or w < outer:
        return [], []

    stride = max(tile_inner // 2, 24)
    candidates = []
    for y in range(0, h - outer + 1, stride):
        for x in range(0, w - outer + 1, stride):
            bt = blur_pq[y:y + outer, x:x + outer]
            gt = gt_pq[y + 1:y + 1 + tile_inner, x + 1:x + 1 + tile_inner]
            # Measure local detail energy (1-px finite diff) & luminance
            dx = np.abs(gt[:, 1:] - gt[:, :-1]).mean()
            dy = np.abs(gt[1:, :] - gt[:-1, :]).mean()
            detail = float(dx + dy)
            if detail < 0.0025:
                continue  # skip empty uniform sky/wall
            mean_l = float(gt.mean())
            candidates.append((detail, mean_l, bt, gt))

    if not candidates:
        return [], []

    # Bucket by mean luminance (shadows, midtones, bright/HDR) and prefer higher detail within each bucket
    buckets = [[], [], []]
    for c in candidates:
        ml = c[1]
        b = 0 if ml < 0.25 else (1 if ml < 0.52 else 2)
        buckets[b].append(c)

    picked_b, picked_g = [], []
    per_b = max(2, max_tiles // 3)
    for b in buckets:
        if not b:
            continue
        # Mix top-detail tiles (foliage/edges) with random tiles for balanced coverage
        b.sort(key=lambda item: item[0], reverse=True)
        n_take = min(per_b, len(b))
        n_top = max(1, (n_take * 2) // 3)
        chosen = b[:n_top]
        rest = b[n_top:]
        if rest and n_take > n_top:
            idxs = rng.choice(len(rest), size=min(n_take - n_top, len(rest)), replace=False)
            chosen.extend(rest[int(i)] for i in idxs)
        for _, _, bt, gt in chosen:
            picked_b.append(bt)
            picked_g.append(gt)

    return picked_b[:max_tiles], picked_g[:max_tiles]


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare flat rectilinear 2D HDR tiles for spatial CNN training.")
    parser.add_argument("--exr-dir", default="dataset/raw_exr", help="Folder with linear .exr/.hdr images")
    parser.add_argument("--pq-dir", default="dataset/raw_pq", help="Optional folder with flat 16-bit HDR10 PQ .png/.tif images")
    parser.add_argument("--out-dir", default="dataset", help="Output folder for tiles_<mode>.npz and previews")
    parser.add_argument("--downscale", type=float, default=2.0, help="Linear SSAA downscale factor for clean GT (default: 2.0)")
    parser.add_argument("--mode", default="stationary", choices=["stationary", "motion"], help="Degradation mode")
    parser.add_argument("--tile-size", type=int, default=64, help="Interior 2D tile size (default: 64 -> 66x66 input)")
    parser.add_argument("--tiles-per-view", type=int, default=24, help="Max 2D tiles extracted per camera view (default: 24)")
    parser.add_argument("--variants", type=int, default=2, help="Degradation variants per view (default: 2)")
    parser.add_argument("--no-rectilinear", action="store_true", help="Disable 360->flat camera projection for .exr panoramas")
    parser.add_argument("--previews", type=int, default=8, help="Number of side-by-side preview PNGs to save (default: 8)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    preview_dir = os.path.join(args.out_dir, "preview")
    os.makedirs(preview_dir, exist_ok=True)

    sources = []
    seen = set()

    def collect(folder: str, kind: str, exts: tuple[str, ...]) -> None:
        if not os.path.isdir(folder):
            return
        for name in sorted(os.listdir(folder)):
            if name.lower().endswith(exts):
                p = os.path.join(folder, name)
                key = os.path.normcase(os.path.abspath(p))
                if key not in seen and os.path.isfile(p):
                    seen.add(key)
                    sources.append((kind, p))

    collect(args.exr_dir, "exr", (".exr", ".hdr"))
    collect(args.pq_dir, "pq", (".png", ".tif", ".tiff"))

    if not sources:
        print(f"No HDR images found in '{args.exr_dir}' or '{args.pq_dir}'.", file=sys.stderr)
        print("Run `python download_polyhaven_hdr.py` first, or place .exr / 16-bit PQ .png files there.", file=sys.stderr)
        sys.exit(1)

    rectilinear = not args.no_rectilinear
    print(
        f"Processing {len(sources)} HDR images "
        f"(mode={args.mode}, rectilinear={rectilinear}, downscale={args.downscale}x, tile={args.tile_size}x{args.tile_size})..."
    )

    all_blur, all_gt = [], []
    previews_saved = 0

    for idx, (kind, path) in enumerate(sources, 1):
        views = load_linear_exr_views(path, rng, rectilinear=rectilinear) if kind == "exr" else load_pq_image_views(path)
        if not views:
            continue

        stem = os.path.splitext(os.path.basename(path))[0]
        for vi, gt_lin in enumerate(views):
            # 2x area downscale in LINEAR light -> alias-free 4x SSAA optical ground truth
            if args.downscale > 1.01:
                h, w = gt_lin.shape
                nh = max(args.tile_size + 4, int(round(h / args.downscale)))
                nw = max(args.tile_size + 4, int(round(w / args.downscale)))
                gt_lin = cv2.resize(gt_lin, (nw, nh), interpolation=cv2.INTER_AREA)

            gt_pq = linear_to_pq(gt_lin)
            for v in range(args.variants):
                blur_pq = degrade_linear_hdr(gt_lin, args.mode, rng)
                if previews_saved < args.previews and vi == 0 and v == 0:
                    save_preview(gt_pq, blur_pq, os.path.join(preview_dir, f"{stem}_flat_blur_vs_gt.png"))
                    previews_saved += 1

                tb, tg = extract_stratified_tiles(blur_pq, gt_pq, args.tile_size, args.tiles_per_view, rng)
                all_blur.extend(tb)
                all_gt.extend(tg)

        if idx % 5 == 0 or idx == len(sources):
            print(f"  [{idx:3d}/{len(sources)}] {os.path.basename(path)} -> {len(all_blur):,} 2D tiles collected")

    if not all_blur:
        print(
            "\nERROR: 0 images could be decoded.\n"
            "On Windows, install the official OpenEXR wheel:\n"
            "  pip install OpenEXR",
            file=sys.stderr,
        )
        sys.exit(1)

    # Shuffle tiles and store compactly as uint16 PQ (16-bit precision = 0.000015 PQ step, 2x smaller on disk!)
    perm = rng.permutation(len(all_blur))
    blur_arr = np.stack([all_blur[int(i)] for i in perm], axis=0)
    gt_arr   = np.stack([all_gt[int(i)]   for i in perm], axis=0)

    blur_u16 = np.round(np.clip(blur_arr, 0.0, 1.0) * 65535.0).astype(np.uint16)
    gt_u16   = np.round(np.clip(gt_arr,   0.0, 1.0) * 65535.0).astype(np.uint16)

    out_npz = os.path.join(args.out_dir, f"tiles_{args.mode}.npz")
    np.savez(out_npz, blur_u16=blur_u16, gt_u16=gt_u16, tile_size=np.int32(args.tile_size))
    size_mb = os.path.getsize(out_npz) / (1024 * 1024)
    total_px = blur_u16.shape[0] * args.tile_size * args.tile_size
    print(f"\nSaved {blur_u16.shape[0]:,} 2D HDR tiles ({total_px:,} spatial pixels, {size_mb:.1f} MB) -> {out_npz}")
    print(f"Saved {previews_saved} flat perspective previews -> {preview_dir}")


if __name__ == "__main__":
    main()
