# HDR-Native D4 CNN Trainer (2D Spatial Crops + Fast9 / HQ9 Export)

End-to-end pipeline to download free CC0 linear HDR scenes (or use your own 16-bit HDR10 PQ / `.exr` captures), project 360° panoramas into **undistorted flat perspective camera views**, simulate realistic TAA/DLSS/motion blur strictly in **linear HDR light**, train a 2D spatial-loss D4-invariant HDR CNN on your RTX 4080 (~3–5 min on CUDA), and export drop-in HLSL for `Shaders/Neural_Sharpen_HDR.fx`.

## Architectures Supported (Both Drop-In Compatible with `Neural_Sharpen_HDR.fx`!)
- **`--arch hq9` (default):** `9 → 8 → 8 → 1` (`161` params, `144` FMAs, 2 `float4` regs/layer, ~`0.085–0.095 ms` on RTX 4080) — higher effective capacity than Barbatos's raw 264-FMA CNN because exact D4 symmetry wastes zero neurons on rotated copies.
- **`--arch fast9`:** `9 → 4 → 4 → 1` (`73` params, `56` FMAs, 1 `float4` reg/layer, ~`0.075 ms` on RTX 4080).

Both export the exact 9-argument `RunModelA_Fast9(...)` or `RunModelB_Fast9(...)` function — paste directly into `Shaders/Neural_Sharpen_HDR.fx` with zero other edits!

## 1. Setup (Windows PowerShell)

```powershell
pip install -r requirements.txt
# Recommended on RTX 4080 (~10x faster 2D training):
pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu124
```

## 2. Download Diverse A–Z CC0 Linear HDR Scenes (Poly Haven)

```powershell
# 80 distinct A-Z locations across nature/foliage, urban, dark interiors, and night/high-contrast:
python download_polyhaven_hdr.py --count 80
```

*(Optional: drop flat 16-bit HDR10 PQ `.png` images — e.g. Special K game screenshots or [HDRTV1K](https://huggingface.co/datasets/chxy95/HDRTV1K) — into `dataset/raw_pq/`.)*

## 3. Project to Flat Camera Views, 2× Linear SSAA Resize & Extract 2D `66×66` Tiles

```powershell
python prepare_hdr_dataset.py
```

- Projects each 360° `.exr` into **4 flat 90° FOV camera views** (zero panorama curvature).
- Downscales 2× in **linear HDR light** (alias-free 4× SSAA ground truth), applies linear-light DLSS/TAA blur + 10-bit PQ quantization, saves flat visual previews to `dataset/preview/`, and writes `dataset/tiles_stationary.npz`.

## 4. Train (2D Spatial Gradient + SSIM + Asymmetric OLED Halo Loss) & Export HLSL

```powershell
# Trains BOTH fast9 (9->4->4->1, 56 FMAs) and hq9 (9->8->8->1, 144 FMAs), 3 seeds each:
python train_hdr_cnn.py
```

Outputs `exported_fast9_hlsl.txt` and `exported_hq9_hlsl.txt` with a side-by-side validation summary. Paste `RunModelB_Fast9()` from either file directly over `RunModelB_Fast9()` in `Shaders/Neural_Sharpen_HDR.fx` and set `NEURAL_SHARPEN_MODEL=0` in ReShade to toggle live between **Model A (Barbatos)** and **Model B (your HDR-native model)**!

## Adaptive anti-halo mask experiment

See [ADAPTIVE_HALO.md](ADAPTIVE_HALO.md) for the separate 15-parameter controller trainer using existing Poly Haven HDRIs.
