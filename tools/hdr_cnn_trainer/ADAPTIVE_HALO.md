# Adaptive HDR anti-halo controller

Experimental 5 → 2 → 1 per-pixel neural mask (15 trainable parameters, 12 MACs, ReLU + saturate). The existing X36 v9.9 Fast9 sharpening weights are frozen and pinned in adaptive_halo_frozen_fast9.json. The production shader is not changed by training.

## Run locally

From the trainer directory, with existing Poly Haven EXR/HDR files in dataset/raw_exr:

    python prepare_adaptive_halo_dataset.py
    python train_adaptive_halo.py

No download is performed. If your HDRIs are elsewhere:

    python prepare_adaptive_halo_dataset.py --exr-dir "D:/path/to/existing/HDRIs"

The dataset is written separately to dataset/adaptive_halo. It reuses the existing projection and linear-light degradation infrastructure, adds mild softness variants and bright-edge/texture sampling, and assigns entire HDRI locations to train or validation (80/20 by default). Resolution suffixes identify copies of the same source. Source shards are saved atomically, and interrupted preparation can be resumed with identical settings. Existing tiles_stationary.npz is not reused because it lacks source identifiers. Keep benchmark captures out of the EXR directory: the benchmark is reserved for final independent testing.

## Model

The five features are directional coherence squared, gradient agreement, saturate(localRange * 8), local maximum PQ and fraction of the existing sharpening residual outside the input neighborhood bounds. The network predicts a directional mask; the existing contrast/brightness gates, black guard, aliasing/firefly protection and bounded residual equation remain. A smooth safety floor approaches full protection on very coherent monotone edges (coherence 0.85–0.95 and agreement 0.90–0.98). This is an experimental engineering constraint, not a learned guarantee on all edges.

The original Fast9 residual is computed without gradients; only 15 controller parameters are optimized. Training uses neutral PQ luminance, with reference reconstruction, gradient, bright-edge excursion and useful-correction preservation losses. This does not model RGB chroma or exact scRGB conversion, nor actual temporal history; those require independent testing.

## Outputs

dataset/adaptive_halo_results contains adaptive_mask.pt, exported_adaptive_mask_hlsl.txt and validation.json. The report compares unsharpened input, unprotected Fast9, current fixed anti-halo and learned mask at intensities 0.5, 1.0 and 1.5 on all held-out HDRI tiles. It reports PQ/gradient error, bright-edge excursions, useful-correction error and average mask. Use the fixed mask as the primary competitor. Reject the new controller if it simply suppresses all sharpening or worsens visible halos. The validation split also selects the checkpoint, so it is not an untouched final test set. The benchmark scene is independent.

Export contains the neural mask function; integration must use the exact features, safety floor, contrast/brightness gates and output equation in adaptive_halo_runtime.py. No extra texture samples are needed, but the complete shader cost must be benchmarked.

    python train_adaptive_halo.py --self-test

Optional training arguments: --epochs 30 --seeds 3 --tiles-per-epoch 1024 --batch-size 32 --device auto. Training uses CUDA when available. Run with the existing requirements.txt; CUDA-enabled PyTorch recommended.

After training, provide validation.json and exported_adaptive_mask_hlsl.txt for review before changing any shader.

## Hosted training

The **Train adaptive HDR anti-halo mask** workflow prepares a reproducible 40-image 4K Poly Haven dataset using the existing downloader (seed 42), or reuses its prepared-data cache. It trains the three-seed controller on a CPU runner and publishes weights, HLSL, validation and the source manifest as an artifact. This is a reproduced public collection, not necessarily the exact HDRIs stored on your PC. No benchmark scene data is used.

## V2: artifact-aware pixel mining and oracle supervision

Run `python train_adaptive_halo_v2.py` on the existing prepared dataset. The hosted V2 workflow restores the exact V1 cache and verifies its manifest SHA256. It aborts rather than silently switching datasets. No additional HDRIs or benchmark scenes are used.

For strengths 0.5, 1.0 and 1.5, V2 scans each tile, retains actionable interior pixels only (nontrivial protection gate, nonzero available correction, safety floor below full protection), and computes an oracle mask on a 33-point grid including the constrained endpoints. The oracle minimizes normalized reconstruction error plus added excursion and directional excursion regression penalties relative to input/fixed protection. Masks are constrained by the existing brightness/contrast gate and safety floor.

Pixels are grouped by measured halo proxies, beneficial texture correction, beneficial directional correction, excessive correction, fine bright structures and ambiguous cases. These are measurable proxies rather than annotated artifact labels. Uniform random reservoirs per class and oracle-target bin limit memory; training balances category weights (25/25/20/15/10/5 percent) and low/mid/high optimal mask bins, reallocating when a class/bin is unavailable. The loss combines 80% effective-mask supervision and 20% normalized output cost. The five features, 15 parameters and frozen Fast9 are unchanged.

Outputs in dataset/adaptive_halo_v2_results include class/bin counts, raw mask distribution, category diagnostics and full held-out comparison against input, unprotected, fixed, V1 and a constant mask tuned on the same balanced validation objective. Added excursion metrics separate sharpening-induced excess from errors already present in the input. The original held-out HDRIs also select the checkpoint; the benchmark scene remains the independent final test. Mining is restricted to the V1 tile collection for an apples-to-apples experiment, so it cannot recover silhouettes absent from those tiles.
