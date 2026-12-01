# Decoupled 108-MAC dual-branch HDR sharpening refinement

Exact 108-MAC decoupled dual-branch graph matching the two-network shader cost: `9->4->4->1` PReLU sharpening branch (56 MACs, 73 params) plus dedicated `12->4->1` ReLU protection branch (52 MACs, 57 params), 130 total parameters, packaged as one unified HLSL helper (`RunUnifiedNeuralSharpen`) with shared `x8` normalized difference locals and zero extra texture fetches.

## Why decoupled 108 MACs over 98-MAC partial sharing
- The 98-MAC partial dual-head refinement (run `46731828773`) hit a 2-neuron protection capacity bottleneck: `h` barely used the 3 extra inputs (`peakPQ`, `coherence2`, `agreement`, ~12 wasted MACs), forcing protection onto 2 dedicated neurons + shared `h.z`, which regressed real `1.0x` `useful_mae` by `+2.69%` while leaving silhouettes leaking (`0.63–1.00` halo deficit).
- Keeping all 4 dedicated protection ReLU neurons (`12->4->1`) and original 9-input sharpening (`9->4->4->1`) adds only 10 scalar MACs (`98 -> 108`, unmeasurable in a 9-tap texture-bound ReShade pass), starts at exact `0.000000` epoch-0 teacher parity, and eliminates sharpening-vs-protection subspace interference.

## Experiment design & training parameters
- Verified 120-HDRI corpus (exact 78/18/24 split, manifest hash checked) + 20% independently seeded procedural stress rows (`silhouette` 28%, `thin_geometry_alias` 24%, `firefly` 24%, `fine_texture` 8%, `smooth_gradient` 8%, `specular` 8%).
- **Teacher-harm masking on synthetic tiles:** wherever the frozen real-only teacher itself introduces harmful amplification or excursion (`> 0.25` PQ code at `1.0x`), teacher-gain imitation is masked out and replaced with direct zero-gain supervision (`-0.015` margin) + multi-strength Huber anti-harm penalties. Clean synthetic pixels and all real HDRIs retain exact teacher parity supervision.
- **Two competing arms in one run** (120 epochs, 128 steps/epoch, batch 4096, cosine LR, 50% hard mining every 10 epochs, gentle `max_improve=0.05` over final 35% of epochs):
  - **Arm A (`prot_only`, seeds 42–43):** `Fast9` frozen (`raw_rmse = 0.000000` guaranteed), `12->4->1` refined at `lr=6e-4 -> 2e-5`.
  - **Arm B (`joint_108`, seeds 44–45):** both branches unfrozen (`Fast9` at `lr=8e-5`, `12->4->1` at `lr=6e-4`, cosine to `2e-5`).
  - **Comparator (`teacher_baseline`):** unchanged epoch-0 teacher competes directly in selection ranking.
- Selection on 18 selection HDRIs + 24 tiles/scenario; final report evaluates overall winner, `best_prot_only`, and `best_joint_108` side-by-side on the 24 test HDRIs, legacy subset, and independent 192-tile stress audit (`AUDIT_SEED=1810000`), with `< 3e-6` HLSL rounding parity checks. No automatic production shader changes.
