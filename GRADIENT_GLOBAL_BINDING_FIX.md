# Fused resource-binding correctness fix

User reported severe visual corruption from the fused comparison shader. HDRRAW capture matches Cyberpunk 4 reference scene (log-luminance Pearson correlation .932 on stride-4 samples). 53.53% of sampled pixels are 1250–1320 nits, compared with 0% source; median luminance 1282.92 nits vs source 266.34 nits. Mean 889.68 vs 315.72 nits. Source comparison is unboosted, not a matched baseline output.

Likely fault: original fused shader's MGLinearTile(bool useB) reads both A/B resources through shared helpers and references both A/B UAVs. Literal arguments do not guarantee disjoint ReShade pass resource bindings. New compute entry points explicitly read only A and write only B or vice versa, with shared tile math and resource-independent split projection. Presmoothing still reads both but writes only separate scratch. All 16 iterations, FP32 math, tile extent and original constraints retained. No production or accepted baseline changes. Visual confirmation required; actual binding failure not yet directly observed.

## Verification

ReShade fork source `source/effect_parser_exp.cpp`: callee sampler/storage reference sets are unioned into callers; `source/effect_parser_stmt.cpp` uses compute entry-point sets to create pass bindings. Thus the original overlap is an established binding defect, although the exact hardware failure mechanism is not captured. Static call-graph resource audit: both old fused entries referenced all four state/edge A/B textures as SRV and UAV. Both fixed entries in standalone ac9f75e579bfcaba229fa2cb532c3d95b6dc222e and visual 49fb6697d48a72446decd421fb2ebebf37d0b836 have zero overlap, reading only their respective source pair and writing only the destination pair. No math changes.

Bridge job 6: ok, 492 valid samples, mean 4.78868605 ms, p95 4.90188800 ms. Original restored, benchmark closed. Same recorded configuration as previous tests. Old 4.78433 ms fused timing was for visually broken shader and must not be used as quality-valid evidence. Corrected 4.78869 ms remains provisional until visual verification. Combined comparison shader not compiled by bridge. Accepted baseline branches untouched.
