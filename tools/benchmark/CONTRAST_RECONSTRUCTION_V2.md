# Gradient reconstruction round 2

Hypotheses: stronger anchoring, multiscale local-mean preservation, or long-distance constraints can prevent broad brightness redistribution without losing the gradient-domain advantage. The short variants measure how many iterations may be necessary. This round does not modify the live shader.

Controls Balanced and Gradient_anchored (v1). Eight new candidates: anchor .20/.40, 16/40 iterations at .08 anchor, mean-preserving box widths 9/33 at weights .25/.50 with 160 or 40 iterations, long-distance constraint at 8/16/32 px with target baseline and at most 25% of missing gradient allowed, and combined mean/long. The latter is deliberately restrictive, an ablation rather than final design. Primal/dual steps are conservative for the increased operator count. Report native-resolution 7 scenes x 2 gains x 10 candidates = 140 rows, 280 JOD evaluations, plus synthetic flat/edge/texture tests.

Additional diagnostics: local mean drift at 9/33/65 pixels, broad plateau departure and outward changes without the Gaussian target, long-distance gradient recovery/excess, solver wall time (CPU, not GPU estimates). Synthetic step compares near-edge plateaus to far-field plateaus. Some plateau departures can be legitimate reconstruction; no metric alone proves no visible halo. Compare paired changes against v1, retain both proxy JOD scales and absolute halo metrics. Offline approximated X36, provisional display model, fixed gains. No claims of shader parity. 

Decision rule: prefer candidates lowering halo proxy excursions and broad mean drift at comparable or higher JOD and strong gradient recovery; do not optimize one score alone. Short variants are separately assessed for quality vs cost.
