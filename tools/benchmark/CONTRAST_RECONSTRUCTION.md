# Offline contrast reconstruction experiment

Run with the verified seven-scene dataset, using the same fixed gains, X36 approximation, ColorVideoVDP installation and two reference proxies as the first sweep. Controls: Off, Fast, Original, Balanced.

* Monotone: spatially uniform linear PQ shoulder, anchored at the source knee and roll-off peak. Cannot generate spatial luminance extrema by itself; not a guarantee of invisible artifacts or restored contrast.
* LocalGuided: locally regressed boost offset; slope constrained inside individual fits, with output bounds. Spatially varying coefficients may still cause halos.
* Gradient_anchored / Gradient_strong: 160 primal-dual iterations, quadratic original gradient matching at 1 and 4 pixels, baseline anchor .08/.012. Box constraints are enforced; pair-gradient interval constraints are approximate until converged. Baseline is feasible. Measure residuals, not assume halo-free output.

Report multiscale diagnostics and JOD vs both original proxy references, plus gradient error reduction and pair interval exceedance. Gradient recovery is percent reduction of RMS gradient error versus Off, not percent of all original image contrast. The source/peak/knee floor and fixed out-of-shoulder pixels are retained; actual display response and shader parity remain unverified. No shader changes.

Run: `python sweep_cvvdp.py --device cpu --self-test`. Full real-image workflow is cvvdp-reconstruction.yml. The same dataset release is downloaded and integrity checked on each job. 112 output rows, 224 model evaluations. Compare on identical scenes/gains, not raw global JOD alone. Independent synthetic and real scene tests are needed before declaring a preferred algorithm.
