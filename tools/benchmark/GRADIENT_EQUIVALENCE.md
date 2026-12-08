# Optimization against the visually preferred reference

User visual evaluation: Gradient Anchored has no visible halos in the tested scenes; Mean40 visibly reduces contrast with no perceived improvement around bright boundaries. Do not select candidates using the Gaussian halo proxy alone.

Use unmodified 160-iteration gradient output as the reference. PD4/8/16/24/40/80 checkpoints use identical objective and solver. PD160 self-test must exactly equal the original CPU implementation. PG4/8/16/32/64 is a projected accelerated gradient candidate, omitting pair-gradient constraints but retaining the original objective and luminance bounds; each iteration only needs one neighbor stencil. Balanced is a baseline control. Report ColorVideoVDP directly against PD160, active and full-frame PQ RMS, active p99, max error, and gradient overshoot. Retain all scenes and both gains. 182 rows, 182 JOD comparisons. CPU timings are not GPU timing measurements. Fixed-gain approximate shader with provisional display model. This evaluates similarity to the visually approved reference, not independent absolute perceptual quality.

Live candidate on test/x36-gradient-optimization uses exact one-iteration fused shared-memory compute; this workflow is independent of actual GPU compilation/profiling.
