# Coarse8 FP32 correctness candidate

User's diagnostic feedback: Coarse only looks fine; Packed refinement and Packed guide baseline both look broken. This isolates a fault in the packed guide write/read/decode path, independently of the refinement stencil. It does not yet identify which integer resource or conversion operation is faulty. FP32 refinement and FP32 guide baseline have not been independently confirmed by the user.

This revision is based on four-neighbor candidate 59ea907138ff1c9941be5ed8ff37844888052a11. Replaces R32I packed guide with RGBA32F source PQ, baseline PQ and exact lower/upper bounds. Uses the same FP32 guide sampling as diagnostic mode 1. Removes all guide bit packing and decoding; retains the same coarse extraction/reduction, solver, interpolation, 4-neighbor objective, step and center bounds. No algorithm/quality optimization introduced. Full-size guide allocation ~75.59 MiB at 3440x1440 versus ~18.90 MiB packed. Mode value 1 for bridge. Verify compilation, actual visual correctness and GPU parity before assessing performance; do not infer these from offline metrics.

Original reference and production branches untouched.
