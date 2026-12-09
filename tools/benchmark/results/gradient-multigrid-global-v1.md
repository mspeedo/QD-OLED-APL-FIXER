# Completed global multigrid validation and adopted visual baseline

Run 48178513192: all seven scene jobs and aggregate succeeded; 210 unique full-frame cases. Pooled error ratios relative to recovery Off, with PD160 as mathematical reference. LF = box-filtered correction residual on >90% active windows. D4 violation = edges with >=90% compression exceeding allowed gradient interval by more than one PQ10 code.

| Candidate | Active RMS % | LF33 % | LF65 % | LF129 % | D4 retention % | D16 retention % | D4 violation % |
|--|--:|--:|--:|--:|--:|--:|--:|
| Off | 100.000 | 100.000 | 100.000 | 100.000 | 0.000 | 0.000 | 0.000 |
| PD160 | 0.000 | 0.000 | 0.000 | 0.000 | 100.000 | 100.000 | 0.007 |
| C4_PD16 | 24.842 | 32.540 | 31.022 | 29.223 | 105.183 | 100.064 | 0.865 |
| A2_16 | 22.127 | 24.366 | 23.569 | 22.505 | 96.861 | 92.543 | 4.268 |
| A2_16_PD8 | 19.823 | 22.207 | 20.224 | 18.468 | 109.569 | 101.684 | 2.034 |
| MG2_16 | 22.276 | 24.603 | 23.795 | 22.688 | 97.059 | 92.750 | 4.296 |
| MG2_16_PD8 | 19.943 | 22.440 | 20.473 | 18.689 | 109.636 | 101.775 | 2.037 |
| MG2_16_PD8_Preserve17 | 20.247 | 24.262 | 23.330 | 22.166 | 102.123 | 96.052 | 1.748 |
| MG2_16_PD8_Preserve17Half | 19.774 | 23.126 | 21.774 | 20.369 | 105.858 | 98.910 | 1.751 |
| MG2_16_PD16 | 17.417 | 20.828 | 18.705 | 16.648 | 107.066 | 102.894 | 0.761 |

## New visual quality baseline — user accepted December 9, 2026

Exact visual shader 3ba5cf61ac2fb3fff7c57a3ce9a2956b3f157529, standalone timing shader 52282ff614c445fce825b5c4120efe534c2f01a2. User: Global Multigrid looks good, possibly better/more natural than Anchored 160 because it allows some brightness leakage into larger objects; use as new baseline for optimizations. This is the MG2_16 architecture with no native PD refinement or extra low-frequency preservation. Preserve its object-interior luminance response, do not optimize toward PD160 blindly. PD160 remains historical mathematical reference, not preferred visual target. Future equivalence metrics should compare actual output against the adopted multigrid baseline, include whole-object and large-scale residuals, and check temporal stability and artifacts. Offline metrics not actual GPU output parity. Visual feedback establishes the combined shader works on the user's tested scene; standalone performance unmeasured, bridge closed. No change to production main.
