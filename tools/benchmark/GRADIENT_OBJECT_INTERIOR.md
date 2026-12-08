# Object-interior propagation failure and global coarse solve

User reports both C4+PD8 and C4+PD16 restore contrast near edges but not interiors of larger darker objects. This is reproduced with a 192x192 synthetic image, 590-nit surround, 400-nit square, fixed gain 6, peak 600, shape 1.5. Compare center-to-background PQ contrast including baseline, relative to PD160. No claim these are actual game gain settings.

| Width px | Off | C4 fine | C4 PD8 | C4 PD16 | Global A4/8 | Global A2/16 |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 14.5% | 22.2% | 48.6% | 77.2% | 84.2% | 106.0% |
| 96 | 16.5% | 16.5% | 17.1% | 24.5% | 80.0% | 97.2% |
| 128 | 19.9% | 19.9% | 19.9% | 19.9% | 82.3% | 84.9% |

Reference PD160 contrast 0.02709/0.02383/0.01983 PQ respectively. Larger objects reveal the slow propagation of equality constraints in source plateaus. Local edge metrics do not measure center luminance. Global ADMM coarse solve: minimize same approximate coarse objective, split edge differences and pixel bounds, solve d-update with exact Neumann screened Laplacian inverse using DCT-II; rho=1, box rho=.08, overrelax=1.6. This is not exact fine-grid multigrid. It uses global coupling each iteration. Native correction can undo some improvement: A4/8+PD16 center retention 65.4%,63.7%,65.9% respectively. Do not select solely on synthetic contrast.

Real crop pilot: 21 selected 256x256 native HDR crops, all seven scenes and three stress settings, mean normalized active RMS vs PD160 divided by Off, mean combined D1/D4 violations >1 PQ10 code, and pooled normalized 33px box-filtered correction error in >90% active windows.

| Candidate | Active RMS % | Violations % | Low-frequency RMS % |
|---|---:|---:|---:|
| C4 Fine |32.840|6.130|41.749|
| C4 PD16 |18.848|2.036|22.298|
| A4/8 |35.220|5.737|46.434|
| A4/8 PD8 |22.943|4.214|28.443|
| A4/16 PD8 |21.864|4.136|26.884|
| A2/16 |18.583|5.494|19.550|
| A2/16 PD8 |15.776|3.577|15.465|

Half-resolution global solve improves overall and low-frequency RMS but has more violations than C4 PD16. Candidate, not accepted fix. Full-frame 210-row workflow adds 33/65/129-pixel low-frequency error. CPU DCT solver is not yet a real-time GPU implementation. No new visual shader or GPU benchmark this round. Existing PD160 unchanged.

Completed previous compression run 48172045269: 336 cases; C4 PD16 100.065% retention at 16px >=90% compression yet fails visually on larger objects. Use object center and low-frequency metrics in addition to gradient constraints. Next test an efficient multilevel approximation to the global linear solve, verify against exact spectral solution. 
