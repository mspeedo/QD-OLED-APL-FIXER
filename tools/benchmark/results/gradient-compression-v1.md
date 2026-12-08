# Completed compression-stratified sweep

Run 48172045269: all seven scene jobs and aggregate succeeded; 336 unique results. Pool raw directional projections and squared errors across all 21 cases, not average ratios. Static fixed-gain approximation, not GPU parity.

| Candidate | Active RMS vs Off % | 4px >=90% retention | 16px >=90% retention | 16px >=75% retention | 4px >=90% violations % |
|--|--:|--:|--:|--:|--:|
| Off | 100.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| PD160 | 0.000 | 100.000 | 100.000 | 100.000 | 0.007 |
| C8_Fine | 50.322 | 60.312 | 57.590 | 61.466 | 4.066 |
| C8_PD4 | 41.844 | 94.662 | 82.564 | 78.240 | 6.540 |
| C8_PD8 | 36.267 | 101.941 | 91.732 | 85.449 | 3.390 |
| C8_PD16 | 28.666 | 103.066 | 97.533 | 92.684 | 0.989 |
| C4_Fine | 38.512 | 81.242 | 75.733 | 79.341 | 4.566 |
| C4_PD2 | 35.995 | 94.143 | 83.953 | 84.437 | 5.460 |
| C4_PD4 | 33.755 | 102.002 | 90.819 | 88.282 | 5.083 |
| C4_PD8 | 30.321 | 105.430 | 96.429 | 92.452 | 2.596 |
| C4_PD16 | 24.842 | 105.179 | 100.065 | 96.454 | 0.869 |
| C4_PD24 | 20.339 | 103.725 | 100.729 | 97.935 | 0.430 |
| C2_Fine | 27.130 | 110.399 | 102.415 | 99.458 | 5.419 |
| C2_PD4 | 25.548 | 113.665 | 104.439 | 101.527 | 3.718 |
| C2_PD8 | 23.454 | 111.156 | 104.511 | 101.840 | 1.754 |
| C2_PD16 | 19.333 | 107.764 | 103.844 | 101.565 | 0.733 |

User observed PD8 and PD16 still restore contrast near edges but not interiors of larger dark objects. Even 16px metric insufficient to establish object-scale correctness. New object-scale synthetic tests and low-frequency correction error needed.
