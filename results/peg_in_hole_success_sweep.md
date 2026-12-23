# UR5e peg-in-hole success rate (MuJoCo)

Insertion success over 20 offset directions per cell (1 trial at 0 mm), 0.5 mm clearance per side. Rows: Cartesian stiffness K (N/m); columns: lateral offset (mm).

## Plain impedance descent

| K (N/m) | 0 | 0.5 | 1 | 1.5 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|---|---|
| 300 | 100% | 80% | 0% | 0% | 0% | 0% | 0% | 0% |
| 500 | 100% | 95% | 0% | 0% | 0% | 0% | 0% | 0% |
| 800 | 100% | 100% | 0% | 0% | 0% | 0% | 0% | 0% |
| 1200 | 100% | 100% | 0% | 0% | 0% | 0% | 0% | 0% |

## Force-triggered spiral search

| K (N/m) | 0 | 0.5 | 1 | 1.5 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|---|---|
| 300 | 100% | 100% | 100% | 85% | 45% | 20% | 5% | 0% |
| 500 | 100% | 100% | 95% | 95% | 100% | 100% | 55% | 10% |
| 800 | 100% | 100% | 95% | 85% | 90% | 100% | 100% | 100% |
| 1200 | 100% | 90% | 0% | 0% | 5% | 0% | 0% | 0% |
