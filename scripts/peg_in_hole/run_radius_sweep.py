"""Spiral search success against maximum radius at 5 mm offset, 20 directions, K=800 N/m.
Writes results/peg_in_hole_radius_sweep.csv. Single process."""
import csv, os, sys
import numpy as np
root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, root)
from envs.ur_peg_in_hole_env import PegInHole

ANGLES = np.deg2rad(np.arange(0, 360, 18))
# (offset mm, max radius mm): the radius sweep at 5 mm, then checks that a wider spiral keeps the small offsets
CASES = [(5, 6), (5, 7), (5, 8), (5, 9), (1, 8), (3, 8)]

env = PegInHole()
rows = []
for off, r_max in CASES:
    ok, reach = 0, []
    for a in ANGLES:
        e = np.array([np.cos(a), np.sin(a)]) * off * 1e-3
        r = env.run(k_lin=800.0, lateral_offset=tuple(e), t_end=18.0, search=True, r_max=r_max * 1e-3)
        ok += r["inserted"]
        m = r["mode"] == 1
        if m.any() and not r["inserted"]:
            reach.append(np.linalg.norm(r["tip"][m, :2] - (env.hole_pos[:2] + e), axis=1).max() * 1e3)
    rows.append((off, r_max, len(ANGLES), ok, f"{np.median(reach):.2f}" if reach else ""))
    print(rows[-1], flush=True)

with open(os.path.join(root, "results", "peg_in_hole_radius_sweep.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["offset_mm", "r_max_mm", "trials", "inserted", "median_tip_radius_failed_mm"])
    w.writerows(rows)
