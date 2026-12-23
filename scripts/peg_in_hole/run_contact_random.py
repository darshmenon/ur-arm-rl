"""Evaluate plain descent vs spiral search under randomised contact parameters (friction, contact stiffness).
Each trial draws a friction coefficient mu ~ U(0.3, 0.8) for peg and fixture and a contact solref time constant
scaled by U(0.5, 2.0), then a random direction at the given offset. Writes results/peg_in_hole_contact_random.csv."""
import csv, os, sys
import numpy as np
root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, root)
from envs.ur_peg_in_hole_env import PegInHole

OFFSETS_MM = [2.0, 3.0]
N = 20
K = 800.0
env = PegInHole()
mu0, sol0 = env.m.geom_friction.copy(), env.m.geom_solref.copy()
rows = []
for off in OFFSETS_MM:
    for search in (False, True):
        rng = np.random.default_rng(0)            # same draws for plain and spiral
        ok = 0
        for _ in range(N):
            mu, sc, a = rng.uniform(0.3, 0.8), rng.uniform(0.5, 2.0), rng.uniform(0, 2 * np.pi)
            env.m.geom_friction[:] = mu0; env.m.geom_friction[:, 0] = mu
            env.m.geom_solref[:] = sol0; env.m.geom_solref[:, 0] = sol0[:, 0] * sc
            ok += env.run(k_lin=K, lateral_offset=(off * 1e-3 * np.cos(a), off * 1e-3 * np.sin(a)),
                          t_end=18.0, search=search)["inserted"]
        rows.append(("spiral" if search else "plain", off, N, ok, ok / N))
        print(rows[-1], flush=True)
with open(os.path.join(root, "results", "peg_in_hole_contact_random.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["method", "offset_mm", "trials", "inserted", "rate"]); w.writerows(rows)
