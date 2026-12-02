"""20-direction success-rate check at K=800 N/m with Wilson 95% intervals: plain descent vs spiral search.
Writes results/peg_in_hole_success_ci.{csv,png}. Single process."""
import csv, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, root)
from envs.ur_peg_in_hole_env import PegInHole

OFFSETS_MM = [1.0, 2.0, 3.0, 5.0]
ANGLES = np.deg2rad(np.arange(0, 360, 18))        # 20 directions
K = 800.0


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


env = PegInHole()
rows = []
for off in OFFSETS_MM:
    for search in (False, True):
        ok = sum(env.run(k_lin=K, lateral_offset=(off * 1e-3 * np.cos(a), off * 1e-3 * np.sin(a)),
                         t_end=18.0, search=search, r_max=0.006)["inserted"] for a in ANGLES)
        lo, hi = wilson(ok, len(ANGLES))
        rows.append(("spiral" if search else "plain", off, len(ANGLES), ok, ok / len(ANGLES), lo, hi))
        print(rows[-1], flush=True)
out = os.path.join(root, "results")
with open(os.path.join(out, "peg_in_hole_success_ci.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["method", "offset_mm", "trials", "inserted", "rate", "ci_lo", "ci_hi"]); w.writerows(rows)
fig, ax = plt.subplots(figsize=(6.5, 4))
for m, c in (("plain", "#8a8984"), ("spiral", "#c4571f")):
    r = [x for x in rows if x[0] == m]
    x = np.array([q[1] for q in r]); y = np.array([q[4] for q in r])
    ax.errorbar(x, y * 100, yerr=[(y - [q[5] for q in r]) * 100, ([q[6] for q in r] - y) * 100],
                marker="o", capsize=3, label=f"{m} ({m=='spiral' and 'force-triggered spiral' or 'impedance descent'})", color=c)
ax.set_xlabel("lateral offset (mm)"); ax.set_ylabel("insertion success (%)")
ax.set_title(f"UR5e peg-in-hole, K={K:.0f} N/m, 20 directions/point, Wilson 95% CI")
ax.grid(alpha=.3); ax.legend(); ax.set_ylim(-3, 103)
fig.tight_layout(); fig.savefig(os.path.join(out, "peg_in_hole_success_ci.png"), dpi=130)
