"""Figures for the spiral radius result: scene render, one failed 5 mm trial from above, success against radius.
Usage: MUJOCO_GL=egl python3 make_radius_figures.py OUT_DIR   (run run_radius_sweep.py first).
--radius-only draws the success chart from the CSV without loading the simulator."""
import csv, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, root)

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
with open(os.path.join(root, "results", "peg_in_hole_radius_sweep.csv")) as f:
    rows = [x for x in csv.DictReader(f) if x["offset_mm"] == "5"]
fig, ax = plt.subplots(figsize=(6, 3.8))
x = [f"{row['r_max_mm']} mm" for row in rows]
y = [int(row["inserted"]) for row in rows]
ax.bar(x, y, width=0.5, color="#2a78d6")
for i, v in enumerate(y):
    ax.text(i, v + 0.3, f"{v}/20", ha="center")
ax.set_ylim(0, 22); ax.set_yticks(range(0, 21, 5)); ax.set_xlabel("maximum spiral radius"); ax.set_ylabel("insertions out of 20")
ax.set_title("5 mm offset, K = 800 N/m, simulation")
ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", alpha=.25); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(os.path.join(out, "fig4_radius.png"), dpi=150)

if "--radius-only" in sys.argv:
    sys.exit(0)

import mujoco
from envs.ur_peg_in_hole_env import PegInHole, HOLE_HALF, PEG_R
env = PegInHole()
OFF, R_MAX, PITCH = 5.0, 6.0, 0.8

# first of the 20 directions that fails at 5 mm
for a in np.deg2rad(np.arange(0, 360, 18)):
    e = np.array([np.cos(a), np.sin(a)]) * OFF * 1e-3
    r = env.run(k_lin=800.0, lateral_offset=tuple(e), t_end=18.0, search=True, r_max=R_MAX * 1e-3)
    if not r["inserted"]:
        break
goal = env.hole_pos[:2] + e
m = r["mode"] == 1
t = r["t"][m] - r["t"][m][0]
rad = np.minimum(R_MAX, PITCH * t)
cmd = np.c_[rad * np.cos(2 * np.pi * t), rad * np.sin(2 * np.pi * t)]
tip = (r["tip"][m, :2] - goal) * 1e3
hole = -e * 1e3

fig, ax = plt.subplots(figsize=(6, 6))
ax.plot(*cmd.T, color="#2a78d6", lw=1.2, label="commanded spiral")
ax.plot(*tip.T, color="#eb6834", lw=1.6, label="peg tip")
c = HOLE_HALF * 1e3 - PEG_R * 1e3
ax.add_patch(plt.Rectangle(hole - c, 2 * c, 2 * c, color="#0b0b0b", label="peg centre must get here"))
ax.set_aspect("equal"); ax.set_xlabel("x from spiral centre (mm)"); ax.set_ylabel("y from spiral centre (mm)")
ax.set_title(f"A failed trial: 5 mm offset, {R_MAX:.0f} mm maximum radius")
ax.set_xlim(-7.5, 7.5); ax.set_ylim(-7.5, 7.5); ax.grid(alpha=.25)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=3, frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(out, "fig3_failed_trial.png"), dpi=150)
print("failed direction deg", round(float(np.rad2deg(a))), "max tip radius mm", round(float(np.linalg.norm(tip, axis=1).max()), 2))

# scene: the arm with the peg part way into the hole
r = env.run(k_lin=800.0, lateral_offset=(0.0, 0.0), t_end=4.5)
env.m.vis.global_.offwidth, env.m.vis.global_.offheight = 1280, 800
cam = mujoco.MjvCamera()
cam.lookat[:] = env.hole_pos + np.array([-0.12, -0.05, 0.08])
cam.distance, cam.azimuth, cam.elevation = 1.15, 135, -22
with mujoco.Renderer(env.m, 800, 1280) as ren:
    ren.update_scene(env.d, cam)
    plt.imsave(os.path.join(out, "fig1_scene.png"), ren.render())
print("scene depth mm", round(float(r["depth"][-1] * 1e3), 1))
