"""Static side-view (x-z) snapshots of recorded pcnoise rollouts: observed noisy cloud vs clean cloud + cube path.

  python scripts/eval/plot_pc_noise_snapshots.py --rec logs/eval/cube_pcnoise/run/pcrec__model_000150__pcnoise.npz \
      --out logs/eval/cube_pcnoise/report/pc_noise_snapshots.png --step 35
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ORANGE, GREY, PLUM, BLUE, GREEN = "#B84A0A", "#9A9A9A", "#892B5D", "#124690", "#0E7A51"

ap = argparse.ArgumentParser()
ap.add_argument("--rec", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--step", type=int, default=35)
ap.add_argument("--alphas", default="0,0.02,0.05,0.075,0.1,0.2")
a = ap.parse_args()
r = np.load(a.rec)
alpha = r["alpha"]
want = [float(x) for x in a.alphas.split(",")]
ks = [int(np.argmin(np.abs(alpha - w))) for w in want]
t = a.step
fig, axes = plt.subplots(1, len(ks), figsize=(3.0 * len(ks), 3.4), sharex=True, sharey=True)
for ax, k in zip(axes, ks):
    c = r["pc_clean"][t, k].astype(np.float32)
    n = r["pc_noisy"][t, k].astype(np.float32)
    ax.scatter(c[0], c[2], s=1, c=GREY, alpha=0.35, lw=0, label="clean cloud")
    if "pc_objmask" in r.files and r["pc_objmask"].shape[-1] == n.shape[-1]:
        om = r["pc_objmask"][t, k]
        ax.scatter(n[0, ~om], n[2, ~om], s=1.5, c=ORANGE, alpha=0.7, lw=0, label="observed cloud (robot)")
        ax.scatter(n[0, om], n[2, om], s=4, c=PLUM, alpha=0.9, lw=0, label="observed cloud (cube points)")
    else:
        ax.scatter(n[0], n[2], s=1.5, c=ORANGE, alpha=0.7, lw=0, label="observed cloud")
    path = r["cube_pose"][:, k, :3]
    ax.plot(path[:, 0], path[:, 2], color=PLUM, lw=1.5, label="true cube path (whole episode)", alpha=0.8)
    ax.scatter(*r["cube_pose"][t, k, [0, 2]], s=30, c=PLUM, marker="s", zorder=5)
    ax.scatter(r["hand_pos"][t, k, :, 0], r["hand_pos"][t, k, :, 2], s=12, c=BLUE, zorder=5, label="palm + fingertips")
    ax.scatter(r["target"][0], r["target"][2], s=40, c=GREEN, marker="*", zorder=5, label="target")
    ok = bool(r["succ"][:, k].max() > 0.5)
    ax.set_title(f"a = {alpha[k]:g}  ({'reached target' if ok else 'failed'})", fontsize=10)
    ax.set_xlim(-0.2, 1.0)
    ax.set_ylim(-0.1, 0.8)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
axes[0].set_ylabel("z (m)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=6, frameon=False, markerscale=2, fontsize=8)
fig.text(0.5, 0.01, f"side view at step {t}; observed = (1-a) x + a N(0, I)", ha="center", fontsize=9)
fig.tight_layout(rect=(0, 0.06, 1, 0.9))
fig.savefig(a.out, dpi=150)
print(a.out)
