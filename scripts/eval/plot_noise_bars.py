"""Bar chart: success (any step) per cube-noise level for one policy, from a metacube trace file.

Usage: plot_noise_bars.py --traces logs/eval/.../traces__<tag>__metacube_att1.npz --label "flat RFS ckpt 150" --out <png>
Error bars: 95% normal-approximation CI over episodes.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--traces", required=True)
ap.add_argument("--label", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

tr = np.load(a.traces)
al = tr["pc_alpha"][0]
ever = (tr["succ"] & tr["alive"]).any(0)
levels = np.unique(al)
p = np.array([ever[al == x].mean() for x in levels])
n = np.array([(al == x).sum() for x in levels])
ci = 1.96 * np.sqrt(p * (1 - p) / n)

fig, ax = plt.subplots(figsize=(7.5, 4))
xs = np.arange(len(levels))
ax.bar(xs, p, width=0.7, color="#124690", edgecolor="white", linewidth=2)
ax.errorbar(xs, p, yerr=ci, fmt="none", ecolor="#555555", capsize=3, lw=1)
ax.set_axisbelow(True)
for x, v, e in zip(xs, p, ci):
    ax.text(x, v + e + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color="#333333")
ax.set_xticks(xs)
ax.set_xticklabels([f"{v:g}" for v in levels])
ax.set_xlabel("cube point-cloud noise a   ((1-a) x + a N(0, I), cube points only)")
ax.set_ylabel("success rate (any step)")
ax.set_ylim(0, 1)
ax.set_title(f"{a.label}: success vs cube noise ({int(n[0])} episodes per level)")
ax.grid(axis="y", alpha=0.25)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
fig.savefig(a.out, dpi=150)
print(a.out, dict(zip(levels.round(3).tolist(), p.round(3).tolist())))
