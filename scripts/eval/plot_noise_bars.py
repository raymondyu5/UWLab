"""Bar chart per cube-noise level for one policy, from a metacube trace file:
--metric success (default): success at any step; --metric first_success: policy steps to the first success,
conditioned on success (mean over successful episodes; the number of successes is printed under each bar).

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
ap.add_argument("--metric", choices=["success", "first_success"], default="success")
ap.add_argument("--out", required=True)
a = ap.parse_args()

tr = np.load(a.traces)
al = tr["pc_alpha"][0]
sa = tr["succ"] & tr["alive"]
ever = sa.any(0)
first = np.where(ever, sa.argmax(0) + 1, 0)  # 1-based policy step of the first success
levels = np.unique(al)
n = np.array([(al == x).sum() for x in levels])
if a.metric == "success":
    p = np.array([ever[al == x].mean() for x in levels])
    ci = 1.96 * np.sqrt(p * (1 - p) / n)
else:
    ns = np.array([((al == x) & ever).sum() for x in levels])
    p = np.array([first[(al == x) & ever].mean() if k else np.nan for x, k in zip(levels, ns)])
    ci = np.array([1.96 * first[(al == x) & ever].std() / np.sqrt(k) if k > 1 else np.nan for x, k in zip(levels, ns)])

fig, ax = plt.subplots(figsize=(7.5, 4))
xs = np.arange(len(levels))
ax.bar(xs, np.nan_to_num(p), width=0.7, color="#124690", edgecolor="white", linewidth=2)
ax.errorbar(xs, p, yerr=ci, fmt="none", ecolor="#555555", capsize=3, lw=1)
ax.set_axisbelow(True)
top = 1.0 if a.metric == "success" else float(np.nanmax(p + np.nan_to_num(ci))) * 1.2
for i, (x, v, e) in enumerate(zip(xs, p, ci)):
    if np.isnan(v):
        ax.text(x, 0.01 * top, "no\nsuccess", ha="center", va="bottom", fontsize=7, color="#777777")
        continue
    txt = f"{v:.2f}" if a.metric == "success" else f"{v:.0f}\n(n={ns[i]})"
    ax.text(x, v + np.nan_to_num(e) + 0.015 * top, txt, ha="center", va="bottom", fontsize=8, color="#333333")
ax.set_xticks(xs)
ax.set_xticklabels([f"{v:g}" for v in levels])
ax.set_xlabel("cube point-cloud noise a   ((1-a) x + a N(0, I), cube points only)")
if a.metric == "success":
    ax.set_ylabel("success rate (any step)")
    ax.set_title(f"{a.label}: success vs cube noise ({int(n[0])} episodes per level)")
else:
    ax.set_ylabel("policy steps to first success")
    ax.set_title(f"{a.label}: steps to first success (successful episodes only)")
ax.set_ylim(0, top)
ax.grid(axis="y", alpha=0.25)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
fig.savefig(a.out, dpi=150)
print(a.out, dict(zip(levels.round(3).tolist(), p.round(3).tolist())))
