"""Where later attempts save time: paired change in steps from attempt 1 to attempt k (same meta-episode, both attempts
successful), split into reaching (steps to first finger-cube contact) and grasping (first contact -> first success).

Rows: attempt 2 - attempt 1, attempt 3 - attempt 1. Columns: policies. x: noise group. Bars: total, reach, grasp
(dark -> light shades of the policy color). Error bars: 1 SE. n (paired episodes) under each group.

Usage: plot_attempt_speedup.py --policy <eval dir>:<trace tag>:<label>:<hex color> ... --out <png>
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

GROUPS = [("a ≤ 0.05", lambda a: a <= 0.05), ("a 0.075-0.3", lambda a: (a >= 0.075) & (a <= 0.3)),
          ("a ≥ 0.5", lambda a: a >= 0.5)]
PARTS = [("total", 1.0), ("reach (to first touch)", 0.62), ("grasp (touch to success)", 0.32)]
T = 123


def shade(hex_color, f):
    c = np.array([int(hex_color[i:i + 2], 16) for i in (1, 3, 5)]) / 255.0
    return tuple(1 - f * (1 - c))


def first(x):
    return np.where(x.any(0), x.argmax(0) + 1, 0)


def load(d, tag, k):
    t = dict(np.load(os.path.join(d, f"traces__{tag}__metacube_att{k}.npz")))
    al = t["alive"][:T]
    return first(t["succ"][:T] & al), first(t["contact"][:T] & al), t["pc_alpha"][0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", nargs="+", required=True, help="dir:tag:label:#color")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    P = len(a.policy)
    fig, axes = plt.subplots(2, P, figsize=(4.3 * P, 7.6), sharey=True, squeeze=False)
    for pi, spec in enumerate(a.policy):
        d, tag, label, color = spec.split(":")
        s1, c1, al = load(d, tag, 1)
        for ri, k in enumerate((2, 3)):
            sk, ck, _ = load(d, tag, k)
            ax = axes[ri, pi]
            for gi, (gl, gf) in enumerate(GROUPS):
                m = gf(al) & (s1 > 0) & (sk > 0) & (c1 > 0) & (ck > 0) & (c1 <= s1) & (ck <= sk)
                total = (sk - s1)[m]
                reach = (ck - c1)[m]
                vals = [total, reach, total - reach]
                for j, ((pl, f), v) in enumerate(zip(PARTS, vals)):
                    x = gi + (j - 1) * 0.26
                    if len(v) < 5:
                        continue
                    ax.bar(x, v.mean(), width=0.24, color=shade(color, f),
                           label=pl if gi == 0 else None)
                    ax.errorbar(x, v.mean(), yerr=v.std() / np.sqrt(len(v)), color="#333333", capsize=2, lw=1)
                if m.sum() < 5:
                    ax.text(gi, 0.5, "no paired\nsuccesses", transform=ax.get_xaxis_transform(), ha="center",
                            fontsize=8, color="#555555")
                ax.text(gi, 0.02, f"n={m.sum()}", transform=ax.get_xaxis_transform(), ha="center", fontsize=8,
                        color="#555555")
            ax.axhline(0, color="#555555", lw=0.8)
            ax.set_xlim(-0.5, len(GROUPS) - 0.5)
            ax.set_xticks(range(len(GROUPS)), [g[0] for g in GROUPS], fontsize=9)
            ax.grid(axis="y", alpha=0.25)
            if ri == 0:
                ax.set_title(label, fontsize=11)
                ax.legend(frameon=False, fontsize=8, loc="upper right")
            if pi == 0:
                ax.set_ylabel(f"steps, attempt {k} − attempt 1\n(both attempts succeeded)")
            if ri == 1:
                ax.set_xlabel("cube point-cloud noise")
    axes[0, 0].set_ylim(top=13)
    fig.suptitle("Paired change in steps to first success, split into reaching and grasping "
                 "(negative = faster than attempt 1)", fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print(a.out)


if __name__ == "__main__":
    main()
