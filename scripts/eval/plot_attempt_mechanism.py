"""Why later attempts do better: per attempt, how often the fingers touch the cube, how often a touch becomes a
success, and the step of first touch, for several policies, in a low- and a high-noise group (metacube traces).

Rows: noise groups. Columns: touch rate, success given touch, first-touch step. x: attempt. Error bars: 1 SE.

Usage: plot_attempt_mechanism.py --policy <eval dir>:<trace tag>:<label>:<hex color> ... --out <png>
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

GROUPS = [("noise a ≤ 0.05", lambda a: a <= 0.05), ("noise a ≥ 0.5", lambda a: a >= 0.5)]


def stats(tr, m, T=123):
    alive = tr["alive"][:T][:, m]
    c = (tr["contact"][:T][:, m] & alive)
    s = (tr["succ"][:T][:, m] & alive).any(0)
    touched = c.any(0)
    ft = c.argmax(0)[touched] + 1
    p_t = touched.mean()
    p_s = s[touched].mean()
    return [(p_t, np.sqrt(p_t * (1 - p_t) / m.sum())),
            (p_s, np.sqrt(p_s * (1 - p_s) / touched.sum())),
            (ft.mean(), ft.std() / np.sqrt(len(ft)) if len(ft) else np.nan)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", nargs="+", required=True, help="dir:tag:label:#color")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    titles = ["fingers touch the cube", "success, given a touch", "step of first touch"]
    fig, axes = plt.subplots(len(GROUPS), 3, figsize=(12.5, 7.4), sharex=True)
    n_pol = len(a.policy)
    for pi, spec in enumerate(a.policy):
        d, tag, label, color = spec.split(":")
        trs = [dict(np.load(os.path.join(d, f"traces__{tag}__metacube_att{k}.npz"))) for k in (1, 2, 3)]
        al = trs[0]["pc_alpha"][0]
        for gi, (gname, gf) in enumerate(GROUPS):
            m = gf(al)
            vals = np.array([stats(tr, m) for tr in trs])  # (3 att, 3 metric, 2)
            x = np.arange(1, 4) + (pi - (n_pol - 1) / 2) * 0.06
            for j in range(3):
                y, e = vals[:, j, 0], vals[:, j, 1]
                if j == 2 and np.isnan(y).all():
                    continue
                axes[gi, j].errorbar(x, y, yerr=e, color=color, lw=2, marker="o", ms=5, capsize=2,
                                     label=label if (gi == 0 and j == 0) else None)
    for gi, (gname, _) in enumerate(GROUPS):
        for j in range(3):
            ax = axes[gi, j]
            ax.grid(alpha=0.25)
            ax.set_xticks([1, 2, 3])
            if gi == 0:
                ax.set_title(titles[j], fontsize=11)
            if gi == len(GROUPS) - 1:
                ax.set_xlabel("attempt (same cube pose, same noise)")
            if j < 2:
                ax.set_ylim(0, 1)
                ax.set_ylabel("rate")
            else:
                ax.set_ylabel("policy steps (episodes that touched)")
        axes[gi, 0].annotate(gname, xy=(-0.32, 0.5), xycoords="axes fraction", rotation=90, va="center",
                             ha="center", fontsize=11, fontweight="bold")
    # flat policy almost never touches at high noise: its success-given-touch and first-touch points are noise
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=n_pol, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0.02, 0.06, 1, 1))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print(a.out)


if __name__ == "__main__":
    main()
