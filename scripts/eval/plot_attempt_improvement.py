"""Improvement over attempts, policies side by side, by noise group.

Row 1: success rate of each attempt (any step), over all meta-episodes in the noise group.
Row 2: absolute steps to first success of each attempt, mean over that attempt's successful episodes.
Row 3: paired change in steps to first success vs attempt 1 (same meta-episode, both successful). Error bars: 1 SE.

Usage: plot_attempt_improvement.py --policy <traces npz pattern with %d for the attempt>:<label>:<hex> ... --out <png>
"""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

GROUPS = [("α ≤ 0.05", lambda a: a <= 0.05), ("α 0.075–0.3", lambda a: (a >= 0.075) & (a <= 0.3)),
          ("α ≥ 0.5", lambda a: a >= 0.5)]


def load(pattern):
    d = [np.load(pattern % k) for k in (1, 2, 3)]
    alpha = d[0]["pc_alpha"][0]
    succ = [x["succ"].any(0) for x in d]
    steps = [np.where(x["succ"].any(0), x["succ"].argmax(0) + 1, np.nan) for x in d]
    return alpha, succ, steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", action="append", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    pols = []
    for spec in args.policy:
        path, label, color = spec.rsplit(":", 2)
        pols.append((label, color, *load(path)))

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(3, len(GROUPS), figsize=(4 * len(GROUPS), 9.2), sharex=True, sharey="row")
    x = np.array([1, 2, 3])
    for j, (gname, gf) in enumerate(GROUPS):
        ax_s, ax_a, ax_d = axes[0, j], axes[1, j], axes[2, j]
        for label, color, alpha, succ, steps in pols:
            m = gf(alpha)
            p = np.array([s[m].mean() for s in succ])
            se = np.sqrt(p * (1 - p) / m.sum())
            ax_s.errorbar(x, p, yerr=se, color=color, marker="o", ms=8, lw=2, capsize=3, label=label)
            am = [np.nanmean(st[m]) if np.isfinite(st[m]).sum() > 1 else np.nan for st in steps]
            asd = [np.nanstd(st[m]) / np.sqrt(np.isfinite(st[m]).sum()) if np.isfinite(st[m]).sum() > 1 else np.nan
                   for st in steps]
            if not np.all(np.isnan(am)):
                ax_a.errorbar(x, am, yerr=asd, color=color, marker="o", ms=8, lw=2, capsize=3, label=label)
            dm, ds = [0.0], [0.0]
            for k in (1, 2):
                pm = m & succ[0] & succ[k]
                dd = steps[k][pm] - steps[0][pm]
                dm.append(dd.mean() if len(dd) > 1 else np.nan)
                ds.append(dd.std() / np.sqrt(len(dd)) if len(dd) > 1 else np.nan)
            if not np.all(np.isnan(dm[1:])):
                ax_d.errorbar(x, dm, yerr=ds, color=color, marker="o", ms=8, lw=2, capsize=3, label=label)
            else:
                ax_d.text(2, -5, f"{label}:\nno successes", color="#555", ha="center", va="center", fontsize=9)
                ax_a.text(2, 40, f"{label}:\nno successes", color="#555", ha="center", va="center", fontsize=9)
        ax_s.set_title(gname)
        ax_d.axhline(0, color="#999", lw=1, zorder=0)
        ax_s.set_ylim(-0.02, 1.02)
        ax_s.grid(axis="y", color="#e5e5e5")
        ax_d.grid(axis="y", color="#e5e5e5")
        ax_a.grid(axis="y", color="#e5e5e5")
        ax_d.set_xticks(x, ["1", "2", "3"])
        ax_d.set_xlabel("attempt")
    axes[0, 0].set_ylabel("success rate")
    axes[1, 0].set_ylabel("steps to success\n(successful episodes)")
    axes[2, 0].set_ylabel("Δ steps to success vs attempt 1\n(paired; lower = faster)")
    axes[0, 0].legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(args.out, dpi=160)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
