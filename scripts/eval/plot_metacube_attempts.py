"""Two-panel metacube plot: success at any step (full attempt) and policy steps to first success vs cube-noise level,
for selected attempts of several policies. Error bars: 1 standard error (binomial for success; over successful
episodes for steps). Attempt 1 dashed, later attempts solid (darker).

Usage: plot_metacube_attempts.py --policy <eval dir>:<trace tag>:<label>:<hex color> ... [--attempts 1,2] --out <png>
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from compare_metacube import ever, first_grasp


def shade(hex_color, f):
    """f < 1 lightens toward white."""
    c = np.array([int(hex_color[i:i + 2], 16) for i in (1, 3, 5)]) / 255.0
    return tuple(1 - f * (1 - c))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", nargs="+", required=True, help="dir:tag:label:#color")
    ap.add_argument("--attempts", default="1,2")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    atts = [int(x) for x in a.attempts.split(",")]

    P = len(a.policy)
    fig = plt.figure(figsize=(5.2 + 3.6 * P, 4.8))
    gs = fig.add_gridspec(1, 2 + P, width_ratios=[1.45, 0.22] + [1] * P, wspace=0.08)  # col 1: spacer
    ax_s = fig.add_subplot(gs[0])
    ax_t = [fig.add_subplot(gs[2])]
    ax_t += [fig.add_subplot(gs[i + 2], sharey=ax_t[0]) for i in range(1, P)]
    for pi, spec in enumerate(a.policy):
        d, tag, label, color = spec.split(":")
        for att in atts:
            tr = dict(np.load(os.path.join(d, f"traces__{tag}__metacube_att{att}.npz")))
            al = tr["pc_alpha"][0]
            levels = np.unique(al)
            s = ever(tr)
            fs = first_grasp(tr, "succ")
            ys, es, yt, et = [], [], [], []
            for lv in levels:
                m = al == lv
                p = s[m].mean()
                ys.append(p)
                es.append(np.sqrt(p * (1 - p) / m.sum()))
                st = fs[m][fs[m] > 0]
                yt.append(st.mean() if len(st) >= 5 else np.nan)
                et.append(st.std() / np.sqrt(len(st)) if len(st) >= 5 else np.nan)
            x = np.arange(len(levels))
            c = shade(color, 0.55) if att == 1 else color
            kw = dict(color=c, lw=2, marker="o", ms=4, capsize=2, ls="--" if att == 1 else "-",
                      label=f"{label}, attempt {att}")
            ax_s.errorbar(x, ys, yerr=es, **kw)
            ax_t[pi].errorbar(x, yt, yerr=et, **kw)
        ax_t[pi].set_title(f"{label}\nsteps to first success", fontsize=10)
    for ax in [ax_s] + ax_t:
        ax.set_xticks(x, [f"{v:g}" for v in levels], fontsize=7.5, rotation=60)
        ax.set_xlabel("cube point-cloud noise level a")
        ax.grid(alpha=0.25)
    for ax in ax_t[1:]:
        plt.setp(ax.get_yticklabels(), visible=False)
    ax_s.set_ylim(0, 1)
    ax_s.set_ylabel("success rate")
    ax_s.set_title("success at any step (full attempt)", fontsize=10)
    ax_t[0].set_ylabel("policy steps (successful episodes)")
    h, l = ax_s.get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8.5, loc="lower center", ncol=len(a.policy), bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.05, right=0.99, top=0.88, bottom=0.25 + 0.03 * (len(atts) - 2))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print(a.out)


if __name__ == "__main__":
    main()
