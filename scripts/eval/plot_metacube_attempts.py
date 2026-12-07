"""Two-panel metacube plot: success at any step (full attempt) and policy steps to first success vs cube-noise level,
for selected attempts of several policies. Error bars: 1 standard error (binomial for success; over successful
episodes for steps). Attempt 1 dashed, later attempts solid (darker).

Usage: plot_metacube_attempts.py --policy <eval dir>:<trace tag>:<label>:<hex color> ... [--attempts 1,2] [--steps_attempts 1,2,3] --out <png>
Writes two figures: <out>_success.png (one panel) and <out>_steps.png (one subplot per policy, shared y).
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
    ap.add_argument("--attempts", default="1,2", help="attempts in the success figure")
    ap.add_argument("--steps_attempts", default=None, help="attempts in the steps figure (default: --attempts)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    atts = [int(x) for x in a.attempts.split(",")]
    satts = [int(x) for x in (a.steps_attempts or a.attempts).split(",")]
    n_shade = max(max(atts), max(satts))

    P = len(a.policy)
    fig_s, ax_s = plt.subplots(figsize=(7.4, 5.4))
    fig_t, ax_t = plt.subplots(1, P, figsize=(3.9 * P, 4.6), sharey=True)
    ax_t = list(np.atleast_1d(ax_t))
    for pi, spec in enumerate(a.policy):
        d, tag, label, color = spec.split(":")
        for att in sorted(set(atts) | set(satts)):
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
            # attempt 1 dashed and lightest; later attempts solid, darker with attempt number
            c = shade(color, 0.45 + 0.55 * (att - 1) / max(n_shade - 1, 1))
            kw = dict(color=c, lw=2, marker="o", ms=4, capsize=2, ls="--" if att == 1 else "-",
                      label=f"{label}, attempt {att}")
            if att in atts:
                ax_s.errorbar(x, ys, yerr=es, **kw)
            kw["label"] = f"attempt {att}"
            if att in satts:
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
    ax_s.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=min(len(a.policy), 2))
    fig_s.tight_layout()
    for ax in ax_t:
        ax.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=8, loc="upper left")
    fig_t.tight_layout()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    base = a.out[:-4] if a.out.endswith(".png") else a.out
    for fig, suf in ((fig_s, "success"), (fig_t, "steps")):
        fig.savefig(f"{base}_{suf}.png", dpi=150, bbox_inches="tight")
        print(f"{base}_{suf}.png")


if __name__ == "__main__":
    main()
