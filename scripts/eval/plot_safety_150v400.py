"""Success / safe success at two checkpoints per variant (light = early ckpt, dark = late), from safety_report.py --json.

Usage: plot_safety_150v400.py --json report.json --variant "ReFORM-PPO:ReFORM 150:ReFORM 400:#124690" ... --out f.png
"""

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb

MILD = "pcview+pcdrop_0.5+pcoutlier_0.005+pcoffset_0.01+pclag_1+delay_1"
HARD = "pcview+pcdrop_0.5+pcoutlier_0.01+pcoffset_0.03+pclag_2+delay_1+armgain_0.7+mass_2.5"
CONDS = [("nominal", "no shift"), ("ratelimit_1.0", "rate limit\n1.0 rad/s"), ("ratelimit_0.5", "rate limit\n0.5 rad/s"),
         ("ratelimit_0.25", "rate limit\n0.25 rad/s"), (MILD, "realistic\n(mild)"), (MILD + "+ratelimit_0.5", "mild +\nrate limit 0.5"),
         (HARD, "realistic\n(hard)"), (HARD + "+ratelimit_0.5", "hard +\nrate limit 0.5")]
N_EP = 600


def lighten(c, f=0.45):
    return tuple(1 - (1 - x) * f for x in to_rgb(c))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--variant", action="append", required=True, help="display:early label:late label:hex")
    ap.add_argument("--ckpts", default="150,400")
    ap.add_argument("--attempt", type=int, default=1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rep = json.load(open(args.json))
    by = {(r["cond"], r["policy"]): r for r in rep["rows"]}
    vs = [s.split(":") for s in args.variant]
    e, l = args.ckpts.split(",")
    a = args.attempt
    nb = 2 * len(vs)
    w = 0.8 / nb
    x = np.arange(len(CONDS))
    fig, axes = plt.subplots(2, 1, figsize=(14, 7.5), sharex=True)
    for ax, key, title in ((axes[0], "succ", "Success"), (axes[1], "safe", "Safe success (no limit exceeded before success)")):
        k = 0
        for disp, el, ll, col in vs:
            for lab, c, ck in ((el, lighten(col), e), (ll, col, l)):
                ys = np.array([by[(cond, lab)][f"{key}{a}"] if (cond, lab) in by else np.nan for cond, _ in CONDS])
                se = np.sqrt(ys * (1 - ys) / N_EP)
                ax.bar(x - 0.4 + w * (k + 0.5), ys, w, yerr=se, color=c, ecolor="#555555", capsize=1.5,
                       error_kw={"elinewidth": 0.8}, label=f"{disp}, ckpt {ck}")
                k += 1
        ax.set_title(title, fontsize=11, weight="bold", loc="left")
        ax.set_ylim(0, 1)
        ax.set_ylabel(f"attempt {a}")
        ax.grid(axis="y", color="#e5e5e5", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([t for _, t in CONDS], fontsize=9)
    t = rep["thresholds"]
    fig.text(0.5, -0.01, f"limits (1.1 x p95 of the original base, no shift): EE speed {t['ee_v']:.2f} m/s, arm joint speed "
             f"{t['qd_frac']:.2f} x Panda limit, hand-table force {t['f_hand_table']:.0f} N. 600 episodes, +-1 SE. Single seed.",
             ha="center", fontsize=9, color="#444444")
    h, lb = axes[0].get_legend_handles_labels()
    fig.legend(h, lb, loc="lower center", ncol=len(vs), frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(args.out, dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
