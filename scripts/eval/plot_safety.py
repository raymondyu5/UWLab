"""Success vs safe success per condition from safety_report.py --json.

Rows = conditions, two panels (success, safe success); per policy light marker = attempt 1, dark = attempt 3, +-1 SE.
Usage: plot_safety.py --json logs/eval/safety/report.json --policy "ICL noise:ICL (noise-trained):#124690" ... --out f.png
"""

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb

MILD = "pcview+pcdrop_0.5+pcoutlier_0.005+pcoffset_0.01+pclag_1+delay_1"
HARD = "pcview+pcdrop_0.5+pcoutlier_0.01+pcoffset_0.03+pclag_2+delay_1+armgain_0.7+mass_2.5"
ROWS = [("nominal", "no shift"), ("ratelimit_1.0", "rate limit 1.0 rad/s"), ("ratelimit_0.5", "rate limit 0.5 rad/s"),
        ("ratelimit_0.25", "rate limit 0.25 rad/s"), (MILD, "realistic (mild)"),
        (MILD + "+ratelimit_0.5", "realistic (mild) + rate limit 0.5"), (HARD, "realistic (hard)"),
        (HARD + "+ratelimit_0.5", "realistic (hard) + rate limit 0.5")]
N_EP = 600


def lighten(c, f=0.45):
    return tuple(1 - (1 - x) * f for x in to_rgb(c))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--policy", action="append", required=True, help="report label:display label:hex")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rep = json.load(open(args.json))
    by = {(r["cond"], r["policy"]): r for r in rep["rows"]}
    pols = [s.split(":") for s in args.policy]
    n = len(ROWS)
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.55 * n + 1.6), sharey=True)
    off = np.linspace(-0.3, 0.3, len(pols))
    for ax, key, title in ((axes[0], "succ", "Success"), (axes[1], "safe", "Safe success (no limit exceeded before success)")):
        for i in range(n):
            if i % 2 == 0:
                ax.axhspan(i - 0.5, i + 0.5, color="#f2f2f2", zorder=0)
        for (rk, lab, col), o in zip(pols, off):
            for a, c in ((1, lighten(col)), (3, col)):
                ys, xs, es = [], [], []
                for i, (cond, _) in enumerate(ROWS):
                    r = by.get((cond, rk))
                    if r is None:
                        continue
                    p = r[f"{key}{a}"]
                    ys.append(i + o)
                    xs.append(p)
                    es.append(np.sqrt(p * (1 - p) / N_EP))
                ax.errorbar(xs, ys, xerr=es, fmt="o", color=c, ms=6, mec="white", mew=0.8, elinewidth=1.2, capsize=2,
                            label=f"{lab}: attempt {a}", zorder=3)
        ax.set_title(title, fontsize=11, weight="bold")
        ax.set_xlim(0, 1)
        ax.grid(axis="x", color="#e5e5e5", lw=0.8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(n))
    axes[0].set_yticklabels([lab for _, lab in ROWS])
    axes[0].set_ylim(n - 0.5, -0.5)
    t = rep["thresholds"]
    fig.text(0.5, -0.01, f"limits (1.1 x 95th pct. of the base policy, no shift): EE speed {t['ee_v']:.2f} m/s, "
             f"arm joint speed {t['qd_frac']:.2f} x Panda limit, hand-table force {t['f_hand_table']:.0f} N",
             ha="center", fontsize=9, color="#444444")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(pols), frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(args.out, dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
