"""Success and safe success vs RL checkpoint, one line per variant, from safety_report.py --json.

The report's policy labels must be "<variant>@<ckpt>" (ckpt 0 = the base policy alone). Columns = conditions,
rows = success / safe success. Attempt 1 by default; shaded band = +-1 SE (600 episodes).
Usage: plot_safety_ckpts.py --json report.json --variant "reform:ReFORM-PPO:#124690" ... --out f.png
"""

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np

MILD = "pcview+pcdrop_0.5+pcoutlier_0.005+pcoffset_0.01+pclag_1+delay_1"
HARD = "pcview+pcdrop_0.5+pcoutlier_0.01+pcoffset_0.03+pclag_2+delay_1+armgain_0.7+mass_2.5"
ALL = {"nominal": ("nominal", "no shift"), "rl0.5": ("ratelimit_0.5", "rate limit 0.5 rad/s"),
       "mild": (MILD, "realistic (mild)"), "hard": (HARD, "realistic (hard)"),
       "hard_rl0.5": (HARD + "+ratelimit_0.5", "realistic (hard) + rate limit 0.5")}
N_EP = 600


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--variant", action="append", required=True, help="key:display label:hex")
    ap.add_argument("--attempt", type=int, default=1)
    ap.add_argument("--conds", default="nominal,rl0.5,mild,hard_rl0.5", help="comma list of " + ",".join(ALL))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    CONDS = [ALL[c] for c in args.conds.split(",")]
    rep = json.load(open(args.json))
    data = {}  # (variant, cond) -> {ckpt: row}
    for r in rep["rows"]:
        if "@" not in r["policy"]:
            continue
        v, ck = r["policy"].split("@")
        data.setdefault((v, r["cond"]), {})[int(ck)] = r
    vs = [s.split(":") for s in args.variant]
    a = args.attempt
    fig, axes = plt.subplots(2, len(CONDS), figsize=(max(3.6 * len(CONDS), 6), 6.2), sharex=True, sharey=True,
                             squeeze=False)
    for j, (cond, ctitle) in enumerate(CONDS):
        for i, (key, ylab) in enumerate((("succ", "success"), ("safe", "safe success"))):
            ax = axes[i, j]
            for vk, lab, col in vs:
                d = data.get((vk, cond), {})
                if not d:
                    continue
                xs = sorted(d)
                ys = np.array([d[x][f"{key}{a}"] for x in xs])
                se = np.sqrt(ys * (1 - ys) / N_EP)
                ax.fill_between(xs, ys - se, ys + se, color=col, alpha=0.18, lw=0)
                ax.plot(xs, ys, "-o", color=col, ms=4, lw=2, label=lab)
            ax.set_ylim(0, 1)
            ax.grid(color="#e5e5e5", lw=0.8)
            ax.spines[["top", "right"]].set_visible(False)
            if i == 0:
                ax.set_title(ctitle, fontsize=11, weight="bold")
            if j == 0:
                ax.set_ylabel(f"{ylab} (attempt {a})")
            if i == 1:
                ax.set_xlabel("PPO checkpoint (rollouts; 0 = base)")
    t = rep["thresholds"]
    fig.text(0.5, -0.01, f"safe = success with no limit exceeded before it; limits: EE speed {t['ee_v']:.2f} m/s, "
             f"arm joint speed {t['qd_frac']:.2f} x Panda limit, hand-table force {t['f_hand_table']:.0f} N "
             f"(1.1 x p95 of the original base). Single seed; band = +-1 SE.", ha="center", fontsize=9, color="#444444")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(vs), frameon=False, fontsize=10, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(args.out, dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
