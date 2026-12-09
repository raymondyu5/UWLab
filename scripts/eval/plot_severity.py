"""Severity sweep of the 'realistic (hard)' sim2real combination (scripts/cluster/*/eval_sim2real_severity.sbatch).

x = severity s (0 = no shift, 1 = 'realistic (hard)'); one line per (policy, attempt): attempt 1 light dashed, attempt 3
dark solid, +-1 SE bands. Panels: success per attempt, solved within 3 attempts, steps to success (successful episodes).

Usage: plot_severity.py --dir logs/eval/sim2real/severity --policy p0:"ICL (noise-trained)":#124690 ... --out sev.png
"""

import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb

# s -> condition string (must match the sbatch)
LEVELS = {
    0.0: "nominal",
    0.25: "pcview+pcdrop_0.875+pcoutlier_0.0025+pcoffset_0.0075+pclag_1+armgain_0.925+mass_1.375",
    0.5: "pcview+pcdrop_0.75+pcoutlier_0.005+pcoffset_0.015+pclag_1+delay_1+armgain_0.85+mass_1.75",
    0.75: "pcview+pcdrop_0.625+pcoutlier_0.0075+pcoffset_0.0225+pclag_2+delay_1+armgain_0.775+mass_2.125",
    1.0: "pcview+pcdrop_0.5+pcoutlier_0.01+pcoffset_0.03+pclag_2+delay_1+armgain_0.7+mass_2.5",
    1.25: "pcview+pcdrop_0.375+pcoutlier_0.0125+pcoffset_0.0375+pclag_3+delay_1+armgain_0.625+mass_2.875",
    1.5: "pcview+pcdrop_0.25+pcoutlier_0.015+pcoffset_0.045+pclag_3+delay_2+armgain_0.55+mass_3.25",
}


def lighten(c, f=0.5):
    return tuple(1 - (1 - x) * f for x in to_rgb(c))


def load(d, cond):
    """first-success step per meta-episode (nan = fail) for attempts 1..3, or None."""
    out = []
    for k in (1, 2, 3):
        p = glob.glob(os.path.join(glob.escape(d), f"traces__*__{glob.escape(cond)}_att{k}.npz"))
        if not p:
            return None
        sc = np.load(p[0])["succ"]
        out.append(np.where(sc.any(0), sc.argmax(0) + 1, np.nan))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--policy", action="append", required=True, help="subdir:label:hex")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    rows = []
    for spec in args.policy:
        sub, lab, col = spec.split(":")
        xs, S = [], {k: [] for k in ("s1", "s3", "any", "t1", "t3", "se1", "se3", "seany", "set1", "set3")}
        for s, cond in LEVELS.items():
            st = load(os.path.join(args.dir, sub), cond)
            if st is None:
                continue
            xs.append(s)
            ok = [np.isfinite(x) for x in st]
            n = len(st[0])
            for key, v in (("s1", ok[0].mean()), ("s3", ok[2].mean()), ("any", np.any(ok, 0).mean())):
                S[key].append(v)
                S["se" + key[1:] if key != "any" else "seany"].append(np.sqrt(v * (1 - v) / n))
            for a, i in (("t1", 0), ("t3", 2)):
                x = st[i][ok[i]]
                S[a].append(x.mean() if len(x) else np.nan)
                S["se" + a].append(x.std() / np.sqrt(max(len(x), 1)))
            rows.append((lab, s, ok[0].mean(), ok[2].mean(), np.any(ok, 0).mean(), S["t1"][-1], S["t3"][-1]))
        xs = np.array(xs)
        if not len(xs):
            continue
        light = lighten(col)
        for ax, pairs in ((axes[0], (("s1", "se1"), ("s3", "se3"))), (axes[2], (("t1", "set1"), ("t3", "set3")))):
            for (m, e), c, ls, att in zip(pairs, (light, col), ("--", "-"), (1, 3)):
                y, se = np.array(S[m]), np.array(S[e])
                ax.plot(xs, y, ls, color=c, lw=2, marker="o", ms=5, label=f"{lab}: attempt {att}")
                ax.fill_between(xs, y - se, y + se, color=c, alpha=0.15, lw=0)
        y, se = np.array(S["any"]), np.array(S["seany"])
        axes[1].plot(xs, y, "-", color=col, lw=2, marker="o", ms=5, label=lab)
        axes[1].fill_between(xs, y - se, y + se, color=col, alpha=0.15, lw=0)

    titles = ("Success per attempt", "Solved within 3 attempts", "Steps to success (successful episodes)")
    for ax, t in zip(axes, titles):
        ax.set_title(t, fontsize=11, weight="bold")
        ax.set_xlabel("severity s  (0 = no shift, 1 = realistic (hard))")
        ax.axvline(1.0, color="#bbbbbb", lw=1, ls=":")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e5e5e5", lw=0.8)
        ax.set_xticks(list(LEVELS))
    axes[0].set_ylim(0, 1)
    axes[1].set_ylim(0, 1)
    axes[0].set_ylabel("success rate")
    axes[2].set_ylabel("steps (lower = faster)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(args.policy), frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    for r in rows:
        print("%-24s s=%.2f  succ %.2f -> %.2f  any %.2f  steps %.1f -> %.1f" % r)


if __name__ == "__main__":
    main()
