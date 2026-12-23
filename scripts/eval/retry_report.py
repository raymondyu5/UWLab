"""Retries per episode for 3-attempt meta-episode evals (eval_rfs_robustness.py --meta_all traces, *_att{k}.npz).

A reach starts when the mean fingertip -> cube distance drops below reach_near (12 cm) and ends when it rises above
reach_far (20 cm) while the cube is not lifted (robustness_metrics.py). retries = reaches - 1 (0 if it never reached).
  retries           all re-approaches in the episode
  retries_to_succ   re-approaches before the first success (successful episodes only)

Usage: retry_report.py --dir <dir> [--dir ...] --policy <tag substring>:<label> ... [--out prefix]
"""

import argparse
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from robustness_metrics import DEFAULTS, episode_metrics  # noqa: E402

COND_NAMES = {"nominal": "nominal",
              "pcview+pcdrop_0.5+pcoutlier_0.005+pcoffset_0.01+pclag_1+delay_1": "mild",
              "pcview+pcdrop_0.5+pcoutlier_0.01+pcoffset_0.03+pclag_2+delay_1+armgain_0.7+mass_2.5": "hard",
              "pcview+pcdrop_0.375+pcoutlier_0.0125+pcoffset_0.0375+pclag_3+delay_1+armgain_0.625+mass_2.875": "hard x1.25",
              "pcview+pcdrop_0.25+pcoutlier_0.015+pcoffset_0.045+pclag_3+delay_2+armgain_0.55+mass_3.25": "hard x1.5"}
COLORS = ["#8C8C8C", "#124690", "#B84A0A", "#0E7A51"]  # first policy = baseline (grey), second = main method (blue)


def reach_starts(tr: dict, i: int) -> list:
    """Steps at which episode i starts a reach (same rule as robustness_metrics.episode_metrics)."""
    d = tr["d_hand"][:, i, 1:].mean(-1)
    lifted = tr["zrel"][:, i] > DEFAULTS["lift_z"]
    near, out = False, []
    for t in range(len(d)):
        if not near and d[t] < DEFAULTS["reach_near"]:
            near = True
            out.append(t)
        elif near and d[t] > DEFAULTS["reach_far"] and not lifted[t]:
            near = False
    return out


def episode_retries(path: str) -> dict:
    tr = dict(np.load(path))
    ep = episode_metrics(tr)
    keep = ~ep["interrupted"]
    r = np.maximum(ep["n_reach"] - 1, 0)
    rs = np.maximum(ep["reach_at_success"] - 1, 0)
    return {"retries": r[keep], "retries_to_succ": rs[keep & ep["success_ever"]], "success_ever": ep["success_ever"][keep],
            "never_reached": (ep["n_reach"] == 0)[keep]}


def stats(x: np.ndarray) -> dict:
    x = np.asarray(x, float)
    if not len(x):
        return {}
    return {"n": int(len(x)), "mean": float(x.mean()), "se": float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0,
            "median": float(np.median(x)), "p90": float(np.percentile(x, 90)), "max": int(x.max()),
            "frac_any": float((x >= 1).mean()), "frac_0": float((x == 0).mean()), "frac_1": float((x == 1).mean()),
            "frac_2": float((x == 2).mean()), "frac_3plus": float((x >= 3).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", action="append", required=True)
    ap.add_argument("--policy", action="append", required=True, help="tag substring[!excluded substring]:label (first = baseline)")
    ap.add_argument("--out", default="logs/eval/retries/retries")
    args = ap.parse_args()
    pols = [p.split(":", 1) for p in args.policy]
    res = {}
    for d in args.dir:
        for f in sorted(glob.glob(os.path.join(glob.escape(d), "traces__*_att1.npz"))):
            name = os.path.basename(f)[len("traces__"):-len("_att1.npz")]
            for sub, lab in pols:
                inc, _, exc = sub.partition("!")  # "<substring>!<excluded substring>"
                if inc not in name or (exc and exc in name):
                    continue
                cond = name.split("__")[-1]
                cname = COND_NAMES.get(cond, cond)
                for k in (1, 2, 3):
                    e = episode_retries(f.replace("_att1.npz", f"_att{k}.npz"))
                    res.setdefault(lab, {}).setdefault(cname, {})[k] = {
                        "retries": stats(e["retries"]), "retries_to_succ": stats(e["retries_to_succ"]),
                        "success_ever": float(e["success_ever"].mean()), "never_reached": float(e["never_reached"].mean())}
    conds = [c for c in COND_NAMES.values() if all(c in res.get(lab, {}) for _, lab in pols)]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(res, open(args.out + ".json", "w"), indent=1)

    for key, title in [("retries", "retries per episode (all episodes)"),
                       ("retries_to_succ", "retries before first success (successful episodes)")]:
        print(f"\n{title}: mean (se) | median p90 max | % with 0 / 1 / 2 / 3+ retries")
        for c in conds:
            for _, lab in pols:
                for k in (1, 2, 3):
                    s = res[lab][c][k][key]
                    print(f"{c:11s} {lab:22s} att{k}  {s['mean']:.2f} ({s['se']:.2f}) | {s['median']:.0f} {s['p90']:.0f} "
                          f"{s['max']:2d} | {100 * s['frac_0']:4.1f} {100 * s['frac_1']:4.1f} {100 * s['frac_2']:4.1f} "
                          f"{100 * s['frac_3plus']:4.1f}   (n={s['n']}, success_ever {res[lab][c][k]['success_ever']:.2f})")

    # figure: top row mean retries vs attempt; bottom row share of episodes with 0/1/2/3+ retries
    fig, axes = plt.subplots(2, len(conds), figsize=(3.3 * len(conds), 6.4), sharey="row", squeeze=False)
    for j, c in enumerate(conds):
        ax = axes[0, j]
        for (_, lab), col in zip(pols, COLORS):
            m = [res[lab][c][k]["retries"]["mean"] for k in (1, 2, 3)]
            se = [res[lab][c][k]["retries"]["se"] for k in (1, 2, 3)]
            ax.errorbar([1, 2, 3], m, yerr=1.96 * np.array(se), color=col, marker="o", ms=4, capsize=0, label=lab)
        ax.set_title(c, fontsize=10)
        ax.set_xticks([1, 2, 3])
        ax.spines[["top", "right"]].set_visible(False)
        ax = axes[1, j]
        w = 0.8 / len(pols)
        shades = {0: 0.25, 1: 0.5, 2: 0.75, 3: 1.0}
        for p, ((_, lab), col) in enumerate(zip(pols, COLORS)):
            for k in (1, 2, 3):
                s = res[lab][c][k]["retries"]
                bottom = 0.0
                for b, fk in enumerate(["frac_1", "frac_2", "frac_3plus"]):
                    ax.bar(k + (p - (len(pols) - 1) / 2) * w, s[fk], w, bottom=bottom, color=col,
                           alpha=[0.35, 0.65, 1.0][b], edgecolor="white", linewidth=0.3)
                    bottom += s[fk]
        ax.set_xticks([1, 2, 3])
        ax.set_xlabel("attempt")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylim(bottom=0)
    axes[0, 0].set_ylabel("mean retries per episode\n(95% CI)")
    axes[1, 0].set_ylabel("share of episodes with\n1 / 2 / 3+ retries (light to dark)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(pols), frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.95))
    from matplotlib.patches import Patch
    fig.legend([Patch(color="#444444", alpha=a) for a in (0.35, 0.65, 1.0)],
               ["1 retry", "2 retries", "3+ retries  (bottom row; bar height = share of episodes with any retry)"],
               loc="upper center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.905))
    fig.suptitle("Retries within an episode across the 3 attempts of a meta-episode", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.86), h_pad=2.0)
    fig.savefig(args.out + ".png", dpi=150)
    print("->", args.out + ".png")


if __name__ == "__main__":
    main()
