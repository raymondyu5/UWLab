"""Sim-to-real proxy suite: success per condition, attempt 1 vs attempt 3, for each policy (light / dark markers).
Error bars: 1 SE (binomial for success; SE of the mean over successful episodes for steps).

Reads results.jsonl from eval_rfs_robustness.py --meta_all (conditions named <cond>_att<k>, metric success_ever =
success at any step of that attempt).

Usage: plot_sim2real.py --results <results.jsonl> --policy <tag>:<label>:<hex> ... --out <png> [--table <md>]
"""

import argparse
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MILD = "pcview+pcdrop_0.5+pcoutlier_0.005+pcoffset_0.01+pclag_1+delay_1"
HARD = "pcview+pcdrop_0.5+pcoutlier_0.01+pcoffset_0.03+pclag_2+delay_1+armgain_0.7+mass_2.5"
ROWS = [
    ("Train Conditions", [("nominal", "no shift")]),
    ("Test Shift: Point Cloud", [("pcview", "camera view + occlusion"), ("pcdrop_0.5", "50% cube points dropped"),
                     ("pcdrop_0.2", "80% cube points dropped"), ("pcoutlier_0.005", "0.5% outliers"),
                     ("pcoutlier_0.02", "2% outliers"), ("pcoffset_0.02", "2 cm calibration offset"),
                     ("pcoffset_0.04", "4 cm calibration offset"), ("pclag_2", "200 ms cloud latency"),
                     ("pcstale_3", "3.3 Hz cloud rate")]),
    ("Test Shift: Dynamics", [("delay_1", "100 ms action latency"), ("delay_2", "200 ms action latency"),
                  ("armgain_0.5", "arm gains x0.5"), ("handgain_0.5", "hand gains x0.5"),
                  ("mass_3", "cube mass x3"), ("fric_0.2", "friction 0.2")]),
    ("Test Shift: Realistic Combination", [(MILD, "realistic (mild)"), (HARD, "realistic (hard)")]),
]


def shade(hex_color, f):
    c = np.array([int(hex_color[i:i + 2], 16) for i in (1, 3, 5)]) / 255.0
    return tuple(1 - f * (1 - c))


def any_of_3(d, tag, cond):
    """Fraction of meta-episodes solved in at least one attempt (from the per-attempt traces)."""
    paths = [os.path.join(d, f"traces__{tag}__{cond}_att{k}.npz") for k in (1, 2, 3)]
    if not all(os.path.exists(p) for p in paths):
        return None
    return float(np.any([np.load(p)["succ"].any(0) for p in paths], axis=0).mean())


def steps_1_3(d, tag, cond):
    """Mean steps to first success on attempts 1 and 3 (each over its successful episodes), and the paired change
    att3 - att1 over meta-episodes successful in both, with its SE."""
    paths = [os.path.join(d, f"traces__{tag}__{cond}_att{k}.npz") for k in (1, 3)]
    if not all(os.path.exists(p) for p in paths):
        return None
    st = []
    for p in paths:
        sc = np.load(p)["succ"]
        st.append(np.where(sc.any(0), sc.argmax(0) + 1, np.nan))
    both = np.isfinite(st[0]) & np.isfinite(st[1])
    dd = st[1][both] - st[0][both]
    se = [np.nanstd(x) / np.sqrt(max(np.isfinite(x).sum(), 1)) for x in st]
    return np.nanmean(st[0]), np.nanmean(st[1]), dd.mean(), dd.std() / np.sqrt(max(len(dd), 1)), se[0], se[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--policy", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--table", default=None)
    ap.add_argument("--metric", default="success", choices=["success", "steps"])
    args = ap.parse_args()
    res = defaultdict(dict)  # (policy, cond) -> {att: (p, n)}
    for line in open(args.results):
        r = json.loads(line)
        cond, _, att = r["condition"].rpartition("_att")
        res[(r["policy"], cond)][int(att)] = (r["success_ever"], r["n_episodes"] - r.get("n_interrupted", 0))
    pols = [p.rsplit(":", 2) for p in args.policy]

    rows = []  # (y label, cond) with group gaps
    for g, items in ROWS:
        if rows:
            rows.append(None)
        if g:
            rows.append((None, g))
        rows += items
    n = len(rows)
    fig, ax = plt.subplots(figsize=(8.2, 0.27 * n + 1.2))
    plt.rcParams.update({"font.size": 10})
    off = np.linspace(-0.17, 0.17, len(pols))
    labels, ys = [], []
    spans = []  # per group: [top y (header or first row), bottom y]
    steps = args.metric == "steps"
    hdr = "steps att1 / att3 / paired Δ" if steps else "att1 / att3 / any of 3"
    md = ["| condition | " + " | ".join(f"{lab} {hdr}" for _, lab, _ in pols) + " |",
          "|---|" + "---|" * len(pols)]
    for i, row in enumerate(rows):
        y = n - 1 - i
        if row is None:
            spans.append(None)  # gap between groups
            continue
        cond, lab = row
        if cond is None:  # group header: centred over the plot, starts a new "table"
            ax.text(0.5, y, lab, transform=ax.get_yaxis_transform(), ha="center", va="center",
                    fontsize=10.5, fontweight="bold", color="#333")
            spans.append([y, y])
            continue
        if not spans or spans[-1] is None:
            spans.append([y, y])
        spans[-1][1] = y
        labels.append(lab)
        ys.append(y)
        if len(ys) % 2 == 0:  # alternating row bands so each condition's markers read as one row
            ax.axhspan(y - 0.5, y + 0.5, color="#f2f2f2", zorder=0, lw=0)
        cells = []
        for (tag, plab, col), o in zip(pols, off):
            d = res.get((tag, cond))
            if not d or 1 not in d or 3 not in d:
                cells.append("–")
                continue
            p1, n1 = d[1]
            p3, n3 = d[3]
            if steps:
                st = steps_1_3(os.path.dirname(args.results), tag, cond)
                if st is None:
                    cells.append("–")
                    continue
                p1, p3, dm, dse, e1, e3 = st
            else:
                e1, e3 = np.sqrt(p1 * (1 - p1) / n1), np.sqrt(p3 * (1 - p3) / n3)
            ax.errorbar([p1], [y + o], xerr=[e1], fmt="none", ecolor=shade(col, 0.45), elinewidth=1.2, capsize=2.5,
                        zorder=2)
            ax.errorbar([p3], [y + o], xerr=[e3], fmt="none", ecolor=col, elinewidth=1.2, capsize=2.5, zorder=3)
            ax.scatter([p1], [y + o], s=42, color=shade(col, 0.45), edgecolor="white", linewidth=1.5, zorder=2,
                       label=f"{plab}: attempt 1" if cond == "nominal" else None)
            ax.scatter([p3], [y + o], s=42, color=col, edgecolor="white", linewidth=1.5, zorder=3,
                       label=f"{plab}: attempt 3" if cond == "nominal" else None)
            if steps:
                cells.append(f"{p1:.0f} / {p3:.0f} / {dm:+.1f}±{dse:.1f}")
            else:
                anyp = any_of_3(os.path.dirname(args.results), tag, cond)
                cells.append(f"{p1:.2f} / {p3:.2f} / " + (f"{anyp:.2f}" if anyp is not None else "–"))
        md.append(f"| {lab} | " + " | ".join(cells) + " |")
    ax.set_yticks(ys, labels)
    ax.set_ylim(-0.7, n - 0.3)
    if steps:
        ax.set_xlabel("steps to success (mean over successful episodes; lower = faster)")
    else:
        ax.set_xlim(0, 1)
        ax.set_xlabel("success rate (any step of the attempt)")
    # vertical grid lines only inside each group's condition rows (not through headers or gaps): separate tables
    xlo, xhi = ax.get_xlim()
    ticks = [t for t in ax.get_xticks() if xlo <= t <= xhi]
    for sp in spans:
        if sp is None:
            continue
        top, bot = sp
        has_header = any(r is not None and r[0] is None and n - 1 - j == top for j, r in enumerate(rows))
        y_top = top - 0.5 if has_header else top + 0.5
        ax.vlines(ticks, bot - 0.5, y_top, color="#e5e5e5", lw=0.8, zorder=0.5)
    ax.set_xlim(xlo, xhi)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=len(pols), fontsize=9)  # one column per policy
    fig.tight_layout()
    fig.savefig(args.out, dpi=160)
    print("wrote", args.out)
    if args.table:
        open(args.table, "w").write("\n".join(md) + "\n")
        print("\n".join(md))


if __name__ == "__main__":
    main()
