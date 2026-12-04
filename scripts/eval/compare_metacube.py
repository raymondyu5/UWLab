"""Compare several policies on the metacube eval (3 attempts per meta-episode, fixed cube-noise level per env).

Attempt 1 runs 123 recorded policy steps (after warmup); attempts 2-3 run 143 (auto-reset, no warmup). To remove that
length confound, success_ever is also computed over the first ``--trunc`` steps of every attempt (default 123).

Usage: compare_metacube.py --dirs <eval dirs> --policies tagA:labelA tagB:labelB ... --out <dir>
The first policy is drawn in blue, others in orange/green..., a policy whose label contains "flat" in grey.
Also: steps to the first grasp (``grasped`` trace; 1-based policy step, mean over episodes that grasped) per attempt.
Writes compare_metacube.png and compare_metacube.md.
"""

import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = ["#124690", "#B84A0A", "#0E7A51", "#894C12", "#892B5D"]
GREY = "#7a7a7a"


def load(dirs, tag):
    out = {}
    for d in dirs:
        for f in glob.glob(os.path.join(d, f"traces__{tag}__metacube_att*.npz")):
            att = int(f[:-4].split("_att")[1])
            out[att] = dict(np.load(f))
    return out


def ever(tr, T=None):
    s = tr["succ"] & tr["alive"]
    if T is not None:
        s = s[:T]
    return s.any(0)


def first_grasp(tr, key="grasped"):
    """Per env: 1-based step of the first grasp (or success with key="succ"), or 0 if never."""
    g = tr[key] & tr["alive"]
    return np.where(g.any(0), g.argmax(0) + 1, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--policies", nargs="+", required=True, help="tag:label")
    ap.add_argument("--trunc", type=int, default=123)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    pols = [p.split(":", 1) for p in a.policies]
    data = {label: load(a.dirs, tag) for tag, label in pols}
    alphas = np.unique(next(iter(next(iter(data.values())).values()))["pc_alpha"][0])

    lines = [f"# metacube comparison (any-step success; 'trunc' = first {a.trunc} steps of every attempt)", "",
             "| policy | metric | " + " | ".join(f"a={x:g}" for x in alphas) + " | mean |",
             "|---|---|" + "---|" * (len(alphas) + 1)]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.4))
    ci = 0
    for label, atts in data.items():
        color = GREY if "flat" in label else COLORS[ci]
        ci += 0 if "flat" in label else 1
        for att in sorted(atts):
            tr = atts[att]
            al = tr["pc_alpha"][0]
            for ax, T, name in ((axes[0], None, "full"), (axes[1], a.trunc, "trunc")):
                e = ever(tr, T)
                y = np.array([e[al == x].mean() for x in alphas])
                lines.append(f"| {label} | att{att} {name} | " + " | ".join(f"{v:.2f}" for v in y) +
                             f" | {y.mean():.3f} |")
                ax.plot(alphas, y, color=color, lw=1.2 + 0.5 * att, alpha=0.4 + 0.2 * att, marker="o", ms=3,
                        label=f"{label}, attempt {att}")
            fg = first_grasp(tr)
            y = np.array([fg[(al == x) & (fg > 0)].mean() if ((al == x) & (fg > 0)).any() else np.nan for x in alphas])
            gr = np.array([(fg[al == x] > 0).mean() for x in alphas])
            lines.append(f"| {label} | att{att} grasp rate | " + " | ".join(f"{v:.2f}" for v in gr) + f" | {gr.mean():.3f} |")
            lines.append(f"| {label} | att{att} steps to 1st grasp | " + " | ".join(f"{v:.1f}" for v in y) +
                         f" | {np.nanmean(y):.1f} |")
            fs = first_grasp(tr, "succ")
            ys = np.array([fs[(al == x) & (fs > 0)].mean() if ((al == x) & (fs > 0)).any() else np.nan for x in alphas])
            lines.append(f"| {label} | att{att} steps to 1st success | " + " | ".join(f"{v:.1f}" for v in ys) +
                         f" | {np.nanmean(ys):.1f} |")
            axes[2].plot(alphas, ys, color=color, lw=1.2 + 0.5 * att, alpha=0.4 + 0.2 * att, marker="o", ms=3)
        # paired gain: attempt 3 vs attempt 1 on the same envs (same pose and noise level), truncated
        if 1 in atts and 3 in atts:
            al = atts[1]["pc_alpha"][0]
            d = ever(atts[3], a.trunc).astype(float) - ever(atts[1], a.trunc).astype(float)
            g = np.array([d[al == x].mean() for x in alphas])
            se = np.array([d[al == x].std() / np.sqrt((al == x).sum()) for x in alphas])
            lines.append(f"| {label} | att3-att1 trunc (paired) | " +
                         " | ".join(f"{v:+.2f}±{s:.2f}" for v, s in zip(g, se)) + f" | {g.mean():+.3f} |")
    titles = ["success at any step (full attempt)", f"success at any step (first {a.trunc} steps)",
              "policy steps to first success (successful episodes)"]
    for i, (ax, t) in enumerate(zip(axes, titles)):
        ax.set_xscale("symlog", linthresh=0.02)
        ax.set_xticks(alphas)
        ax.set_xticklabels([f"{v:g}" for v in alphas], rotation=70, fontsize=8)
        if i < 2:
            ax.set_ylim(0, 1)
        ax.set_xlim(-0.003, 1.1)
        ax.set_xlabel("cube point noise a")
        ax.set_title(t)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("rate")
    axes[2].set_ylabel("steps")
    axes[0].legend(frameon=False, fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "compare_metacube.png"), dpi=150)
    open(os.path.join(a.out, "compare_metacube.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
