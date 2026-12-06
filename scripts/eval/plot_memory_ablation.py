"""Memory ablation at the attempt boundary (eval_rfs_robustness.py --memory_ablation): paired change from attempt 1 to
attempt 2 (and 3) in success and in steps to first success, per ablation and noise group.

Panels: (1) success change (paired over all meta-episodes), (2) steps-to-first-success change (paired over meta-episodes
where both attempts succeeded). Noise groups in blue shades (light = low noise). Error bars: 1 SE.

Usage: plot_memory_ablation.py --base <eval dir of the un-ablated run> --abl_root logs/eval/recurrent_cube \
       --tag <trace tag> --title "..." --out <png>   (ablation dirs: <abl_root>/memabl_<mode>, tags <tag>__mem<mode>)
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODES = [("none", "full memory"), ("reset", "memory reset"),
         ("shuffle", "memory of another\nmeta-episode")]
GROUPS = [("a ≤ 0.05", lambda a: a <= 0.05, 0.35), ("a 0.075-0.3", lambda a: (a >= 0.075) & (a <= 0.3), 0.7),
          ("a ≥ 0.5", lambda a: a >= 0.5, 1.0)]
PANEL_COLORS = ("#124690", "#B84A0A")  # success panel blue, steps panel orange; noise groups light -> dark shades


def shade(hex_color, f):
    c = np.array([int(hex_color[i:i + 2], 16) for i in (1, 3, 5)]) / 255.0
    return tuple(1 - f * (1 - c))
T = 123


def first(x):
    return np.where(x.any(0), x.argmax(0) + 1, 0)


def load(d, tag):
    out = []
    for k in (1, 2, 3):
        t = dict(np.load(os.path.join(d, f"traces__{tag}__metacube_att{k}.npz")))
        out.append((first(t["succ"][:T] & t["alive"][:T]), t["pc_alpha"][0]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--abl_root", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--att", type=int, default=2, help="later attempt compared with attempt 1")
    ap.add_argument("--title", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    k = a.att - 1
    for mi, (mode, mlabel) in enumerate(MODES):
        d, tag = (a.base, a.tag) if mode == "none" else (os.path.join(a.abl_root, f"memabl_{mode}"),
                                                         f"{a.tag}__mem{mode}")
        F = load(d, tag)
        al = F[0][1]
        for gi, (gl, gf, f) in enumerate(GROUPS):
            m = gf(al)
            ds = (F[k][0][m] > 0).astype(float) - (F[0][0][m] > 0)
            both = m & (F[0][0] > 0) & (F[k][0] > 0)
            dt = (F[k][0] - F[0][0])[both]
            x = mi + (gi - 1) * 0.22
            for ax, v, pc in ((axes[0], ds, PANEL_COLORS[0]), (axes[1], dt, PANEL_COLORS[1])):
                ax.bar(x, v.mean(), width=0.2, color=shade(pc, f), label=gl if mi == 0 else None)
                ax.errorbar(x, v.mean(), yerr=v.std() / np.sqrt(len(v)), color="#333333", capsize=2, lw=1)
    for ax in axes:
        ax.axhline(0, color="#555555", lw=0.8)
        ax.set_xticks(range(len(MODES)), [m[1] for m in MODES], fontsize=9)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel(f"success, attempt {a.att} − attempt 1")
    axes[0].set_title("change in success (paired)", fontsize=11)
    axes[1].set_ylabel(f"steps, attempt {a.att} − attempt 1")
    axes[1].set_title("change in steps to first success\n(meta-episodes where both attempts succeeded)", fontsize=11)
    axes[0].legend(frameon=False, fontsize=9, title="cube noise", loc="lower left")
    axes[1].legend(frameon=False, fontsize=9, title="cube noise", loc="upper left")
    fig.suptitle(a.title, fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print(a.out)


if __name__ == "__main__":
    main()
