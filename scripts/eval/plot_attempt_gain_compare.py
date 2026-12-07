"""Does a policy do better on later attempts of the same meta-episode? Paired change from attempt 1 to attempts 2 and 3
in success and in steps to first success, pooled over all noise levels, for several policies side by side.

Every attempt is scored on its first 123 recorded steps (older evals recorded 143 steps on attempts 2-3).
Panels: (1) success change (paired over all meta-episodes), (2) steps-to-first-success change (paired over
meta-episodes where both attempts succeeded; n printed under the bars). Bars: attempt 2 - 1 (light), 3 - 1 (dark).
Error bars: 1 SE.

Usage: plot_attempt_gain_compare.py --policy <eval dir>:<trace tag>:<label>:<hex color> ... [--title ...] --out <png>
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

T = 123


def shade(hex_color, f):
    c = np.array([int(hex_color[i:i + 2], 16) for i in (1, 3, 5)]) / 255.0
    return tuple(1 - f * (1 - c))


def first(x):
    return np.where(x.any(0), x.argmax(0) + 1, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", nargs="+", required=True, help="dir:tag:label:#color")
    ap.add_argument("--attempts", default="2,3", help="later attempts compared with attempt 1")
    ap.add_argument("--title", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    later = [int(k) for k in a.attempts.split(",")]
    nb = len(later)
    w = 0.7 / nb

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    labels = []
    for pi, spec in enumerate(a.policy):
        d, tag, label, color = spec.split(":")
        labels.append(label.replace("\\n", "\n"))
        F = []
        for k in (1, 2, 3):
            t = dict(np.load(os.path.join(d, f"traces__{tag}__metacube_att{k}.npz")))
            F.append(first(t["succ"][:T] & t["alive"][:T]))
        ns = []
        for j, k in enumerate(k - 1 for k in later):
            ds = (F[k] > 0).astype(float) - (F[0] > 0)
            both = (F[0] > 0) & (F[k] > 0)
            dt = (F[k] - F[0])[both]
            x = pi + (j - (nb - 1) / 2) * w
            col = shade(color, 1.0 if j == nb - 1 else 0.5)
            for ax, v in ((axes[0], ds), (axes[1], dt)):
                ax.bar(x, v.mean(), width=w * 0.95, color=col)
                ax.errorbar(x, v.mean(), yerr=v.std() / np.sqrt(len(v)), color="#333333", capsize=2, lw=1)
            ns.append(str(both.sum()))
        axes[1].text(pi, 0.02, "n=" + "/".join(ns), transform=axes[1].get_xaxis_transform(), ha="center",
                     fontsize=7.5, color="#555555")
    for ax in axes:
        ax.axhline(0, color="#555555", lw=0.8)
        ax.set_xticks(range(len(labels)), labels, fontsize=8.5, linespacing=1.3)
        ax.grid(axis="y", alpha=0.25)
    kl = f"attempt {later[0]}" if nb == 1 else "attempt k"
    axes[0].set_ylabel(f"success, {kl} − attempt 1")
    axes[0].set_title("change in success (paired, all noise levels)", fontsize=11)
    axes[1].set_ylabel(f"steps, {kl} − attempt 1")
    axes[1].set_title("change in steps to first success\n(meta-episodes where both attempts succeeded)", fontsize=11)
    from matplotlib.patches import Patch
    if nb > 1:
        axes[0].legend(handles=[Patch(color="#b0b0b0", label="attempt 2 − attempt 1"),
                                Patch(color="#555555", label="attempt 3 − attempt 1")],
                       frameon=False, fontsize=9, loc="upper left")
    fig.suptitle(a.title, fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print(a.out)


if __name__ == "__main__":
    main()
