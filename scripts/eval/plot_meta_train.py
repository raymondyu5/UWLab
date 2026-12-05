"""Learning curves of meta-episode (recurrent) RFS runs from <run>/meta_train.jsonl (MetaTrainLogCallback).

Panels: training success per noise bin (main run, blue shades light -> dark = more noise), success per attempt (main run
in blue shades, reference runs grey), and, when logged, steps to first grasp per attempt.
Each rollout only contains the attempts whose episodes ended in it, so curves are smoothed with a centered rolling
mean over --smooth rollouts (ignoring missing values).

Usage: plot_meta_train.py --run logs/rfs/<main run> [--ref logs/rfs/<run>:label ...] --label v5 --out <png>
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUES = ["#9db8e0", "#6f95cf", "#4472b4", "#1f569f", "#124690", "#0b2f63"]
GREYS = ["#c4c4c4", "#9a9a9a", "#6e6e6e"]
BINS = ["0-0.05", "0.05-0.1", "0.1-0.2", "0.2-0.5", "0.5-1"]


def load(run):
    rows = [json.loads(l) for l in open(os.path.join(run, "meta_train.jsonl"))]
    rows = [r for r in rows if r["rollout"] > 1]  # rollout 1: bins mislabeled (alpha snapshot taken before the reset)
    x = np.array([r["rollout"] for r in rows])
    get = lambda k: np.array([np.nan if r.get(k) is None else r[k] for r in rows], dtype=float)
    return x, get


def smooth(y, w):
    out = np.full_like(y, np.nan)
    h = w // 2
    for i in range(len(y)):
        seg = y[max(0, i - h): i + h + 1]
        if np.isfinite(seg).any():
            out[i] = np.nanmean(seg)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--label", default="recurrent")
    ap.add_argument("--ref", nargs="*", default=[], help="run_dir:label, drawn in grey")
    ap.add_argument("--smooth", type=int, default=9)
    ap.add_argument("--flat_eval", default=None,
                    help="traces__<flat>__metacube_att1.npz: draw the flat policy's eval success per noise bin as dashed "
                         "horizontal lines (eval levels are discrete: 0,.02 | .05,.075 | .1 | .2,.3 | .5,.75,1)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    x, get = load(a.run)
    has_grasp = np.isfinite(get("meta/first_grasp_steps_att1")).any()
    has_bc = np.isfinite(get("meta/bc_att1")).any()
    n = 2 + has_grasp + has_bc
    fig, axes = plt.subplots(1, n, figsize=(5.6 * n, 4.2))

    ax = axes[0]
    for j, b in enumerate(BINS):
        ax.plot(x, smooth(get(f"meta/success_a{b}"), a.smooth), color=BLUES[j], lw=2, label=f"noise a in {b}")
    if a.flat_eval:
        tr = np.load(a.flat_eval)
        al = tr["pc_alpha"][0]
        ever = (tr["succ"] & tr["alive"]).any(0)
        edges = [0.0, 0.05, 0.1, 0.2, 0.5, 1.0 + 1e-6]
        for j in range(len(BINS)):
            m = (al >= edges[j]) & (al < edges[j + 1])
            if m.any():
                ax.axhline(ever[m].mean(), color=BLUES[j], ls="--", lw=1.2, alpha=0.8)
        ax.plot([], [], color="grey", ls="--", label="flat RFS ckpt 150 (eval, no noise training)")
    ax.set_title(f"{a.label}: training success by noise level")
    ax.set_ylim(0, 1)

    ax = axes[1]
    for k in (1, 2, 3):
        ax.plot(x, smooth(get(f"meta/success_att{k}"), a.smooth), color=BLUES[2 * k - 1], lw=2,
                label=f"{a.label}, attempt {k}")
    for i, spec in enumerate(a.ref):
        path, lab = spec.split(":", 1)
        xr, gr = load(path)
        keep = xr <= x.max()
        for k, ls in ((1, ":"), (3, "--")):
            ax.plot(xr[keep], smooth(gr(f"meta/success_att{k}"), a.smooth)[keep], color=GREYS[min(i + 1, 2)], lw=1.8,
                    ls=ls, label=f"{lab}, attempt {k}")
    ax.set_title("training success by attempt (a ~ U[0, 1])")
    ax.set_ylim(0, max(0.4, ax.get_ylim()[1]))

    if has_grasp:
        ax = axes[2]
        for k in (1, 2, 3):
            ax.plot(x, smooth(get(f"meta/first_grasp_steps_att{k}"), a.smooth), color=BLUES[2 * k - 1], lw=2,
                    label=f"attempt {k}")
        ax.set_title("policy steps to first grasp (episodes that grasped)")
        ax.set_ylabel("steps")

    if has_bc:
        ax = axes[-1]
        for k in (1, 2, 3):
            ax.plot(x, smooth(get(f"meta/bc_att{k}_a0.5-1"), a.smooth), color=BLUES[2 * k - 1], lw=2,
                    label=f"attempt {k}, a in 0.5-1")
        ax.plot(x, smooth(get("meta/bc_att1_a0-0.05"), a.smooth), color="grey", lw=1.5, ls=":",
                label="attempt 1, a in 0-0.05")
        ax.set_title("distillation error vs teacher (MSE of action means)")
        ax.set_yscale("log")

    for ax in axes:
        ax.set_xlabel("rollout (4096 envs x 200 steps)")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("success rate (any step)")
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print(a.out)


if __name__ == "__main__":
    main()
