"""RMA vs RFS dynamics eval (scripts/cluster/tillicum/eval_rma.sbatch): table + figure with success and safe success.

Single-episode traces. A violation is any step whose peak exceeds a fixed limit; safe success = the episode reaches
success before (or at the step of) its first violation (a real robot would have stopped at the violation).
Limits: "train" = the safety stop used in training, "strict" = the base-derived eval limits (EE .478 m/s, qd .775 x hw).

Usage: rma_report.py --dir logs/eval/rma/main_638292_r2 [--out <prefix>]
"""

import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

KEYS = ("qd_frac", "qdd_frac", "ee_v", "f_hand_table", "f_arm_table")
LIMITS = {"train": {"qd_frac": 1.163, "ee_v": 0.717, "f_hand_table": 58.0},
          "strict": {"qd_frac": 0.775, "ee_v": 0.478, "f_hand_table": 58.0}}
# label, color (palette: main method blue, baseline grey, oracle pink, variant orange)
POLS = [("model_000700", "RFS 700", "#8C8C8C"), ("__adapt", "RMA (adaptation module)", "#124690"),
        ("__mean", "RMA (constant latent)", "#B84A0A"), ("__oracle", "RMA (true latent)", "#E97BA4")]
PANELS = [("Joint ranges", ["dyn_indist", "dyn_soft", "dyn_stiff", "dyn_xsoft+delay_2"],
           ["in range", "soft", "stiff", "x-soft\n+delay 2"]),
          ("Object mass (x nominal; train 1-3)", ["nominal", "mass_3", "mass_4", "mass_5"], ["1-2", "3", "4", "5"]),
          ("Arm gain (train 0.6-1.3)", ["armgain_0.25", "armgain_0.4", "armgain_0.6", "armgain_1.3", "armgain_2"],
           ["0.25", "0.4", "0.6", "1.3", "2"]),
          ("Action delay (steps; train 0-1)", ["nominal", "delay_1", "delay_2", "delay_3"], ["0", "1", "2", "3"]),
          ("Friction (train 0.3-0.6)", ["nominal", "fric_0.3", "fric_0.2", "fric_0.1"], [".3-.6", ".3", ".2", ".1"])]


def trace(d, key, cond):
    p = [p for p in glob.glob(os.path.join(glob.escape(d), f"traces__*__{glob.escape(cond)}.npz"))
         if os.path.basename(p)[len("traces__"):].split("__" + cond + ".npz")[0].endswith(key)
         or (key == "model_000700" and os.path.basename(p) == f"traces__model_000700__{cond}.npz")]
    assert len(p) == 1, (key, cond, p)
    return np.load(p[0])


def metrics(z):
    succ, saf = z["succ"].astype(bool), z["safety"]
    T = succ.shape[0]
    first_s = np.where(succ.any(0), succ.argmax(0), T)
    out = {"success": succ[-1].mean(), "success_ever": succ.any(0).mean()}
    st = first_s[first_s < T].astype(float)  # control steps to first success, over episodes that ever succeed
    out["steps_to_success"] = st.mean() if len(st) else np.nan
    out["steps_to_success_se"] = st.std(ddof=1) / np.sqrt(len(st)) if len(st) > 1 else np.nan
    for name, lim in LIMITS.items():
        bad = np.zeros_like(succ)
        for k, v in lim.items():
            bad |= np.nan_to_num(saf[..., KEYS.index(k)], nan=0.0) > v
        first_v = np.where(bad.any(0), bad.argmax(0), T)
        out[f"viol_{name}"] = bad.any(0).mean()
        out[f"safe_success_{name}"] = ((first_s < T) & (first_s <= first_v)).mean()
    return {k: float(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no_oracle", action="store_true", help="figure without the true-latent bars")
    ap.add_argument("--summary", action="store_true", help="one figure: mean over all conditions, without true latent")
    ap.add_argument("--steps", action="store_true", help="steps to first success per condition, without true latent")
    args = ap.parse_args()
    out = args.out or os.path.join(args.dir, "rma_report")
    conds = list(dict.fromkeys(c for _, cs, _ in PANELS for c in cs))
    res = {key: {c: metrics(trace(args.dir, key, c)) for c in conds} for key, _, _ in POLS}
    json.dump(res, open(out + ".json", "w"), indent=1)
    cols = ["success", "success_ever", "safe_success_train", "safe_success_strict", "viol_strict"]
    for m in cols:
        print(f"\n{m}\n{'condition':18s}" + "".join(f"{lab[:14]:>16s}" for _, lab, _ in POLS))
        for c in conds:
            print(f"{c:18s}" + "".join(f"{res[k][c][m]:16.3f}" for k, _, _ in POLS))
    n = 2048
    if args.steps:
        plot_steps(res, conds, [p for p in POLS if p[0] != "__oracle"], f"{out}_steps.png")
        return
    if args.summary:
        plot_summary(res, conds, [p for p in POLS if p[0] != "__oracle"], n, f"{out}_summary.png")
        return
    if args.no_oracle:
        plot_rows(res, [p for p in POLS if p[0] != "__oracle"], n, f"{out}_no_oracle.png")
        return
    for metric, ylab in [("success", "end success"), ("safe_success_strict", "safe success (strict limits)")]:
        fig, axes = plt.subplots(1, len(PANELS), figsize=(4.0 * len(PANELS), 3.6), sharey=True,
                                 gridspec_kw={"width_ratios": [len(cs) for _, cs, _ in PANELS]})
        for ax, (title, cs, labs) in zip(axes, PANELS):
            x = np.arange(len(cs))
            w = 0.8 / len(POLS)
            for i, (k, lab, col) in enumerate(POLS):
                y = np.array([res[k][c][metric] for c in cs])
                se = np.sqrt(y * (1 - y) / n)
                ax.bar(x + (i - (len(POLS) - 1) / 2) * w, y, w, yerr=1.96 * se, color=col, label=lab,
                       error_kw={"elinewidth": 0.6, "capsize": 0})
            ax.set_xticks(x, labs)
            ax.set_title(title, fontsize=10)
            ax.set_ylim(0, 1)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel(ylab)
        axes[0].legend(fontsize=8, loc="lower left", frameon=False)
        fig.suptitle(f"RMA vs RFS 700 under dynamics shift ({ylab}; {n} episodes per bar, 95% CI)", fontsize=11)
        fig.tight_layout()
        fig.savefig(f"{out}_{metric}.png", dpi=150)
        print("->", f"{out}_{metric}.png")


def plot_rows(res, pols, n, path):
    """One row per metric (end success, success ever), one panel per dynamics factor."""
    rows = [("success", "end success"), ("success_ever", "success ever")]
    fig, axes = plt.subplots(len(rows), len(PANELS), figsize=(4.0 * len(PANELS), 3.4 * len(rows)), sharey=True,
                             gridspec_kw={"width_ratios": [len(cs) for _, cs, _ in PANELS]}, squeeze=False)
    w = 0.8 / len(pols)
    for ri, (metric, ylab) in enumerate(rows):
        for ax, (title, cs, labs) in zip(axes[ri], PANELS):
            x = np.arange(len(cs))
            for i, (k, lab, col) in enumerate(pols):
                y = np.array([res[k][c][metric] for c in cs])
                ax.bar(x + (i - (len(pols) - 1) / 2) * w, y, w, yerr=1.96 * np.sqrt(y * (1 - y) / n), color=col,
                       label=lab, error_kw={"elinewidth": 0.6, "capsize": 0})
            ax.set_xticks(x, labs)
            ax.set_ylim(0, 1)
            ax.spines[["top", "right"]].set_visible(False)
            if ri == 0:
                ax.set_title(title, fontsize=10)
        axes[ri, 0].set_ylabel(ylab)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(pols), frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.95))
    fig.suptitle(f"RFS 700 vs RMA under dynamics shift ({n} episodes per bar, 95% CI)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=150)
    print("->", path)


def plot_summary(res, conds, pols, n, path):
    """Mean over all (unique) conditions, equally weighted; 95% CI from the per-condition binomial errors."""
    metrics = [("success", "end success"), ("success_ever", "success ever")]
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    w = 0.8 / len(pols)
    for i, (k, lab, col) in enumerate(pols):
        ys, es = [], []
        for m, _ in metrics:
            y = np.array([res[k][c][m] for c in conds])
            ys.append(y.mean())
            es.append(1.96 * np.sqrt((y * (1 - y) / n).sum()) / len(y))
        xs = np.arange(len(metrics)) + (i - (len(pols) - 1) / 2) * w
        ax.bar(xs, ys, w, yerr=es, color=col, label=lab, error_kw={"elinewidth": 0.8, "capsize": 0})
        for x, y in zip(xs, ys):
            ax.text(x, y + 0.01, f"{y:.3f}", ha="center", va="bottom", fontsize=7)
        print(f"{lab:26s}" + "".join(f"  {m} {y:.3f} +- {e:.3f}" for (m, _), y, e in zip(metrics, ys, es)))
    ax.set_xticks(np.arange(len(metrics)), [lab for _, lab in metrics])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel(f"mean over {len(conds)} dynamics conditions")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
    ax.set_title("RFS 700 vs RMA, all dynamics conditions", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print("->", path)


def plot_steps(res, conds, pols, path):
    """Mean control steps to first success (episodes that ever succeed), per condition plus the mean over all."""
    panels = [("All conditions (mean)", None, [""])] + PANELS
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.6), sharey=True,
                             gridspec_kw={"width_ratios": [max(len(cs or [0]), 1.5) for _, cs, _ in panels]})
    w = 0.8 / len(pols)
    for ax, (title, cs, labs) in zip(axes, panels):
        for i, (k, lab, col) in enumerate(pols):
            if cs is None:
                v = np.array([res[k][c]["steps_to_success"] for c in conds])
                y, e = np.array([v.mean()]), np.array([1.96 * np.sqrt(sum(res[k][c]["steps_to_success_se"] ** 2
                                                                         for c in conds)) / len(conds)])
                x = np.zeros(1)
            else:
                y = np.array([res[k][c]["steps_to_success"] for c in cs])
                e = 1.96 * np.array([res[k][c]["steps_to_success_se"] for c in cs])
                x = np.arange(len(cs))
            ax.bar(x + (i - (len(pols) - 1) / 2) * w, y, w, yerr=e, color=col, label=lab,
                   error_kw={"elinewidth": 0.6, "capsize": 0})
            if cs is None:
                ax.text(x[0] + (i - (len(pols) - 1) / 2) * w, y[0] + 1, f"{y[0]:.1f}", ha="center", fontsize=7)
                print(f"{lab:26s} mean steps to success {y[0]:.2f} +- {e[0]:.2f}")
        ax.set_xticks(np.arange(len(labs)), labs)
        ax.set_title(title, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("steps to first success\n(episodes that succeed)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(pols), frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.92))
    fig.suptitle("Steps to success under dynamics shift (lower is faster; 95% CI)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(path, dpi=150)
    print("->", path)


if __name__ == "__main__":
    main()
