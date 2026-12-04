"""
Tables + plots for eval_rfs_robustness.py outputs (no Isaac needed; recomputes metrics from the saved traces).

  python scripts/eval/analyze_rfs_robustness.py --ckpt_dir logs/eval/cube_robustness/ckpt_sweep \
      --pert_dir logs/eval/cube_robustness/perturb --out logs/eval/cube_robustness/report

Writes <out>/ckpt_sweep.png, <out>/perturbations.png, <out>/summary.md, <out>/summary.json.
Error bars: 95% normal-approx binomial CI per proportion.
"""

import argparse
import glob
import json
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from robustness_metrics import DEFAULTS, episode_metrics, summarize  # noqa: E402

BLUE, ORANGE, GREEN, BROWN, PLUM, PINK = "#124690", "#B84A0A", "#0E7A51", "#894C12", "#892B5D", "#E97BA4"
GREY = "#8C8C8C"
METRICS = [("success", "success (end of episode)"), ("success_ever", "success at any step"),
           ("first_try", "first-try success")]
FAMILIES = [  # (prefix, title, x label, nominal value, training range or None, log x)
    ("mass", "Cube mass", "mass scale (x default 0.2 kg)", 1.0, (1.0, 2.0), True),
    ("fric", "Cube friction", "friction coefficient", None, (0.3, 0.6), True),
    ("armgain", "Arm PD gains", "stiffness & damping scale", 1.0, None, True),
    ("handgain", "Hand PD gains", "stiffness & damping scale", 1.0, None, True),
    ("delay", "Action latency", "delay (control steps of 100 ms)", 0.0, None, False),
    ("push", "Random pushes on cube", "push force (x cube weight), 0.2 s every 1 s", 0.0, None, False),
]


def load_dir(d):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "traces__*.npz"))):
        _, pol, cond = os.path.basename(f)[:-4].split("__")
        tr = dict(np.load(f))
        out[(pol, cond)] = summarize(episode_metrics(tr))
    return out


def ci(p, n):
    return 1.96 * np.sqrt(max(p * (1 - p), 1e-12) / n)


def ckpt_num(pol):
    m = re.search(r"model_(\d+)", pol)
    return int(m.group(1)) if m else None


def plot_ckpt_sweep(res, out):
    pols = sorted([p for (p, c) in res if c == "nominal" and ckpt_num(p) is not None], key=ckpt_num)
    xs = [ckpt_num(p) for p in pols]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for ax, (k, title) in zip(axes, METRICS):
        ys = np.array([res[(p, "nominal")][k] for p in pols])
        ns = [res[(p, "nominal")]["n_episodes"] - res[(p, "nominal")]["n_interrupted"] for p in pols]
        es = np.array([ci(y, n) for y, n in zip(ys, ns)])
        ax.plot(xs, ys, color=BLUE, lw=2, marker="o", ms=5, label="RFS checkpoint")
        ax.fill_between(xs, ys - es, ys + es, color=BLUE, alpha=0.15, lw=0)
        if ("base", "nominal") in res:
            b = res[("base", "nominal")][k]
            ax.axhline(b, color=GREY, lw=2, ls="--", label="base CFM (no RFS)")
        ax.set_title(title)
        ax.set_xlabel("RFS checkpoint (PPO iterations)")
        ax.grid(alpha=0.25)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("rate")
    axes[0].legend(frameon=False, loc="center right")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "ckpt_sweep.png"), dpi=150)
    plt.close(fig)


def family_points(res, pol, prefix):
    pts = []
    for (p, c), s in res.items():
        if p != pol:
            continue
        if c.startswith(prefix + "_"):
            pts.append((float(c.split("_", 1)[1]), s))
    return sorted(pts, key=lambda t: t[0])


def plot_perturbations(res, pol_styles, out, metric="success", fname="perturbations.png"):
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    for ax, (prefix, title, xl, nominal_x, train, logx) in zip(axes.flat, FAMILIES):
        for pol, (color, label) in pol_styles.items():
            pts = family_points(res, pol, prefix)
            if nominal_x is not None and (pol, "nominal") in res and all(abs(x - nominal_x) > 1e-9 for x, _ in pts):
                pts = sorted(pts + [(nominal_x, res[(pol, "nominal")])], key=lambda t: t[0])
            if not pts:
                continue
            x = np.array([t[0] for t in pts])
            y = np.array([t[1][metric] for t in pts])
            e = np.array([ci(t[1][metric], t[1]["n_episodes"] - t[1]["n_interrupted"]) for t in pts])
            ax.plot(x, y, color=color, lw=2, marker="o", ms=5, label=label)
            ax.fill_between(x, y - e, y + e, color=color, alpha=0.15, lw=0)
        if train is not None:
            ax.axvspan(*train, color="#000000", alpha=0.06, lw=0, label="training range")
        if nominal_x is not None:
            ax.axvline(nominal_x, color="#000000", lw=0.8, ls=":")
        if logx:
            ax.set_xscale("log")
        ax.set_title(title)
        ax.set_xlabel(xl)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25)
    for ax in axes[:, 0]:
        ax.set_ylabel(dict(METRICS)[metric])
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(l), frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(out, fname), dpi=150)
    plt.close(fig)


def pcnoise_report(d, out):
    """Group pcnoise / cubenoise episodes by noise level a (traces carry pc_alpha (1, N))."""
    rows = []
    files = []
    for dd in (d if isinstance(d, (list, tuple)) else [d]):
        files += glob.glob(os.path.join(dd, "traces__*__pcnoise.npz")) + glob.glob(os.path.join(dd, "traces__*__cubenoise.npz"))
    for f in sorted(files):
        tr = dict(np.load(f))
        pol = os.path.basename(f).split("__")[1]
        cond = os.path.basename(f)[:-4].split("__")[2]
        alpha = tr.pop("pc_alpha")[0]
        ep = episode_metrics(tr)
        for a_ in np.unique(alpha):
            m = alpha == a_
            s = summarize({k: v[m] for k, v in ep.items()})
            s.update(policy=pol, alpha=float(a_), condition=cond)
            rows.append(s)
    if not rows:
        return [], []
    styles = {"cubenoise": (BLUE, "noise on cube points only"), "pcnoise": (ORANGE, "noise on whole cloud")}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    for ax, (k, title) in zip(axes, [("success_ever", "success at any step"), ("first_try", "first-try success"),
                                     ("success", "success at end of episode")]):
        for cond in [c for c in styles if any(r["condition"] == c for r in rows)]:
            rr = sorted([r for r in rows if r["condition"] == cond], key=lambda r: r["alpha"])
            x = np.array([r["alpha"] for r in rr])
            y = np.array([r[k] for r in rr])
            e = np.array([ci(r[k], r["n_episodes"] - r["n_interrupted"]) for r in rr])
            color, lab = styles[cond]
            ax.plot(x, y, color=color, lw=2, marker="o", ms=5, label=lab)
            ax.fill_between(x, y - e, y + e, color=color, alpha=0.15, lw=0)
        ax.set_xscale("symlog", linthresh=0.005)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{v:g}" for v in x], rotation=70, fontsize=8)
        ax.set_xlim(-0.0005, 1.1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("noise level a   ((1-a) x + a N(0, I))")
        ax.set_title(title)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("rate")
    axes[0].legend(frameon=False, loc="lower left")
    fig.suptitle(f"Point-cloud observation noise, RFS {rows[0]['policy']}", y=0.99)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "pc_noise.png"), dpi=150)
    plt.close(fig)
    cols = ["condition", "alpha", "success", "success_ever", "first_try", "first_try_given_success", "n_reach",
            "steps_to_success", "n_episodes"]
    lines = ["## Point-cloud noise", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in sorted(rows, key=lambda r: (r["condition"], r["alpha"])):
        lines.append("| " + " | ".join(f"{r['alpha']:g}" if k == "alpha" else r[k] if k == "condition" else fmt(r, k)
                                       for k in cols) + " |")
    return rows, lines + [""]


BLUE_SHADES = ["#8FB3E3", "#3F73BF", "#124690", "#0A2A5A"]  # light -> dark (attempt 1, 2, 3, ...)
GREY_SHADES = ["#C8C8C8", "#9A9A9A", "#6B6B6B", "#404040"]


def metacube_report(dirs, out, main=None, base="model_000150"):
    """Meta-episode eval (condition metacube_att<k>): success vs cube-noise level a per attempt.
    main (blue shades): recurrent policy tag (default: first tag that is not ``base``); base (grey shades)."""
    rows = []
    for dd in dirs:
        for f in sorted(glob.glob(os.path.join(dd, "traces__*__metacube_att*.npz"))):
            parts = os.path.basename(f)[:-4].split("__")
            pol, cond = "__".join(parts[1:-1]), parts[-1]
            att = int(cond.split("_att")[1])
            tr = dict(np.load(f))
            alpha = tr.pop("pc_alpha")[0]
            ep = episode_metrics(tr)
            for a_ in np.unique(alpha):
                m = alpha == a_
                r = summarize({k: v[m] for k, v in ep.items()})
                r.update(policy=pol, attempt=att, alpha=float(a_))
                rows.append(r)
    if not rows:
        return [], []
    pols = sorted({r["policy"] for r in rows})
    main = main or next((p for p in pols if p != base), pols[0])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    for ax, (k, title) in zip(axes, [("success_ever", "success at any step"), ("first_try", "first-try success"),
                                     ("success", "success at end of episode")]):
        for pol, shades, lw in ((base, GREY_SHADES, 1.5), (main, BLUE_SHADES, 2.2)):
            for att in sorted({r["attempt"] for r in rows if r["policy"] == pol}):
                rr = sorted([r for r in rows if r["policy"] == pol and r["attempt"] == att], key=lambda r: r["alpha"])
                x = np.array([r["alpha"] for r in rr])
                y = np.array([r[k] for r in rr])
                e = np.array([ci(r[k], max(r["n_episodes"] - r["n_interrupted"], 1)) for r in rr])
                c = shades[min(att - 1, len(shades) - 1)]
                name = "recurrent RFS" if pol == main else f"flat RFS {pol}"
                ax.plot(x, y, color=c, lw=lw, marker="o", ms=4, label=f"{name}, attempt {att}")
                ax.fill_between(x, y - e, y + e, color=c, alpha=0.12, lw=0)
        ax.set_xscale("symlog", linthresh=0.02)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{v:g}" for v in x], rotation=70, fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_xlabel("cube point noise a   ((1-a) x + a N(0, I), cube points only)")
        ax.set_title(title)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("rate")
    axes[0].legend(frameon=False, fontsize=7, loc="upper right")
    fig.suptitle(f"Meta-episodes (same cube pose and noise for all attempts): {main} vs {base}", y=0.99)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "meta_cube_noise.png"), dpi=150)
    plt.close(fig)
    cols = ["policy", "attempt", "alpha", "success", "success_ever", "first_try", "n_reach", "steps_to_success",
            "n_episodes"]
    lines = ["## Meta-episodes (metacube)", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in sorted(rows, key=lambda r: (r["policy"], r["alpha"], r["attempt"])):
        lines.append("| " + " | ".join(r[k] if k == "policy" else str(r[k]) if k == "attempt" else
                                       f"{r[k]:g}" if k == "alpha" else fmt(r, k) for k in cols) + " |")
    return rows, lines + [""]


def fmt(s, k):
    v = s.get(k)
    return "-" if v is None else f"{v:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir")
    ap.add_argument("--pert_dir")
    ap.add_argument("--pcnoise_dir", nargs="*", default=None, help="dirs with pcnoise / cubenoise traces")
    ap.add_argument("--meta_dir", nargs="*", default=None, help="dirs with metacube_att<k> traces")
    ap.add_argument("--meta_main", default=None, help="recurrent policy tag for the meta plot (blue)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--main", default="model_000150", help="policy drawn in blue")
    ap.add_argument("--alt", default=None, help="second RFS policy (orange); default: best nominal success_ever")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    lines = [f"Metric thresholds: {DEFAULTS}", ""]
    allres = {}
    cols = ["success", "success_ever", "first_try", "first_try_given_success", "first_try_lift", "n_reach",
            "steps_to_success", "n_episodes", "n_interrupted"]
    if a.ckpt_dir:
        res = load_dir(a.ckpt_dir)
        allres["ckpt_sweep"] = {f"{p}|{c}": s for (p, c), s in res.items()}
        plot_ckpt_sweep(res, a.out)
        lines += ["## Checkpoint sweep (nominal dynamics)", "", "| policy | " + " | ".join(cols) + " |",
                  "|" + "---|" * (len(cols) + 1)]
        for (p, c), s in sorted(res.items(), key=lambda kv: (ckpt_num(kv[0][0]) or -1)):
            lines.append(f"| {p} | " + " | ".join(fmt(s, k) for k in cols) + " |")
        lines.append("")
    if a.pert_dir:
        res = load_dir(a.pert_dir)
        allres["perturb"] = {f"{p}|{c}": s for (p, c), s in res.items()}
        pols = sorted({p for p, _ in res})
        alt = a.alt or next((p for p in pols if p not in (a.main, "base")), None)
        styles = {a.main: (BLUE, f"RFS {a.main}")}
        if alt:
            styles[alt] = (ORANGE, f"RFS {alt}")
        if "base" in pols:
            styles["base"] = (GREY, "base CFM (no RFS)")
        for m in ("success", "first_try"):
            plot_perturbations(res, styles, a.out, metric=m, fname=f"perturbations_{m}.png")
        conds = sorted({c for _, c in res}, key=lambda c: (c != "nominal", c.split("_")[0],
                                                           float(c.split("_")[1]) if "_" in c else 0))
        for p in [a.main, alt, "base"]:
            if p is None or p not in pols:
                continue
            lines += [f"## Perturbations: {p}", "", "| condition | " + " | ".join(cols) + " |",
                      "|" + "---|" * (len(cols) + 1)]
            for c in conds:
                if (p, c) in res:
                    lines.append(f"| {c} | " + " | ".join(fmt(res[(p, c)], k) for k in cols) + " |")
            lines.append("")
    if a.pcnoise_dir:
        rows, pl = pcnoise_report(a.pcnoise_dir, a.out)
        allres["pcnoise"] = rows
        lines += pl
    if a.meta_dir:
        rows, ml = metacube_report(a.meta_dir, a.out, main=a.meta_main, base=a.main)
        allres["metacube"] = rows
        lines += ml
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(lines))
    json.dump(allres, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
