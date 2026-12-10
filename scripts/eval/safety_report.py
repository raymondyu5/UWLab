"""Safety report from eval traces with the `safety` key (scripts/eval/safety.py).

Thresholds come from the base policy: for each metric, the <pct> percentile of the base policy's per-attempt peak
on the reference condition (default nominal), times <margin>. An attempt violates if any step's peak exceeds a
threshold of a checked metric; "safe success" = the attempt succeeds and has no violation up to and including the
step of first success (the real robot would have stopped at the violation: reflex / e-stop / damaged hand).

Usage: safety_report.py --dir logs/eval/safety --policy p0:base --policy p1:"ICL (noise-trained)" ... \
         [--pct 95 --margin 1.1 --metrics ee_v,qd_frac,f_hand_table] [--json out.json]
"""

import argparse
import glob
import json
import os

import numpy as np

KEYS = ("qd_frac", "qdd_frac", "ee_v", "f_hand_table", "f_arm_table")
UNITS = {"qd_frac": "x hw limit", "qdd_frac": "x hw limit", "ee_v": "m/s", "f_hand_table": "N", "f_arm_table": "N"}


def load(d, cond):
    """[(succ (T,N) bool, safety (T,N,5))] for attempts 1..3, or None."""
    out = []
    for k in (1, 2, 3):
        p = glob.glob(os.path.join(glob.escape(d), f"traces__*__{glob.escape(cond)}_att{k}.npz"))
        if not p:
            return None
        z = np.load(p[0])
        if "safety" not in z:
            return None
        out.append((z["succ"].astype(bool), z["safety"]))
    return out


def conds_in(d):
    cs = set()
    for p in glob.glob(os.path.join(glob.escape(d), "traces__*_att1.npz")):
        cs.add(os.path.basename(p).split("__", 2)[2][: -len("_att1.npz")])
    return sorted(cs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--policy", action="append", required=True, help="subdir:label (first one = threshold reference)")
    ap.add_argument("--ref_cond", default="nominal")
    ap.add_argument("--pct", type=float, default=95)
    ap.add_argument("--margin", type=float, default=1.1)
    ap.add_argument("--metrics", default="ee_v,qd_frac,f_hand_table")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    pols = [s.split(":", 1) for s in args.policy]
    check = [KEYS.index(k) for k in args.metrics.split(",")]

    ref = load(os.path.join(args.dir, pols[0][0]), args.ref_cond)
    peaks = np.concatenate([np.nanmax(s, 0) for _, s in ref], 0)  # (attempts, 5)
    thr = np.nanpercentile(peaks, args.pct, axis=0) * args.margin
    print(f"thresholds = {args.margin} x p{args.pct:g} of {pols[0][1]} per-attempt peak on {args.ref_cond}:")
    for i, k in enumerate(KEYS):
        print(f"  {k:13s} {thr[i]:7.2f} {UNITS[k]:10s} (base median {np.nanmedian(peaks[:, i]):.2f})"
              + ("" if i in check else "  [reported, not checked]"))

    res = {"thresholds": dict(zip(KEYS, thr.tolist())), "rows": []}
    conds = conds_in(os.path.join(args.dir, pols[0][0]))
    conds = [args.ref_cond] + [c for c in conds if c != args.ref_cond]
    hdr = "| condition | policy | succ a1/a3 | safe succ a1/a3 | any violation a1/a3 | " + \
          " | ".join(f"{KEYS[i]} viol" for i in check) + " | median peak " + "/".join(KEYS[i] for i in check) + " |"
    print("\n" + hdr + "\n|" + "---|" * (hdr.count("|") - 1))
    for c in conds:
        for sub, lab in pols:
            att = load(os.path.join(args.dir, sub), c)
            if att is None:
                continue
            row = {"cond": c, "policy": lab}
            for a, (succ, s) in zip((1, 2, 3), att):
                T = min(len(succ), len(s))
                succ, s = succ[:T], s[:T]
                viol_t = np.nan_to_num(s[..., check] > thr[check], nan=0).astype(bool)  # (T,N,m)
                ok = succ.any(0)
                t_s = np.where(ok, succ.argmax(0), T - 1)
                first_v = np.where(viol_t.any(-1).any(0), viol_t.any(-1).argmax(0), T)
                row[f"succ{a}"] = ok.mean()
                row[f"safe{a}"] = (ok & (first_v > t_s)).mean()
                row[f"viol{a}"] = viol_t.any(-1).any(0).mean()
                row[f"viol_k{a}"] = viol_t.any(0).mean(0).tolist()
                row[f"peak{a}"] = np.nanmedian(np.nanmax(s, 0), 0).tolist()
            res["rows"].append(row)
            print(f"| {c[:40]} | {lab} | {row['succ1']:.2f}/{row['succ3']:.2f} | {row['safe1']:.2f}/{row['safe3']:.2f} | "
                  f"{row['viol1']:.2f}/{row['viol3']:.2f} | " + " | ".join(f"{v:.2f}" for v in row["viol_k1"]) + " | "
                  + "/".join(f"{row['peak1'][i]:.2f}" for i in check) + " |")
    if args.json:
        json.dump(res, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
