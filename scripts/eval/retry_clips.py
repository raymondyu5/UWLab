"""Cut labelled clips of retries from a warp video run (eval_recurrent_safety.sbatch VIDEO=1: 4-column grid of envs,
videos/<tag>__<cond>.mp4 + .json with attempt_start_frame) and its traces (traces__<tag>__<cond>_att{k}.npz).

Each panel is one meta-episode (all 3 attempts), labelled with the attempt, the reach count from the retry metric
(retry_report.py / robustness_metrics.py), the live fingertip -> cube distance against the 12 / 20 cm thresholds, and
success. Picks the envs with the most retries plus a few with none, for comparison.

Usage: retry_clips.py --dir logs/eval/retries/video --policy <tag substring>:<label> --cond <cond> [--n 6] [--out <mp4>]
"""

import argparse
import glob
import json
import os
import sys

import imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from robustness_metrics import DEFAULTS  # noqa: E402
from retry_report import COND_NAMES, reach_starts  # noqa: E402

COLS = 4


def font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--policy", required=True, help="tag substring:label")
    ap.add_argument("--cond", required=True)
    ap.add_argument("--n", type=int, default=6, help="panels: about 2/3 with retries, the rest without")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    sub, label = args.policy.split(":", 1)
    vids = [p for p in glob.glob(os.path.join(glob.escape(args.dir), "videos", f"*__{glob.escape(args.cond)}.mp4"))
            if sub in os.path.basename(p)]
    assert len(vids) == 1, vids
    vid = vids[0]
    tag = os.path.basename(vid)[: -len(f"__{args.cond}.mp4")]
    meta = json.load(open(vid[:-4] + ".json"))
    starts = meta["attempt_start_frame"]
    frames = imageio.mimread(vid, memtest=False)
    H, W = frames[0].shape[:2]
    trs = [dict(np.load(os.path.join(args.dir, f"traces__{tag}__{args.cond}_att{k}.npz"))) for k in (1, 2, 3)]
    n_env = trs[0]["succ"].shape[1]
    rows = -(-n_env // COLS)
    ph, pw = H // rows, W // COLS

    reaches = [[reach_starts(tr, i) for i in range(n_env)] for tr in trs]  # [att][env] -> reach start steps
    retries = np.array([[max(len(reaches[a][i]) - 1, 0) for a in range(3)] for i in range(n_env)])  # (env, att)
    tot = retries.sum(1)
    n_ret = max(1, round(args.n * 2 / 3))
    order = np.argsort(-tot, kind="stable")
    pick = [int(i) for i in order[:n_ret] if tot[i] > 0]
    pick += [int(i) for i in np.where(tot == 0)[0][: args.n - len(pick)]]
    print(f"{label} / {args.cond}: retries per env (att1/att2/att3):")
    for i in range(n_env):
        print(f"  env {i:2d}: {retries[i].tolist()}  success_ever {[bool(tr['succ'][:, i].any()) for tr in trs]}"
              + ("   <- shown" if i in pick else ""))

    f_big, f_small = font(max(12, pw // 22)), font(max(10, pw // 28))
    gcols = 3 if len(pick) > 4 else 2
    grows = -(-len(pick) // gcols)
    out_frames = []
    for a in range(3):
        f0 = starts[a]
        f1 = starts[a + 1] if a + 1 < len(starts) else len(frames)
        T = trs[a]["succ"].shape[0]
        for t in range(min(f1 - f0, T)):
            canvas = np.zeros((grows * ph, gcols * pw, 3), np.uint8)
            for j, i in enumerate(pick):
                r, c = divmod(i, COLS)
                img = Image.fromarray(frames[f0 + t][r * ph:(r + 1) * ph, c * pw:(c + 1) * pw, :3].copy())
                d = ImageDraw.Draw(img)
                n_r = sum(s <= t for s in reaches[a][i])
                dist = float(trs[a]["d_hand"][t, i, 1:].mean())
                succ_now = bool(trs[a]["succ"][t, i])
                st = np.flatnonzero(trs[a]["succ"][: t + 1, i])
                retry_now = any(0 < k and s <= t < s + 8 for k, s in enumerate(reaches[a][i]))
                d.rectangle([0, 0, pw, int(pw / 22 * 3.6)], fill=(0, 0, 0))
                d.text((6, 3), f"env {i}  attempt {a + 1}  t={t}", fill=(255, 255, 255), font=f_big)
                col = (255, 80, 80) if retry_now else (255, 255, 255)
                d.text((6, 3 + pw // 18), f"reach #{n_r}  retries so far: {max(n_r - 1, 0)}  (attempt total {retries[i, a]})",
                       fill=col, font=f_small)
                near = dist < DEFAULTS["reach_near"]
                d.text((6, 3 + 2 * pw // 18), f"fingertip-cube {100 * dist:4.1f} cm  (reach <12, leave >20)",
                       fill=(120, 220, 255) if near else (200, 200, 200), font=f_small)
                if succ_now:
                    d.text((pw - 6 - pw // 4, 3), "SUCCESS", fill=(90, 230, 90), font=f_big)
                elif len(st):
                    d.text((pw - 6 - pw // 3, 3), f"succeeded t={st[0]}", fill=(230, 200, 90), font=f_small)
                if retry_now:
                    d.rectangle([1, 1, pw - 2, ph - 2], outline=(255, 60, 60), width=4)
                gr, gc = divmod(j, gcols)
                canvas[gr * ph:(gr + 1) * ph, gc * pw:(gc + 1) * pw] = np.asarray(img)
            out_frames.append(canvas)
    out = args.out or os.path.join(args.dir, f"retries__{label.split()[0].lower()}__{COND_NAMES.get(args.cond, args.cond).replace(' ', '')}.mp4")
    imageio.mimsave(out, out_frames, fps=meta.get("fps", 10) / 2, macro_block_size=1)  # half speed
    print("->", out, f"({len(out_frames)} frames, panels = envs {pick})")


if __name__ == "__main__":
    main()
