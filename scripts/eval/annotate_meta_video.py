"""Annotate a metacube eval video (eval_rfs_robustness.py --video with UWLAB_RENDER_BACKEND=warp).

Reads <video>.mp4 and its <video>.json sidecar (attempt start frames, per-frame success of each panel, alpha per panel)
and writes <out>.mp4 with, on every panel, "env i  a=<alpha>  attempt k  step t" and a green border while the cube is
lifted (success). With --safety_traces, a red border while a safety limit is exceeded (label names the limit and
value) and a red label for the rest of that attempt once any limit was exceeded. A one-second title card is inserted at the start of every attempt.

Usage: annotate_meta_video.py --video <mp4> [--title "..."] [--slow 1.0] --out <mp4>
"""

import argparse
import json

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

GREEN = (14, 122, 81)
RED = (210, 30, 30)


def font(size):
    for f in ("DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--title", default="")
    ap.add_argument("--slow", type=float, default=1.0, help="playback slow-down factor")
    ap.add_argument("--out", required=True)
    ap.add_argument("--safety_traces", default=None,
                    help="traces prefix (…/traces__<policy>__<cond>) whose _att{1,2,3}.npz 'safety' arrays mark limit "
                         "violations: red border while a limit is exceeded, red label for the rest of that attempt")
    ap.add_argument("--limits", default="0.48,0.78,58.46",
                    help="EE speed m/s, arm joint speed x Panda limit, hand-table force N (safety_report thresholds)")
    a = ap.parse_args()

    meta = json.load(open(a.video[:-4] + ".json"))
    frames = imageio.mimread(a.video, memtest=False)
    n_panels = len(meta["alpha"])
    H, W = frames[0].shape[:2]
    cols = min(4, n_panels)
    rows = (n_panels + cols - 1) // cols
    ph, pw = H // rows, W // cols
    starts = meta["attempt_start_frame"]
    f_small, f_big = font(14), font(28)
    fps = meta["fps"] / a.slow

    viol = None
    if a.safety_traces:
        ee_l, qd_l, f_l = (float(x) for x in a.limits.split(","))
        # the last step of an attempt also holds the auto-reset warmup (with delay_k the first warmup step replays the
        # last policy action on the reset arm -> a fake speed spike), so it is not checked
        per = [np.load(f"{a.safety_traces}_att{k}.npz")["safety"] for k in (1, 2, 3)]
        for x in per:
            x[-1] = np.nan
        sf = np.concatenate(per, 0)  # (T, N, 5)
        sf = np.nan_to_num(sf[:, :n_panels], nan=0.0)
        viol = np.stack([sf[..., 2] > ee_l, sf[..., 0] > qd_l, sf[..., 3] > f_l], -1)  # (T, N, 3)
        vals = np.stack([sf[..., 2], sf[..., 0], sf[..., 3]], -1)
        ever = np.zeros(n_panels, bool)

    out = []
    for t, fr in enumerate(frames):
        if viol is not None and t in starts:
            ever[:] = False
        att = int(np.searchsorted(starts, t, side="right"))  # 1-based
        if t in starts:
            card = Image.new("RGB", (W, H), (245, 245, 245))
            d = ImageDraw.Draw(card)
            d.text((W // 2, H // 2 - 20), a.title, fill=(40, 40, 40), font=f_big, anchor="mm")
            d.text((W // 2, H // 2 + 20), f"attempt {att} (same cube pose, same noise)", fill=(18, 70, 144),
                   font=f_big, anchor="mm")
            out += [np.asarray(card)] * int(round(fps))
        img = Image.fromarray(fr)
        d = ImageDraw.Draw(img)
        succ = meta["succ"][t] if t < len(meta["succ"]) else [0] * n_panels
        for i in range(n_panels):
            x0, y0 = (i % cols) * pw, (i // cols) * ph
            if succ[i] > 0.5:
                d.rectangle([x0 + 1, y0 + 1, x0 + pw - 2, y0 + ph - 2], outline=GREEN, width=5)
            if viol is None:
                label = f"env {i}  a={meta['alpha'][i]:.2f}  attempt {att}  step {t - starts[att - 1] + 1}"
                bg = (255, 255, 255)
            else:
                label = f"env {i}  attempt {att}  step {t - starts[att - 1] + 1}"
                v = viol[t, i] if t < len(viol) else np.zeros(3, bool)
                if v.any():
                    ever[i] = True
                    inset = 7 if succ[i] > 0.5 else 1
                    d.rectangle([x0 + inset, y0 + inset, x0 + pw - 1 - inset, y0 + ph - 1 - inset], outline=RED, width=5)
                    ee, qd, f = vals[t, i]
                    parts = [p for p, on in zip((f"EE {ee:.2f} m/s", f"joint {qd:.2f}x", f"force {f:.0f} N"), v) if on]
                    label += "  " + ", ".join(parts)
                bg = (255, 205, 205) if ever[i] else (255, 255, 255)
            d.rectangle([x0 + 4, y0 + 4, x0 + 8 + d.textlength(label, font=f_small), y0 + 22], fill=bg)
            d.text((x0 + 6, y0 + 5), label, fill=(30, 30, 30), font=f_small)
        out.append(np.asarray(img))
    imageio.mimsave(a.out, out, fps=fps, macro_block_size=8)
    print(a.out, len(out), "frames")


if __name__ == "__main__":
    main()
