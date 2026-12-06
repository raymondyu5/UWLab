"""Annotate a metacube eval video (eval_rfs_robustness.py --video with UWLAB_RENDER_BACKEND=warp).

Reads <video>.mp4 and its <video>.json sidecar (attempt start frames, per-frame success of each panel, alpha per panel)
and writes <out>.mp4 with, on every panel, "env i  a=<alpha>  attempt k  step t" and a green border while the cube is
lifted (success). A one-second title card is inserted at the start of every attempt.

Usage: annotate_meta_video.py --video <mp4> [--title "..."] [--slow 1.0] --out <mp4>
"""

import argparse
import json

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

GREEN = (14, 122, 81)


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

    out = []
    for t, fr in enumerate(frames):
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
            label = f"env {i}  a={meta['alpha'][i]:.2f}  attempt {att}  step {t - starts[att - 1] + 1}"
            d.rectangle([x0 + 4, y0 + 4, x0 + 8 + d.textlength(label, font=f_small), y0 + 22], fill=(255, 255, 255))
            d.text((x0 + 6, y0 + 5), label, fill=(30, 30, 30), font=f_small)
        out.append(np.asarray(img))
    imageio.mimsave(a.out, out, fps=fps, macro_block_size=8)
    print(a.out, len(out), "frames")


if __name__ == "__main__":
    main()
