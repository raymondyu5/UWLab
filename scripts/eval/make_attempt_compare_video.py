"""Side-by-side attempts video from a metacube eval video (eval_rfs_robustness.py --video, UWLAB_RENDER_BACKEND=warp).

The eval video tiles envs 0..K-1 four per row and plays the attempts of a meta-episode one after another; its .json
sidecar has the attempt start frames, per-frame success of every panel and each env's alpha. This script cuts the
chosen envs' panels per attempt and lays them out one row per env, columns = attempt 1, 2, 3, all starting together.
Every panel shows its step counter, and once the cube is lifted a green border plus "success @ step N" (kept). The
right of each row lists the steps to first success of every attempt.

Usage: make_attempt_compare_video.py --video <mp4> --envs 0,21,24 [--steps 100] [--fps 10] [--title ...] --out <mp4>
"""

import argparse
import json

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

GREEN = (14, 122, 81)
BLUE = (18, 70, 144)
GREY = (90, 90, 90)


def font(size, bold=True):
    for f in (("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"),
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--envs", required=True, help="comma list of env indices (rows)")
    ap.add_argument("--steps", type=int, default=100, help="steps shown per attempt")
    ap.add_argument("--fps", type=float, default=10)
    ap.add_argument("--per_row", type=int, default=4, help="panels per row in the source video")
    ap.add_argument("--title", default="")
    ap.add_argument("--minimal", action="store_true", default=False,
                    help="only small 'Attempt k' headers and a thin green border once lifted (no title, labels, "
                         "step counters, banners or side column)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    meta = json.load(open(a.video[:-4] + ".json"))
    succ = np.array(meta["succ"]) > 0.5  # (F, K)
    alpha = meta["alpha"]
    K = len(alpha)
    starts = list(meta["attempt_start_frame"]) + [len(succ)]
    n_att = len(starts) - 1
    frames = imageio.mimread(a.video, memtest=False)
    n_rows_src = -(-K // a.per_row)
    H, W = frames[0].shape[:2]
    ph, pw = H // n_rows_src, W // a.per_row
    envs = [int(e) for e in a.envs.split(",")]

    first = {}  # (env, attempt) -> first success step or None
    for e in envs:
        for k in range(n_att):
            s = succ[starts[k]:starts[k + 1], e]
            first[e, k] = int(np.argmax(s)) if s.any() else None

    head_h, label_w, side_w, gap = 70, 150, 230, 8
    col_head = 36
    if a.minimal:
        head_h, label_w, side_w, gap, col_head = 0, 0, 0, 6, 40
    out_w = label_w + n_att * (pw + gap) + side_w
    out_h = head_h + col_head + len(envs) * (ph + gap)
    f_title, f_col, f_lab, f_pan, f_side = font(28), font(24), font(22), font(20), font(20, bold=False)

    out = []
    for t in range(a.steps):
        img = Image.new("RGB", (out_w, out_h), (255, 255, 255))
        d = ImageDraw.Draw(img)
        if not a.minimal:
            d.text((label_w, 18), a.title, fill=(20, 20, 20), font=f_title)
        for k in range(n_att):
            x = label_w + k * (pw + gap)
            d.text((x + pw // 2, head_h + col_head // 2), f"Attempt {k + 1}",
                   fill=(60, 60, 60) if a.minimal else BLUE, font=f_pan if a.minimal else f_col, anchor="mm")
        if not a.minimal:
            d.text((label_w + n_att * (pw + gap) + 12, head_h + 4), "steps to success", fill=GREY, font=f_side)
        for r, e in enumerate(envs):
            y = head_h + col_head + r * (ph + gap)
            if a.minimal:
                pass
            else:
                d.text((12, y + ph // 2 - 14), f"cube {r + 1}", fill=(20, 20, 20), font=f_lab)
                d.text((12, y + ph // 2 + 14), f"α = {alpha[e]:g}", fill=GREY, font=f_side)
            for k in range(n_att):
                x = label_w + k * (pw + gap)
                fi = min(starts[k] + t, starts[k + 1] - 1)
                src = frames[fi]
                pr, pc = divmod(e, a.per_row)
                panel = src[pr * ph:(pr + 1) * ph, pc * pw:(pc + 1) * pw]
                img.paste(Image.fromarray(panel), (x, y))
                fs = first[e, k]
                done = fs is not None and t >= fs
                if done and a.minimal:
                    for b in range(4):
                        d.rectangle([x + b, y + b, x + pw - 1 - b, y + ph - 1 - b], outline=GREEN)
                    continue
                if done:
                    for b in range(6):
                        d.rectangle([x + b, y + b, x + pw - 1 - b, y + ph - 1 - b], outline=GREEN)
                    d.rectangle([x + 6, y + ph - 40, x + pw - 7, y + ph - 7], fill=GREEN)
                    d.text((x + pw // 2, y + ph - 23), f"success @ step {fs}", fill=(255, 255, 255), font=f_pan,
                           anchor="mm")
                if not a.minimal:
                    d.rectangle([x + 8, y + 8, x + 118, y + 38], fill=(255, 255, 255))
                    d.text((x + 14, y + 12), f"step {t:3d}", fill=(20, 20, 20), font=f_pan)
            if a.minimal:
                continue
            sx = label_w + n_att * (pw + gap) + 12
            txt = "  ".join("–" if first[e, k] is None else str(first[e, k]) for k in range(n_att))
            d.text((sx, y + ph // 2 - 12), txt, fill=(20, 20, 20), font=f_lab)
        arr = np.asarray(img)
        ph16, pw16 = (-arr.shape[0]) % 16, (-arr.shape[1]) % 16  # pad (not rescale) to the codec's 16-px blocks
        out.append(np.pad(arr, ((0, ph16), (0, pw16), (0, 0)), constant_values=255))
    out += [out[-1]] * int(2 * a.fps)  # hold the last frame 2 s
    imageio.mimsave(a.out, out, fps=a.fps, codec="libx264", quality=None,
                    output_params=["-crf", "16", "-pix_fmt", "yuv420p"])
    print(f"{a.out}: {len(out)} frames, {out_w}x{out_h}; first success per attempt:",
          {e: [first[e, k] for k in range(n_att)] for e in envs})


if __name__ == "__main__":
    main()
