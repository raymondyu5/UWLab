"""
Viser viewer for point-cloud-noise rollouts recorded by eval_rfs_robustness.py (--conditions pcnoise --record_pc K).

Shows the K recorded rollouts (one per noise level a) side by side on one synchronized timeline:
  - the noisy point cloud the policy observed (orange), optional clean cloud (grey),
  - the true cube pose (box) and its trajectory, the five hand bodies (palm + fingertips), the target (green sphere),
  - a label per tile: a, success state at the current step, first success step.

Runs in its own venv (no Isaac): ~/.venvs/viser/bin/python scripts/eval/viz_pc_noise_viser.py \
    --rec logs/eval/cube_pcnoise/run/pcrec__model_000150__pcnoise.npz --port 8080
then open http://localhost:8080. Add --share for a public link (relayed through viser's share server).
"""

import argparse
import time

import numpy as np
import viser

ORANGE = np.array([184, 74, 10], np.uint8)
GREY = np.array([150, 150, 150], np.uint8)
CUBE_PTS = np.array([137, 43, 93], np.uint8)
BLUE = (18, 70, 144)
GREEN = (14, 122, 81)
CUBE_COLOR = (137, 43, 93)
# display crop (env frame) so very noisy clouds don't spill into neighbouring tiles
CROP_LO, CROP_HI = np.array([-0.35, -0.6, -0.15]), np.array([1.05, 0.6, 0.95])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec", required=True)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--spacing", type=float, default=1.6)
    ap.add_argument("--start_step", type=int, default=0)
    ap.add_argument("--paused", action="store_true")
    ap.add_argument("--share", action="store_true",
                    help="also request a public share URL (tunnel via viser's share server; anyone with the link can view "
                         "while this process runs)")
    a = ap.parse_args()

    r = np.load(a.rec)
    noisy = r["pc_noisy"].astype(np.float32).transpose(0, 1, 3, 2)  # (T, K, P, 3)
    clean = r["pc_clean"].astype(np.float32).transpose(0, 1, 3, 2)
    cube = r["cube_pose"]  # (T, K, 7) pos + wxyz
    hand = r["hand_pos"]  # (T, K, 5, 3)
    succ = r["succ"] > 0.5  # (T, K)
    alpha = r["alpha"]
    objmask = r["pc_objmask"] if "pc_objmask" in r.files and r["pc_objmask"].shape[-1] == noisy.shape[2] else None
    target = r["target"]
    T, K = succ.shape
    first_succ = [int(np.argmax(succ[:, k])) if succ[:, k].any() else None for k in range(K)]

    offsets = np.array([[(k // a.cols) * -a.spacing * 1.0, (k % a.cols) * a.spacing, 0.0] for k in range(K)])
    server = viser.ViserServer(port=a.port)
    server.scene.set_up_direction("+z")
    server.scene.add_grid("/grid", width=a.spacing * a.cols + 2, height=a.spacing * ((K - 1) // a.cols + 1) + 2,
                          position=(-a.spacing * ((K - 1) // a.cols) / 2, a.spacing * (a.cols - 1) / 2, -0.001),
                          cell_size=0.1, section_size=0.5)

    with server.gui.add_folder("Playback"):
        t_slider = server.gui.add_slider("step", min=0, max=T - 1, step=1, initial_value=a.start_step)
        playing = server.gui.add_checkbox("play", initial_value=not a.paused)
        fps = server.gui.add_slider("fps", min=1, max=30, step=1, initial_value=10)
    with server.gui.add_folder("Display"):
        show_noisy = server.gui.add_checkbox("observed (noisy) cloud", initial_value=True)
        show_clean = server.gui.add_checkbox("clean cloud", initial_value=False)
        crop = server.gui.add_checkbox("crop noisy cloud to tile", initial_value=True)
        psize = server.gui.add_slider("point size", min=0.002, max=0.02, step=0.001, initial_value=0.006)
        focus = server.gui.add_dropdown("show", options=["all"] + [f"a={x:g}" for x in alpha], initial_value="all")
    server.gui.add_markdown(
        "Point cloud observation: x' = (1-a) x + a N(0, I), fresh noise each step, one a per episode. "
        "Orange: what the policy saw (cube points in purple when recorded). Purple box: true cube. Blue: palm + fingertips. Green: target.")

    tiles = []
    for k in range(K):
        root = f"/tile{k}"
        h = dict(
            frame=server.scene.add_frame(root, show_axes=False, position=offsets[k]),
            target=server.scene.add_icosphere(f"{root}/target", radius=0.02, color=GREEN, position=target),
            cube=server.scene.add_box(f"{root}/cube", color=CUBE_COLOR, dimensions=(0.05, 0.05, 0.05)),
            label=server.scene.add_label(f"{root}/label", "", position=(0.3, -0.45, 0.9), font_screen_scale=1.2),
            hands=[server.scene.add_icosphere(f"{root}/hand{j}", radius=0.012 if j else 0.02, color=BLUE)
                   for j in range(5)],
            noisy=None, clean=None, trail=None,
        )
        tiles.append(h)

    def draw(t):
        vis = [focus.value in ("all", f"a={alpha[k]:g}") for k in range(K)]
        for k, h in enumerate(tiles):
            h["frame"].visible = vis[k]
            if not vis[k]:
                continue
            root = f"/tile{k}"
            pts = noisy[t, k]
            cols = np.tile(ORANGE, (len(pts), 1))
            if objmask is not None:  # cube points (the ones noised under cubenoise) in plum
                cols[objmask[t, k]] = CUBE_PTS
            if crop.value:
                keep = ((pts >= CROP_LO) & (pts <= CROP_HI)).all(1)
                pts, cols = pts[keep], cols[keep]
            h["noisy"] = server.scene.add_point_cloud(f"{root}/noisy", pts, cols, point_size=psize.value,
                                                      visible=show_noisy.value)
            h["clean"] = server.scene.add_point_cloud(f"{root}/clean", clean[t, k], GREY, point_size=psize.value,
                                                      visible=show_clean.value)
            h["cube"].position = cube[t, k, :3]
            h["cube"].wxyz = cube[t, k, 3:7]
            for j in range(5):
                h["hands"][j].position = hand[t, k, j]
            if t > 0:
                seg = np.stack([cube[:t, k, :3], cube[1:t + 1, k, :3]], 1)
                h["trail"] = server.scene.add_line_segments(f"{root}/trail", seg, CUBE_COLOR, thickness=0.004)
            fs = first_succ[k]
            state = "SUCCESS" if succ[t, k] else ("reached" if fs is not None and t >= fs else "...")
            h["label"].text = f"a = {alpha[k]:g}   {state}" + (f"  (first at step {fs})" if fs is not None else "  (never)")

    center = np.array([-a.spacing * ((K - 1) // a.cols) / 2, a.spacing * (a.cols - 1) / 2, 0.3])

    @server.on_client_connect
    def _(client):  # start looking down at the whole grid from the front-left
        client.camera.position = tuple(center + np.array([a.spacing * 2.6, -a.spacing * 1.2, a.spacing * 2.4]))
        client.camera.look_at = tuple(center)
        client.camera.up_direction = (0.0, 0.0, 1.0)

    for ctl in (t_slider, show_noisy, show_clean, crop, psize, focus):
        ctl.on_update(lambda _: draw(int(t_slider.value)))
    draw(int(t_slider.value))
    print(f"viser running: http://localhost:{a.port}  ({K} rollouts, {T} steps)", flush=True)
    if a.share:
        url = server.request_share_url()
        print(f"public share URL: {url}" if url else "share URL request failed", flush=True)
    while True:
        if playing.value:
            t_slider.value = (int(t_slider.value) + 1) % T  # triggers draw via on_update
        time.sleep(1.0 / fps.value)


if __name__ == "__main__":
    main()
