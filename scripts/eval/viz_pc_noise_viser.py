"""
Viser viewer for point-cloud-noise rollouts recorded by eval_rfs_robustness.py (--conditions pcnoise|cubenoise --record_pc K).

Shows the K recorded rollouts (one per noise level a) side by side on one synchronized timeline:
  - the noisy point cloud the policy observed (orange; cube points in plum when the object mask was recorded),
    optional clean cloud (grey),
  - the true cube pose (box) and its trajectory, the five hand bodies (palm + fingertips), the target (green sphere),
  - a label per tile: a, success state at the current step, first success step.
Several --rec files can be given; a "recording" dropdown switches between them.

Runs in its own venv (no Isaac): ~/.venvs/viser/bin/python scripts/eval/viz_pc_noise_viser.py \
    --rec logs/eval/cube_pcnoise/run/pcrec__model_000150__pcnoise.npz \
          logs/eval/cube_pcnoise/run_cube/pcrec__model_000150__cubenoise.npz --port 8080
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
PRETTY = {"pcnoise": "whole cloud noised", "cubenoise": "cube points only noised",
          "metacube": "meta-episode (3 attempts), cube points noised"}


def load_rec(path):
    r = np.load(path)
    noisy = r["pc_noisy"].astype(np.float32).transpose(0, 1, 3, 2)  # (T, K, P, 3)
    succ = r["succ"] > 0.5  # (T, K)
    objmask = r["pc_objmask"] if "pc_objmask" in r.files and r["pc_objmask"].shape[-1] == noisy.shape[2] else None
    T = succ.shape[0]
    starts = r["attempt_start"] if "attempt_start" in r.files else np.array([0])
    attempt = np.searchsorted(starts, np.arange(T), side="right")  # 1-based attempt index per step
    return dict(
        attempt=attempt, n_att=len(starts),
        noisy=noisy, clean=r["pc_clean"].astype(np.float32).transpose(0, 1, 3, 2),
        cube=r["cube_pose"], hand=r["hand_pos"], succ=succ, alpha=r["alpha"], objmask=objmask, target=r["target"],
        first_succ=[int(np.argmax(succ[:, k])) if succ[:, k].any() else None for k in range(succ.shape[1])],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec", required=True, nargs="+", help="one or more pcrec__*.npz files")
    ap.add_argument("--names", nargs="*", default=None, help="display name per --rec (default: from the condition)")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--spacing", type=float, default=1.6)
    ap.add_argument("--start_step", type=int, default=0)
    ap.add_argument("--paused", action="store_true")
    ap.add_argument("--share", action="store_true",
                    help="also request a public share URL (tunnel via viser's share server; anyone with the link can view "
                         "while this process runs)")
    a = ap.parse_args()

    recs = [load_rec(p) for p in a.rec]
    names = a.names or [PRETTY.get(p.rsplit("__", 1)[-1].removesuffix(".npz"), p) for p in a.rec]
    T = max(r["succ"].shape[0] for r in recs)
    Kmax = max(r["succ"].shape[1] for r in recs)
    offsets = np.array([[(k // a.cols) * -a.spacing, (k % a.cols) * a.spacing, 0.0] for k in range(Kmax)])

    server = viser.ViserServer(port=a.port)
    server.scene.set_up_direction("+z")
    server.scene.add_grid("/grid", width=a.spacing * a.cols + 2, height=a.spacing * ((Kmax - 1) // a.cols + 1) + 2,
                          position=(-a.spacing * ((Kmax - 1) // a.cols) / 2, a.spacing * (a.cols - 1) / 2, -0.001),
                          cell_size=0.1, section_size=0.5)

    with server.gui.add_folder("Playback"):
        rec_dd = server.gui.add_dropdown("recording", options=names, initial_value=names[0])
        t_slider = server.gui.add_slider("step", min=0, max=T - 1, step=1, initial_value=a.start_step)
        playing = server.gui.add_checkbox("play", initial_value=not a.paused)
        fps = server.gui.add_slider("fps", min=1, max=30, step=1, initial_value=10)
    with server.gui.add_folder("Display"):
        show_noisy = server.gui.add_checkbox("observed (noisy) cloud", initial_value=True)
        show_clean = server.gui.add_checkbox("clean cloud", initial_value=False)
        color_cube = server.gui.add_checkbox("color cube points", initial_value=True)
        crop = server.gui.add_checkbox("crop noisy cloud to tile", initial_value=True)
        psize = server.gui.add_slider("point size", min=0.002, max=0.02, step=0.001, initial_value=0.006)
        alphas = sorted({float(x) for r in recs for x in r["alpha"]})
        focus = server.gui.add_dropdown("show", options=["all"] + [f"a={x:g}" for x in alphas], initial_value="all")
    server.gui.add_markdown(
        "One rollout per noise level a, fresh noise every step. **whole cloud**: x' = (1-a) x + a N(0, I) on all points. "
        "**cube points only**: same, but only on the cube's points (arm/hand stay clean). "
        "Orange: cloud the policy saw; plum points: cube points. Plum box + trail: true cube. "
        "Blue: palm + fingertips. Green: target.")

    tiles = []
    for k in range(Kmax):
        root = f"/tile{k}"
        tiles.append(dict(
            frame=server.scene.add_frame(root, show_axes=False, position=offsets[k]),
            target=server.scene.add_icosphere(f"{root}/target", radius=0.02, color=GREEN, position=recs[0]["target"]),
            cube=server.scene.add_box(f"{root}/cube", color=CUBE_COLOR, dimensions=(0.05, 0.05, 0.05)),
            label=server.scene.add_label(f"{root}/label", "", position=(0.3, -0.45, 0.9), font_screen_scale=1.2),
            hands=[server.scene.add_icosphere(f"{root}/hand{j}", radius=0.012 if j else 0.02, color=BLUE)
                   for j in range(5)],
        ))

    def draw(t):
        R = recs[names.index(rec_dd.value)]
        Tr, K = R["succ"].shape
        t = min(t, Tr - 1)
        for k, h in enumerate(tiles):
            vis = k < K and focus.value in ("all", f"a={float(R['alpha'][k]):g}")
            h["frame"].visible = vis
            if not vis:
                continue
            root = f"/tile{k}"
            pts = R["noisy"][t, k]
            cols = np.tile(ORANGE, (len(pts), 1))
            if R["objmask"] is not None and color_cube.value:
                cols[R["objmask"][t, k]] = CUBE_PTS
            if crop.value:
                keep = ((pts >= CROP_LO) & (pts <= CROP_HI)).all(1)
                pts, cols = pts[keep], cols[keep]
            server.scene.add_point_cloud(f"{root}/noisy", pts, cols, point_size=psize.value, visible=show_noisy.value)
            server.scene.add_point_cloud(f"{root}/clean", R["clean"][t, k], GREY, point_size=psize.value,
                                         visible=show_clean.value)
            h["target"].position = R["target"]
            h["cube"].position = R["cube"][t, k, :3]
            h["cube"].wxyz = R["cube"][t, k, 3:7]
            for j in range(5):
                h["hands"][j].position = R["hand"][t, k, j]
            c = R["cube"][: t + 1, k, :3]
            seg = np.stack([c[:-1], c[1:]], 1) if t > 0 else np.zeros((1, 2, 3))
            server.scene.add_line_segments(f"{root}/trail", seg, CUBE_COLOR, thickness=0.004, visible=t > 0)
            fs = R["first_succ"][k]
            state = "SUCCESS" if R["succ"][t, k] else ("reached" if fs is not None and t >= fs else "...")
            att = f"  attempt {R['attempt'][t]}/{R['n_att']}" if R["n_att"] > 1 else ""
            h["label"].text = f"a = {float(R['alpha'][k]):g}{att}   {state}" + (
                f"  (first at step {fs})" if fs is not None else "  (never)")

    center = np.array([-a.spacing * ((Kmax - 1) // a.cols) / 2, a.spacing * (a.cols - 1) / 2, 0.3])

    @server.on_client_connect
    def _(client):  # start looking down at the whole grid from the front-left
        client.camera.position = tuple(center + np.array([a.spacing * 2.6, -a.spacing * 1.2, a.spacing * 2.4]))
        client.camera.look_at = tuple(center)
        client.camera.up_direction = (0.0, 0.0, 1.0)

    for ctl in (rec_dd, t_slider, show_noisy, show_clean, color_cube, crop, psize, focus):
        ctl.on_update(lambda _: draw(int(t_slider.value)))
    draw(int(t_slider.value))
    print(f"viser running: http://localhost:{a.port}  ({len(recs)} recordings: {names}, {T} steps)", flush=True)
    if a.share:
        url = server.request_share_url()
        print(f"public share URL: {url}" if url else "share URL request failed", flush=True)
    while True:
        if playing.value:
            t_slider.value = (int(t_slider.value) + 1) % T  # triggers draw via on_update
        time.sleep(1.0 / fps.value)


if __name__ == "__main__":
    main()
