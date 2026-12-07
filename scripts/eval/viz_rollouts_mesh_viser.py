"""
Viser overlay of base-policy rollouts recorded by record_base_rollouts_mesh.py: every env's robot and cube meshes drawn
in one shared scene (all envs start from the same cube pose), animated on one timeline, colored by point-cloud noise
level a (light -> dark blue for the robot, light -> dark plum for the cube). Shows how much the motion spreads out as the
cube's points get noisier.

GUI: step slider / play, a checkbox per noise level, a single-env filter, robot opacity, fingertip and cube trails
(whole episode), and the observed (noisy) point cloud of one chosen env. "Record video" renders the chosen step range
from the browser's current camera with the current settings, saves an mp4 to --video_dir (default ~/Downloads).

Runs in the viser venv (no Isaac):
  ~/.venvs/viser/bin/python scripts/eval/viz_rollouts_mesh_viser.py --rec logs/eval/base_mesh/base_orig.npz [--port 8080]
Then open http://localhost:8080. --share prints a public link (relayed via viser's share server).
"""

import argparse
import os
import threading
import time

import numpy as np
import trimesh
import viser

BLUE = np.array([18, 70, 144])
PLUM = np.array([137, 43, 93])
ORANGE = np.array([184, 74, 10], np.uint8)
GREY = np.array([160, 160, 160], np.uint8)
TIPS = ("fingertip", "thumb_fingertip", "fingertip_2", "fingertip_3")


def shade(rgb, f):
    """f in (0, 1]: 1 = the full color, small = close to white."""
    return tuple(int(v) for v in np.round(255 - f * (255 - rgb)))


def decimate(v, f, n_faces):
    m = trimesh.Trimesh(v, f, process=True)
    if len(m.faces) > n_faces:
        try:
            m = m.simplify_quadric_decimation(face_count=n_faces)
        except Exception as e:  # keep the full mesh rather than fail
            print(f"decimation failed ({e}); keeping {len(m.faces)} faces")
    return np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.int32)


def load(path, face_budget):
    r = np.load(path, allow_pickle=False)
    R = {k: r[k] for k in ("body_pos", "body_quat", "cube_pos", "cube_quat", "succ", "alpha", "levels", "body_names",
                           "pc", "pc_objmask")}
    R["diffusion_path"] = str(r["diffusion_path"]) if "diffusion_path" in r.files else ""
    R["iid"] = bool(r["iid_noise"]) if "iid_noise" in r.files else False
    by_body = {}
    for k, b in enumerate(r["mesh_body"]):
        by_body.setdefault(str(b), []).append((r[f"mesh_verts_{k}"], r[f"mesh_faces_{k}"]))
    meshes = {}
    for b, parts in by_body.items():
        vs, fs, o = [], [], 0
        for v, f in parts:
            vs.append(v)
            fs.append(f + o)
            o += len(v)
        v, f = np.concatenate(vs), np.concatenate(fs)
        meshes[b] = decimate(v, f, 300 if b == "__cube__" else face_budget)
    R["meshes"] = meshes
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec", required=True)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--faces", type=int, default=6000, help="max faces per robot body after decimation")
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--video_dir", default="~/Downloads", help="where Record video saves mp4s")
    a = ap.parse_args()

    R = load(a.rec, a.faces)
    T, N, B = R["body_pos"].shape[:3]
    names = [str(x) for x in R["body_names"]]
    levels = [float(x) for x in R["levels"]]
    lvl_of = np.abs(R["alpha"][:, None] - np.array(levels)[None]).argmin(1)  # float32 alphas vs float64 levels
    fshade = np.linspace(0.35, 1.0, len(levels)) if len(levels) > 1 else np.array([1.0])
    robot_col = [shade(BLUE, fshade[lvl_of[i]]) for i in range(N)]
    cube_col = [shade(PLUM, fshade[lvl_of[i]]) for i in range(N)]
    tip_ids = [names.index(t) for t in TIPS if t in names]
    tips = R["body_pos"][:, :, tip_ids].mean(2)  # (T, N, 3)
    first_succ = [int(np.argmax(R["succ"][:, i])) if R["succ"][:, i].any() else None for i in range(N)]
    print(f"{N} envs, {T} steps, {len(R['meshes'])} meshes, "
          f"{sum(len(f) for _, f in R['meshes'].values())} faces per robot+cube after decimation", flush=True)

    server = viser.ViserServer(port=a.port)
    server.scene.set_up_direction("+z")
    server.gui.configure_theme(dark_mode=False)
    BG = {"white": (255, 255, 255), "light grey": (235, 235, 235), "black": (0, 0, 0)}

    def set_bg(name):
        server.scene.set_background_image(np.full((8, 8, 3), BG[name], np.uint8), format="png")

    set_bg("white")
    cube_half = 0.5 * np.ptp(R["meshes"]["__cube__"][0][:, 2])
    table_z = float(R["cube_pos"][0, :, 2].mean() - cube_half)
    c0 = R["cube_pos"][0, 0]
    server.scene.add_box("/table", color=(225, 220, 210), dimensions=(0.6, 0.6, 0.01),
                         position=(float(c0[0]), float(c0[1]), table_z - 0.005))
    server.scene.add_grid("/grid", width=2.0, height=2.0, position=(0.4, 0.0, 0.0), cell_size=0.1)

    with server.gui.add_folder("Playback"):
        t_slider = server.gui.add_slider("step", min=0, max=T - 1, step=1, initial_value=0)
        playing = server.gui.add_checkbox("play", initial_value=True)
        fps = server.gui.add_slider("fps", min=1, max=30, step=1, initial_value=10)
    with server.gui.add_folder("Noise levels (a)"):
        lvl_boxes = []
        for li, lv in enumerate(levels):
            n_s = int(R["succ"][:, lvl_of == li].any(0).sum())
            lvl_boxes.append(server.gui.add_checkbox(f"a = {lv:g}  ({n_s}/{int((lvl_of == li).sum())} ever succeed)",
                                                     initial_value=True))
        only = server.gui.add_dropdown("only env", options=["all"] + [f"env {i} (a={R['alpha'][i]:g})" for i in range(N)],
                                       initial_value="all")
    with server.gui.add_folder("Display"):
        bg = server.gui.add_dropdown("background", options=list(BG), initial_value="white")
        bg.on_update(lambda _: set_bg(bg.value))
        opacity = server.gui.add_slider("robot opacity", min=0.05, max=1.0, step=0.05, initial_value=0.35)
        show_tips = server.gui.add_checkbox("fingertip trails", initial_value=True)
        show_cube_tr = server.gui.add_checkbox("cube trails", initial_value=True)
        pc_env = server.gui.add_dropdown("observed cloud of", options=["none"] + [f"env {i}" for i in range(N)],
                                         initial_value="none")
    with server.gui.add_folder("Record video"):
        rec_start = server.gui.add_number("from step", initial_value=0, min=0, max=T - 1, step=1)
        rec_end = server.gui.add_number("to step", initial_value=T - 1, min=0, max=T - 1, step=1)
        rec_w = server.gui.add_number("width", initial_value=1920, min=320, max=3840, step=16)
        rec_h = server.gui.add_number("height", initial_value=1080, min=240, max=2160, step=16)
        rec_ss = server.gui.add_dropdown("supersample", options=["1x", "2x"], initial_value="2x")
        rec_fps = server.gui.add_number("video fps", initial_value=10, min=1, max=60, step=1)
        rec_btn = server.gui.add_button("record (current view + settings)")
        rec_msg = server.gui.add_markdown("Uses this browser tab's camera; keep the tab open while it records.")
    status = server.gui.add_markdown("")
    server.gui.add_markdown(
        f"**{a.rec}**  \nbase: `{R['diffusion_path'].rstrip('/').split('/')[-1]}`  \n"
        "Same cube start in every env; cube points x' = (1-a)x + a·eps, "
        + ("eps redrawn i.i.d. every step. " if R["iid"] else "eps held per episode (each env its own fixed noisy cube). ")
        + "Robot: light→dark blue = low→high a; cube: plum shades.")

    handles = {}
    lock = threading.RLock()  # GUI callbacks run on other threads than the play loop

    def visible(i):
        if only.value != "all":
            return i == int(only.value.split()[1])
        return lvl_boxes[lvl_of[i]].value

    def build_meshes():
        for h in handles.values():
            h.remove()
        handles.clear()
        for i in range(N):
            for b, (v, f) in R["meshes"].items():
                if b in ("__cube__", "__block__"):
                    continue
                if b not in names:
                    continue
                handles[(i, b)] = server.scene.add_mesh_simple(
                    f"/env{i}/{b}", v, f, color=robot_col[i], opacity=float(opacity.value), cast_shadow=False,
                    receive_shadow=False)
            v, f = R["meshes"]["__cube__"]
            handles[(i, "__cube__")] = server.scene.add_mesh_simple(f"/env{i}/cube", v, f, color=cube_col[i],
                                                                    opacity=0.9, cast_shadow=False)

    def build_trails():
        for i in range(N):
            seg = np.stack([tips[:-1, i], tips[1:, i]], 1)
            server.scene.add_line_segments(f"/trails/tips{i}", seg, robot_col[i], thickness=0.003,
                                           visible=show_tips.value and visible(i))
            cs = np.stack([R["cube_pos"][:-1, i], R["cube_pos"][1:, i]], 1)
            server.scene.add_line_segments(f"/trails/cube{i}", cs, cube_col[i], thickness=0.004,
                                           visible=show_cube_tr.value and visible(i))

    def draw(t):
      with lock:
          for i in range(N):
              vis = visible(i)
              for b in names:
                  h = handles.get((i, b))
                  if h is None:
                      continue
                  h.visible = vis
                  if vis:
                      j = names.index(b)
                      h.position = R["body_pos"][t, i, j]
                      h.wxyz = R["body_quat"][t, i, j]
              h = handles.get((i, "__cube__"))
              if h is None:
                  continue
              h.visible = vis
              if vis:
                  h.position = R["cube_pos"][t, i]
                  h.wxyz = R["cube_quat"][t, i]
          if pc_env.value != "none":
              i = int(pc_env.value.split()[1])
              pts = R["pc"][t, i].astype(np.float32)
              m = R["pc_objmask"][t, i]
              keep = np.all(np.abs(pts - R["cube_pos"][0, i]) < 1.0, axis=1)  # very noisy points: crop to 1 m
              cols = np.where(m[:, None], ORANGE[None], GREY[None])
              server.scene.add_point_cloud("/pc", pts[keep], cols[keep], point_size=0.005)
          else:
              server.scene.add_point_cloud("/pc", np.zeros((0, 3), np.float32), GREY, point_size=0.005, visible=False)
          lines = []
          for li, lv in enumerate(levels):
              ids = np.nonzero(lvl_of == li)[0]
              lines.append(f"a={lv:g}: success now {int(R['succ'][t, ids].sum())}/{len(ids)}")
          status.content = f"**step {t}/{T - 1}**  \n" + "  \n".join(lines)

    build_meshes()
    build_trails()

    @server.on_client_connect
    def _(client):
        client.camera.position = (float(c0[0]) + 0.9, float(c0[1]) - 0.9, 0.8)
        client.camera.look_at = (float(c0[0]) - 0.1, float(c0[1]), 0.15)
        client.camera.up_direction = (0.0, 0.0, 1.0)

    def refresh(_=None):
        with lock:
            build_trails()
        draw(int(t_slider.value))

    for ctl in [t_slider, only, pc_env] + lvl_boxes:
        ctl.on_update(refresh if ctl is not t_slider else (lambda _: draw(int(t_slider.value))))
    for ctl in (show_tips, show_cube_tr):
        ctl.on_update(refresh)
    def set_opacity(_):
        with lock:
            for (i, b), h in handles.items():
                if b != "__cube__":
                    h.opacity = float(opacity.value)

    opacity.on_update(set_opacity)
    draw(0)
    print(f"viser running: http://localhost:{a.port}", flush=True)
    for i in range(N):
        fs = first_succ[i]
        print(f"  env {i:2d} a={R['alpha'][i]:g}  first success {fs if fs is not None else '-'}", flush=True)
    if a.share:
        url = server.request_share_url()
        print(f"public share URL: {url}" if url else "share URL request failed", flush=True)
    def grab(client, w, h, ss):
        """Render w x h (rendered at ss x and downscaled for antialiasing), transparent background composited
        over the selected background color."""
        from PIL import Image
        img = client.get_render(h * ss, w * ss, transport_format="png")
        if img.shape[-1] == 4:
            al = img[..., 3:4].astype(np.float32) / 255.0
            img = (img[..., :3] * al + np.array(BG[bg.value], np.float32) * (1 - al)).astype(np.uint8)
        else:
            img = img[..., :3]
        if ss > 1:
            img = np.asarray(Image.fromarray(img).resize((w, h), Image.LANCZOS))
        return img

    @rec_btn.on_click
    def _(event):
        client = event.client
        if client is None:
            return
        import imageio
        t0, t1 = int(rec_start.value), int(rec_end.value)
        if t1 < t0:
            t0, t1 = t1, t0
        was_playing = playing.value
        playing.value = False
        rec_btn.disabled = True
        frames = []
        try:
            for t in range(t0, t1 + 1):
                t_slider.value = t  # draws step t
                time.sleep(0.05)  # let the scene update reach the client before rendering
                frames.append(grab(client, int(rec_w.value), int(rec_h.value), 2 if rec_ss.value == "2x" else 1))
                rec_msg.content = f"recording: step {t} ({t - t0 + 1}/{t1 - t0 + 1})"
            vdir = os.path.expanduser(a.video_dir)
            os.makedirs(vdir, exist_ok=True)
            base = os.path.splitext(os.path.basename(a.rec))[0]
            sel = only.value.replace(" ", "").replace("(", "_").replace(")", "").replace("=", "") if only.value != "all" \
                else "a" + "-".join(f"{lv:g}" for li, lv in enumerate(levels) if lvl_boxes[li].value)
            path = os.path.join(vdir, f"{base}__{sel}__t{t0}-{t1}__{time.strftime('%H%M%S')}.mp4")
            imageio.mimsave(path, frames, fps=int(rec_fps.value), macro_block_size=1, codec="libx264", quality=None,
                            output_params=["-crf", "14", "-preset", "slow", "-pix_fmt", "yuv420p"])
            rec_msg.content = f"saved `{path}` ({len(frames)} frames)"
            print(f"video -> {path}", flush=True)
        except Exception as e:
            rec_msg.content = f"recording failed: {e}"
            print(f"recording failed: {e}", flush=True)
        finally:
            rec_btn.disabled = False
            playing.value = was_playing

    while True:
        if playing.value:
            try:
                t_slider.value = (int(t_slider.value) + 1) % T
            except Exception as e:  # never let one bad frame take the server down
                print(f"draw error at step {int(t_slider.value)}: {e!r}", flush=True)
        time.sleep(1.0 / fps.value)


if __name__ == "__main__":
    main()
