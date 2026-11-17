"""Physics check of a surgical-style task: is the goal path collision-free in sim, does the fixture constrain it,
and does the tool stay put when released at the final pose (which decides whether retract can be on)?

For each pose along the goal path the tool is teleported (zero velocity) and physics is stepped a few times; a pose
that penetrates the fixture gets pushed out by the solver, a free pose only falls under gravity. Env groups:
  nominal : the goal path itself
  shifted : the path moved by 3 x clearance along the task's first constraint axis (must collide)
  air     : the path lifted 0.25 m (no fixture there; the free-fall baseline)

    ./uwlab.sh -p scripts/play2perfect_ref/surgical_sim_check.py --headless --task Trocar

One task per process (a second env in the same Kit process does not start).
"""
import argparse

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--task", required=True, help="gym id task name, e.g. Trocar")
p.add_argument("--per_group", type=int, default=4)
p.add_argument("--num_poses", type=int, default=41)
p.add_argument("--substeps", type=int, default=2, help="physics steps (1/120 s) after each teleport")
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
app = AppLauncher(args).app

import gymnasium as gym
import numpy as np
import torch

import isaaclab_tasks  # noqa: F401
import uwlab_tasks  # noqa: F401
from isaaclab.utils.math import quat_apply, quat_from_matrix, quat_mul
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
from uwlab_tasks.direct.play2perfect_kuka_assembly.evaluation.problems.surgical.surgical_geom import TASKS


def ang_deg(q0, q1):
    return torch.rad2deg(2.0 * torch.acos((q0 * q1).sum(-1).abs().clamp(max=1.0)))


def check(task: str) -> None:
    gym_id = f"UW-KukaSharpa-Play2Perfect-{task}-Direct-v0"
    cfg = load_cfg_from_registry(gym_id, "env_cfg_entry_point")
    spec = TASKS[cfg.precise_assembly.problem]
    n_grp = args.per_group
    cfg.scene.num_envs = 3 * n_grp
    cfg.seed = 0
    env = gym.make(gym_id, cfg=cfg)
    u = env.unwrapped
    env.reset()
    dev, N = u.device, u.num_envs
    ids = torch.arange(N, device=dev)
    origins = u.scene.env_origins
    tag = f"[{task}]"

    sep = (u.hole_pos[:, :2] - (u.object.data.root_pos_w - origins)[:, :2]).norm(dim=-1)
    print(f"{tag} fixture-to-tool spawn distance: min {sep.min():.3f} mean {sep.mean():.3f} m", flush=True)

    axis = "xyz".index(spec.shift_axes[0])
    shift = 3.0 * spec.clearance
    offset = torch.zeros(N, 3, device=dev)
    offset[n_grp:2 * n_grp, axis] = shift
    offset[2 * n_grp:, 2] = 0.25
    groups = {"nominal": slice(0, n_grp), "shifted": slice(n_grp, 2 * n_grp), "air": slice(2 * n_grp, N)}
    hole_q = u.hole_quat_wxyz.clone()
    hole_p = u.hole_pos + origins

    def place(pose):
        pos, rot = pose
        pos_t = torch.tensor(pos, dtype=torch.float32, device=dev).expand(N, 3) + offset
        quat_t = quat_from_matrix(torch.tensor(rot, dtype=torch.float32, device=dev)).expand(N, 4)
        w_pos, w_quat = hole_p + quat_apply(hole_q, pos_t), quat_mul(hole_q, quat_t)
        u.object.write_root_pose_to_sim(torch.cat([w_pos, w_quat], dim=-1), env_ids=ids)
        u.object.write_root_velocity_to_sim(torch.zeros(N, 6, device=dev), env_ids=ids)
        return w_pos, w_quat

    def step(k):
        for _ in range(k):
            u.scene.write_data_to_sim()
            u.sim.step(render=False)
            u.scene.update(u.physics_dt)

    body_d = (u.robot.data.body_pos_w - hole_p.unsqueeze(1)).norm(dim=-1).min()
    print(f"{tag} closest robot body origin to a fixture origin: {body_d:.3f} m", flush=True)

    tip_x = min(float(c[0] - s[0] / 2) for s, c, _ in spec.tool_boxes)  # tool boxes are axis-aligned in the tool frame
    tip = torch.tensor([tip_x, 0.0, 0.0], device=dev).expand(N, 3)
    path = spec.sweep(args.num_poses)
    lat = np.zeros((len(path), N)); rot = np.zeros_like(lat)
    for i, pose in enumerate(path):
        w_pos, w_quat = place(pose)
        step(args.substeps)
        # Displacement of the working end (not the grip centre: a push at the tip mostly rotates the tool).
        d = (u.object.data.root_pos_w + quat_apply(u.object.data.root_quat_w, tip)) - (w_pos + quat_apply(w_quat, tip))
        lat[i] = d[:, :2].norm(dim=-1).cpu().numpy() * 1e3  # horizontal: gravity-free
        rot[i] = ang_deg(u.object.data.root_quat_w, w_quat).cpu().numpy()
    print(f"{tag} {len(path)} poses, {args.substeps} physics steps each; shifted group: {shift * 1e3:.1f} mm in {'xyz'[axis]}")
    for name, sl in groups.items():
        print(f"{tag}   {name:8s} tip horizontal disp max {lat[:, sl].max():7.3f} mean {lat[:, sl].mean():7.3f} mm, rot max {rot[:, sl].max():6.3f} deg")
    # Per-pose medians over the envs of a group: robust to the odd env where the robot's rest pose is in the way.
    for name, sl in groups.items():
        print(f"{tag}   {name:8s} median tip horizontal disp per pose (mm): " + " ".join(f"{v:.1f}" for v in np.median(lat[:, sl], axis=1)))
    pushed = np.median(lat[:, groups["shifted"]], axis=1) > 0.3
    print(f"{tag}   shifted pushed > 0.3 mm (median) at {int(pushed.sum())}/{len(path)} poses (last pose: {bool(pushed[-1])})")

    w_pos, w_quat = place(path[-1])
    step(120)
    sl = groups["nominal"]
    d = (u.object.data.root_pos_w - w_pos).norm(dim=-1)[sl] * 1e3  # grip centre, where the goal keypoints are
    r = ang_deg(u.object.data.root_quat_w, w_quat)[sl]
    print(f"{tag} released at the final pose: after 1 s moved {d.mean():.1f} mm, rotated {r.mean():.1f} deg "
          f"(retract is {'on' if cfg.precise_assembly.enable_retract else 'off'}; needs ~< 5 mm at the keypoints)", flush=True)
    env.close()


check(args.task)
app.close()
