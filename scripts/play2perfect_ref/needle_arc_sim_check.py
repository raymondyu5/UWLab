"""Physics check of the curved-needle arc task: is the nominal stitch path collision-free in sim, and do the slots constrain it?

For each stitch angle the needle is teleported (zero velocity) to a pose and physics is stepped a few times; a pose that
penetrates the pad gets pushed out by the solver, a free pose only falls under gravity. Three groups of envs:
  nominal : the goal path itself
  shifted : the goal path moved sideways by --shift_mm along the pad's y (deeper than the slot clearance; must collide)
  air     : the goal path lifted 0.25 m (no pad there; the free-fall baseline)
Then a release test: the needle is left alone at mid-stitch and at the final pose for 1 s.

    ./uwlab.sh -p scripts/play2perfect_ref/needle_arc_sim_check.py --headless
"""
import argparse

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--per_group", type=int, default=4)
p.add_argument("--num_angles", type=int, default=41)
p.add_argument("--substeps", type=int, default=2, help="physics steps (1/120 s) after each teleport")
p.add_argument("--shift_mm", type=float, default=3.0)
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
from uwlab_tasks.direct.play2perfect_kuka_assembly.evaluation.problems.needle_arc import geometry as g

TASK = "UW-KukaSharpa-Play2Perfect-NeedleArc-Direct-v0"
n_grp = args.per_group
cfg = load_cfg_from_registry(TASK, "env_cfg_entry_point")
cfg.scene.num_envs = 3 * n_grp
cfg.seed = 0
env = gym.make(TASK, cfg=cfg)
u = env.unwrapped
env.reset()
dev = u.device
N = u.num_envs
ids = torch.arange(N, device=dev)
origins = u.scene.env_origins

# Spawn separation actually achieved by the reset (cfg.precise_assembly.hole_min_object_distance).
obj_xy = (u.object.data.root_pos_w - origins)[:, :2]
sep = (u.hole_pos[:, :2] - obj_xy).norm(dim=-1)
print(f"[check] pad-to-needle spawn distance: min {sep.min():.3f} mean {sep.mean():.3f} m "
      f"(requested >= {cfg.precise_assembly.hole_min_object_distance})", flush=True)

# Per-env offset of the commanded path, in the pad frame.
offset = torch.zeros(N, 3, device=dev)
offset[n_grp:2 * n_grp, 1] = args.shift_mm / 1000.0
offset[2 * n_grp:, 2] = 0.25
groups = {"nominal": slice(0, n_grp), "shifted": slice(n_grp, 2 * n_grp), "air": slice(2 * n_grp, N)}
hole_q = u.hole_quat_wxyz.clone()
hole_p = u.hole_pos + origins


def place(phi: float) -> tuple[torch.Tensor, torch.Tensor]:
    pos, rot = g.object_pose_in_pad(phi)
    pos_t = torch.tensor(pos, dtype=torch.float32, device=dev).expand(N, 3) + offset
    quat_t = quat_from_matrix(torch.tensor(rot, dtype=torch.float32, device=dev)).expand(N, 4)
    w_pos, w_quat = hole_p + quat_apply(hole_q, pos_t), quat_mul(hole_q, quat_t)
    u.object.write_root_pose_to_sim(torch.cat([w_pos, w_quat], dim=-1), env_ids=ids)
    u.object.write_root_velocity_to_sim(torch.zeros(N, 6, device=dev), env_ids=ids)
    return w_pos, w_quat


def step(k: int) -> None:
    for _ in range(k):
        u.scene.write_data_to_sim()
        u.sim.step(render=False)
        u.scene.update(u.physics_dt)


def ang_deg(q0: torch.Tensor, q1: torch.Tensor) -> torch.Tensor:
    return torch.rad2deg(2.0 * torch.acos((q0 * q1).sum(-1).abs().clamp(max=1.0)))


# Robot bodies near the test volume would corrupt the test; report the closest one.
body_d = (u.robot.data.body_pos_w - hole_p.unsqueeze(1)).norm(dim=-1).min()
print(f"[check] closest robot body origin to a pad origin: {body_d:.3f} m", flush=True)

phis = np.linspace(g.PHI_PRE, g.PHI_FINAL, args.num_angles)
disp = np.zeros((len(phis), N)); rot = np.zeros_like(disp); speed = np.zeros_like(disp); lat = np.zeros_like(disp)
for i, phi in enumerate(phis):
    w_pos, w_quat = place(float(phi))
    step(args.substeps)
    disp[i] = (u.object.data.root_pos_w - w_pos).norm(dim=-1).cpu().numpy() * 1e3
    lat[i] = (u.object.data.root_pos_w - w_pos)[:, :2].norm(dim=-1).cpu().numpy() * 1e3  # horizontal: gravity-free
    rot[i] = ang_deg(u.object.data.root_quat_w, w_quat).cpu().numpy()
    speed[i] = u.object.data.root_lin_vel_w.norm(dim=-1).cpu().numpy()

t = args.substeps * u.physics_dt
print(f"[check] {len(phis)} stitch angles, {args.substeps} physics steps after each teleport "
      f"(free fall: {0.5 * 9.81 * t * t * 1e3:.2f} mm, {9.81 * t:.3f} m/s)")
print("[check] group     max disp mm   mean disp mm   max horiz mm   mean horiz mm   max rot deg   max speed m/s")
for name, sl in groups.items():
    print(f"[check] {name:8s}  {disp[:, sl].max():11.3f}   {disp[:, sl].mean():12.3f}   {lat[:, sl].max():12.3f}   {lat[:, sl].mean():13.3f}   {rot[:, sl].max():11.3f}   {speed[:, sl].max():13.3f}")
in_plate = (phis >= g.PHI_IN)  # tip at or past the entry slot
print(f"[check] nominal, tip inside the pad only: max disp {disp[in_plate][:, groups['nominal']].max():.3f} mm, "
      f"max rot {rot[in_plate][:, groups['nominal']].max():.3f} deg")
pushed = lat[:, groups["shifted"]].min(axis=1) > 0.5  # every shifted env pushed sideways by > 0.5 mm
print(f"[check] shifted: pushed sideways > 0.5 mm at {int(pushed[in_plate].sum())}/{int(in_plate.sum())} in-pad angles "
      f"and {int(pushed[~in_plate].sum())}/{int((~in_plate).sum())} pre-entry angles; "
      f"nominal max horizontal disp in pad {lat[in_plate][:, groups['nominal']].max():.3f} mm")

print("[check] shifted, mean horizontal disp (mm) per stitch angle (deg):")
print("[check]   " + "  ".join(f"{np.degrees(a):.0f}:{v:.1f}" for a, v in zip(phis, lat[:, groups["shifted"]].mean(axis=1))))

# Release test (nominal group only matters): leave the needle alone for 1 s.
for label, phi in (("mid-stitch", 0.5 * (g.PHI_IN + g.PHI_OUT)), ("final", g.PHI_FINAL)):
    w_pos, w_quat = place(float(phi))
    step(120)
    sl = groups["nominal"]
    d = (u.object.data.root_pos_w - w_pos).norm(dim=-1)[sl] * 1e3
    r = ang_deg(u.object.data.root_quat_w, w_quat)[sl]
    z_drop = (w_pos - u.object.data.root_pos_w)[sl, 2] * 1e3
    print(f"[check] released at {label}: after 1 s moved {d.mean():.1f} mm (z drop {z_drop.mean():.1f} mm), rotated {r.mean():.1f} deg")

env.close()
app.close()
