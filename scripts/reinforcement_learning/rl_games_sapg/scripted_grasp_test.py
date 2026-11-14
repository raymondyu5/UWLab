"""Policy-free grasp check: put each object between the open fingertips, close the hand with full-scale actions, then raise the arm.

Reports whether the object follows the palm (grasp physics + hand action mapping). Run small and local, or via sbatch.
"""

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="UW-FrankaLeap-Play2Perfect-Play-Direct-v0")
parser.add_argument("--close_sign", type=float, default=1.0, help="hand action sign that closes the hand")
parser.add_argument("--close_steps", type=int, default=60)
parser.add_argument("--lift_steps", type=int, default=90)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym
import torch
from isaaclab.utils.math import quat_apply

import isaaclab_tasks  # noqa: F401
import uwlab_tasks  # noqa: F401
from uwlab_tasks.utils.hydra import hydra_task_config


@hydra_task_config(args_cli.task, "rl_games_sapg_cfg_entry_point")
def main(env_cfg, agent_cfg):
    d = env_cfg.domain_randomization
    d.use_action_delay = False
    d.use_obs_delay = False
    d.force_prob_range = (0.0, 0.0)
    d.torque_prob_range = (0.0, 0.0)
    env = gym.make(args_cli.task, cfg=env_cfg)
    env.reset()
    u = env.unwrapped
    n, dev = u.num_envs, u.device
    org = u.scene.env_origins
    ids = torch.arange(n, device=dev)
    hand = u._hand_joint_ids
    lo, hi = u._joint_lower[hand], u._joint_upper[hand]

    def frac_closed():  # mean fraction of the hand joint range
        q = u.robot.data.joint_pos[:, hand]
        return ((q - lo) / (hi - lo)).mean().item()

    off = torch.as_tensor(u.cfg.robot.fingertip_offset, device=dev, dtype=torch.float32)

    def ft_centroid():  # centroid of the fingertip pad points (body + rotated offset)
        pos = u.robot.data.body_pos_w[:, u._fingertip_body_ids]
        rot = u.robot.data.body_quat_w[:, u._fingertip_body_ids]
        o = off.expand(n, len(u._fingertip_body_ids), 3)
        return (pos + quat_apply(rot.reshape(-1, 4), o.reshape(-1, 3)).reshape(n, -1, 3)).mean(1)

    zero = torch.zeros(n, 23, device=dev)
    for _ in range(20):  # settle with the hand open (action -close_sign on the hand)
        a = zero.clone(); a[:, 7:] = -args_cli.close_sign
        env.step(a)
    print(f"[grasp] open: hand_frac={frac_closed():.2f}", flush=True)

    # Phase 0: close the empty hand (object parked 2 m above) and record where the pads end up in the palm frame.
    park = torch.cat([u.scene.env_origins + torch.tensor([0.0, 0.0, 2.0], device=dev), torch.tensor([[1.0, 0, 0, 0]], device=dev).expand(n, 4)], dim=-1)
    for _ in range(args_cli.close_steps):
        a = zero.clone(); a[:, 7:] = args_cli.close_sign
        u.object.write_root_pose_to_sim(park, env_ids=ids)
        u.object.write_root_velocity_to_sim(torch.zeros(n, 6, device=dev), env_ids=ids)
        env.step(a)
    palm_pos = u.robot.data.body_pos_w[:, u._palm_body_id]
    palm_quat = u.robot.data.body_quat_w[:, u._palm_body_id]
    from isaaclab.utils.math import quat_apply_inverse
    closed_local = quat_apply_inverse(palm_quat, ft_centroid() - palm_pos)
    print(f"[grasp] closed pad centroid in palm frame: {closed_local.mean(0).tolist()}", flush=True)
    for _ in range(args_cli.close_steps):  # reopen
        a = zero.clone(); a[:, 7:] = -args_cli.close_sign
        u.object.write_root_pose_to_sim(park, env_ids=ids)
        u.object.write_root_velocity_to_sim(torch.zeros(n, 6, device=dev), env_ids=ids)
        env.step(a)

    # Teleport the object to where the closed pads meet (the grasp pocket), expressed from the palm pose.
    c = palm_pos + quat_apply(palm_quat, closed_local)
    pose = torch.cat([c + torch.tensor([0.0, 0.0, 0.0], device=dev), torch.tensor([[1.0, 0, 0, 0]], device=dev).expand(n, 4)], dim=-1)
    u.object.write_root_pose_to_sim(pose, env_ids=ids)
    u.object.write_root_velocity_to_sim(torch.zeros(n, 6, device=dev), env_ids=ids)
    a = zero.clone(); a[:, 7:] = -args_cli.close_sign
    env.step(a)
    obj0 = u.object.data.root_pos_w.clone()
    hold = torch.cat([obj0, torch.tensor([[1.0, 0, 0, 0]], device=dev).expand(n, 4)], dim=-1)
    for _ in range(args_cli.close_steps):  # hold the object in place while the hand closes
        a = zero.clone(); a[:, 7:] = args_cli.close_sign
        u.object.write_root_pose_to_sim(hold, env_ids=ids)
        u.object.write_root_velocity_to_sim(torch.zeros(n, 6, device=dev), env_ids=ids)
        env.step(a)
    for _ in range(15):  # release: gravity acts, the grasp alone must support the object
        a = zero.clone(); a[:, 7:] = args_cli.close_sign
        env.step(a)
    palm0 = u.robot.data.body_pos_w[:, u._palm_body_id].clone()
    obj1 = u.object.data.root_pos_w.clone()
    print(f"[grasp] closed: hand_frac={frac_closed():.2f} obj_drop={(obj0[:,2]-obj1[:,2]).mean().item():.3f} "
          f"obj_to_ft={(obj1 - ft_centroid()).norm(dim=-1).mean().item():.3f}", flush=True)
    for _ in range(args_cli.lift_steps):  # raise the arm: joint 2 (index 1) negative lifts a forward-reaching arm
        a = zero.clone(); a[:, 7:] = args_cli.close_sign; a[:, 1] = -1.0; a[:, 3] = 1.0
        env.step(a)
    palm1 = u.robot.data.body_pos_w[:, u._palm_body_id]
    obj2 = u.object.data.root_pos_w
    dpalm = (palm1 - palm0)
    dobj = (obj2 - obj1)
    follow = (dobj * dpalm).sum(-1) / (dpalm.norm(dim=-1) ** 2).clamp(min=1e-6)
    still_near = (obj2 - ft_centroid()).norm(dim=-1) < 0.08
    print(f"[grasp] lift: palm_moved={dpalm.norm(dim=-1).mean().item():.3f} obj_moved={dobj.norm(dim=-1).mean().item():.3f} "
          f"follow_ratio_mean={follow.mean().item():.2f} held={still_near.float().mean().item():.2f} ({int(still_near.sum())}/{n})", flush=True)
    print("[grasp] per-env follow:", [round(x, 2) for x in follow.tolist()], flush=True)
    env.close()


main()
simulation_app.close()
