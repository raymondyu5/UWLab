"""CEM search (in sim) for a Franka arm pose whose closed-hand grasp pocket sits at the object, with the open fingers clear of the table.

Unlike search_arm_pose.py there is no fingers-down constraint: the pocket (where the closed pads meet, measured with
scripted_grasp_test.py) is ~6 cm from the palm origin, so the palm itself has to be next to the object (side-on approach).
"""

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="UW-FrankaLeap-Play2Perfect-Play-Direct-v0")
parser.add_argument("--iters", type=int, default=25)
parser.add_argument("--target", type=float, nargs=3, default=[0.0, 0.0, 0.58], help="pocket target (env frame)")
parser.add_argument("--pocket", type=float, nargs=3, default=[0.025, 0.029, 0.058], help="closed-pad centroid in the palm frame")
parser.add_argument("--clear_z", type=float, default=0.56, help="min z of open fingertip pads and palm origin (table top is 0.53)")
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
    env = gym.make(args_cli.task, cfg=env_cfg)
    env.reset()
    u = env.unwrapped
    n, dev = u.num_envs, u.device
    org = u.scene.env_origins
    arm_ids, palm_id, ft_ids = u._arm_joint_ids, u._palm_body_id, u._fingertip_body_ids
    lo, hi = u._joint_lower[arm_ids], u._joint_upper[arm_ids]
    q_hand = u.robot.data.default_joint_pos[:, u._hand_joint_ids].clone()  # open
    target = torch.tensor(args_cli.target, device=dev)
    pocket = torch.tensor(args_cli.pocket, device=dev)
    off = torch.as_tensor(u.cfg.robot.fingertip_offset, device=dev, dtype=torch.float32)
    mean = u.robot.data.default_joint_pos[0, arm_ids].clone()
    std = torch.full_like(mean, 0.5)

    def evaluate(q_arm):
        q = u.robot.data.default_joint_pos.clone()
        q[:, arm_ids] = q_arm
        q[:, u._hand_joint_ids] = q_hand
        u.robot.write_joint_state_to_sim(q, torch.zeros_like(q))
        u.robot.set_joint_position_target(q)
        u.scene.write_data_to_sim()
        u.sim.step(render=False)
        u.scene.update(dt=u.physics_dt)
        palm = u.robot.data.body_pos_w[:, palm_id]
        palm_q = u.robot.data.body_quat_w[:, palm_id]
        pk = palm + quat_apply(palm_q, pocket.expand(n, 3)) - org
        ft_w = u.robot.data.body_pos_w[:, ft_ids]
        ft_q = u.robot.data.body_quat_w[:, ft_ids]
        pads = ft_w + quat_apply(ft_q.reshape(-1, 4), off.expand(n, len(ft_ids), 3).reshape(-1, 3)).reshape(n, -1, 3)
        pads_z = pads[..., 2] - org[:, 2:3]
        palm_z = palm[:, 2] - org[:, 2]
        cost = (pk - target).norm(dim=-1)
        cost = cost + 5.0 * (args_cli.clear_z - pads_z).clamp(min=0).sum(-1) + 5.0 * (args_cli.clear_z - palm_z).clamp(min=0)
        cost = cost + 0.02 * (q_arm - u.robot.data.default_joint_pos[:, arm_ids]).abs().sum(-1)  # stay near the nominal pose
        return cost, pk, palm - org, pads_z, palm_q

    best = (1e9, None)
    for it in range(args_cli.iters):
        q = (mean + std * torch.randn(n, 7, device=dev)).clamp(lo, hi)
        q[0] = mean
        cost, pk, palm, pads_z, palm_q = evaluate(q)
        idx = cost.argsort()[: max(4, n // 10)]
        mean, std = q[idx].mean(0), q[idx].std(0).clamp(min=0.02)
        if cost[idx[0]] < best[0]:
            best = (cost[idx[0]].item(), q[idx[0]].clone(), pk[idx[0]].tolist(), palm[idx[0]].tolist(), pads_z[idx[0]].tolist(), palm_q[idx[0]].tolist())
        print(f"[psrch] iter {it} best_cost={cost[idx[0]].item():.3f} mean_cost={cost[idx].mean().item():.3f}", flush=True)
    print(f"[psrch] BEST cost={best[0]:.3f} q={[round(x, 4) for x in best[1].tolist()]} pocket={best[2]} palm={best[3]} pads_z={best[4]} palm_quat_wxyz={best[5]}", flush=True)
    env.close()


main()
simulation_app.close()
