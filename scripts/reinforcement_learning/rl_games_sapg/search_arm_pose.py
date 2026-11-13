"""CEM search (in sim) for a Franka arm pose with the palm above the object and fingers pointing down."""

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="UW-FrankaLeap-SimToolReal-Direct-v0")
parser.add_argument("--iters", type=int, default=12)
parser.add_argument("--target", type=float, nargs=3, default=[0.0, 0.0, 0.85], help="palm target (env frame)")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym
import torch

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
    q_hand = u.robot.data.default_joint_pos[:, u._hand_joint_ids].clone()
    target = torch.tensor(args_cli.target, device=dev)
    down = torch.tensor([0.0, 0.0, -1.0], device=dev)
    mean = u.robot.data.default_joint_pos[0, arm_ids].clone()
    std = torch.full_like(mean, 0.4)

    def evaluate(q_arm):
        q = u.robot.data.default_joint_pos.clone()
        q[:, arm_ids] = q_arm
        q[:, u._hand_joint_ids] = q_hand
        u.robot.write_joint_state_to_sim(q, torch.zeros_like(q))
        u.robot.set_joint_position_target(q)
        u.scene.write_data_to_sim()
        u.sim.step(render=False)
        u.scene.update(dt=u.physics_dt)
        palm = u.robot.data.body_pos_w[:, palm_id] - org
        ft = u.robot.data.body_pos_w[:, ft_ids] - org.unsqueeze(1)
        d = ft.mean(1) - palm
        d = d / d.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        cost = (palm - target).norm(dim=-1) + 1.0 * (d - down).norm(dim=-1) + 5.0 * (0.58 - ft[..., 2]).clamp(min=0).sum(-1)
        return cost, palm, d, ft

    best = (1e9, None)
    for it in range(args_cli.iters):
        q = (mean + std * torch.randn(n, 7, device=dev)).clamp(lo, hi)
        q[0] = mean
        cost, palm, d, ft = evaluate(q)
        idx = cost.argsort()[: max(4, n // 10)]
        mean, std = q[idx].mean(0), q[idx].std(0).clamp(min=0.02)
        if cost[idx[0]] < best[0]:
            best = (cost[idx[0]].item(), q[idx[0]].clone(), palm[idx[0]].tolist(), d[idx[0]].tolist(), ft[idx[0], :, 2].tolist())
        print(f"[srch] iter {it} best_cost={cost[idx[0]].item():.3f} mean_cost={cost[idx].mean().item():.3f}", flush=True)
    print(f"[srch] BEST cost={best[0]:.3f} q={[round(x, 4) for x in best[1].tolist()]} palm={best[2]} dir={best[3]} ft_z={best[4]}", flush=True)
    env.close()


main()
simulation_app.close()
