"""Command constant full-scale arm actions and report how far the joints and palm actually move (arm gain check)."""

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="UW-FrankaLeap-Play2Perfect-Play-Direct-v0")
parser.add_argument("--steps", type=int, default=60)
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
    env_cfg.domain_randomization.use_action_delay = False
    env = gym.make(args_cli.task, cfg=env_cfg)
    env.reset()
    u = env.unwrapped
    arm_ids = u._arm_joint_ids
    palm = u._palm_body_id
    for j in range(7):
        env.reset()
        q0 = u.robot.data.joint_pos[:, arm_ids].clone()
        p0 = u.robot.data.body_pos_w[:, palm].clone()
        act = torch.zeros(u.num_envs, 23, device=u.device)
        act[:, j] = 1.0
        for _ in range(args_cli.steps):
            env.step(act)
        dq = (u.robot.data.joint_pos[:, arm_ids] - q0)[:, j].mean().item()
        tgt = (u._cur_targets[:, arm_ids] - q0)[:, j].mean().item()
        dp = (u.robot.data.body_pos_w[:, palm] - p0).norm(dim=-1).mean().item()
        print(f"[trk] joint {j}: target_delta={tgt:.3f} actual_delta={dq:.3f} palm_moved={dp:.3f} m in {args_cli.steps} steps", flush=True)
    env.close()


main()
simulation_app.close()
