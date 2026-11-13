"""Step the SimToolReal env with random actions and report NaNs / reward stats (no RL)."""

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="UW-FrankaLeap-SimToolReal-Direct-v0")
parser.add_argument("--steps", type=int, default=30)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401
import uwlab_tasks  # noqa: F401
from uwlab_tasks.utils.hydra import hydra_task_config


def report(tag, t):
    t = t.float()
    bad = (~torch.isfinite(t)).any(dim=0)
    print(f"[dbg] {tag}: shape={tuple(t.shape)} nonfinite_cols={bad.nonzero().flatten().tolist()} "
          f"absmax={t[torch.isfinite(t)].abs().max().item() if torch.isfinite(t).any() else 'nan'}", flush=True)


@hydra_task_config(args_cli.task, "rl_games_sapg_cfg_entry_point")
def main(env_cfg, agent_cfg):
    env = gym.make(args_cli.task, cfg=env_cfg)
    obs, _ = env.reset()
    u = env.unwrapped
    names = u.robot.joint_names
    lo, hi = u._joint_lower, u._joint_upper
    for j, n in enumerate(names):
        print(f"[dbg] joint {j} {n} lo={lo[j].item():.3f} hi={hi[j].item():.3f} q0={u.robot.data.joint_pos[0, j].item():.3f}", flush=True)
    org = u.scene.env_origins
    palm = u.robot.data.body_pos_w[:, u._palm_body_id] - org
    ft = u.robot.data.body_pos_w[:, u._fingertip_body_ids] - org.unsqueeze(1)
    objp = u.object.data.root_pos_w - org
    goal = u.goal_viz.data.root_pos_w - org
    base = u.robot.data.root_pos_w - org
    for e in range(4):
        print(f"[dbg] env{e} base={base[e].tolist()} palm={palm[e].tolist()} obj={objp[e].tolist()} goal={goal[e].tolist()} "
              f"ft_mean={ft[e].mean(0).tolist()} ft_obj_dist={(ft[e]-objp[e]).norm(dim=-1).tolist()}", flush=True)
    print(f"[dbg] palm-obj dist mean={(palm-objp).norm(dim=-1).mean().item():.3f} goal-obj dist mean={(goal-objp).norm(dim=-1).mean().item():.3f} "
          f"obj z range=({objp[:,2].min().item():.3f},{objp[:,2].max().item():.3f}) goal z range=({goal[:,2].min().item():.3f},{goal[:,2].max().item():.3f})", flush=True)
    for k, v in obs.items():
        report(f"reset obs[{k}]", v)
    for i in range(args_cli.steps):
        a = torch.rand(env.unwrapped.num_envs, env.unwrapped.cfg.action_space, device=env.unwrapped.device) * 2 - 1
        obs, rew, term, trunc, info = env.step(a)
        if i % 5 == 0 or not torch.isfinite(rew).all() or any(not torch.isfinite(v).all() for v in obs.values()):
            for k, v in obs.items():
                report(f"step{i} obs[{k}]", v)
            print(f"[dbg] step{i} rew mean={rew.mean().item():.4f} finite={torch.isfinite(rew).all().item()} "
                  f"term={term.sum().item()} trunc={trunc.sum().item()}", flush=True)
    env.close()


main()
simulation_app.close()
