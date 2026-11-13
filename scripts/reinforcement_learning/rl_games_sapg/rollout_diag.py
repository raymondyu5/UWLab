"""Roll out a trained SimToolReal SAPG checkpoint and print behaviour diagnostics (no training).

Use few envs with a small SAPG block (e.g. env.scene.num_envs=24 expl_coef_block_size=4 -> 6 blocks).
"""

import argparse
import math
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="UW-FrankaLeap-SimToolReal-Direct-v0")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--steps", type=int, default=600)
parser.add_argument("--deterministic", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401
import uwlab_tasks  # noqa: F401
from uwlab_rl.rl_games_sapg.glue import MultiObserver, EnvStatsAlgoObserver, register_rlgames_env
from uwlab_rl.rl_games_sapg.torch_runner import Runner
from uwlab_tasks.utils.hydra import hydra_task_config


@hydra_task_config(args_cli.task, "rl_games_sapg_cfg_entry_point")
def main(env_cfg, agent_cfg):
    cfgp = agent_cfg["params"]["config"]
    cfgp["num_actors"] = env_cfg.scene.num_envs
    cfgp["full_experiment_name"] = "0_rollout_diag"
    cfgp["train_dir"] = "/tmp/rollout_diag"
    env = gym.make(args_cli.task, cfg=env_cfg)
    register_rlgames_env(env, rl_device=cfgp["device"], clip_obs=float(agent_cfg["params"]["env"].get("clip_observations", math.inf)),
                         clip_actions=float(agent_cfg["params"]["env"].get("clip_actions", math.inf)))
    runner = Runner(MultiObserver([EnvStatsAlgoObserver()]))
    runner.load(agent_cfg)
    player = runner.create_player()
    player.restore(args_cli.checkpoint)
    player.has_batch_dimension = True  # vecenv obs are already (N, D)
    player.reset()
    u = env.unwrapped
    obs = player.env_reset(player.env)
    n = u.num_envs
    max_lift = torch.zeros(n, device=u.device)
    min_ft = torch.full((n,), 9.0, device=u.device)
    for t in range(args_cli.steps):
        act = player.get_action(obs, is_deterministic=args_cli.deterministic)
        obs, rew, done, info = player.env_step(player.env, act)
        org = u.scene.env_origins
        objz = u.object.data.root_pos_w[:, 2] - org[:, 2]
        lift = objz - u._object_init_z
        max_lift = torch.maximum(max_lift, lift)
        ftd = u._curr_fingertip_distances  # (N, 4)
        min_ft = torch.minimum(min_ft, ftd.mean(-1))
        if t % 40 == 0 or t == args_cli.steps - 1:
            q = u.robot.data.joint_pos[:, u._hand_joint_ids]
            qn = (q - u._joint_lower[u._hand_joint_ids]) / (u._joint_upper[u._hand_joint_ids] - u._joint_lower[u._hand_joint_ids])
            palm = u.robot.data.body_pos_w[:, u._palm_body_id] - org
            objp = u.object.data.root_pos_w - org
            tr = {k: int(v.sum().item()) for k, v in getattr(u, "_termination_reasons", {}).items()}
            print(f"[roll] t={t:3d} ft_dist_mean={ftd.mean().item():.3f} ft_dist_min={ftd.min(-1).values.mean().item():.3f} "
                  f"palm_obj={(palm-objp).norm(dim=-1).mean().item():.3f} palm_z={palm[:,2].mean().item():.3f} obj_z={objz.mean().item():.3f} "
                  f"lift_mean={lift.mean().item():.3f} lifted={int(u._lifted_object.sum().item())}/{n} hand_close_mean={qn.mean().item():.2f} "
                  f"arm_vel={u.robot.data.joint_vel[:, u._arm_joint_ids].abs().mean().item():.3f} term={tr}", flush=True)
    print(f"[roll] SUMMARY max_lift per env: {[round(x,3) for x in max_lift.tolist()]}", flush=True)
    print(f"[roll] SUMMARY min mean-fingertip dist per env: {[round(x,3) for x in min_ft.tolist()]}", flush=True)
    env.close()


main()
simulation_app.close()
