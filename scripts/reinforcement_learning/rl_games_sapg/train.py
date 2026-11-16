# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Train an RL agent with the vendored SAPG rl_games fork (uwlab_rl.rl_games_sapg).

Example (24576 envs, SAPG block size 4096):
    ./uwlab.sh -p scripts/reinforcement_learning/rl_games_sapg/train.py \
        --task UW-FrankaLeap-SimToolReal-Direct-v0 --agent rl_games_sapg_cfg_entry_point --headless \
        env.scene.num_envs=24576 agent.params.config.expl_coef_block_size=4096
"""

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Train an RL agent with SAPG (vendored rl_games).")
parser.add_argument("--task", type=str, default="UW-FrankaLeap-SimToolReal-Direct-v0", help="Name of the task.")
parser.add_argument("--agent", type=str, default="rl_games_sapg_cfg_entry_point", help="Agent cfg entry point.")
parser.add_argument("--num_envs", type=int, default=None, help="Override env.scene.num_envs.")
parser.add_argument("--seed", type=int, default=None, help="Override agent seed.")
parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint to resume from.")
parser.add_argument("--checkpoint_load_mode", type=str, choices=("resume", "weights"), default="resume",
                    help="resume restores optimizer/rollout/env state; weights starts fresh from the model weights (finetuning).")
parser.add_argument("--max_iterations", type=int, default=None, help="Override max epochs.")
parser.add_argument("--wandb_activate", action="store_true", default=False, help="Log to Weights & Biases.")
parser.add_argument("--wandb_project", type=str, default=None)
parser.add_argument("--wandb_entity", type=str, default=None)
parser.add_argument("--wandb_name", type=str, default=None)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

# Hydra only sees the key=value overrides.
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import math
import os
from datetime import datetime

import gymnasium as gym

from isaaclab.utils.io import dump_yaml

import isaaclab_tasks  # noqa: F401
import uwlab_tasks  # noqa: F401
from uwlab_rl.rl_games_sapg.glue import EnvStatsAlgoObserver, MultiObserver, register_rlgames_env
from uwlab_rl.rl_games_sapg.torch_runner import Runner
from uwlab_tasks.utils.hydra import hydra_task_config


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg: dict):
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
        agent_cfg["params"]["config"]["device"] = args_cli.device
        agent_cfg["params"]["config"]["device_name"] = args_cli.device
    if args_cli.seed is not None:
        agent_cfg["params"]["seed"] = args_cli.seed
    if args_cli.max_iterations is not None:
        agent_cfg["params"]["config"]["max_epochs"] = args_cli.max_iterations
    env_cfg.seed = agent_cfg["params"]["seed"]

    # SAPG needs num_envs divisible by the exploration block size.
    block = agent_cfg["params"]["config"].get("expl_coef_block_size", None)
    if block is not None and env_cfg.scene.num_envs % int(block) != 0:
        raise ValueError(f"num_envs={env_cfg.scene.num_envs} must be a multiple of expl_coef_block_size={block}")

    config_name = agent_cfg["params"]["config"]["name"]
    log_root_path = os.path.abspath(os.path.join("logs", "rl_games_sapg", config_name))
    # SAPG parses the leading "<int>_" of the experiment name as the policy index.
    log_dir = "0_" + datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    agent_cfg["params"]["config"]["train_dir"] = log_root_path
    agent_cfg["params"]["config"]["full_experiment_name"] = log_dir
    agent_cfg["params"]["config"]["num_actors"] = env_cfg.scene.num_envs
    print(f"[INFO] Logging experiment in directory: {os.path.join(log_root_path, log_dir)}")
    dump_yaml(os.path.join(log_root_path, log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_root_path, log_dir, "params", "agent.yaml"), agent_cfg)
    env_cfg.log_dir = os.path.join(log_root_path, log_dir)

    rl_device = agent_cfg["params"]["config"]["device"]
    clip_obs = float(agent_cfg["params"]["env"].get("clip_observations", math.inf))
    clip_actions = float(agent_cfg["params"]["env"].get("clip_actions", math.inf))

    env = gym.make(args_cli.task, cfg=env_cfg)
    register_rlgames_env(env, rl_device=rl_device, clip_obs=clip_obs, clip_actions=clip_actions)

    if args_cli.checkpoint is not None and args_cli.checkpoint_load_mode == "resume":
        agent_cfg["params"]["load_checkpoint"] = True
        agent_cfg["params"]["load_path"] = args_cli.checkpoint

    if args_cli.wandb_activate:
        import wandb

        wandb.init(
            project=args_cli.wandb_project or config_name,
            entity=args_cli.wandb_entity,
            name=args_cli.wandb_name or f"{config_name}_{log_dir}",
            sync_tensorboard=True,
            config={"env_cfg": env_cfg.to_dict(), "agent_cfg": agent_cfg},
        )

    runner = Runner(MultiObserver([EnvStatsAlgoObserver()]))
    runner.load(agent_cfg)
    runner.reset()
    run_args = {"train": True, "play": False}
    if args_cli.checkpoint is not None:
        run_args["checkpoint"] = args_cli.checkpoint
        run_args["checkpoint_load_mode"] = args_cli.checkpoint_load_mode
    runner.run(run_args)
    env.close()


if __name__ == "__main__":
    main()
    # Kit shutdown can hang; exit hard once training is done.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
