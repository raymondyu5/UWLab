"""Record videos of the released play policy with its hand projected onto saved synergy bases.

Reads bases.pt written by eigengrasp_projection_eval.py (offset + named bases). For each requested basis
("none" = unmodified expert) it resets, rolls out deterministically and records one env (default: the SAPG leader block) from a TiledCamera.
Same env count/seed for every config, so the filmed env starts from the same object and goal each time.
Run with numpy 1.x on PYTHONPATH (see docs/claude/implementations/play2perfect-kuka-sharpa.md section 6).
"""

import argparse
import math
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="UW-KukaSharpa-Play2Perfect-Play-Direct-v0")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--bases", type=str, required=True, help="bases.pt from eigengrasp_projection_eval.py")
parser.add_argument("--configs", type=str, nargs="+", default=["none", "anatomical_14", "synergy_k8", "synergy_k5"])
parser.add_argument("--steps", type=int, default=900)
parser.add_argument("--env_idx", type=int, default=-1, help="env to film; -1 = last env (SAPG leader block)")
parser.add_argument("--eval_tol", type=float, default=0.01)
parser.add_argument("--cam_eye", type=float, nargs=3, default=(0.5, -1.5, 1.2))
parser.add_argument("--cam_target", type=float, nargs=3, default=(0.0, 0.4, 0.5))
parser.add_argument("--width", type=int, default=960)
parser.add_argument("--height", type=int, default=540)
parser.add_argument("--out_dir", type=str, default="logs/eigengrasp_videos")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
args_cli.enable_cameras = True
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym
import imageio
import torch

import isaaclab.sim as sim_utils
import isaaclab_tasks  # noqa: F401
import uwlab_tasks  # noqa: F401
from isaaclab.sensors import TiledCameraCfg
from isaaclab.utils.math import quat_from_matrix
from uwlab_rl.rl_games_sapg.glue import EnvStatsAlgoObserver, MultiObserver, register_rlgames_env
from uwlab_rl.rl_games_sapg.torch_runner import Runner
from uwlab_tasks.direct.play2perfect_kuka.utils import eigengrasps as eg
from uwlab_tasks.utils.hydra import hydra_task_config

HAND = slice(7, 29)


@hydra_task_config(args_cli.task, "rl_games_sapg_cfg_entry_point")
def main(env_cfg, agent_cfg):
    cfgp = agent_cfg["params"]["config"]
    cfgp["num_actors"] = env_cfg.scene.num_envs
    cfgp["full_experiment_name"] = "0_eigengrasp_video"
    cfgp["train_dir"] = "/tmp/eigengrasp_video"
    env_cfg.termination.eval_success_tolerance = args_cli.eval_tol
    eye = torch.tensor(args_cli.cam_eye); tgt = torch.tensor(args_cli.cam_target)
    f = (tgt - eye) / (tgt - eye).norm()
    y = torch.linalg.cross(torch.tensor([0.0, 0.0, 1.0]), f); y = y / y.norm()
    z = torch.linalg.cross(f, y)
    rot = tuple(quat_from_matrix(torch.stack([f, y, z], dim=1)).tolist())
    env_cfg.sim.render.rendering_mode = "balanced"
    env_cfg.sim.render.antialiasing_mode = "FXAA"
    env_cfg.scene.video_cam = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/VideoCam", update_period=0.0, height=args_cli.height, width=args_cli.width, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=20.955, clipping_range=(0.05, 20.0)),
        offset=TiledCameraCfg.OffsetCfg(pos=tuple(args_cli.cam_eye), rot=rot, convention="world"))

    env = gym.make(args_cli.task, cfg=env_cfg)
    register_rlgames_env(env, rl_device=cfgp["device"], clip_obs=float(agent_cfg["params"]["env"].get("clip_observations", math.inf)),
                         clip_actions=float(agent_cfg["params"]["env"].get("clip_actions", math.inf)))
    runner = Runner(MultiObserver([EnvStatsAlgoObserver()]))
    runner.load(agent_cfg)
    player = runner.create_player()
    player.restore(args_cli.checkpoint)
    player.has_batch_dimension = True
    u = env.unwrapped
    saved = torch.load(args_cli.bases)
    offset = saved["offset"].to(u.device)
    os.makedirs(args_cli.out_dir, exist_ok=True)
    e = args_cli.env_idx % u.num_envs

    for name in args_cli.configs:
        basis = None if name == "none" else saved["bases"][name].to(u.device)
        torch.manual_seed(0)
        player.reset()
        obs = player.env_reset(player.env)
        frames, goals = [], 0
        for t in range(args_cli.steps):
            act = player.get_action(obs, is_deterministic=True)
            if basis is not None:
                act = act.clone()
                act[:, HAND] = eg.project_hand_actions(act[:, HAND], basis, offset)
            obs, rew, done, info = player.env_step(player.env, act)
            goals += int(u._is_success[e].item())
            if done.any() and player.is_rnn:
                for s in player.states:
                    s[:, done.nonzero().squeeze(-1), :] = 0.0
            frames.append(u.scene["video_cam"].data.output["rgb"][e, ..., :3].cpu().numpy().copy())
        out = os.path.join(args_cli.out_dir, f"{name}.mp4")
        imageio.mimsave(out, frames, fps=60)
        print(f"[egv] {name}: env{e} goals {goals} in {args_cli.steps} steps -> {out}", flush=True)
    env.close()


main()
simulation_app.close()
