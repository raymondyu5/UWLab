"""Roll out a SAPG checkpoint with UWLab's rl_games_sapg runner on the Kuka+Sharpa Play2Perfect task; print behaviour metrics.

Use few envs with a small SAPG block (e.g. env.scene.num_envs=24 agent.params.config.expl_coef_block_size=4 -> 6 blocks).
Only reads attributes shared by the SimToolReal and play2perfect envs, so it works for both.
"""

import argparse
import math
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="UW-KukaSharpa-Play2Perfect-Play-Direct-v0")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--steps", type=int, default=1500)
parser.add_argument("--deterministic", action="store_true")
parser.add_argument("--video", action="store_true", help="record an mp4 of the rollout (enables cameras)")
parser.add_argument("--video_length", type=int, default=600, help="frames (policy steps) to record")
parser.add_argument("--cam_eye", type=float, nargs=3, default=(0.5, -1.5, 1.2))
parser.add_argument("--cam_target", type=float, nargs=3, default=(0.0, 0.4, 0.5))
parser.add_argument("--render_mode", default="balanced")
parser.add_argument("--aa", default="FXAA")
parser.add_argument("--video_dir", type=str, default="logs/play_ckpt_videos")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
if args_cli.video:
    args_cli.enable_cameras = True
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym
import numpy as np
import torch


import isaaclab_tasks  # noqa: F401
import uwlab_tasks  # noqa: F401
from uwlab_rl.rl_games_sapg.glue import EnvStatsAlgoObserver, MultiObserver, register_rlgames_env
from uwlab_rl.rl_games_sapg.torch_runner import Runner
from uwlab_tasks.utils.hydra import hydra_task_config


@hydra_task_config(args_cli.task, "rl_games_sapg_cfg_entry_point")
def main(env_cfg, agent_cfg):
    cfgp = agent_cfg["params"]["config"]
    cfgp["num_actors"] = env_cfg.scene.num_envs
    cfgp["full_experiment_name"] = "0_play_ckpt_diag"
    cfgp["train_dir"] = "/tmp/play_ckpt_diag"
    if args_cli.video:
        # DirectRLEnv.render()/RecordVideo crash in the replicator RGB annotator here; use a TiledCamera in the scene.
        import isaaclab.sim as sim_utils
        from isaaclab.sensors import TiledCameraCfg
        from isaaclab.utils.math import quat_from_matrix
        eye = torch.tensor(args_cli.cam_eye); tgt = torch.tensor(args_cli.cam_target)
        f = (tgt - eye) / (tgt - eye).norm()
        y = torch.linalg.cross(torch.tensor([0.0, 0.0, 1.0]), f); y = y / y.norm()
        z = torch.linalg.cross(f, y)
        rot = tuple(quat_from_matrix(torch.stack([f, y, z], dim=1)).tolist())
        env_cfg.sim.render.rendering_mode = args_cli.render_mode  # task cfg uses performance + AA off (speckled video)
        env_cfg.sim.render.antialiasing_mode = args_cli.aa
        env_cfg.scene.video_cam = TiledCameraCfg(
            prim_path="{ENV_REGEX_NS}/VideoCam", update_period=0.0, height=720, width=1280, data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=20.955, clipping_range=(0.05, 20.0)),
            offset=TiledCameraCfg.OffsetCfg(pos=tuple(args_cli.cam_eye), rot=rot, convention="world"))
    env = gym.make(args_cli.task, cfg=env_cfg)
    frames = []
    register_rlgames_env(env, rl_device=cfgp["device"], clip_obs=float(agent_cfg["params"]["env"].get("clip_observations", math.inf)),
                         clip_actions=float(agent_cfg["params"]["env"].get("clip_actions", math.inf)))
    runner = Runner(MultiObserver([EnvStatsAlgoObserver()]))
    runner.load(agent_cfg)
    player = runner.create_player()
    player.restore(args_cli.checkpoint)
    player.has_batch_dimension = True
    player.reset()
    u = env.unwrapped
    obs = player.env_reset(player.env)
    ft, lift_h, succ_h, agh = [], [], [], []
    for t in range(args_cli.steps):
        act = player.get_action(obs, is_deterministic=args_cli.deterministic)
        obs, rew, done, info = player.env_step(player.env, act)
        if args_cli.video and t < args_cli.video_length:
            frames.append(u.scene['video_cam'].data.output['rgb'][0, ..., :3].cpu().numpy().copy())
        z = u.object.data.root_pos_w[:, 2] - u.scene.env_origins[:, 2]
        ft.append(u._curr_fingertip_distances.min(dim=1).values.mean().item())
        lift_h.append((z - u._object_init_z).mean().item())
        succ_h.append(u._successes.float().mean().item())
        agh.append(float(u.extras.get('all_goals_hit_ratio', 0.0)))
        if (t + 1) % 100 == 0:
            k = lambda a: sum(a[-100:]) / 100
            print(f"[diag] step {t+1} minFtDist {k(ft):.3f} meanLift {k(lift_h):.3f} successes {k(succ_h):.3f} "
                  f"lifted {u._lifted_object.float().mean().item():.2f} allGoalsHit {k(agh):.3f}", flush=True)
    n = len(ft)
    print(f"[diag] SUMMARY steps {n} minFtDist {sum(ft)/n:.3f} meanLift {sum(lift_h)/n:.3f} successes {sum(succ_h)/n:.2f}", flush=True)
    if frames:
        import imageio, os
        os.makedirs(args_cli.video_dir, exist_ok=True)
        out = os.path.join(args_cli.video_dir, 'rollout.mp4')
        imageio.mimsave(out, frames, fps=30)
        print(f'[diag] wrote {out} ({len(frames)} frames)', flush=True)
    env.close()


main()
simulation_app.close()
