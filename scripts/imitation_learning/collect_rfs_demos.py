"""
Collect BC demos for the CFM base policy by rolling out an RFS policy (frozen CFM base + PPO noise/residual).

Each policy step is one env step (residual_step 1), so every recorded step is (obs before the step, env action sent).
Episodes are timeout-only and all envs run in lockstep: one trial = reset all envs, run one full episode, keep the envs
whose cube is still a success at the last step (same "success" as robustness_metrics). Repeats until --num_demos kept.

Saved per episode (ZarrDataset nested format, <out>/episode_k/episode_k.zarr, data/<key>, zarr format 2):
  seg_pc (T, P, 3) float32       the clean policy point cloud (what the base CFM saw)
  seg_pc_objmask (T, P) bool     which of those points are the cube (CachedSamplePC.track_object_mask)
  arm_joint_pos (T, 7), hand_joint_pos (T, 16)
  arm_joint_pos_target (T, 7), hand_action (T, 16)   the env action (base + residual), split arm / hand
  is_success (T,) bool, cube_pos (T, 3) (env frame)
The cube mask lets the BC trainer noise only the cube's points (dataset.cube_noise_alpha).

Usage:
  ./uwlab.sh -p scripts/imitation_learning/collect_rfs_demos.py --eval_cfg configs/eval/cube_grasp_rfs_joint_abs.yaml \\
      --num_demos 100 --num_envs 64 --output_dir logs/demos/cube_rfs150_100 --headless
"""

import argparse
import os
import sys

from uwlab.utils.paths import setup_third_party_paths

setup_third_party_paths()

from isaaclab.app import AppLauncher

_RFS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../reinforcement_learning/sb3/rfs")
sys.path.insert(0, _RFS_DIR)

parser = argparse.ArgumentParser(description="Collect successful RFS rollouts as BC demos.")
parser.add_argument("--eval_cfg", type=str, required=True, help="task_id, diffusion_path, rfs_checkpoint")
parser.add_argument("--rfs_cfg", type=str, default="configs/rl/arm_rfs_joint_cfg.yaml")
parser.add_argument("--rfs_checkpoint", type=str, default=None, help="default: eval_cfg's rfs_checkpoint")
parser.add_argument("--num_demos", type=int, default=100)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--max_trials", type=int, default=20)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--deterministic", action="store_true", default=False)
parser.add_argument("--output_dir", type=str, required=True)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import json  # noqa: E402
import time  # noqa: E402
import zipfile  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
import zarr  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402

import uwlab_tasks  # noqa: E402,F401
from uwlab_tasks.manager_based.manipulation.grasp.config.franka_leap.grasp_franka_leap import (  # noqa: E402
    RL_MODE,
    parse_franka_leap_env_cfg,
)

from asymmetric_policy import AsymmetricActorCriticPolicy, resolve_asymmetric_ac  # noqa: E402
from eval_callback import _sb3_process_obs  # noqa: E402
from isaaclab_rl.sb3 import Sb3VecEnvWrapper  # noqa: E402
from meta_episode import PcNoise  # noqa: E402
from wrapper import RFSWrapper, parse_dims  # noqa: E402

_UWLAB_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))


def load_model(path, sb3_env, asym, device):
    data = json.loads(zipfile.ZipFile(path).read("data"))
    keep = {"policy_class", "policy_kwargs", "rollout_buffer_class"}
    co = {k: None for k, v in data.items() if isinstance(v, dict) and ":serialized:" in v and k not in keep}
    co.update(lr_schedule=lambda _: 3e-4, clip_range=lambda _: 0.2,
              observation_space=sb3_env.observation_space, action_space=sb3_env.action_space)
    if asym:
        co["policy_class"] = AsymmetricActorCriticPolicy
    return PPO.load(path, env=None, custom_objects=co, print_system_info=False, device=device)


def save_episode(out_dir, k, ep):
    d = os.path.join(out_dir, f"episode_{k}")
    os.makedirs(d, exist_ok=True)
    g = zarr.open_group(os.path.join(d, f"episode_{k}.zarr"), mode="w", zarr_format=2)
    for key, arr in ep.items():
        g.create_array(f"data/{key}", data=arr, chunks=arr.shape)


def main():
    eval_cfg = yaml.safe_load(open(args_cli.eval_cfg))
    cfg = yaml.safe_load(open(os.path.join(_UWLAB_DIR, args_cli.rfs_cfg)))
    ppo_cfg, rfs_cfg = cfg["ppo"], cfg["rfs"]
    assert int(rfs_cfg.get("residual_step", 1)) == 1, "one env step per policy step is assumed"
    ckpt = args_cli.rfs_checkpoint or eval_cfg["rfs_checkpoint"]
    device = eval_cfg.get("device", "cuda:0")
    task_id = eval_cfg["task_id"]
    torch.manual_seed(args_cli.seed)
    np.random.seed(args_cli.seed)

    env_cfg = parse_franka_leap_env_cfg(task_id, run_mode=RL_MODE, device=device, num_envs=args_cli.num_envs)
    env_cfg.seed = args_cli.seed
    env = gym.make(task_id, cfg=env_cfg)
    asym = resolve_asymmetric_ac(False, rfs_cfg, ckpt)
    rfs_env = RFSWrapper.from_cfg(
        env, diffusion_path=eval_cfg["diffusion_path"], rfs_cfg=rfs_cfg, gamma=ppo_cfg["gamma"],
        noise_dims=parse_dims(rfs_cfg["noise_dims"]), residual_dims=parse_dims(rfs_cfg.get("residual_dims") or ""),
        asymmetric_ac=asym)
    isaac_env = rfs_env.env.unwrapped
    pcn = PcNoise(isaac_env, cube_only=True)  # alpha 0: clean cloud, only records last_clean / last_objmask
    sb3_env = Sb3VecEnvWrapper(rfs_env)
    model = load_model(ckpt, sb3_env, asym, rfs_env.device)
    obj = isaac_env.scene["grasp_object"]
    origins = isaac_env.scene.env_origins

    os.makedirs(args_cli.output_dir, exist_ok=True)
    kept, stats = 0, []
    for trial in range(args_cli.max_trials):
        t0 = time.time()
        obs_np = _sb3_process_obs(rfs_env.reset()[0])
        steps = int(isaac_env.max_episode_length) - int(isaac_env.episode_length_buf[0].item())
        rec = {k: [] for k in ("seg_pc", "seg_pc_objmask", "arm_joint_pos", "hand_joint_pos", "action",
                               "is_success", "cube_pos")}
        for t in range(steps):
            po = rfs_env.last_obs["policy"]
            pc = po["seg_pc"]
            assert pcn.last_objmask is not None and pcn.last_objmask.shape == (pc.shape[0], pc.shape[2])
            assert torch.equal(pc, pcn.last_clean), "seg_pc is not the clean cloud PcNoise last saw"
            rec["seg_pc"].append(pc.permute(0, 2, 1).float().cpu())
            rec["seg_pc_objmask"].append(pcn.last_objmask.cpu())
            rec["arm_joint_pos"].append(po["arm_joint_pos"].float().cpu())
            rec["hand_joint_pos"].append(po["hand_joint_pos"].float().cpu())
            rec["is_success"].append(isaac_env.metrics.get_metrics_tensors()["is_success"].bool().cpu())
            rec["cube_pos"].append((obj.data.root_pos_w - origins).float().cpu())
            action, _ = model.predict(obs_np, deterministic=args_cli.deterministic)
            obs_dict, _, term, trunc, _ = rfs_env.step(torch.as_tensor(action, dtype=torch.float32,
                                                                       device=rfs_env.device))
            rec["action"].append(rfs_env.last_action.float().cpu())
            obs_np = _sb3_process_obs(obs_dict)
            done = (term | trunc)
            if t < steps - 1 and bool(done.any()):
                raise RuntimeError(f"env reset mid-episode at step {t} (episodes should be timeout-only)")
        R = {k: torch.stack(v, 1).numpy() for k, v in rec.items()}  # (N, T, ...)
        succ = R["is_success"][:, -1]
        na = R["arm_joint_pos"].shape[-1]
        assert R["action"].shape[-1] == na + R["hand_joint_pos"].shape[-1], R["action"].shape
        for i in np.nonzero(succ)[0]:
            if kept >= args_cli.num_demos:
                break
            save_episode(args_cli.output_dir, kept, {
                "seg_pc": R["seg_pc"][i].astype(np.float32),
                "seg_pc_objmask": R["seg_pc_objmask"][i].astype(bool),
                "arm_joint_pos": R["arm_joint_pos"][i], "hand_joint_pos": R["hand_joint_pos"][i],
                "arm_joint_pos_target": R["action"][i, :, :na], "hand_action": R["action"][i, :, na:],
                "is_success": R["is_success"][i], "cube_pos": R["cube_pos"][i]})
            kept += 1
        s = dict(trial=trial, T=steps, success_last=float(succ.mean()), success_ever=float(R["is_success"].any(1).mean()),
                 kept_total=kept, cube_pts_mean=float(R["seg_pc_objmask"].sum(-1).mean()),
                 seconds=round(time.time() - t0, 1))
        stats.append(s)
        print(f"[collect] {json.dumps(s)}", flush=True)
        if kept >= args_cli.num_demos:
            break
    with open(os.path.join(args_cli.output_dir, "collect_stats.json"), "w") as f:
        json.dump(dict(args=vars(args_cli), rfs_checkpoint=ckpt, diffusion_path=eval_cfg["diffusion_path"],
                       trials=stats, kept=kept), f, indent=1)
    print(f"[collect] kept {kept} demos -> {args_cli.output_dir}", flush=True)
    rfs_env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
