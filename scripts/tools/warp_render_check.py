"""Smoke test for the Warp viewport (uwlab.render.warp_viewport): build a task without RTX, render, time it.

Writes <out>/frame_XX.png and prints the render time per frame. Runs on GPUs without RTX/Vulkan (H200).

    UWLAB_RENDER_BACKEND=warp ./uwlab.sh -p scripts/tools/warp_render_check.py \\
        --task UW-FrankaLeap-GraspCube-JointAbs-v0 --out logs/warp_render_check --headless
"""

import argparse
import os

os.environ.setdefault("UWLAB_RENDER_BACKEND", "warp")

from uwlab.utils.paths import setup_third_party_paths

setup_third_party_paths()

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="UW-FrankaLeap-GraspCube-JointAbs-v0")
parser.add_argument("--num_envs", type=int, default=2)
parser.add_argument("--steps", type=int, default=40, help="Steps with the task's warmup (hold) action.")
parser.add_argument("--frames", type=int, default=4, help="PNG frames saved, spread over the steps.")
parser.add_argument("--out", default="logs/warp_render_check")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
app = AppLauncher(args_cli).app

import time

import gymnasium as gym
import numpy as np
import torch
from PIL import Image

import uwlab_tasks  # noqa: F401
from uwlab_tasks.manager_based.manipulation.grasp.config.franka_leap.grasp_franka_leap import (
    RL_MODE,
    parse_franka_leap_env_cfg,
)


def main():
    os.makedirs(args_cli.out, exist_ok=True)
    cfg = parse_franka_leap_env_cfg(args_cli.task, run_mode=RL_MODE, device="cuda:0", num_envs=args_cli.num_envs)
    env = gym.make(args_cli.task, cfg=cfg, render_mode="rgb_array")
    u = env.unwrapped
    assert hasattr(u, "warp_viewport"), "UWLAB_RENDER_BACKEND=warp did not install the Warp viewport"
    env.reset()
    print(f"[check] GPU {torch.cuda.get_device_name(0)}", flush=True)
    save_at = set(np.linspace(0, args_cli.steps - 1, args_cli.frames).astype(int).tolist())
    times = []
    for i in range(args_cli.steps):
        env.step(u.cfg.warmup_action(u))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        img = env.render()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        if i in save_at:
            Image.fromarray(img).save(os.path.join(args_cli.out, f"frame_{i:02d}.png"))
    assert img.dtype == np.uint8 and img.ndim == 3 and img.shape[2] == 3, img.shape
    assert img.std() > 5, "image is flat: nothing rendered?"
    print(f"[check] image {img.shape}, first render {times[0]*1e3:.0f} ms (scene build + kernel compile),"
          f" then {np.median(times[1:])*1e3:.1f} ms/frame (median)", flush=True)
    print("WARP_RENDER_CHECK_OK", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    app.close()
