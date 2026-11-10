"""Per-phase timing of ManagerBasedRLEnv.step for an RFS task (no policy; zero-ish actions).

Usage (inside container):
    ./uwlab.sh -p scripts/profile/profile_env_step.py --task UW-FrankaLeap-GraspCube-JointAbs-v0 --num_envs 512 --headless

Each wrapped phase is bracketed by cuda syncs, so absolute numbers are slightly inflated; use them for ratios.
Only steady-state steps are counted (warmup steps are excluded).
"""

import argparse
import time

from isaaclab.app import AppLauncher
from uwlab.utils.paths import setup_third_party_paths

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--num_envs", type=int, default=512)
parser.add_argument("--warmup", type=int, default=20)
parser.add_argument("--steps", type=int, default=60)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
setup_third_party_paths()
simulation_app = AppLauncher(args).app

import gymnasium as gym
import torch
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

import uwlab_tasks  # noqa: F401

env_cfg = parse_env_cfg(args.task, device="cuda:0", num_envs=args.num_envs)
env_cfg.run_mode = "rl_mode"
env = gym.make(args.task, cfg=env_cfg)
u = env.unwrapped
env.reset()
action = torch.zeros(u.num_envs, u.action_manager.total_action_dim, device=u.device)
if hasattr(u.cfg, "warmup_action"):
    action = u.cfg.warmup_action(u)

acc: dict[str, float] = {}


def wrap(obj, name, label):
    fn = getattr(obj, name)

    def timed(*a, **k):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = fn(*a, **k)
        torch.cuda.synchronize()
        acc[label] = acc.get(label, 0.0) + (time.perf_counter() - t0) * 1e3
        return out

    setattr(obj, name, timed)


targets = [
    (u.sim, "step", "sim.step (physx+kit, all substeps)"),
    (u.scene, "write_data_to_sim", "scene.write_data_to_sim"),
    (u.scene, "update", "scene.update"),
    (u.observation_manager, "compute", "obs.compute"),
    (u.reward_manager, "compute", "reward.compute"),
    (u.termination_manager, "compute", "termination.compute"),
    (u.action_manager, "process_action", "action.process"),
    (u.action_manager, "apply_action", "action.apply"),
    (u, "_reset_idx", "reset_idx"),
]
sc = u.scene
for group in ("articulations", "rigid_objects", "deformable_objects", "sensors"):
    for ename, ent in getattr(sc, group, {}).items():
        targets.append((ent, "update", f"  {group}/{ename}.update"))
        targets.append((ent, "write_data_to_sim", f"  {group}/{ename}.write_data_to_sim"))
        for aname, act in getattr(ent, "actuators", {}).items():
            targets.append((act, "compute", f"    actuator {ename}/{aname}.compute ({type(act).__name__})"))
print("[ENVPROFILE] scene entities:", {g: list(getattr(sc, g, {}).keys()) for g in ("articulations", "rigid_objects", "sensors")}, flush=True)
for obj, name, label in targets:
    if hasattr(obj, name):
        wrap(obj, name, label)

for _ in range(args.warmup):
    env.step(action)
acc.clear()
torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(args.steps):
    env.step(action)
torch.cuda.synchronize()
total = (time.perf_counter() - t0) * 1e3 / args.steps
print(f"[ENVPROFILE] task={args.task} num_envs={args.num_envs} decimation={u.cfg.decimation} steps={args.steps}", flush=True)
print(f"[ENVPROFILE] total wall per env.step: {total:.2f} ms (incl. timer syncs)", flush=True)
covered = 0.0
for k, v in sorted(acc.items(), key=lambda kv: -kv[1]):
    print(f"[ENVPROFILE]   {k:40s} {v / args.steps:8.2f} ms", flush=True)
    if k != "scene.update" or True:
        covered += v / args.steps
print(f"[ENVPROFILE] note: scene.update/write_data_to_sim run every substep; reset_idx may nest inside other phases", flush=True)
env.close()
simulation_app.close()
