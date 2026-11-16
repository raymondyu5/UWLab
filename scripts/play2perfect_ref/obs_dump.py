"""Dump policy/critic observations from the reference env or the UWLab port with identical seed and scripted actions.

  --which ref  : reference isaacsimenvs Isaacsimenvs-Play-Direct-v0 (cwd must be the reference repo root; paths below)
  --which port : UWLab UW-KukaSharpa-Play2Perfect-Play-Direct-v0
Saves npz of obs at chosen steps; compare with obs_compare.py.
"""
import argparse, sys, yaml
from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--which", choices=["ref", "port"], required=True)
p.add_argument("--out", required=True)
p.add_argument("--num_envs", type=int, default=8)
p.add_argument("--steps", type=int, default=60)
p.add_argument("--assembly", action="store_true", help="tight-insertion precise-assembly task instead of play")
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
REF = "/home/willhuey/research/play2perfect_ref"
if args.which == "ref":
    sys.path[:0] = [f"{REF}/repo", f"{REF}/repo/rl_games", f"{REF}/deps"]
app = AppLauncher(args).app

import gymnasium as gym, numpy as np, torch
import isaaclab_tasks  # noqa
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

if args.which == "ref":
    import isaacsimenvs.tasks.play, isaacsimenvs.tasks.precise_assembly  # noqa  (registers)
    task = "Isaacsimenvs-PreciseAssembly-Direct-v0" if args.assembly else "Isaacsimenvs-Play-Direct-v0"
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    cfg.from_dict(yaml.safe_load(open(gym.spec(task).kwargs["env_cfg_yaml_entry_point"])))
else:
    import uwlab_tasks  # noqa
    task = "UW-KukaSharpa-Play2Perfect-TightInsertion-Direct-v0" if args.assembly else "UW-KukaSharpa-Play2Perfect-Play-Direct-v0"
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
cfg.scene.num_envs = args.num_envs
cfg.seed = 42
env = gym.make(task, cfg=cfg)
u = env.unwrapped
g = torch.Generator(device="cpu").manual_seed(123)
obs, _ = env.reset()
out = {"policy_0": obs["policy"].cpu().numpy(), "critic_0": obs["critic"].cpu().numpy() if "critic" in obs else np.zeros(1)}
keep = {1, 5, 20, 40, args.steps}
for t in range(1, args.steps + 1):
    a = (torch.rand(args.num_envs, 29, generator=g) * 2 - 1).to(u.device) * 0.5
    obs, rew, term, trunc, info = env.step(a)
    if t in keep:
        out[f"policy_{t}"] = obs["policy"].cpu().numpy()
        out[f"reward_{t}"] = rew.cpu().numpy()
        out[f"critic_{t}"] = obs["critic"].cpu().numpy() if "critic" in obs else np.zeros(1)
np.savez(args.out, **out)
print("[dump] saved", args.out, {k: v.shape for k, v in out.items()}, flush=True)
env.close(); app.close()
