"""
Robustness eval for RFS cube-grasp policies: success, first-try success, dynamics perturbations.

One Isaac process loops over policies (RFS checkpoints and/or the base CFM alone) x perturbation
conditions, so startup is paid once. Every perturbation is applied at runtime:

  nominal             object mass x U(1,2), friction U(0.3,0.6) per env (the training ranges)
  mass_<s>            object mass (and inertia) x s fixed; friction from the training range
  fric_<mu>           object static=dynamic friction mu fixed; mass from the training range
  armgain_<s>         arm joint PD stiffness and damping x s
  handgain_<s>        hand joint PD stiffness and damping x s
  delay_<k>           env actions delayed k control steps (100 ms each)
  push_<k>            random pushes on the cube: every 1 s a random-direction force of k x cube weight for 0.2 s

The env's own mass/friction reset events are disabled; this script samples those values itself.

Metrics per (policy, condition), over num_envs x num_trials episodes:
  success         object at the target (within 15 cm) at the end of the episode (same as play_rfs_wrapper)
  success_ever    at the target at any step
  first_try       success_ever, and the first success happened before the object was ever dropped, i.e.
                  during the first lift (lift = object > 3 cm above its rest height)
  first_try_touch success_ever, with exactly one hand-object contact episode before the first success
                  (contact = >= 1 palm/fingertip sensor > 4 N; a new contact episode starts after >= 3 steps
                  without contact)
  n_lifts         mean number of lifts per episode; steps_to_success: mean over successful episodes

Usage:
  ./uwlab.sh -p scripts/eval/eval_rfs_robustness.py --eval_cfg configs/eval/cube_grasp_rfs_joint_abs.yaml \\
      --policies base,logs/rfs/GraspCube-JointAbs_0509_0950_e7765f/model_000150.zip \\
      --conditions nominal,mass_3,fric_0.2,delay_2 --num_envs 512 --num_trials 2 \\
      --output_dir logs/eval/cube_robustness/run --headless
Add --video (with a small --num_envs) to save an mp4 of env 0 for the first trial of each (policy, condition).
"""

import argparse
import os
import sys

from uwlab.utils.paths import setup_third_party_paths

setup_third_party_paths()

from isaaclab.app import AppLauncher

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../scripts/reinforcement_learning/sb3/rfs"))
from speed_args import add_speed_args, apply_speed_overrides  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
parser.add_argument("--eval_cfg", type=str, required=True)
parser.add_argument("--rfs_cfg", type=str, default="configs/rl/arm_rfs_joint_cfg.yaml")
parser.add_argument("--policies", type=str, required=True, help="Comma list of PPO .zip paths and/or 'base'.")
parser.add_argument("--conditions", type=str, default="nominal")
parser.add_argument("--num_envs", type=int, default=512)
parser.add_argument("--num_trials", type=int, default=2)
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--output_dir", type=str, required=True)
parser.add_argument("--video", action="store_true", default=False)
add_speed_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
if args_cli.video:
    args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import json  # noqa: E402
import time  # noqa: E402
from collections import deque  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from isaaclab_rl.sb3 import Sb3VecEnvWrapper  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402

import uwlab_tasks  # noqa: E402,F401
from uwlab_tasks.manager_based.manipulation.grasp.config.franka_leap.grasp_franka_leap import (  # noqa: E402
    RL_MODE,
    parse_franka_leap_env_cfg,
)

from asymmetric_policy import AsymmetricActorCriticPolicy, resolve_asymmetric_ac  # noqa: E402
from eval_callback import _sb3_process_obs  # noqa: E402
from wrapper import RFSWrapper, parse_dims  # noqa: E402

_UWLAB_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
LIFT_Z = 0.03          # m above rest height that counts as "lifted"
CONTACT_N = 4.0        # N, same threshold as the cube contact obs
CONTACT_GAP = 3        # steps without contact that end a contact episode
TRAIN_MASS = (1.0, 2.0)
TRAIN_FRIC = (0.3, 0.6)
PUSH_PERIOD, PUSH_LEN = 10, 2  # control steps
CONTACT_SENSORS = ["palm_lower_contact", "fingertip_contact", "thumb_fingertip_contact",
                   "fingertip_2_contact", "fingertip_3_contact"]


def parse_condition(name: str):
    if name == "nominal":
        return "nominal", None
    kind, _, val = name.partition("_")
    if kind not in ("mass", "fric", "armgain", "handgain", "delay", "push"):
        raise ValueError(f"unknown condition {name!r}")
    return kind, float(val)


class Perturber:
    """Applies one condition's dynamics to the live sim and restores defaults between conditions."""

    def __init__(self, isaac_env, rfs_env):
        self.env = isaac_env
        self.rfs_env = rfs_env
        self.obj = isaac_env.scene["grasp_object"]
        self.robot = isaac_env.scene["robot"]
        view = self.obj.root_physx_view
        self.n = isaac_env.num_envs
        self.idx_cpu = torch.arange(self.n, dtype=torch.int32)
        self.mass0 = view.get_masses().clone()
        self.inertia0 = view.get_inertias().clone()
        self.mat0 = view.get_material_properties().clone()
        self.kp0 = self.robot.data.default_joint_stiffness.clone()
        self.kd0 = self.robot.data.default_joint_damping.clone()
        self.arm_ids, _ = self.robot.find_joints("panda_joint.*")
        self.hand_ids, _ = self.robot.find_joints("j[0-9]+")
        self.weight = (self.mass0[:, 0] * 9.81).to(isaac_env.device)  # N, default mass
        self.kind, self.val = "nominal", None
        self._orig_env_step = rfs_env.env.step
        self._delay_buf = None
        self.rng = np.random.default_rng(args_cli.seed)

    # -- per-condition setup -------------------------------------------------
    def set_condition(self, name):
        self.kind, self.val = parse_condition(name)
        kp, kd = self.kp0.clone(), self.kd0.clone()
        if self.kind in ("armgain", "handgain"):
            ids = self.arm_ids if self.kind == "armgain" else self.hand_ids
            kp[:, ids] *= self.val
            kd[:, ids] *= self.val
        self.robot.write_joint_stiffness_to_sim(kp)
        self.robot.write_joint_damping_to_sim(kd)
        self.rfs_env.env.step = self._orig_env_step
        self._delay_buf = None
        if self.kind == "delay" and self.val > 0:
            self.rfs_env.env.step = self._delayed_step
        self._clear_push()

    def _delayed_step(self, action):
        k = int(self.val)
        if self._delay_buf is None:
            self._delay_buf = deque([action.clone()] * k, maxlen=k + 1)
        self._delay_buf.append(action.clone())
        return self._orig_env_step(self._delay_buf.popleft())

    # -- per-trial (after env reset, before warmup ends) ----------------------
    def on_trial_start(self):
        """Resample object mass/friction for this trial (training ranges unless fixed by the condition)."""
        # (the delay buffer is not cleared: the 5 warmup steps already flushed it with warmup actions)
        n = self.n
        mass_s = self.rng.uniform(*TRAIN_MASS, size=n)
        fric = self.rng.uniform(*TRAIN_FRIC, size=n)
        if self.kind == "mass":
            mass_s[:] = self.val
        if self.kind == "fric":
            fric[:] = self.val
        view = self.obj.root_physx_view
        s = torch.tensor(mass_s, dtype=self.mass0.dtype)
        view.set_masses(self.mass0 * s[:, None], self.idx_cpu)
        view.set_inertias(self.inertia0 * s[:, None], self.idx_cpu)
        mat = self.mat0.clone()
        f = torch.tensor(fric, dtype=mat.dtype)
        mat[:, :, 0] = f[:, None]
        mat[:, :, 1] = f[:, None]
        view.set_material_properties(mat, self.idx_cpu)

    # -- per control step ------------------------------------------------------
    def before_step(self, step_idx):
        if self.kind != "push":
            return
        phase = step_idx % PUSH_PERIOD
        if phase == 0:
            d = torch.randn(self.n, 3, device=self.env.device)
            self._push_f = d / d.norm(dim=1, keepdim=True) * (self.val * self.weight)[:, None]
        self._clear_push()
        if phase < PUSH_LEN:
            # re-set every step: the composer stores the force in the body frame at the time of the call
            f = self._push_f
            self.obj.permanent_wrench_composer.set_forces_and_torques(
                forces=f[:, None, :].contiguous(), torques=torch.zeros_like(f)[:, None, :].contiguous(), is_global=True)

    def _clear_push(self):
        self.obj.permanent_wrench_composer.reset()


class BasePolicy:
    """No RFS: zero residual, N(0, I) noise, i.e. sampling the base CFM."""

    def __init__(self, rfs_env):
        self.r = rfs_env

    def predict(self, obs, deterministic=False):
        b = self.r.num_envs
        res = np.zeros((b, self.r.n_residual_flat), dtype=np.float32)
        noise = np.random.randn(b, self.r.n_noise * self.r.policy_horizon).astype(np.float32)
        return np.concatenate([res, noise], axis=1), {}


def contact_any(isaac_env):
    keys = [k for k in CONTACT_SENSORS if k in isaac_env.scene.keys()]
    forces = [torch.linalg.norm(isaac_env.scene[k]._data.force_matrix_w.reshape(isaac_env.num_envs, -1, 3), dim=-1).amax(-1)
              for k in keys]
    return (torch.stack(forces, 1) > CONTACT_N).any(1)


def run_trial(rfs_env, isaac_env, model, pert, frames_out=None):
    dev = rfs_env.device
    n = rfs_env.num_envs
    obs_dict, _ = rfs_env.reset()
    # mass/friction set after reset events and warmup; takes effect from the first policy step
    pert.on_trial_start()
    obs_np = _sb3_process_obs(obs_dict)
    obj = isaac_env.scene["grasp_object"]
    z0 = (obj.data.root_pos_w[:, 2] - isaac_env.scene.env_origins[:, 2]).clone()
    max_ep = int(isaac_env.max_episode_length)
    steps = max(1, (max_ep - int(isaac_env.episode_length_buf[0].item())) // rfs_env.residual_step)

    z = lambda b: torch.zeros(n, dtype=b, device=dev)  # noqa: E731
    done = z(torch.bool)
    last_succ, ever_succ, ever_grasp = z(torch.bool), z(torch.bool), z(torch.bool)
    lifted_prev, dropped = z(torch.bool), z(torch.bool)
    n_lifts = z(torch.int32)
    first_succ_step = torch.full((n,), -1, dtype=torch.int32, device=dev)
    first_try = z(torch.bool)
    touching, gap = z(torch.bool), torch.full((n,), CONTACT_GAP, dtype=torch.int32, device=dev)
    n_touch, touch_at_succ = z(torch.int32), z(torch.int32)

    if frames_out is not None:
        rfs_env._collect_substep_frames = True
    for t in range(steps):
        act = ~done
        m = isaac_env.metrics.get_metrics_tensors()
        succ = m["is_success"].bool()
        zrel = obj.data.root_pos_w[:, 2] - isaac_env.scene.env_origins[:, 2] - z0
        lifted = zrel > LIFT_Z
        c = contact_any(isaac_env)
        # contact episodes with debounce
        gap = torch.where(c, torch.zeros_like(gap), gap + 1)
        new_touch = c & (~touching)
        touching = torch.where(c, torch.ones_like(touching), touching & (gap < CONTACT_GAP))
        n_touch += (new_touch & act).int()
        # lifts / drops
        n_lifts += (lifted & ~lifted_prev & act).int()
        dropped |= (~lifted & lifted_prev & act)
        lifted_prev = lifted
        new_succ = succ & ~ever_succ & act
        first_succ_step = torch.where(new_succ, torch.full_like(first_succ_step, t), first_succ_step)
        first_try |= new_succ & ~dropped
        touch_at_succ = torch.where(new_succ, n_touch, touch_at_succ)
        last_succ = torch.where(act, succ, last_succ)
        ever_succ |= succ & act
        ever_grasp |= m["is_grasped"].bool() & act

        pert.before_step(t)
        action, _ = model.predict(obs_np, deterministic=False)
        obs_dict, _, term, trunc, _ = rfs_env.step(torch.as_tensor(action, dtype=torch.float32, device=dev))
        obs_np = _sb3_process_obs(obs_dict)
        if frames_out is not None and rfs_env.last_substep_frames:
            frames_out.extend(f for f in rfs_env.last_substep_frames if f is not None)
        done |= (term | trunc).to(dev)
        if bool(done.all()):
            break
    rfs_env._collect_substep_frames = False
    pert._clear_push()
    out = dict(success=last_succ, success_ever=ever_succ, grasped=ever_grasp, first_try=first_try & ever_succ,
               first_try_touch=ever_succ & (touch_at_succ == 1), n_lifts=n_lifts, n_touch=n_touch,
               steps_to_success=first_succ_step)
    return {k: v.cpu().numpy() for k, v in out.items()}


def summarize(eps):
    s = {k: float(np.mean(eps[k])) for k in ("success", "success_ever", "grasped", "first_try", "first_try_touch",
                                              "n_lifts", "n_touch")}
    ok = eps["steps_to_success"] >= 0
    s["steps_to_success"] = float(np.mean(eps["steps_to_success"][ok])) if ok.any() else None
    s["first_try_given_success"] = float(eps["first_try"].sum() / max(1, eps["success_ever"].sum()))
    s["n_episodes"] = int(len(eps["success"]))
    return s


def main():
    eval_cfg = yaml.safe_load(open(args_cli.eval_cfg))
    cfg = yaml.safe_load(open(os.path.join(_UWLAB_DIR, args_cli.rfs_cfg)))
    ppo_cfg, rfs_cfg = cfg["ppo"], cfg["rfs"]
    apply_speed_overrides(rfs_cfg, args_cli)
    device = eval_cfg.get("device", "cuda:0")
    task_id = eval_cfg["task_id"]

    env_cfg = parse_franka_leap_env_cfg(task_id, run_mode=RL_MODE, device=device, num_envs=args_cli.num_envs)
    env_cfg.seed = args_cli.seed
    env_cfg.events.randomize_object_material = None  # sampled by Perturber instead
    env_cfg.events.randomize_object_mass = None
    env_cfg.events.log_object_mass = None
    if not args_cli.video:
        env_cfg.scene.fixed_camera = None
        if hasattr(env_cfg.events, "reset_fixed_camera"):
            env_cfg.events.reset_fixed_camera = None
    env = gym.make(task_id, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    policies = [p.strip() for p in args_cli.policies.split(",") if p.strip()]
    ckpts = [p for p in policies if p != "base"]
    asym = resolve_asymmetric_ac(False, rfs_cfg, ckpts[0]) if ckpts else False
    rfs_env = RFSWrapper.from_cfg(
        env, diffusion_path=eval_cfg["diffusion_path"], rfs_cfg=rfs_cfg, gamma=ppo_cfg["gamma"],
        noise_dims=parse_dims(rfs_cfg["noise_dims"]), residual_dims=parse_dims(rfs_cfg.get("residual_dims") or ""),
        asymmetric_ac=asym)
    sb3_env = Sb3VecEnvWrapper(rfs_env)
    isaac_env = rfs_env.env.unwrapped
    pert = Perturber(isaac_env, rfs_env)
    print(f"[robust] cube default mass {pert.mass0[0, 0].item():.4f} kg, weight {pert.weight[0].item():.3f} N", flush=True)

    os.makedirs(args_cli.output_dir, exist_ok=True)
    res_path = os.path.join(args_cli.output_dir, "results.jsonl")
    conds = [c.strip() for c in args_cli.conditions.split(",") if c.strip()]
    for pol in policies:
        if pol == "base":
            model, tag = BasePolicy(rfs_env), "base"
        else:
            co = {"policy_class": AsymmetricActorCriticPolicy} if asym else None
            model = PPO.load(pol, env=sb3_env, custom_objects=co, print_system_info=False)
            tag = os.path.splitext(os.path.basename(pol))[0]
        for cond in conds:
            t0 = time.time()
            pert.set_condition(cond)
            eps = {}
            for trial in range(args_cli.num_trials):
                frames = [] if (args_cli.video and trial == 0) else None
                r = run_trial(rfs_env, isaac_env, model, pert, frames)
                for k, v in r.items():
                    eps.setdefault(k, []).append(v)
                if frames:
                    import imageio
                    vdir = os.path.join(args_cli.output_dir, "videos")
                    os.makedirs(vdir, exist_ok=True)
                    fps = 1.0 / (isaac_env.cfg.sim.dt * isaac_env.cfg.decimation)
                    imageio.mimsave(os.path.join(vdir, f"{tag}__{cond}.mp4"), frames, fps=fps)
            eps = {k: np.concatenate(v) for k, v in eps.items()}
            np.savez(os.path.join(args_cli.output_dir, f"episodes__{tag}__{cond}.npz"), **eps)
            s = summarize(eps)
            s.update(policy=tag, policy_path=pol, condition=cond, seconds=round(time.time() - t0, 1))
            with open(res_path, "a") as f:
                f.write(json.dumps(s) + "\n")
            print(f"[robust] {tag:16s} {cond:14s} succ {s['success']:.3f} ever {s['success_ever']:.3f} "
                  f"first_try {s['first_try']:.3f} touch1 {s['first_try_touch']:.3f} lifts {s['n_lifts']:.2f} "
                  f"({s['seconds']}s)", flush=True)
        pert.set_condition("nominal")
    rfs_env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
