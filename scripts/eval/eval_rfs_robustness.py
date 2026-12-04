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
  pcnoise             observation noise on the point cloud: x' = (1-a) x + a * N(0, I), fresh noise every step, one
                      a per episode from --pc_noise_levels (env i -> levels[i % L]); also pcnoise_<a> (fixed a)
  cubenoise           same as pcnoise but only the cube's points are noised (arm/hand points stay clean); uses
                      CachedSamplePC.track_object_mask to know which points are the cube; also cubenoise_<a>
  push_<k>            random pushes on the cube: every 1 s a random-direction force of k x cube weight for 0.2 s\n                      (k=1 gives ~2 m/s if unresisted, so use k <= 1)

The env's own mass/friction reset events are disabled; this script samples those values itself.

Per (policy, condition) the script saves per-step traces (traces__<policy>__<cond>.npz, shape (T, episodes)) and
appends a summary line to results.jsonl. Metrics (success, success_ever, first_try_reach / _lift / _touch, n_reach,
...) are computed from the traces by robustness_metrics.py, so thresholds can be re-tuned offline without rerunning.
Episodes interrupted by a mid-episode env reset or cube teleport are flagged and excluded (n_interrupted).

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
parser.add_argument("--pc_noise_levels", type=str, default="0,0.005,0.01,0.02,0.03,0.05,0.075,0.1,0.2,0.5,1.0",
                    help="alphas for the 'pcnoise' condition; env i gets levels[i %% L] (balanced, one level per episode)")
parser.add_argument("--record_pc", type=int, default=0,
                    help="pcnoise: save clean+noisy point clouds, cube and hand for envs 0..K-1 in trial 0 (for viser)")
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
    EVAL_MODE,
    RL_MODE,
    parse_franka_leap_env_cfg,
)

from asymmetric_policy import AsymmetricActorCriticPolicy, resolve_asymmetric_ac  # noqa: E402
from eval_callback import _sb3_process_obs  # noqa: E402
from wrapper import RFSWrapper, parse_dims  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from robustness_metrics import episode_metrics, summarize  # noqa: E402

_UWLAB_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
CONTACT_N = 4.0        # N, same threshold as the cube contact obs
TRAIN_MASS = (1.0, 2.0)
TRAIN_FRIC = (0.3, 0.6)
PUSH_PERIOD, PUSH_LEN = 10, 2  # control steps
HAND_BODIES = ["palm_lower", "fingertip", "thumb_fingertip", "fingertip_2", "fingertip_3"]
CONTACT_SENSORS = ["palm_lower_contact", "fingertip_contact", "thumb_fingertip_contact",
                   "fingertip_2_contact", "fingertip_3_contact"]


def parse_condition(name: str):
    if name == "nominal":
        return "nominal", None
    kind, _, val = name.partition("_")
    if name in ("pcnoise", "cubenoise"):
        return name, None
    if kind not in ("mass", "fric", "armgain", "handgain", "delay", "push", "pcnoise", "cubenoise"):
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
        self.pc_alpha = torch.zeros(self.n, device=isaac_env.device)
        self.pc_levels = [float(x) for x in args_cli.pc_noise_levels.split(",")]
        self.last_pc_clean = self.last_pc_noisy = None
        self._wrap_pc_obs()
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

    def _wrap_pc_obs(self):
        """Wrap the seg_pc observation term: x' = (1 - a) x + a * eps, eps ~ N(0, I) fresh per call, a per env."""
        om = self.env.observation_manager
        names = om._group_obs_term_names["policy"]
        if "seg_pc" not in names:
            raise RuntimeError("policy obs has no seg_pc term")
        cfg = om._group_obs_term_cfgs["policy"][names.index("seg_pc")]
        orig = cfg.func
        self.pc_sampler = getattr(orig, "__self__", None)  # CachedSamplePC instance
        if self.pc_sampler is not None and hasattr(self.pc_sampler, "track_object_mask"):
            self.pc_sampler.track_object_mask = True  # label tracking only; output points unchanged
        self.last_pc_objmask = None

        def noisy_pc(env, **kw):
            pc = orig(env, **kw)  # (N, 3, P)
            self.last_pc_clean = pc
            a = self.pc_alpha.view(-1, 1, 1).to(pc.dtype)
            objmask = getattr(self.pc_sampler, "last_object_mask", None)
            self.last_pc_objmask = objmask
            if not bool((self.pc_alpha > 0).any()):
                out = pc
            elif self.kind == "cubenoise":
                if objmask is None:
                    raise RuntimeError("cubenoise needs CachedSamplePC.track_object_mask")
                noisy = (1 - a) * pc + a * torch.randn_like(pc)
                out = torch.where(objmask[:, None, :], noisy, pc)  # (N, 3, P): only cube points change
            else:
                out = (1 - a) * pc + a * torch.randn_like(pc)
            self.last_pc_noisy = out
            return out

        cfg.func = noisy_pc

    def before_reset(self):
        """Set the per-env point-cloud noise level before reset so warmup/history observations are noisy too."""
        a = torch.zeros(self.n, device=self.env.device)
        if self.kind in ("pcnoise", "cubenoise"):
            if self.val is None:
                lv = torch.tensor(self.pc_levels, device=self.env.device)
                a = lv[torch.arange(self.n, device=self.env.device) % len(lv)]
            else:
                a[:] = self.val
        self.pc_alpha = a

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


def run_trial(rfs_env, isaac_env, model, pert, frames_out=None, pc_out=None):
    """One synchronized episode in all envs; returns per-step traces (T, N) for robustness_metrics.
    pc_out: dict to fill with per-step point clouds / poses of envs 0..K-1 (K = args_cli.record_pc)."""
    dev = rfs_env.device
    pert.before_reset()
    obs_dict, _ = rfs_env.reset()
    # mass/friction set after reset events and warmup; takes effect from the first policy step
    pert.on_trial_start()
    obs_np = _sb3_process_obs(obs_dict)
    scene = isaac_env.scene
    obj = scene["grasp_object"]
    hand_ids = [scene["robot"].find_bodies(n)[0][0] for n in HAND_BODIES]
    origins = scene.env_origins
    z0 = (obj.data.root_pos_w[:, 2] - origins[:, 2]).clone()
    max_ep = int(isaac_env.max_episode_length)
    steps = max(1, (max_ep - int(isaac_env.episode_length_buf[0].item())) // rfs_env.residual_step)

    done = torch.zeros(rfs_env.num_envs, dtype=torch.bool, device=dev)
    prev_pos = obj.data.root_pos_w.clone()
    prev_len = isaac_env.episode_length_buf.clone()
    keys = ("succ", "grasped", "contact", "alive", "zrel", "d_palm", "d_hand", "cube_xy", "jump", "env_reset")
    tr = {k: [] for k in keys}
    for t in range(steps):
        m = isaac_env.metrics.get_metrics_tensors()
        pos = obj.data.root_pos_w
        zrel = pos[:, 2] - origins[:, 2] - z0
        # mid-episode reset guard: env episode counter went backwards (cube teleports are detected offline
        # from zrel/jump/d_hand in robustness_metrics.detect_interruptions)
        ep_len = isaac_env.episode_length_buf
        reset_seen = ep_len < prev_len
        tr["succ"].append(m["is_success"].bool())
        tr["grasped"].append(m["is_grasped"].bool())
        tr["contact"].append(contact_any(isaac_env))
        tr["alive"].append(~done)
        tr["zrel"].append(zrel)
        d_bodies = (scene["robot"].data.body_pos_w[:, hand_ids] - pos[:, None]).norm(dim=-1)  # (N, 5)
        tr["d_palm"].append(d_bodies[:, 0])
        tr["d_hand"].append(d_bodies)  # palm, fingertip, thumb, fingertip_2, fingertip_3
        tr["cube_xy"].append(pos[:, :2] - origins[:, :2])
        tr["jump"].append((pos[:, :2] - prev_pos[:, :2]).norm(dim=1))
        tr["env_reset"].append(reset_seen & ~done)
        prev_pos, prev_len = pos.clone(), ep_len.clone()
        if pc_out is not None:
            K = args_cli.record_pc
            # rfs_env.last_obs holds the noisy cloud the CFM/PointNet see at this step; last_pc_clean is the matching clean one
            for k, v in (("pc_noisy", rfs_env.last_obs["policy"]["seg_pc"][:K]), ("pc_clean", pert.last_pc_clean[:K]),
                         ("cube_pose", torch.cat([pos[:K] - origins[:K], obj.data.root_quat_w[:K]], 1)),
                         ("hand_pos", scene["robot"].data.body_pos_w[:K][:, hand_ids] - origins[:K, None]),
                         ("succ", m["is_success"][:K].float()),
                         ("pc_objmask", pert.last_pc_objmask[:K] if pert.last_pc_objmask is not None
                          else torch.zeros(K, 1, device=dev))):
                pc_out.setdefault(k, []).append(v.detach().float().cpu().numpy().astype(bool if k == "pc_objmask" else np.float16 if k.startswith("pc") else np.float32))

        pert.before_step(t)
        action, _ = model.predict(obs_np, deterministic=False)
        obs_dict, _, term, trunc, _ = rfs_env.step(torch.as_tensor(action, dtype=torch.float32, device=dev))
        obs_np = _sb3_process_obs(obs_dict)
        if frames_out is not None:
            rgb = scene["fixed_camera"].data.output["rgb"][:4, ..., :3].cpu().numpy()  # envs 0-3 -> 2x2 grid
            if len(rgb) == 4:
                rgb = np.concatenate([np.concatenate(rgb[:2], 1), np.concatenate(rgb[2:], 1)], 0)
            else:
                rgb = rgb[0]
            frames_out.append(rgb.copy())
        done |= (term | trunc).to(dev)
        if bool(done.all()):
            break
    pert._clear_push()
    out = {k: torch.stack(v).cpu().numpy() for k, v in tr.items()}
    out["pc_alpha"] = pert.pc_alpha.cpu().numpy()[None]  # (1, N)
    return out


def main():
    eval_cfg = yaml.safe_load(open(args_cli.eval_cfg))
    cfg = yaml.safe_load(open(os.path.join(_UWLAB_DIR, args_cli.rfs_cfg)))
    ppo_cfg, rfs_cfg = cfg["ppo"], cfg["rfs"]
    apply_speed_overrides(rfs_cfg, args_cli)
    device = eval_cfg.get("device", "cuda:0")
    task_id = eval_cfg["task_id"]

    # RL mode strips the scene cameras; for video keep the per-env fixed camera (eval mode, RGB only)
    run_mode = EVAL_MODE if args_cli.video else RL_MODE
    env_cfg = parse_franka_leap_env_cfg(task_id, run_mode=run_mode, device=device, num_envs=args_cli.num_envs)
    if args_cli.video:
        env_cfg.scene.train_camera = None
        if hasattr(env_cfg.events, "reset_camera"):
            env_cfg.events.reset_camera = None
        # TiledCamera, RGB only (the stock per-env Camera fails to init locally); pose still set by reset_fixed_camera
        import isaaclab.sim as sim_utils
        from isaaclab.sensors import TiledCameraCfg
        env_cfg.scene.fixed_camera = TiledCameraCfg(
            prim_path="{ENV_REGEX_NS}/FixedCamera", update_period=0.0, height=360, width=360, data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=20.955, clipping_range=(0.05, 20.0)))
        env_cfg.sim.render.rendering_mode = "balanced"  # default mode lacks the LdrColor buffer locally
        env_cfg.sim.render.antialiasing_mode = "FXAA"
    env_cfg.seed = args_cli.seed
    env_cfg.events.randomize_object_material = None  # sampled by Perturber instead
    env_cfg.events.randomize_object_mass = None
    env_cfg.events.log_object_mass = None
    env = gym.make(task_id, cfg=env_cfg)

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
    em = isaac_env.event_manager
    interval_terms = em.active_terms.get("interval", []) if isinstance(em.active_terms, dict) else []
    print(f"[robust] interval (mid-episode) events: {interval_terms or 'none'}; "
          f"terminations: {isaac_env.termination_manager.active_terms}", flush=True)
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
            traces = []
            for trial in range(args_cli.num_trials):
                frames = [] if (args_cli.video and trial == 0) else None
                pc_rec = {} if (args_cli.record_pc and trial == 0 and pert.kind in ("pcnoise", "cubenoise")) else None
                traces.append(run_trial(rfs_env, isaac_env, model, pert, frames, pc_rec))
                if pc_rec:
                    rec = {k: np.stack(v) for k, v in pc_rec.items()}
                    rec["alpha"] = pert.pc_alpha[: args_cli.record_pc].cpu().numpy()
                    rec["target"] = np.array([0.55, 0.0, 0.35], np.float32)
                    np.savez_compressed(os.path.join(args_cli.output_dir, f"pcrec__{tag}__{cond}.npz"), **rec)
                if frames:
                    import imageio
                    vdir = os.path.join(args_cli.output_dir, "videos")
                    os.makedirs(vdir, exist_ok=True)
                    fps = 1.0 / (isaac_env.cfg.sim.dt * isaac_env.cfg.decimation)
                    imageio.mimsave(os.path.join(vdir, f"{tag}__{cond}.mp4"), frames, fps=fps)
            T = min(x["succ"].shape[0] for x in traces)
            tr = {k: np.concatenate([x[k][:T] for x in traces], axis=1) for k in traces[0]}  # pc_alpha: (1, N_total)
            np.savez_compressed(os.path.join(args_cli.output_dir, f"traces__{tag}__{cond}.npz"), **tr)
            s = summarize(episode_metrics(tr))
            s.update(policy=tag, policy_path=pol, condition=cond, seconds=round(time.time() - t0, 1))
            with open(res_path, "a") as f:
                f.write(json.dumps(s) + "\n")
            print(f"[robust] {tag:16s} {cond:14s} succ {s['success']:.3f} ever {s['success_ever']:.3f} "
                  f"first_try {s['first_try']:.3f} ft_reach {s['first_try_reach']:.3f} ft_lift {s['first_try_lift']:.3f} reaches {s['n_reach']:.2f} "
                  f"interrupted {s['n_interrupted']} "
                  f"({s['seconds']}s)", flush=True)
        pert.set_condition("nominal")
    rfs_env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
