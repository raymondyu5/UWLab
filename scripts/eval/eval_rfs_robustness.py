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
  Sim-to-real point-cloud artifacts (scripts/eval/pc_artifacts.py; applied before any synthetic noise, so the base
  policy and the actor both see them):
  pcview              single fixed camera: back side of the cube and cube points hidden behind the arm/hand removed
  pcdrop_<k>          each cube point survives with probability k (sparse returns)
  pcoutlier_<f>       a fraction f of all points becomes uniform outliers in the crop box (flying pixels / clutter)
  pcoffset_<m>        cube points shifted m metres in a random horizontal direction, fixed per trial (calibration error)
  pclag_<k>           the cloud is k control steps old (perception latency)
  pcstale_<k>         the cloud is refreshed every k control steps (low camera rate)
  dyn_<set>           arm gain, mass and delay drawn per env from a named set of ranges (DYN_SETS below)
  Conditions compose with '+', e.g. pcview+pcoffset_0.02+pclag_1+delay_1.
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
parser.add_argument("--diffusion_path", type=str, default=None, help="Override the eval cfg's base policy path.")
parser.add_argument("--policies", type=str, required=True, help="Comma list of PPO .zip paths and/or 'base'.")
parser.add_argument("--conditions", type=str, default="nominal")
parser.add_argument("--num_envs", type=int, default=512)
parser.add_argument("--num_trials", type=int, default=2)
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--output_dir", type=str, required=True)
parser.add_argument("--video", action="store_true", default=False)
parser.add_argument("--outcome_obs", action="store_true", default=False,
                    help="meta-episodes: add the meta_outcome obs (policies trained with memory_inputs=proprio_outcome; "
                         "other recurrent policies then fail to load, so evaluate them in a separate run)")
parser.add_argument("--memory_ablation", type=str, default="none", choices=["none", "reset", "shuffle", "onehot1", "fresh"],
                    help="recurrent policies, metacube: what the policy carries into attempts 2+. reset: zero LSTM "
                         "state; shuffle: LSTM state of the env len(meta_levels) away (same noise level, different "
                         "cube pose); onehot1: keep memory but feed the attempt-1 one-hot; fresh: reset + onehot1 (every "
                         "attempt looks like attempt 1: no history across attempts). Tag gets __mem<mode>.")
parser.add_argument("--video_envs", type=int, default=4,
                    help="with UWLAB_RENDER_BACKEND=warp: number of envs (0..K-1) rendered side by side, 4 per row; "
                         "also writes <video>.json with the attempt and success of every frame")
parser.add_argument("--video_res", type=str, default="320x240", help="warp video: per-env panel WxH")
parser.add_argument("--pc_noise_levels", type=str, default="0,0.005,0.01,0.02,0.03,0.05,0.075,0.1,0.2,0.5,1.0",
                    help="alphas for the 'pcnoise' condition; env i gets levels[i %% L] (balanced, one level per episode)")
parser.add_argument("--base_clean_pc", action="store_true", default=False,
                    help="meta-episodes: the CFM base policy sees the clean cloud, only the PPO actor the noisy one "
                         "(must match how the recurrent policy was trained)")
parser.add_argument("--fixed_noise", action="store_true", default=False,
                    help="meta-episodes: cube noise eps held per object vertex for the whole meta-episode (as train.py "
                         "--fixed_noise), not redrawn every step")
parser.add_argument("--meta_episodes", type=int, default=3,
                    help="'metacube' condition: attempts per meta-episode (same cube start pose, one noise level)")
parser.add_argument("--meta_levels", type=str, default="0,0.02,0.05,0.075,0.1,0.2,0.3,0.5,0.75,1",
                    help="alphas for the 'metacube' condition (cube points only); env i gets levels[i %% L]")
parser.add_argument("--meta_all", action="store_true", default=False,
                    help="run every condition as --meta_episodes-attempt meta-episodes (cube pose pinned, no cube noise "
                         "unless the condition adds it), so recurrent policies can adapt across attempts")
parser.add_argument("--dyn_rand", type=str, default=None,
                    help="dynamics drawn once per trial (meta-episode), like training --dyn_rand: 'default' (arm PD gains "
                         "x U(0.6,1.3), cube mass x U(1,3), 1-step action delay with p=0.5) or "
                         "'gain_lo,gain_hi,mass_lo,mass_hi,delay_p' (e.g. held-out ranges)")
parser.add_argument("--record_pc", type=int, default=0,
                    help="pcnoise: save clean+noisy point clouds, cube and hand for envs 0..K-1 in trial 0 (for viser)")
add_speed_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
WARP_VIDEO = args_cli.video and os.environ.get("UWLAB_RENDER_BACKEND", "").strip().lower() == "warp"
if args_cli.video and not WARP_VIDEO:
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
from meta_episode import MetaEpisodeManager, PcNoise  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pc_artifacts import PcArtifacts  # noqa: E402
from safety import SafetyMonitor, add_safety_sensors  # noqa: E402
from robustness_metrics import episode_metrics, summarize  # noqa: E402

_UWLAB_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
CONTACT_N = 4.0        # N, same threshold as the cube contact obs
TRAIN_MASS = (1.0, 2.0)
TRAIN_FRIC = (0.3, 0.6)
DYN = None  # set by --dyn_rand
DYN_SETS = {  # dyn_<set> conditions; friction stays in the training range unless the condition sets it
    "dyn_indist": {"gain": (0.6, 1.3), "mass": (1.0, 3.0), "delay_p": 0.5},   # training --dyn_rand default
    "dyn_soft": {"gain": (0.4, 0.6), "mass": (3.0, 4.0), "delay_p": 1.0},     # held out: soft arm, heavy, always delayed
    "dyn_stiff": {"gain": (1.3, 1.6), "mass": (0.5, 1.0), "delay_p": 0.0},    # held out: stiff arm, light, no delay
    "dyn_xsoft": {"gain": (0.25, 0.4), "mass": (4.0, 5.0), "delay_p": 0.0},   # further out; use with +delay_2
}
PUSH_PERIOD, PUSH_LEN = 10, 2  # control steps
HAND_BODIES = ["palm_lower", "fingertip", "thumb_fingertip", "fingertip_2", "fingertip_3"]
CONTACT_SENSORS = ["palm_lower_contact", "fingertip_contact", "thumb_fingertip_contact",
                   "fingertip_2_contact", "fingertip_3_contact"]


NOISE_KINDS = ("pcnoise", "cubenoise", "metacube")
ART_KINDS = {"pcview": "view", "pcdrop": "drop", "pcoutlier": "outlier", "pcoffset": "offset", "pclag": "lag",
             "pcstale": "stale"}


def parse_one(name: str):
    if name == "nominal":
        return "nominal", None
    if name in DYN_SETS:
        return "dynset", name
    kind, _, val = name.partition("_")
    if name in NOISE_KINDS or name == "pcview":
        return name, None
    if kind not in ("mass", "fric", "armgain", "handgain", "delay", "push", "pcnoise", "cubenoise",
                    "ratelimit") + tuple(ART_KINDS):
        raise ValueError(f"unknown condition {name!r}")
    return kind, float(val)


def parse_condition(name: str) -> dict:
    """'a_1+b+c_2' -> {kind: value}; the first part's kind is the condition's primary kind."""
    return dict(parse_one(part) for part in name.split("+"))


class Perturber:
    """Applies one condition's dynamics to the live sim and restores defaults between conditions."""

    def __init__(self, isaac_env, rfs_env, meta=None):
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
        self.kind, self.val, self.mods = "nominal", None, {}
        self._orig_env_step = rfs_env.env.step
        self.pc_levels = [float(x) for x in args_cli.pc_noise_levels.split(",")]
        self.meta_levels = [float(x) for x in args_cli.meta_levels.split(",")]
        # point-cloud noise on the seg_pc obs term; with meta-episodes the manager owns it (and sets alpha at resets)
        self.meta = meta
        self.noise = meta.noise if meta is not None else PcNoise(isaac_env, cube_only=False)
        self._delay_buf = None
        self._rl_prev, self._rl_ids, self._rl_cols = None, None, None
        self._inner_step = self._orig_env_step
        self.rng = np.random.default_rng(args_cli.seed)
        self.art = PcArtifacts(self.n, isaac_env.device)

    # -- per-condition setup -------------------------------------------------
    def set_condition(self, name):
        self.mods = parse_condition(name)
        self.kind, self.val = next(iter(self.mods.items()))
        kp, kd = self.kp0.clone(), self.kd0.clone()
        for g in ("armgain", "handgain"):
            if g in self.mods:
                ids = self.arm_ids if g == "armgain" else self.hand_ids
                kp[:, ids] *= self.mods[g]
                kd[:, ids] *= self.mods[g]
        self.robot.write_joint_stiffness_to_sim(kp)
        self.robot.write_joint_damping_to_sim(kd)
        self.rfs_env.env.step = self._orig_env_step
        self._delay_buf = None
        self._rl_prev = None
        # controller-side chain: policy -> [delay] -> [rate limit] -> env
        self._inner_step = self._ratelimited_step if "ratelimit" in self.mods else self._orig_env_step
        if self.mods.get("delay", 0) > 0:
            self.rfs_env.env.step = self._delayed_step
        elif "ratelimit" in self.mods:
            self.rfs_env.env.step = self._ratelimited_step
        self.dyn = DYN_SETS[self.mods["dynset"]] if "dynset" in self.mods else DYN
        if getattr(self.env, "_dyn_rand", None) is not None:  # left over from a dyn_* condition
            self.env._dyn_rand["delay"].zero_()
        if self.rfs_env.env_factors is not None:
            self.rfs_env.env_factors.extra_delay = int(self.mods.get("delay", 0))
        self.art.configure({ART_KINDS[k]: (1.0 if v is None else v) for k, v in self.mods.items() if k in ART_KINDS})
        self.noise.pre = self.art if self.art.active else None
        self._clear_push()

    @property
    def has_pc(self):
        return any(k in NOISE_KINDS or k in ART_KINDS for k in self.mods)

    @property
    def pc_alpha(self):
        return self.noise.alpha

    def before_reset(self):
        """Set the per-env point-cloud noise level before reset so warmup/history observations are noisy too."""
        a = torch.zeros(self.n, device=self.env.device)
        nk = next((k for k in self.mods if k in NOISE_KINDS), None)
        if nk is not None:
            if self.mods[nk] is None:
                levels = self.meta_levels if nk == "metacube" else self.pc_levels
                lv = torch.tensor(levels, device=self.env.device)
                a = lv[torch.arange(self.n, device=self.env.device) % len(lv)]
            else:
                a[:] = self.mods[nk]
        self.noise.cube_only = nk in ("cubenoise", "metacube")
        self.art.resample_offset()
        self.noise.alpha.copy_(a)
        if self.meta is not None:  # every trial starts a new meta-episode; the manager sets alpha at the reset
            self.meta.alpha_fn = lambda ids, a=a: a[ids]
            self.meta.force_new_meta()

    def _delayed_step(self, action):
        k = int(self.mods["delay"])
        if self._delay_buf is None:
            self._delay_buf = deque([action.clone()] * k, maxlen=k + 1)
        self._delay_buf.append(action.clone())
        return self._inner_step(self._delay_buf.popleft())

    def _ratelimited_step(self, action):
        """Deployment-style safety filter: each arm joint target moves at most ratelimit (rad/s) x control dt per
        control step from the previous filtered target. Envs that were just reset restart from their joint state."""
        if self._rl_ids is None:
            term = next(iter(self.env.action_manager._terms.values()))
            jids = term._joint_ids
            jids = list(range(self.robot.num_joints)) if isinstance(jids, slice) else list(jids)  # slice = all joints
            names = [self.robot.joint_names[i] for i in jids]
            self._rl_cols = torch.tensor([i for i, nm in enumerate(names) if nm.startswith("panda_joint")],
                                         device=self.env.device)
            self._rl_ids = torch.tensor(jids, device=self.env.device)[self._rl_cols]
            assert len(self._rl_cols) == 7, names
        q = self.robot.data.joint_pos[:, self._rl_ids]
        if self._rl_prev is None:
            self._rl_prev = q.clone()
        fresh = self.env.episode_length_buf == 0
        self._rl_prev[fresh] = q[fresh]
        step = float(self.mods["ratelimit"]) * self.env.step_dt
        a = action.clone()
        tgt = self._rl_prev + (a[:, self._rl_cols] - self._rl_prev).clamp(-step, step)
        a[:, self._rl_cols] = tgt
        self._rl_prev = tgt
        return self._orig_env_step(a)

    # -- per-trial (after env reset, before warmup ends) ----------------------
    def on_trial_start(self):
        """Resample object mass/friction for this trial (training ranges unless fixed by the condition)."""
        # (the delay buffer is not cleared: the 5 warmup steps already flushed it with warmup actions)
        n = self.n
        mass_s = self.rng.uniform(*(self.dyn["mass"] if self.dyn else TRAIN_MASS), size=n)
        if self.dyn:  # arm PD gain scale and action-delay flag, same for every attempt of the meta-episode
            from dynamics_rand import _state
            st = _state(self.env)
            g = torch.tensor(self.rng.uniform(*self.dyn["gain"], size=n), dtype=self.kp0.dtype, device=self.kp0.device)
            g = g * self.mods.get("armgain", 1.0)
            st["gain"].copy_(g)
            st["delay"].copy_(torch.tensor(self.rng.uniform(size=n) < self.dyn["delay_p"], device=self.env.device))
            ids = self.arm_ids
            self.robot.write_joint_stiffness_to_sim(self.kp0[:, ids] * g[:, None], joint_ids=ids)
            self.robot.write_joint_damping_to_sim(self.kd0[:, ids] * g[:, None], joint_ids=ids)
        fric = self.rng.uniform(*TRAIN_FRIC, size=n)
        if "mass" in self.mods:
            mass_s[:] = self.mods["mass"]
        if "fric" in self.mods:
            fric[:] = self.mods["fric"]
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
        if "push" not in self.mods:
            return
        phase = step_idx % PUSH_PERIOD
        if phase == 0:
            d = torch.randn(self.n, 3, device=self.env.device)
            self._push_f = d / d.norm(dim=1, keepdim=True) * (self.mods["push"] * self.weight)[:, None]
        self._clear_push()
        if phase < PUSH_LEN:
            # re-set every step: the composer stores the force in the body frame at the time of the call
            f = self._push_f
            self.obj.permanent_wrench_composer.set_forces_and_torques(
                forces=f[:, None, :].contiguous(), torques=torch.zeros_like(f)[:, None, :].contiguous(), is_global=True)

    def _clear_push(self):
        self.obj.permanent_wrench_composer.reset()


class FlatModel:
    """Flat SB3 PPO model; drops obs keys it was not trained with (meta_* keys when meta-episodes are on)."""

    def __init__(self, model):
        self.m = model
        self.keys = set(model.observation_space.spaces)

    def begin_meta(self):
        pass

    def predict(self, obs, deterministic=False):
        return self.m.predict({k: v for k, v in obs.items() if k in self.keys}, deterministic=deterministic)


class RecurrentModel:
    """RecurrentRFSPPO model: carries the LSTM state; begin_meta() starts a new meta-episode (state reset)."""

    def __init__(self, model, ablation="none", shuffle_shift=1):
        self.policy = model.policy
        self.state, self.start = None, True
        self.ablation, self.shift, self.att = ablation, shuffle_shift, 0

    def begin_meta(self):
        self.state, self.start, self.att = None, True, 0

    def begin_attempt(self, att):
        """Called before attempt att (0-based) > 0 of a meta-episode: apply the memory ablation."""
        self.att = att
        if self.ablation in ("reset", "fresh"):
            self.state, self.start = None, True
        elif self.ablation == "shuffle" and self.state is not None:
            self.state = tuple(torch.roll(x, self.shift, dims=1) for x in self.state)

    def predict(self, obs, deterministic=False):
        if self.ablation in ("onehot1", "fresh") and self.att > 0:
            obs = dict(obs)
            oh = np.zeros_like(obs["meta_ep_onehot"])
            oh[:, 0] = 1
            obs["meta_ep_onehot"] = oh
        n = next(iter(obs.values())).shape[0]
        es = np.full(n, 1.0 if self.start else 0.0, dtype=np.float32)
        act, self.state = self.policy.predict(obs, self.state, es, deterministic=deterministic)
        self.start = False
        return act, {}


def portable_custom_objects(path: str, env=None) -> dict:
    """custom_objects for SB3 .load() that skip unpickling everything not needed for inference (spaces, schedules,
    buffers, _last_obs): checkpoints pickled under numpy 2 (local venv) otherwise fail in the numpy 1 container
    ('No module named numpy._core'). Only policy_class / policy_kwargs / rollout_buffer_class are unpickled."""
    import zipfile
    data = json.loads(zipfile.ZipFile(path).read("data"))
    keep = {"policy_class", "policy_kwargs", "rollout_buffer_class"}
    co = {k: None for k, v in data.items() if isinstance(v, dict) and ":serialized:" in v and k not in keep}
    co["lr_schedule"] = lambda _: 3e-4
    co["clip_range"] = lambda _: 0.2
    if env is not None:
        co["observation_space"] = env.observation_space
        co["action_space"] = env.action_space
    return co


def is_recurrent_zip(path: str) -> bool:
    import io
    import zipfile
    with zipfile.ZipFile(path) as z:
        return any(k.startswith("lstm_actor") for k in torch.load(io.BytesIO(z.read("policy.pth")), map_location="cpu"))


def split_mode(pol: str):
    """'<zip>@oracle' -> (zip, 'oracle'): how an RMA checkpoint gets its latent (rma.RMAModel); default 'adapt'."""
    path, _, mode = pol.partition("@")
    return path, mode or "adapt"


def is_rma_zip(path: str) -> bool:
    import io
    import zipfile
    with zipfile.ZipFile(path) as z:
        return any(k.startswith("adaptation.") for k in torch.load(io.BytesIO(z.read("policy.pth")), map_location="cpu"))


class BasePolicy:
    """No RFS: zero residual, N(0, I) noise, i.e. sampling the base CFM."""

    def __init__(self, rfs_env):
        self.r = rfs_env

    def begin_meta(self):
        pass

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


_VIEWPORTS = []
_FRAME_SUCC = []
_SAFETY = None


def run_trial(rfs_env, isaac_env, model, pert, frames_out=None, pc_out=None, reset=True, obs_np=None):
    """One synchronized episode in all envs; returns (per-step traces (T, N) for robustness_metrics, last obs).
    pc_out: dict to fill with per-step point clouds / poses of envs 0..K-1 (K = args_cli.record_pc).
    reset=False continues after an auto-reset (next attempt of a meta-episode) from obs_np."""
    dev = rfs_env.device
    if reset:
        pert.before_reset()
        model.begin_meta()
        obs_dict, _ = rfs_env.reset()
        # mass/friction set after reset events and warmup; takes effect from the first policy step
        pert.on_trial_start()
        if rfs_env.env_factors is not None:  # the obs above still has the dynamics from before on_trial_start
            rfs_env.env_factors.dirty = True
            obs_dict["policy"][rfs_env._env_factor_key] = rfs_env.env_factors.get()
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
    tr["safety"] = []  # (N, len(SAFETY_KEYS)) per-step peaks over the step's physics substeps (NaN: step held a reset)
    _SAFETY.pop()
    _SAFETY.forget_velocity()  # the reset/warmup before this attempt is not measured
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
            noisy = pert.noise.last_noisy if pert.noise.last_noisy is not None else rfs_env.last_obs["policy"]["seg_pc"]
            for k, v in (("pc_noisy", noisy[:K]), ("pc_clean", pert.noise.last_clean[:K]),
                         ("cube_pose", torch.cat([pos[:K] - origins[:K], obj.data.root_quat_w[:K]], 1)),
                         ("hand_pos", scene["robot"].data.body_pos_w[:K][:, hand_ids] - origins[:K, None]),
                         ("succ", m["is_success"][:K].float()),
                         ("pc_objmask", pert.noise.last_objmask[:K] if pert.noise.last_objmask is not None
                          else torch.zeros(K, 1, device=dev))):
                pc_out.setdefault(k, []).append(v.detach().float().cpu().numpy().astype(bool if k == "pc_objmask" else np.float16 if k.startswith("pc") else np.float32))

        pert.before_step(t)
        action, _ = model.predict(obs_np, deterministic=False)
        obs_dict, _, term, trunc, _ = rfs_env.step(torch.as_tensor(action, dtype=torch.float32, device=dev))
        obs_np = _sb3_process_obs(obs_dict)
        if frames_out is not None and _VIEWPORTS:
            imgs = [v.render() for v in _VIEWPORTS]
            imgs += [np.zeros_like(imgs[0])] * ((-len(imgs)) % 4 if len(imgs) > 4 else 0)
            rows = [np.concatenate(imgs[i:i + 4], 1) for i in range(0, len(imgs), 4)]
            frames_out.append(np.concatenate(rows, 0))
            _FRAME_SUCC.append(m["is_success"][: len(_VIEWPORTS)].float().cpu().numpy().tolist())
        elif frames_out is not None:
            rgb = scene["fixed_camera"].data.output["rgb"][:4, ..., :3].cpu().numpy()  # envs 0-3 -> 2x2 grid
            if len(rgb) == 4:
                rgb = np.concatenate([np.concatenate(rgb[:2], 1), np.concatenate(rgb[2:], 1)], 0)
            else:
                rgb = rgb[0]
            frames_out.append(rgb.copy())
        ended = (term | trunc).to(dev)
        tr["safety"].append(_SAFETY.pop(discard=ended | done))
        done |= ended
        if bool(done.all()):
            break
    pert._clear_push()
    out = {k: torch.stack(v).cpu().numpy() for k, v in tr.items()}
    out["pc_alpha"] = pert.pc_alpha.cpu().numpy()[None]  # (1, N)
    return out, obs_np


def retry_io(fn, tries: int = 30, wait: float = 60.0):
    """Run a file write again if it fails: the shared cluster filesystem is sometimes briefly full."""
    for i in range(tries):
        try:
            return fn()
        except OSError as e:
            if i == tries - 1:
                raise
            print(f"[robust] write failed ({e}); retry {i + 1}/{tries - 1} in {wait:.0f}s", flush=True)
            time.sleep(wait)


def append_line(path: str, line: str):
    """Append one line; a failed write is rolled back so that a retry cannot leave a partial line."""
    size = os.path.getsize(path) if os.path.exists(path) else 0
    try:
        with open(path, "a") as f:
            f.write(line + "\n")
    except OSError:
        if os.path.exists(path):
            os.truncate(path, size)
        raise


def main():
    eval_cfg = yaml.safe_load(open(args_cli.eval_cfg))
    cfg = yaml.safe_load(open(os.path.join(_UWLAB_DIR, args_cli.rfs_cfg)))
    ppo_cfg, rfs_cfg = cfg["ppo"], cfg["rfs"]
    apply_speed_overrides(rfs_cfg, args_cli)
    device = eval_cfg.get("device", "cuda:0")
    task_id = eval_cfg["task_id"]

    # RL mode strips the scene cameras; for video keep the per-env fixed camera (eval mode, RGB only)
    run_mode = EVAL_MODE if (args_cli.video and not WARP_VIDEO) else RL_MODE
    env_cfg = parse_franka_leap_env_cfg(task_id, run_mode=run_mode, device=device, num_envs=args_cli.num_envs)
    if args_cli.video and not WARP_VIDEO:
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
    add_safety_sensors(env_cfg.scene)  # table-contact sensors for the safety proxies (scripts/eval/safety.py)
    env = gym.make(task_id, cfg=env_cfg)

    policies = [p.strip() for p in args_cli.policies.split(",") if p.strip()]
    ckpts = [p for p in policies if p != "base"]
    recurrent = {p: is_recurrent_zip(split_mode(p)[0]) for p in ckpts}
    rma = {p: is_rma_zip(split_mode(p)[0]) for p in ckpts}
    conds = [c.strip() for c in args_cli.conditions.split(",") if c.strip()]
    use_meta = any(recurrent.values()) or any(c.startswith("metacube") for c in conds) or args_cli.meta_all
    asym = (True if any(recurrent.values()) else resolve_asymmetric_ac(False, rfs_cfg, split_mode(ckpts[0])[0])) if ckpts else False
    rfs_env = RFSWrapper.from_cfg(
        env, diffusion_path=args_cli.diffusion_path or eval_cfg["diffusion_path"], rfs_cfg=rfs_cfg, gamma=ppo_cfg["gamma"],
        noise_dims=parse_dims(rfs_cfg["noise_dims"]), residual_dims=parse_dims(rfs_cfg.get("residual_dims") or ""),
        asymmetric_ac=asym)
    isaac_env = rfs_env.env.unwrapped
    global _VIEWPORTS, _SAFETY
    _SAFETY = SafetyMonitor(isaac_env)
    _VW, _VH = (int(x) for x in args_cli.video_res.split("x"))
    if WARP_VIDEO:  # Warp ray-traced views of envs 0..K-1 (no RTX needed, e.g. H200)
        from uwlab.render.warp_viewport import WarpViewport, WarpViewportCfg
        _VIEWPORTS = [WarpViewport(isaac_env, WarpViewportCfg(env_index=i, width=_VW, height=_VH))
                      for i in range(min(args_cli.video_envs, args_cli.num_envs))]
    if any(rma.values()):
        from rma import EnvFactors
        rfs_env.attach_env_factors(EnvFactors(isaac_env))
    meta = None
    if use_meta:
        meta = MetaEpisodeManager(isaac_env, n_episodes=args_cli.meta_episodes, alpha_range=(0.0, 0.0), cube_only=True,
                                  fixed_noise=args_cli.fixed_noise)
        rfs_env.attach_meta(meta, base_clean_pc=args_cli.base_clean_pc, outcome_obs=args_cli.outcome_obs)
    sb3_env = Sb3VecEnvWrapper(rfs_env)
    global DYN
    if args_cli.dyn_rand:
        from dynamics_rand import DYN_RAND_DEFAULTS, install_action_delay
        d = dict(DYN_RAND_DEFAULTS) if args_cli.dyn_rand == "default" else \
            dict(zip(DYN_RAND_DEFAULTS, map(float, args_cli.dyn_rand.split(","))))
        DYN = {"gain": (d["gain_lo"], d["gain_hi"]), "mass": (d["mass_lo"], d["mass_hi"]), "delay_p": d["delay_p"]}
        install_action_delay(rfs_env)  # before Perturber captures env.step, so condition step chains keep it
        print(f"[robust] dynamics per meta-episode: {DYN}", flush=True)
    elif any("dynset" in parse_condition(c) for c in conds):
        from dynamics_rand import install_action_delay
        install_action_delay(rfs_env)
    pert = Perturber(isaac_env, rfs_env, meta)
    em = isaac_env.event_manager
    interval_terms = em.active_terms.get("interval", []) if isinstance(em.active_terms, dict) else []
    print(f"[robust] interval (mid-episode) events: {interval_terms or 'none'}; "
          f"terminations: {isaac_env.termination_manager.active_terms}", flush=True)
    print(f"[robust] cube default mass {pert.mass0[0, 0].item():.4f} kg, weight {pert.weight[0].item():.3f} N", flush=True)

    os.makedirs(args_cli.output_dir, exist_ok=True)
    res_path = os.path.join(args_cli.output_dir, "results.jsonl")
    extra_keys = meta is not None or rfs_env.env_factors is not None
    for pol in policies:
        if pol == "base":
            model, tag = BasePolicy(rfs_env), "base"
        elif recurrent[pol]:
            from recurrent_ppo import RecurrentRFSPPO
            model = RecurrentModel(RecurrentRFSPPO.load(pol, env=sb3_env, print_system_info=False,
                                                        custom_objects=portable_custom_objects(pol, sb3_env)),
                                   ablation=args_cli.memory_ablation, shuffle_shift=len(pert.meta_levels))
            tag = os.path.basename(os.path.dirname(pol)) + "__" + os.path.splitext(os.path.basename(pol))[0]
            if args_cli.memory_ablation != "none":
                tag += f"__mem{args_cli.memory_ablation}"
        elif rma[pol]:
            import gymnasium as _gym
            from rma import RMAModel, RMAPolicy
            path, mode = split_mode(pol)
            co = portable_custom_objects(path)
            co["policy_class"] = RMAPolicy
            co["observation_space"] = _gym.spaces.Dict(
                {k: v for k, v in sb3_env.observation_space.spaces.items() if not k.startswith("meta_")})
            co["action_space"] = sb3_env.action_space
            model = RMAModel(PPO.load(path, env=None, custom_objects=co, print_system_info=False, device=rfs_env.device), mode)
            tag = os.path.basename(os.path.dirname(path)) + "__" + os.path.splitext(os.path.basename(path))[0] + f"__{mode}"
        else:
            # with meta-episodes the env obs has extra meta_* keys, so skip SB3's space check and filter keys instead
            co = portable_custom_objects(pol, None if extra_keys else sb3_env)
            if asym:
                co["policy_class"] = AsymmetricActorCriticPolicy
            if extra_keys:  # flat policy: its own obs space = the env's minus the meta_* / RMA keys
                import gymnasium as _gym
                co["observation_space"] = _gym.spaces.Dict(
                    {k: v for k, v in sb3_env.observation_space.spaces.items()
                     if not k.startswith("meta_") and k != getattr(rfs_env, "_env_factor_key", None)})
                co["action_space"] = sb3_env.action_space
            model = FlatModel(PPO.load(pol, env=None, custom_objects=co, print_system_info=False,
                                       device=rfs_env.device))
            tag = os.path.splitext(os.path.basename(pol))[0]
        for cond in conds:
            t0 = time.time()
            pert.set_condition(cond)
            n_att = args_cli.meta_episodes if (pert.kind == "metacube" or args_cli.meta_all) else 1
            traces_att = [[] for _ in range(n_att)]
            for trial in range(args_cli.num_trials):
                frames = [] if (args_cli.video and trial == 0) else None
                pc_rec = {} if (args_cli.record_pc and trial == 0 and pert.has_pc) else None
                obs_np, att_start = None, []
                frame_att, _FRAME_SUCC[:] = [], []
                for att in range(n_att):
                    if frames is not None:
                        frame_att.append(len(frames))
                    if att > 0 and hasattr(model, "begin_attempt"):
                        model.begin_attempt(att)
                    att_start.append(len(pc_rec["succ"]) if pc_rec else 0)
                    tr_a, obs_np = run_trial(rfs_env, isaac_env, model, pert, frames, pc_rec, reset=att == 0, obs_np=obs_np)
                    traces_att[att].append(tr_a)
                if pc_rec:
                    rec = {k: np.stack(v) for k, v in pc_rec.items()}
                    rec["attempt_start"] = np.array(att_start)
                    rec["alpha"] = pert.pc_alpha[: args_cli.record_pc].cpu().numpy()
                    rec["target"] = np.array([0.55, 0.0, 0.35], np.float32)
                    np.savez_compressed(os.path.join(args_cli.output_dir, f"pcrec__{tag}__{cond}.npz"), **rec)
                if frames:
                    import imageio
                    vdir = os.path.join(args_cli.output_dir, "videos")
                    os.makedirs(vdir, exist_ok=True)
                    fps = 1.0 / (isaac_env.cfg.sim.dt * isaac_env.cfg.decimation)
                    imageio.mimsave(os.path.join(vdir, f"{tag}__{cond}.mp4"), frames, fps=fps)
                    if _VIEWPORTS:
                        with open(os.path.join(vdir, f"{tag}__{cond}.json"), "w") as f:
                            json.dump({"attempt_start_frame": frame_att, "succ": _FRAME_SUCC, "fps": fps,
                                       "alpha": pert.pc_alpha[: len(_VIEWPORTS)].cpu().numpy().tolist()}, f)
            for att, traces in enumerate(traces_att):
              cname = f"{cond}_att{att + 1}" if n_att > 1 else cond
              T = min(x["succ"].shape[0] for x in traces)
              tr = {k: np.concatenate([x[k][:T] for x in traces], axis=1) for k in traces[0]}  # pc_alpha: (1, N_total)
              retry_io(lambda: np.savez_compressed(os.path.join(args_cli.output_dir, f"traces__{tag}__{cname}.npz"), **tr))
              s = summarize(episode_metrics(tr))
              s.update(policy=tag, policy_path=pol, condition=cname, seconds=round(time.time() - t0, 1))
              if pert.art.active:
                  s["pc_artifacts"] = {k: round(v, 4) for k, v in pert.art.stats.items()}
              retry_io(lambda: append_line(res_path, json.dumps(s)))
              print(f"[robust] {tag:16s} {cname:14s} succ {s['success']:.3f} ever {s['success_ever']:.3f} "
                  f"first_try {s['first_try']:.3f} ft_reach {s['first_try_reach']:.3f} ft_lift {s['first_try_lift']:.3f} reaches {s['n_reach']:.2f} "
                  f"interrupted {s['n_interrupted']} "
                  f"({s['seconds']}s)", flush=True)
        pert.set_condition("nominal")
    rfs_env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
