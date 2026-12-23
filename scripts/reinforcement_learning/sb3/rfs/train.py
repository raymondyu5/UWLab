"""
Train an RFS (Residual Flow-matching RL) policy with PPO.

All algorithm parameters are in configs/rl/rfs_cfg.yaml.
CLI handles env setup and infrastructure only.

Usage (inside container):
    # Grasp task (default eval spawn: cardinal_3x3 from rfs_cfg.yaml)
    ./uwlab.sh -p scripts/reinforcement_learning/sb3/rfs/train.py \\
        --task UW-FrankaLeap-GraspPinkCup-IkRel-v0 \\
        --num_envs 1024 \\
        --diffusion_path logs/real/mini_18/cfm/pcd_cfm/horizon_4_nobs_1 \\
        --headless

    # Pour task (use narrow ±5cm eval grid)
    ./uwlab.sh -p scripts/reinforcement_learning/sb3/rfs/train.py \\
        --task UW-FrankaLeap-PourBottle-IkRel-v0 \\
        --num_envs 1024 \\
        --diffusion_path logs/real/.../cfm/pcd_cfm/horizon_4_nobs_1 \\
        --eval_spawn random_1_trial \\
        --headless
"""

import argparse
import contextlib
import os
import signal
import sys
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from isaaclab.app import AppLauncher
from uwlab.utils.paths import setup_third_party_paths

_RFS_DIR = os.path.dirname(os.path.abspath(__file__))
if _RFS_DIR not in sys.path:
    sys.path.insert(0, _RFS_DIR)
from speed_args import add_speed_args, apply_speed_overrides  # noqa: E402

parser = argparse.ArgumentParser(description="Train RFS policy with PPO.")

# Env / infra
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--video", action="store_true", default=False)
parser.add_argument("--video_length", type=int, default=200)
parser.add_argument("--video_interval", type=int, default=2000)
parser.add_argument("--checkpoint", type=str, default=None, help="Resume PPO from .zip file.")

# RFS — override individual config values from the YAML if needed
parser.add_argument("--diffusion_path", type=str, required=True)
parser.add_argument("--cfg", type=str, default="configs/rl/rfs_cfg.yaml",
                    help="Path to RFS config YAML.")
parser.add_argument("--noise_dims", type=str, default=None,
                    help="Override rfs.noise_dims. Format: 'start:end'.")
parser.add_argument("--residual_dims", type=str, default=None,
                    help="Override rfs.residual_dims. Format: 'start:end'.")
parser.add_argument("--eval_interval", type=int, default=None,
                    help="Override eval.interval.")
parser.add_argument("--eval_spawn", type=str, default=None,
                    help="Override eval.spawn config name.")
add_speed_args(parser)
parser.add_argument("--no_eval_at_start", action="store_true", default=False,
                    help="Skip the eval round at training start (useful for profiling).")
parser.add_argument("--no_eval_video", action="store_true", default=False)
parser.add_argument("--eval_plots", action="store_true", default=False,
                    help="Legacy alias for --eval_debug_plots.")
parser.add_argument("--eval_debug_plots", action="store_true", default=False,
                    help="Enable heavy per-step debug plots (pose/reward).")
parser.add_argument("--asymmetric_ac", action="store_true", default=False,
                    help="Asymmetric AC: actor sees CFM embedding only; critic sees privileged sim state.")
parser.add_argument("--symmetric_pcd", action="store_true", default=False,
                    help="Symmetric non-privileged: both actor and critic see PCD embedding + joint history only.")

# Recurrent RFS / meta-episodes (RL^2-style; see meta_episode.py, recurrent_policy.py)
parser.add_argument("--recurrent", action="store_true", default=False,
                    help="LSTM actor + critic (RecurrentAsymmetricPolicy, RecurrentRFSPPO). Needs --asymmetric_ac and "
                         "--meta_episodes; cfg ppo.lstm_hidden / ppo.seq_len.")
parser.add_argument("--meta_episodes", type=int, default=0,
                    help="Group N consecutive episodes into a meta-episode (same object start pose, one noise level); "
                         "done only at meta-episode ends. 0 = off.")
parser.add_argument("--cube_noise", type=str, default=None,
                    help="'lo:hi': per-meta-episode point-cloud noise level a ~ U[lo, hi] on the object's points only, "
                         "x' = (1-a) x + a N(0, I). Needs --meta_episodes.")
parser.add_argument("--safety_stop", type=str, default=None,
                    help="End episodes (terminal) on a safety-limit violation, like the real robot's safety stop: "
                         "'default' (1.5x base-policy limits: EE 0.717 m/s, arm qd 1.163x Panda limit, table force 58 N) "
                         "or 'ee_v,qd_frac,force'. See scripts/eval/safety.py.")
parser.add_argument("--dyn_rand", type=str, default=None,
                    help="Per-episode dynamics randomization: 'default' (arm PD gains x U(0.6,1.3), object mass x U(1,3), "
                         "1-step action delay with p=0.5) or 'gain_lo,gain_hi,mass_lo,mass_hi,delay_p'. See dynamics_rand.py.")
parser.add_argument("--rma", action="store_true", default=False,
                    help="RMA phase 1 (rma.py): the actor also gets a latent of the true dynamics, encoder trained by PPO. "
                         "Needs --asymmetric_ac and --dyn_rand default.")
parser.add_argument("--rma_adapt", type=str, default=None,
                    help="RMA phase 2: phase-1 .zip; freezes it and trains the adaptation module (latent from history).")
parser.add_argument("--total_timesteps", type=int, default=600_000_000)
parser.add_argument("--per_episode_noise", action="store_true", default=False,
                    help="Resample the cube noise level at every episode (attempt), not once per meta-episode.")
parser.add_argument("--base_clean_pc", action="store_true", default=False,
                    help="The CFM base policy sees the clean point cloud; only the PPO actor (steering + residual) "
                         "sees the cube-noised one.")
parser.add_argument("--noise_curriculum", type=int, default=0,
                    help="Per-attempt noise ramp within a meta-episode (attempt k of n gets a * (1 - c (n-1-k)/(n-1))), "
                         "c decaying linearly from 1 to 0 over this many rollouts. 0 = off (fixed level).")
parser.add_argument("--init_from", type=str, default=None,
                    help="Warm-start the recurrent policy from a flat RFS PPO .zip (LSTM inputs zero-initialized), or "
                         "from a recurrent .zip (e.g. a distilled student; copied whole).")
parser.add_argument("--fixed_noise", action="store_true", default=False,
                    help="Hold the cube noise eps fixed per object vertex for the whole meta-episode (not redrawn every "
                         "step), so the noisy cube is a consistent blob.")
# Asymmetric distillation (ASTEROID-style warm start; distill.py)
parser.add_argument("--distill", action="store_true", default=False,
                    help="Instead of PPO, distill the --init_from flat policy (teacher, clean cloud) into the recurrent "
                         "student (noisy cloud + memory) with on-policy DAgger. Needs --recurrent and a flat --init_from. "
                         "With --base_clean_pc the base sees the clean cloud, otherwise the noisy one.")
parser.add_argument("--bc_coef", type=float, default=1.0, help="Distillation loss weight.")
parser.add_argument("--dagger_beta", type=float, default=0.0,
                    help="Distillation: probability an env executes the teacher for a whole meta-episode (0 = pure "
                         "on-policy student rollouts).")
parser.add_argument("--dagger_beta_rollouts", type=int, default=0,
                    help="Decay dagger_beta linearly to 0 over this many rollouts (0 = constant).")

# Wandb
parser.add_argument("--profile_interval", type=int, default=0,
                    help="Print step-timing summary every N steps (0=disabled). Also enables CachedSamplePC timing.")
parser.add_argument("--wandb_project", type=str, default=None)
parser.add_argument("--wandb_run_name", type=str, default=None)

# Distributed
parser.add_argument("--distributed", action="store_true", default=False,
                    help="Run training with multiple GPUs via torch.distributed.")

AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

# UWLAB_RENDER_BACKEND=warp renders videos with Warp (uwlab.render.warp_viewport): no RTX app, so it runs on H200s.
if args_cli.video and os.environ.get("UWLAB_RENDER_BACKEND", "").lower() != "warp":
    args_cli.enable_cameras = True

sys.argv = [sys.argv[0]] + hydra_args

# Sibling modules (wrapper, eval_callback, ...) are imported by bare name.
setup_third_party_paths()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


def cleanup_pbar(*args):
    import gc
    for obj in gc.get_objects():
        if "tqdm_rich" in type(obj).__name__:
            obj.close()
    raise KeyboardInterrupt


signal.signal(signal.SIGINT, cleanup_pbar)

"""Rest everything follows."""

import gymnasium as gym
import torch
import torch.nn as nn
import wandb
import yaml
from stable_baselines3 import PPO

from stable_baselines3.common.logger import configure as sb3_configure

from isaaclab.utils.io import dump_yaml
from isaaclab_rl.sb3 import Sb3VecEnvWrapper
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

import uwlab_tasks  # noqa: F401

from wrapper import RFSWrapper, parse_dims as _parse_dims
from gpu_vec_env import GpuSb3VecEnvWrapper
from eval_callback import RFSEvalCallback
from callbacks import WandbNoisePredCallback, WandbRewardTermCallback, WandbOutputFormat, WandbSafetyStopCallback
from asymmetric_policy import AsymmetricActorCriticPolicy
from regularized_ppo import RegularizedPPO
from real_dataset import RealDatasetLoader
from buffers import GpuDictRolloutBuffer
from meta_episode import MetaEpisodeManager
from meta_callbacks import MetaTrainLogCallback
from uwlab.eval.spawn import load_spawn_cfg


# TF32: use tensor cores for matmul/conv, ~3x throughput with negligible precision loss.
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# Distributed init: must happen after AppLauncher (CUDA context exists) and after torch import.
# Reads WORLD_SIZE/RANK/LOCAL_RANK set by torch.distributed.run — same pattern as rsl_rl.
if args_cli.distributed:
    _local_rank = int(os.environ.get("LOCAL_RANK", 0))
    _global_rank = int(os.environ.get("RANK", 0))
    _world_size = int(os.environ.get("WORLD_SIZE", 1))
    if not torch.distributed.is_initialized():
        torch.distributed.init_process_group(backend="nccl", rank=_global_rank, world_size=_world_size)
    torch.cuda.set_device(_local_rank)
    print(f"[rank {_global_rank}/{_world_size}] distributed initialized={torch.distributed.is_initialized()}, device=cuda:{_local_rank}")


_ACT_FNS = {"elu": nn.ELU, "tanh": nn.Tanh, "relu": nn.ReLU}


def _load_cfg(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _short_task(task: str) -> str:
    """'UW-FrankaLeap-GraspBottle-IkRel-v0' -> 'GraspBottle'"""
    import re
    name = task
    if name.startswith("UW-FrankaLeap-"):
        name = name[len("UW-FrankaLeap-"):]
    name = re.sub(r"-(IkRel-)?v\d+$", "", name)
    return name


def _format_ckpt_meta(meta: dict | None) -> str:
    if not meta:
        return "unavailable"
    parts = []
    for key in ("epoch", "global_step", "best_val_mse", "best_model_score"):
        if key in meta:
            value = meta[key]
            if isinstance(value, float):
                parts.append(f"{key}={value:.6g}")
            else:
                parts.append(f"{key}={value}")
    return ", ".join(parts) if parts else "unavailable"


def _enable_pcd_timing(env, rfs_env):
    """Turn on CachedSamplePC benchmarking for every observation term that supports it."""
    pcd_terms = []
    try:
        for group_terms in env.unwrapped.observation_manager._group_obs_term_cfgs.values():
            for term_cfg in group_terms:
                obj = getattr(term_cfg.func, "__self__", None)
                if obj is not None and hasattr(obj, "do_benchmark"):
                    obj.do_benchmark = True
                    pcd_terms.append(obj)
                    print(f"[PROFILE] Enabled CachedSamplePC timing on {type(obj).__name__}")
    except Exception as e:
        print(f"[PROFILE] Could not auto-enable CachedSamplePC timing: {e}")
    rfs_env._pcd_terms = pcd_terms


def main():
    cfg = _load_cfg(args_cli.cfg)
    ppo_cfg = cfg["ppo"]
    rfs_cfg = cfg["rfs"]
    apply_speed_overrides(rfs_cfg, args_cli)
    eval_cfg = cfg["eval"]
    reg_cfg = cfg.get("reg", None)
    use_gpu_buffer = cfg.get("gpu_buffer", True)

    # CLI overrides
    noise_dims = _parse_dims(args_cli.noise_dims or rfs_cfg["noise_dims"])
    residual_dims = _parse_dims(args_cli.residual_dims or rfs_cfg["residual_dims"])
    eval_interval = args_cli.eval_interval or eval_cfg["interval"]

    # Eval should be based on number of env steps, not PPO steps
    # env steps are scaled by residual_step
    eval_interval = eval_interval // rfs_cfg["residual_step"]
    eval_spawn = args_cli.eval_spawn or eval_cfg["spawn"]

    timestamp = datetime.now().strftime("%m%d_%H%M")
    if args_cli.distributed:
        job_id = os.environ.get("SLURM_JOB_ID", uuid4().hex[:6])
        run_name = args_cli.wandb_run_name or f"{_short_task(args_cli.task)}_{job_id}"
    else:
        run_name = args_cli.wandb_run_name or f"{_short_task(args_cli.task)}_{timestamp}_{uuid4().hex[:6]}"
    log_dir = os.path.abspath(os.path.join("logs", "rfs", run_name))
    print(f"[INFO] Run: {run_name}")
    print(f"[INFO] Logging to: {log_dir}")
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    command = " ".join(sys.orig_argv)
    (Path(log_dir) / "command.txt").write_text(command)

    if args_cli.distributed:
        device = f"cuda:{app_launcher.local_rank}"
    else:
        device = args_cli.device if args_cli.device else "cuda:0"
    env_cfg = parse_env_cfg(
        args_cli.task,
        device=device,
        num_envs=args_cli.num_envs,
    )
    env_cfg.run_mode = "rl_mode"
    env_cfg.seed = args_cli.seed + (app_launcher.local_rank if args_cli.distributed else 0)
    if hasattr(env_cfg, "table_z_range"):
        env_cfg.table_z_range = (0.0, 0.0)

    internal_warmup = int(getattr(env_cfg, "num_warmup_steps", 0))
    external_warmup = rfs_cfg.get("num_warmup_steps", 0)
    # setup_horizon() already adds internal_warmup to episode_length_s, so only extend by external.
    env_cfg.episode_length_s += external_warmup * env_cfg.decimation * env_cfg.sim.dt

    if args_cli.safety_stop:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../eval"))
        from safety import SAFETY_STOP_DEFAULTS, add_safety_stop
        lim = dict(SAFETY_STOP_DEFAULTS) if args_cli.safety_stop == "default" else \
            dict(zip(("ee_v", "qd_frac", "force"), map(float, args_cli.safety_stop.split(","))))
        add_safety_stop(env_cfg, **lim)
        print(f"[train] safety stop: {lim}")

    if args_cli.dyn_rand:
        from dynamics_rand import DYN_RAND_DEFAULTS, add_dynamics_randomization
        dyn = dict(DYN_RAND_DEFAULTS) if args_cli.dyn_rand == "default" else \
            dict(zip(DYN_RAND_DEFAULTS, map(float, args_cli.dyn_rand.split(","))))
        add_dynamics_randomization(env_cfg, **dyn)
        print(f"[train] dynamics randomization: {dyn}")

    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)

    need_render = args_cli.video or (eval_cfg["record_video"] and not args_cli.no_eval_video)
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if need_render else None)
    control_hz = 1 / (env_cfg.sim.dt * env_cfg.decimation)
    if args_cli.video:
        env = gym.wrappers.RecordVideo(env, **{
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
            "fps": control_hz
        })

    rfs_env = RFSWrapper.from_cfg(
        env,
        diffusion_path=args_cli.diffusion_path,
        rfs_cfg=rfs_cfg,
        gamma=ppo_cfg["gamma"],
        noise_dims=noise_dims,
        residual_dims=residual_dims,
        asymmetric_ac=args_cli.asymmetric_ac,
        symmetric_pcd=args_cli.symmetric_pcd,
    )
    if args_cli.dyn_rand:
        from dynamics_rand import install_action_delay
        install_action_delay(rfs_env)
    if args_cli.rma or args_cli.rma_adapt:
        assert args_cli.asymmetric_ac and args_cli.dyn_rand == "default" and use_gpu_buffer, \
            "RMA needs --asymmetric_ac, --dyn_rand default (the factor normalization assumes it) and gpu_buffer"
        assert not (args_cli.recurrent or args_cli.meta_episodes or args_cli.distributed or reg_cfg)
        from rma import EnvFactors
        rfs_env.attach_env_factors(EnvFactors(env.unwrapped))
    rfs_env.enable_metrics_cache = True  # RFSEvalCallback._on_step logs train success from it

    meta = None
    if args_cli.meta_episodes > 0:
        lo, hi = (float(x) for x in (args_cli.cube_noise or "0:0").split(":"))
        meta = MetaEpisodeManager(env.unwrapped, n_episodes=args_cli.meta_episodes, alpha_range=(lo, hi),
                                  cube_only=True, per_episode_alpha=args_cli.per_episode_noise,
                                  fixed_noise=args_cli.fixed_noise,
                                  # with --dyn_rand, arm gains and the action delay are drawn once per meta-episode
                                  # (same robot for all attempts), like mass and friction
                                  physics_terms=("randomize_object_material", "randomize_object_mass")
                                  + (("randomize_arm_gain_delay",) if args_cli.dyn_rand else ()))
        # also turns on warmup after auto-resets: every attempt has the same length
        rfs_env.attach_meta(meta, base_clean_pc=args_cli.base_clean_pc, teacher_obs=args_cli.distill,
                            outcome_obs=ppo_cfg.get("memory_inputs") == "proprio_outcome")
        if args_cli.noise_curriculum > 0:
            meta.set_curriculum(1.0)  # MetaTrainLogCallback decays it
        print(f"[INFO] Meta-episodes: {args_cli.meta_episodes} episodes, object pose pinned, "
              f"object point-cloud noise a ~ U[{lo}, {hi}], warmup after every reset, "
              f"noise curriculum over {args_cli.noise_curriculum} rollouts, per-episode noise "
              f"{args_cli.per_episode_noise}, base policy sees {'clean' if args_cli.base_clean_pc else 'noisy'} cloud, "
              f"noise eps {'fixed per meta-episode' if args_cli.fixed_noise else 'redrawn every step'}")
        print(f"[INFO] Pinned per meta-episode: {meta.pinned_physics}")
    if args_cli.distill:
        assert args_cli.recurrent and args_cli.init_from, "--distill needs --recurrent and --init_from <flat teacher zip>"
    if args_cli.recurrent:
        assert args_cli.asymmetric_ac and meta is not None and use_gpu_buffer, \
            "--recurrent needs --asymmetric_ac, --meta_episodes and gpu_buffer"
        assert reg_cfg is None, "real-data KL regularization is not supported with --recurrent"
    if args_cli.profile_interval > 0:
        rfs_env.profile_interval = args_cli.profile_interval
        _enable_pcd_timing(env, rfs_env)

    ckpt_path = getattr(rfs_env, "diffusion_ckpt_path", None)
    ckpt_resolved_path = getattr(rfs_env, "diffusion_ckpt_resolved_path", None)
    ckpt_meta = getattr(rfs_env, "diffusion_ckpt_meta", {})
    ckpt_meta_str = _format_ckpt_meta(ckpt_meta)
    print(f"[INFO] Diffusion checkpoint: {ckpt_path}")
    if ckpt_resolved_path and ckpt_resolved_path != ckpt_path:
        print(f"[INFO] Diffusion checkpoint resolved path: {ckpt_resolved_path}")
    print(f"[INFO] Diffusion checkpoint metadata: {ckpt_meta_str}")

    sb3_env = GpuSb3VecEnvWrapper(rfs_env) if use_gpu_buffer else Sb3VecEnvWrapper(rfs_env)

    print(f"[INFO] PPO observation space: {sb3_env.observation_space}")
    print(f"[INFO] PPO action space: {sb3_env.action_space}")

    is_rank0 = not args_cli.distributed or app_launcher.local_rank == 0

    if args_cli.wandb_project and is_rank0:
        ckpt_note_lines = [
            f"diffusion_ckpt={ckpt_path}",
            f"diffusion_ckpt_resolved={ckpt_resolved_path or ckpt_path}",
            f"diffusion_ckpt_meta={ckpt_meta_str}",
        ]
        wandb.init(
            project=args_cli.wandb_project,
            name=run_name,
            notes=f"{command}\n" + "\n".join(ckpt_note_lines),
            config={
                **vars(args_cli),
                **cfg,
                "diffusion_checkpoint_path": ckpt_path,
                "diffusion_checkpoint_resolved_path": ckpt_resolved_path or ckpt_path,
                "diffusion_checkpoint_meta": ckpt_meta,
            },
        )

    act_fn = _ACT_FNS[ppo_cfg.get("activation_fn", "elu")]
    agent_kwargs = dict(
        n_steps=ppo_cfg["n_steps"],
        batch_size=ppo_cfg["batch_size"],
        n_epochs=ppo_cfg["n_epochs"],
        gamma=ppo_cfg["gamma"],
        gae_lambda=ppo_cfg["gae_lambda"],
        clip_range=ppo_cfg["clip_range"],
        learning_rate=ppo_cfg["learning_rate"],
        vf_coef=ppo_cfg["vf_coef"],
        ent_coef=ppo_cfg["ent_coef"],
        target_kl=ppo_cfg["target_kl"],
        max_grad_norm=ppo_cfg["max_grad_norm"],
        policy_kwargs={
            "net_arch": ppo_cfg["net_arch"],
            "activation_fn": act_fn,
        },
        seed=args_cli.seed,
        verbose=1,
    )
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_kwargs)

    if args_cli.recurrent:
        from recurrent_policy import RecurrentAsymmetricPolicy
        from recurrent_ppo import RecurrentRFSPPO
        from recurrent_buffer import GpuRecurrentRolloutBuffer

        lstm_hidden = int(ppo_cfg.get("lstm_hidden", 256))
        agent_kwargs["policy_kwargs"]["lstm_hidden"] = lstm_hidden
        agent_kwargs["policy_kwargs"]["memory_inputs"] = ppo_cfg.get("memory_inputs", "features")
        if ppo_cfg.get("memory_adam_eps") is not None:
            agent_kwargs["policy_kwargs"]["memory_adam_eps"] = float(ppo_cfg["memory_adam_eps"])
        dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_kwargs)
        algo_cls, algo_kw = RecurrentRFSPPO, {"critic_warmup": int(ppo_cfg.get("critic_warmup", 0))}
        if args_cli.distill:
            from distill import RecurrentDistill
            algo_cls, algo_kw = RecurrentDistill, {"bc_coef": args_cli.bc_coef, "dagger_beta": args_cli.dagger_beta,
                                                   "dagger_beta_rollouts": args_cli.dagger_beta_rollouts}
        agent = algo_cls(
            RecurrentAsymmetricPolicy,
            sb3_env,
            **agent_kwargs,
            rollout_buffer_class=GpuRecurrentRolloutBuffer,
            rollout_buffer_kwargs={"seq_len": int(ppo_cfg.get("seq_len", 50)), "lstm_hidden": lstm_hidden},
            **algo_kw,
        )
        if args_cli.checkpoint is not None:
            agent = algo_cls.load(args_cli.checkpoint, env=sb3_env, print_system_info=True)
        elif args_cli.init_from is not None:
            agent.policy.load_flat_ppo(args_cli.init_from)
        if args_cli.distill:
            assert args_cli.checkpoint is None, "resuming a distillation run is not supported (teacher not saved)"
            agent.set_teacher_from_student()
            print(f"[INFO] Distillation: teacher = {args_cli.init_from} on the clean cloud, bc_coef {args_cli.bc_coef}, "
                  f"dagger beta {args_cli.dagger_beta} over {args_cli.dagger_beta_rollouts} rollouts")
    else:
        policy_cls = AsymmetricActorCriticPolicy if args_cli.asymmetric_ac else "MultiInputPolicy"
        algo_cls = RegularizedPPO
        if args_cli.rma or args_cli.rma_adapt:
            from rma import RMAAdapt, RMAPolicy
            policy_cls = RMAPolicy
            algo_cls = RMAAdapt if args_cli.rma_adapt else RegularizedPPO
        agent = algo_cls(
            policy_cls,
            sb3_env,
            **agent_kwargs,
            rollout_buffer_class=GpuDictRolloutBuffer,
            rollout_buffer_kwargs={"gpu_buffer": use_gpu_buffer},
        )
        if args_cli.rma_adapt:
            assert args_cli.checkpoint is None
            agent.init_from_phase1(args_cli.rma_adapt)
        if args_cli.checkpoint is not None:
            agent = RegularizedPPO.load(args_cli.checkpoint, env=sb3_env, print_system_info=True)

    if args_cli.distributed:
        for param in agent.policy.parameters():
            torch.distributed.broadcast(param.data, src=0)
        if is_rank0:
            print("[distributed] policy weights broadcast from rank 0 to all ranks")

    if reg_cfg is not None:
        real_loader = RealDatasetLoader(
            dataset_path=reg_cfg["real_dataset_path"],
            n_obs_steps=rfs_env._ppo_n_obs_steps,
            action_dim=rfs_env.cfm_action_dim,
            downsample_points=rfs_env.formatter.downsample_points,
            device=rfs_env.device,
        )
        agent.set_real_regularization(
            loader=real_loader,
            rfs_env=rfs_env,
            reg_coef=reg_cfg["reg_coef"],
            reg_batch_size=reg_cfg.get("reg_batch_size", 256),
            n_augmentations=reg_cfg.get("n_augmentations", 10),
            pcd_noise=reg_cfg.get("pcd_noise", 0.02),
            noise_extrinsic=reg_cfg.get("noise_extrinsic", False),
            noise_extrinsic_parameter=reg_cfg.get("noise_extrinsic_parameter", None),
        )
        print(f"[INFO] Real-state KL regularization: coef={reg_cfg['reg_coef']}, "
              f"batch={reg_cfg.get('reg_batch_size', 256)}, "
              f"n_aug={reg_cfg.get('n_augmentations', 10)}, "
              f"dataset={reg_cfg['real_dataset_path']}")

    sb3_logger = sb3_configure(folder=None, format_strings=[])
    sb3_logger.output_formats.append(WandbOutputFormat())
    agent.set_logger(sb3_logger)

    spawn_cfg = load_spawn_cfg(eval_spawn, "configs/eval/spawns")

    eval_cb = RFSEvalCallback(
        rfs_env=rfs_env,
        spawn_cfg=spawn_cfg,
        log_dir=log_dir,
        eval_interval=eval_interval,
        record_video=not args_cli.no_eval_video and eval_cfg["record_video"],
        record_scatter=True,
        record_debug_plots=(args_cli.eval_debug_plots or args_cli.eval_plots),
        verbose=1,
        eval_at_start=not args_cli.no_eval_at_start,
    )
    reward_term_cb = WandbRewardTermCallback(env)
    noise_pred_cb = WandbNoisePredCallback(rfs_env)

    callbacks = [reward_term_cb, noise_pred_cb]
    if args_cli.safety_stop:
        callbacks.append(WandbSafetyStopCallback(env))
    if is_rank0:
        if args_cli.rma_adapt:
            from rma import RMAAdaptCallback
            callbacks.append(RMAAdaptCallback(rfs_env, log_dir, eval_interval))
        elif meta is not None:
            # RFSEvalCallback resets the env (would break meta-episodes / LSTM state): log from training rollouts instead
            callbacks.append(MetaTrainLogCallback(rfs_env, log_dir=log_dir, save_interval=eval_interval,
                                                  curriculum_rollouts=args_cli.noise_curriculum))
        else:
            callbacks.append(eval_cb)

    with contextlib.suppress(KeyboardInterrupt):
        agent.learn(
            total_timesteps=args_cli.total_timesteps,
            callback=callbacks,
            progress_bar=True,
            log_interval=1,
        )

    if is_rank0:
        agent.save(os.path.join(log_dir, "model"))
        print(f"[INFO] Model saved to {os.path.join(log_dir, 'model.zip')}")

    if wandb.run is not None:
        wandb.finish()

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
