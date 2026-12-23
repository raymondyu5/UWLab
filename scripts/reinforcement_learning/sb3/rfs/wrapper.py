"""
RFS (Residual Flow-matching RL) environment wrapper.

Wraps a ManagerBasedRLEnv (IkRel-v0) with a frozen CFMPCDPolicy as base policy.
PPO acts in a compound space:
  [residual (n_residual_dims * residual_step) | noise (n_noise_dims * horizon)]

The noise is injected as the starting trajectory for CFM denoising (noise-space RL / DSRL style).
The residual is added on top of the denoised base action for specified action dims.

Usage:
    env = gym.make("UW-FrankaLeap-GraspPinkCup-IkRel-v0", cfg=env_cfg)
    rfs_env = RFSWrapper(
        env,
        diffusion_path="/path/to/cfm/checkpoint_dir",
        noise_dims=(0, 22),     # full action gets noise
        residual_dims=(6, 22),  # hand dims (6:22) get residual
        residual_scale=0.1,
    )
    sb3_env = Sb3VecEnvWrapper(rfs_env)
"""

from collections import deque
from typing import List, Optional

import gymnasium as gym
import numpy as np
import torch

try:  # imported as a package or as a bare module (rfs/ on sys.path)
    from .cfm_loader import LPFilter, _load_cfm_checkpoint  # noqa: F401  (re-exported for callers)
except ImportError:
    from cfm_loader import LPFilter, _load_cfm_checkpoint  # noqa: F401
from uwlab.eval.bc_obs_formatter import BCObsFormatter


def parse_dims(s):
    """'start:end' -> (start, end); None/empty -> None; an existing tuple passes through."""
    if s is None or isinstance(s, (tuple, list)):
        return tuple(s) if s is not None else None
    s = str(s).strip()
    if not s:
        return None
    parts = s.split(":")
    if len(parts) != 2:
        raise ValueError(f"Expected 'start:end', got: {s!r}")
    return (int(parts[0]), int(parts[1]))


def gauss_to_ball(u: torch.Tensor, radius: float) -> torch.Tensor:
    """Radial bijection R^d -> open ball B_radius (d = all non-batch dims) that pushes N(0, I) to U(B_radius):
    z = u/|u| * radius * F(|u|)^(1/d), F = chi_d CDF = P(d/2, |u|^2/2). Monotone in |u|, keeps the direction."""
    flat = u.reshape(u.shape[0], -1).float()
    d = flat.shape[1]
    r = flat.norm(dim=1, keepdim=True)
    cdf = torch.special.gammainc(torch.full_like(r, d / 2.0), 0.5 * r * r)
    rz = radius * cdf.clamp(0.0, 1.0) ** (1.0 / d)
    return (flat / r.clamp_min(1e-12) * rz).reshape(u.shape).to(u.dtype)


class RFSWrapper:
    """
    Wraps a ManagerBasedRLEnv for noise-space RL with a frozen CFMPCDPolicy base.

    PPO action space layout (flat, per-env):
        [residual (n_residual_dims * residual_step) | noise (n_noise_dims * horizon)]

    Args:
        env: Isaac Lab gymnasium env (IkRel-v0 recommended).
        diffusion_path: Directory containing checkpoints/latest.ckpt.
        residual_step: Env substeps per PPO step; also the number of per-dim residual
            vectors (must be <= CFM policy horizon). Rewards accumulate across substeps.
        noise_dims: (start, end) slice of cfm_action_dim that receives PPO noise.
        residual_dims: (start, end) slice of cfm_action_dim that receives PPO residual.
        residual_scale: Scale applied to PPO residual output (in [-1,1]) before adding.
        clip_actions: Clip arm dims to ±0.03m/±0.05rad after scaling.
        finger_smooth_alpha: LPFilter alpha for hand dims. 1.0 = disabled.
        num_warmup_steps: Zero-action warmup steps after each reset.
    """

    def __init__(
        self,
        env,
        diffusion_path: str,
        residual_step: int = 1,
        noise_dims: tuple = (0, 22),
        residual_dims: tuple = (6, 22),
        residual_scale: float = 0.1,
        clip_actions: bool = True,
        finger_smooth_alpha: float = 0.3,
        finger_start_dim: int = 6,
        num_warmup_steps: int = 0,
        asymmetric_ac: bool = False,
        symmetric_pcd: bool = False,
        gamma: float = 0.99,
        ppo_history: bool = False,
        cfm_autocast: bool = False,
        cfm_num_steps: Optional[int] = None,
        fast_substeps: bool = True,
        skip_intermediate_obs: bool = False,
        noise_map: str = "none",
    ):
        self.env = env
        self.unwrapped = env.unwrapped
        self.device = env.unwrapped.device
        if fast_substeps:  # default on (verified identical to baseline; set rfs.fast_substeps: false to disable): skip redundant per-substep sensor/actuator work (see grasp/mdp/fast_step.py)
            from uwlab_tasks.manager_based.manipulation.grasp.mdp.fast_step import enable_fast_substeps

            print(f"[RFSWrapper] fast_substeps: {enable_fast_substeps(env)}")
        self._skip_intermediate_obs = skip_intermediate_obs
        if skip_intermediate_obs:  # opt-in: only the last env step of a PPO step needs its observation computed
            from uwlab_tasks.manager_based.manipulation.grasp.mdp.fast_step import enable_skippable_obs

            enable_skippable_obs(env)
            print("[RFSWrapper] skip_intermediate_obs enabled")
        self.num_envs = env.unwrapped.num_envs
        self.residual_step = residual_step
        self.clip_actions = clip_actions
        self.residual_scale = residual_scale
        self.gamma = gamma
        self.ppo_history = ppo_history
        self.finger_start_dim = finger_start_dim

        self.asymmetric_ac = asymmetric_ac
        self.symmetric_pcd = symmetric_pcd
        self.noise_dims = noise_dims
        self.residual_dims = residual_dims
        self.noise_slice = slice(*noise_dims) if noise_dims else None
        self.residual_slice = slice(*residual_dims) if residual_dims else None
        self.n_noise = (noise_dims[1] - noise_dims[0]) if noise_dims else 0
        self.n_residual = (residual_dims[1] - residual_dims[0]) if residual_dims else 0

        # Whether to maintain PPO history + past_action buffers.
        # Always true for asymmetric_ac / symmetric_pcd (must match BC obs); else follows ppo_history flag.
        self._use_ppo_history: bool = ppo_history or asymmetric_ac or symmetric_pcd

        # PPO history buffers (separate from formatter's buffers, same update cadence).
        self._ppo_history_buf: deque | None = None       # agent_pos frames
        self._ppo_past_action_buf: deque | None = None   # past executed actions

        # Episode reward tracking for SB3 ep_rew_mean logging.
        self._ep_rewards = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

        # Cached per-env "seen" metrics over the internal residual/substeps.
        # Populated in `step()` and read by eval/logging code.
        self._metrics_seen: dict[str, torch.Tensor] | None = None

        # Expensive: computing metrics for all envs at every internal substep.
        # Keep disabled by default; eval code enables it temporarily.
        self.enable_metrics_cache: bool = False

        # Last composite action (base + residual) sent to env. Set in step().
        self.last_action: torch.Tensor | None = None
        self.last_noise_flat: torch.Tensor | None = None
        self.last_residual: torch.Tensor | None = None
        self.last_pcd_embedding: torch.Tensor | None = None

        # Per-substep rendered frames from the most recent step() call.
        # Populated only when _collect_substep_frames is True; None otherwise.
        self.last_substep_frames: list | None = None
        self._collect_substep_frames: bool = False

        # Optional true-dynamics provider (rma.EnvFactors), set via attach_env_factors().
        self.env_factors = None

        # Optional meta-episode manager (meta_episode.MetaEpisodeManager), set via attach_meta().
        self.meta = None
        self.outcome = None  # outcome_obs.OutcomeTracker (attach_meta(outcome_obs=True)): meta_outcome obs key
        self.last_inner_reset: torch.Tensor | None = None  # any env reset during the last step() (inner or meta)
        # Run the env's internal warmup plus num_warmup_steps after auto-resets too (set by attach_meta), so every
        # episode has the same number of policy steps as the first one after an explicit reset().
        self.warmup_on_auto_reset = False
        self._warned_partial_reset = False
        # Clean-base mode (attach_meta(base_clean_pc=True)): the seg_pc obs (CFM input) stays clean and the actor's
        # pcd embedding is computed from the noisy cloud (meta.noise.last_noisy).
        self.base_clean_pc = False
        # Distillation (attach_meta(teacher_obs=True)): obs key teacher_pcd_emb = embedding of the clean cloud, computed
        # as the flat policy's actor_pcd_emb would be (the CFM's pcd_feat in clean-base mode; in noisy-base mode the
        # CFM saw the noisy cloud, so it is recomputed from meta.noise.last_clean).
        self.teacher_obs = False
        self._teacher_pcd_embedding = None
        self._last_step_reward: torch.Tensor | None = None  # reward of the last step (meta_prev_reward obs)

        self.policy, metadata = _load_cfm_checkpoint(diffusion_path, self.device)
        self.policy.model = torch.compile(self.policy.model)
        if cfm_num_steps is not None:  # opt-in: fewer RK2 integration steps (changes the policy; needs a quality check)
            self.policy.num_inference_steps = int(cfm_num_steps)
        self.policy.autocast_bf16 = cfm_autocast  # opt-in bf16 CFM inference (rfs.cfm_autocast)
        self.policy_horizon = self.policy.horizon
        self.cfm_action_dim = self.policy.action_dim
        # ReFORM-PPO: "gauss_to_ball" maps the PPO noise u (Gaussian head) into the base's bounded source support
        # with the measure-preserving radial bijection N(0, I) -> U(B_l) (see gauss_to_ball). The map has no
        # parameters, so PPO ratios on u are exact, and every steered noise stays in supp(q_BC).
        assert noise_map in ("none", "gauss_to_ball"), noise_map
        self.noise_map = noise_map
        if noise_map == "gauss_to_ball":
            assert getattr(self.policy, "noise_prior", "gaussian") == "uniform_ball", \
                "noise_map gauss_to_ball needs a base trained with policy.noise_prior=uniform_ball"
            assert noise_dims is not None and (noise_dims[1] - noise_dims[0]) == self.policy.action_dim, \
                "gauss_to_ball maps the whole chunk: noise_dims must cover all action dims"
            print(f"[RFSWrapper] noise_map=gauss_to_ball, radius {self.policy.noise_radius:.3f}")

        if self.residual_step > self.policy_horizon:
            raise ValueError(
                f"residual_step ({self.residual_step}) must be <= CFM policy horizon "
                f"({self.policy_horizon}) so base_actions[:, substep] is valid for each substep."
            )

        self.n_residual_flat = self.n_residual * self.residual_step

        # Keys that CFM conditions on (used as PPO history when _use_ppo_history=True).
        self._ppo_history_obs_keys: list[str] = metadata["obs_keys"]
        self._ppo_n_obs_steps: int = metadata["n_obs_steps"]
        self._agent_pos_flat_dim: int = metadata["agent_pos_flat_dim"]
        self._use_action_history: bool = metadata["use_action_history"]
        self.diffusion_ckpt_path: str | None = metadata.get("ckpt_path")
        self.diffusion_ckpt_resolved_path: str | None = metadata.get("resolved_ckpt_path")
        self.diffusion_ckpt_meta: dict = metadata.get("ckpt_meta", {})

        self.formatter = BCObsFormatter(
            obs_keys=metadata["obs_keys"],
            image_keys=metadata["image_keys"],
            downsample_points=metadata["downsample_points"],
            device=self.device,
            n_obs_steps=metadata["n_obs_steps"],
            action_dim=self.policy.action_dim if metadata["use_action_history"] else 0,
        )

        print(f"[RFSWrapper] Diffusion obs keys from checkpoint: {metadata['obs_keys']}")
        print(f"[RFSWrapper] n_obs_steps={metadata['n_obs_steps']}, "
              f"use_action_history={metadata['use_action_history']}, "
              f"ppo_history={ppo_history}, residual_step={residual_step}")
        print(f"[RFSWrapper] noise_dims={noise_dims}, residual_dims={residual_dims}")

        total_ppo_dim = self.n_residual_flat + self.n_noise * self.policy_horizon
        print(f"[RFSWrapper] PPO action dim: {self.n_residual}*{self.residual_step} residual + "
              f"{self.n_noise}*{self.policy_horizon} noise = {total_ppo_dim}")

        # Override env action/observation spaces for SB3 compatibility.
        # Sb3VecEnvWrapper reads single_action_space at __init__ time.
        single_as = gym.spaces.Box(low=-10.0, high=10.0, shape=(total_ppo_dim,), dtype=np.float32)
        self.env.unwrapped.single_action_space = single_as
        self.env.unwrapped.action_space = gym.vector.utils.batch_space(single_as, self.num_envs)

        # Patch single_observation_space["policy"] for SB3 compatibility.
        _SKIP_OBS_KEYS = {"seg_pc", "rgb"}
        policy_obs_space = self.env.unwrapped.single_observation_space.get("policy")
        if isinstance(policy_obs_space, gym.spaces.Dict):
            if self.asymmetric_ac:
                self._setup_asymmetric_obs_space(policy_obs_space)
            elif self.symmetric_pcd:
                self._setup_symmetric_pcd_obs_space(policy_obs_space)
            else:
                # Symmetric (default): remove seg_pc/rgb, strip ee_pose to 3D.
                for k in _SKIP_OBS_KEYS:
                    policy_obs_space.spaces.pop(k, None)
                if "ee_pose" in policy_obs_space.spaces:
                    old = policy_obs_space.spaces["ee_pose"]
                    policy_obs_space.spaces["ee_pose"] = gym.spaces.Box(
                        low=old.low[..., :3], high=old.high[..., :3],
                        shape=(3,), dtype=old.dtype,
                    )
                if self.ppo_history:
                    # Replace raw per-step obs_keys with flattened history tensors.
                    for k in self._ppo_history_obs_keys:
                        policy_obs_space.spaces.pop(k, None)
                    policy_obs_space.spaces["agent_pos_history"] = gym.spaces.Box(
                        low=-np.inf, high=np.inf,
                        shape=(self._agent_pos_flat_dim,),
                        dtype=np.float32,
                    )
                    if self._use_action_history and self._ppo_n_obs_steps > 1:
                        past_dim = (self._ppo_n_obs_steps - 1) * self.cfm_action_dim
                        policy_obs_space.spaces["past_actions_history"] = gym.spaces.Box(
                            low=-np.inf, high=np.inf,
                            shape=(past_dim,),
                            dtype=np.float32,
                        )

        if finger_smooth_alpha < 1.0:
            self.finger_filter = LPFilter(alpha=finger_smooth_alpha).to(self.device)
        else:
            self.finger_filter = None

        self.num_warmup_steps = num_warmup_steps
        self.last_obs = None

        # Step profiling. Set profile_interval > 0 to enable.
        # Every `profile_interval` steps, prints mean±std of each phase in ms.
        self.profile_interval: int = 0
        self._prof_step: int = 0
        self._prof_accum: dict = {}
        self._pcd_terms: list = []  # CachedSamplePC instances, set by train.py when profiling

    _SKIP_PPO_KEYS = {"seg_pc", "rgb"}

    @classmethod
    def from_cfg(cls, env, diffusion_path: str, rfs_cfg: dict, gamma: float, noise_dims=None, residual_dims=None, **kwargs):
        """Build from the ``rfs:`` section of an RFS yaml. ``noise_dims``/``residual_dims`` ('start:end' or tuple)
        override the yaml; extra kwargs (asymmetric_ac, symmetric_pcd, ...) go straight to the constructor."""
        return cls(
            env,
            diffusion_path=diffusion_path,
            residual_step=rfs_cfg["residual_step"],
            noise_dims=parse_dims(noise_dims if noise_dims is not None else rfs_cfg.get("noise_dims")),
            residual_dims=parse_dims(residual_dims if residual_dims is not None else rfs_cfg.get("residual_dims")),
            residual_scale=rfs_cfg["residual_scale"],
            clip_actions=rfs_cfg["clip_actions"],
            finger_smooth_alpha=rfs_cfg["finger_smooth_alpha"],
            finger_start_dim=rfs_cfg.get("finger_start_dim", 6),
            num_warmup_steps=rfs_cfg.get("num_warmup_steps", 0),
            gamma=float(gamma),
            ppo_history=rfs_cfg.get("ppo_history", False),
            cfm_autocast=rfs_cfg.get("cfm_autocast", False),
            cfm_num_steps=rfs_cfg.get("cfm_num_steps"),
            fast_substeps=rfs_cfg.get("fast_substeps", True),
            skip_intermediate_obs=rfs_cfg.get("skip_intermediate_obs", False),
            noise_map=rfs_cfg.get("noise_map", "none"),
            **kwargs,
        )

    def attach_meta(self, meta, base_clean_pc: bool = False, teacher_obs: bool = False, outcome_obs: bool = False) -> None:
        """Enable meta-episodes: ``done`` fires only when a reset starts a new meta-episode, and the PPO obs get
        ``meta_*`` keys (ignored by the actor_/critic_ feature extractors; consumed by the recurrent policy):
          meta_ep_onehot (n_episodes): attempt index; meta_inner_reset (1): first obs after a reset;
          meta_alpha (1): point-cloud noise level (privileged: critic only in the recurrent policy);
          meta_proprio (D): current joint positions (latest agent_pos frame); meta_prev_action (A): last executed
          action (0 right after a reset); meta_prev_reward (1): reward of the last step (0 after reset()).
        base_clean_pc: the CFM base policy sees the clean cloud, the actor's pcd embedding the noisy one.
        teacher_obs: also add teacher_pcd_emb (clean-cloud embedding, for distilling from a flat policy that sees the
        clean cloud). Works with either base cloud: with a noisy base the teacher's (residual, steering) labels are
        what the teacher would output on the clean cloud, executed through a base that sees the noisy cloud.
        outcome_obs: also add meta_outcome (outcome_obs.py: misses / grasps / lifts / successes of the current
        attempt and a summary of the previous one; for memory_inputs="proprio_outcome").
        Call before building the SB3 vec env (it reads the obs space at construction)."""
        self.meta = meta
        self.warmup_on_auto_reset = True
        self.base_clean_pc = bool(base_clean_pc)
        self.teacher_obs = bool(teacher_obs)
        meta.noise.return_clean = self.base_clean_pc
        space = self.env.unwrapped.single_observation_space["policy"]
        box = lambda d: gym.spaces.Box(low=-np.inf, high=np.inf, shape=(d,), dtype=np.float32)
        d_pos = self._agent_pos_flat_dim // self._ppo_n_obs_steps
        space.spaces.update({"meta_ep_onehot": box(meta.n_episodes), "meta_inner_reset": box(1), "meta_alpha": box(1),
                             "meta_proprio": box(d_pos), "meta_prev_action": box(self.cfm_action_dim),
                             "meta_prev_reward": box(1)})
        if self.teacher_obs:
            space.spaces["teacher_pcd_emb"] = box(self.policy.pcd_feat_dim)
        if outcome_obs:
            from outcome_obs import OUTCOME_DIM, OutcomeTracker
            self.outcome = OutcomeTracker(self.env.unwrapped)
            space.spaces["meta_outcome"] = box(OUTCOME_DIM)

    def attach_env_factors(self, provider) -> None:
        """RMA: add the true dynamics of each env to the PPO obs (privileged). Call before building the SB3 vec env."""
        from rma import ENV_FACTOR_KEY
        self.env_factors, self._env_factor_key = provider, ENV_FACTOR_KEY
        space = self.env.unwrapped.single_observation_space["policy"]
        space.spaces[ENV_FACTOR_KEY] = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(provider.get().shape[1],),
                                                      dtype=np.float32)

    def _add_meta_obs(self, out: dict) -> dict:
        if self.env_factors is not None:
            out["policy"][self._env_factor_key] = self.env_factors.get()
        if self.meta is None:
            return out
        m = self.meta
        out["policy"]["meta_ep_onehot"] = m.ep_onehot()
        out["policy"]["meta_inner_reset"] = m.inner_reset.float().unsqueeze(-1)
        out["policy"]["meta_alpha"] = m.alpha.unsqueeze(-1).clone()
        n, dev = self.num_envs, self.device
        if self.outcome is not None:
            out["policy"]["meta_outcome"] = self.outcome.obs()
        if self._ppo_history_buf is None:  # no PPO obs at all (e.g. evaluating the base policy alone): no memory keys
            m.inner_reset.zero_()
            return out
        out["policy"]["meta_proprio"] = self._ppo_history_buf[-1].clone()
        out["policy"]["meta_prev_action"] = (self._ppo_past_action_buf[-1].clone() if self._ppo_past_action_buf
                                             else torch.zeros(n, self.cfm_action_dim, device=dev))
        r = self._last_step_reward if self._last_step_reward is not None else torch.zeros(n, device=dev)
        out["policy"]["meta_prev_reward"] = r.float().unsqueeze(-1).clone()
        if self.teacher_obs:
            t = self._teacher_pcd_embedding
            out["policy"]["teacher_pcd_emb"] = (t if t is not None else self._compute_pcd_embedding(noisy=False)).clone()
            self._teacher_pcd_embedding = None
        m.inner_reset.zero_()  # the flag marks only the first PPO obs after a reset
        return out

    @property
    def _needs_pcd_embedding(self) -> bool:
        return self.asymmetric_ac or self.symmetric_pcd

    def _setup_asymmetric_obs_space(self, policy_obs_space: gym.spaces.Dict):
        """Replace the policy obs space with actor_*/critic_* keys for asymmetric AC.

        Actor (non-privileged, matches BC training obs):
          - actor_pcd_emb:              PointNet embedding of current seg_pc
          - actor_agent_pos_history:    flattened n_obs_steps joint-pos history
          - actor_past_actions_history: flattened (n_obs_steps-1) past action history (if checkpoint uses it)

        Critic (privileged sim state):
          - critic_* for all non-PCD policy obs keys
        """
        _SKIP = self._SKIP_PPO_KEYS
        actor_spaces = {
            "actor_pcd_emb": gym.spaces.Box(
                low=-np.inf, high=np.inf,
                shape=(self.policy.pcd_feat_dim,),
                dtype=np.float32,
            ),
            "actor_agent_pos_history": gym.spaces.Box(
                low=-np.inf, high=np.inf,
                shape=(self._agent_pos_flat_dim,),
                dtype=np.float32,
            ),
        }
        if self._use_action_history and self._ppo_n_obs_steps > 1:
            past_dim = (self._ppo_n_obs_steps - 1) * self.cfm_action_dim
            actor_spaces["actor_past_actions_history"] = gym.spaces.Box(
                low=-np.inf, high=np.inf,
                shape=(past_dim,),
                dtype=np.float32,
            )
        critic_spaces = {}
        for k, space in policy_obs_space.spaces.items():
            if k in _SKIP:
                continue
            if k == "ee_pose":
                space = gym.spaces.Box(
                    low=space.low[..., :3], high=space.high[..., :3],
                    shape=(3,), dtype=space.dtype,
                )
            critic_spaces[f"critic_{k}"] = space
        policy_obs_space.spaces.clear()
        policy_obs_space.spaces.update({**actor_spaces, **critic_spaces})

    def _setup_symmetric_pcd_obs_space(self, policy_obs_space: gym.spaces.Dict):
        """Replace the policy obs space with non-privileged keys only (no actor_/critic_ prefix).

        Both actor and critic see the same obs:
          - pcd_emb:              PointNet embedding of current seg_pc
          - agent_pos_history:    flattened n_obs_steps joint-pos history
          - past_actions_history: flattened (n_obs_steps-1) past action history (if checkpoint uses it)
        """
        spaces = {
            "pcd_emb": gym.spaces.Box(
                low=-np.inf, high=np.inf,
                shape=(self.policy.pcd_feat_dim,),
                dtype=np.float32,
            ),
            "agent_pos_history": gym.spaces.Box(
                low=-np.inf, high=np.inf,
                shape=(self._agent_pos_flat_dim,),
                dtype=np.float32,
            ),
        }
        if self._use_action_history and self._ppo_n_obs_steps > 1:
            past_dim = (self._ppo_n_obs_steps - 1) * self.cfm_action_dim
            spaces["past_actions_history"] = gym.spaces.Box(
                low=-np.inf, high=np.inf,
                shape=(past_dim,),
                dtype=np.float32,
            )
        policy_obs_space.spaces.clear()
        policy_obs_space.spaces.update(spaces)

    def _update_ppo_history(self, raw_policy_obs: dict):
        """Push current obs into the PPO history buffer.

        Called once per chunk (at the PPO decision boundary, after all substeps).
        History advances at the same cadence PPO acts — one obs per chunk —
        matching the cadence at which CFM's formatter buffer is updated.
        Buffer has maxlen=n_obs_steps; oldest frame is dropped on each append.
        """
        obs_parts = []
        for key in self._ppo_history_obs_keys:
            val = raw_policy_obs[key]
            if isinstance(val, np.ndarray):
                val = torch.from_numpy(val).to(self.device)
            obs_parts.append(val.float())
        agent_pos = torch.cat(obs_parts, dim=-1)  # (B, D)

        if self._ppo_history_buf is None:
            # Initialize: fill all frames with current obs (episode-start boundary).
            self._ppo_history_buf = deque(
                [agent_pos.clone() for _ in range(self._ppo_n_obs_steps)],
                maxlen=self._ppo_n_obs_steps,
            )
        else:
            self._ppo_history_buf.append(agent_pos)

    def _get_ppo_agent_pos_history(self) -> torch.Tensor:
        """Return flattened PPO joint-pos history (B, n_obs_steps * D), oldest first."""
        return torch.stack(list(self._ppo_history_buf), dim=1).flatten(1)

    def _update_ppo_past_actions(self, action: torch.Tensor):
        """Push last executed action of chunk into PPO past-actions buffer.
        Mirrors formatter.update_action() but at chunk-boundary cadence for PPO.
        """
        if not (self._use_action_history and self._ppo_n_obs_steps > 1):
            return
        n_past = self._ppo_n_obs_steps - 1
        if self._ppo_past_action_buf is None:
            self._ppo_past_action_buf = deque(
                [torch.zeros_like(action) for _ in range(n_past)],
                maxlen=n_past,
            )
        self._ppo_past_action_buf.append(action.clone())

    def _get_ppo_past_actions(self) -> torch.Tensor:
        """Return flattened PPO past-actions history (B, (n_obs_steps-1) * A), oldest first."""
        return torch.stack(list(self._ppo_past_action_buf), dim=1).flatten(1)

    def _reset_ppo_history_for_envs(self, reset_mask: torch.Tensor, raw_policy_obs: dict):
        """Fill all history frames for reset envs with their current (post-reset) obs,
        and zero out their past-actions history."""
        if self._ppo_history_buf is not None:
            obs_parts = []
            for key in self._ppo_history_obs_keys:
                val = raw_policy_obs[key]
                if isinstance(val, np.ndarray):
                    val = torch.from_numpy(val).to(self.device)
                obs_parts.append(val.float())
            current_agent_pos = torch.cat(obs_parts, dim=-1)  # (B, D)
            for frame in self._ppo_history_buf:
                frame[reset_mask] = current_agent_pos[reset_mask]
        if self._ppo_past_action_buf is not None:
            for frame in self._ppo_past_action_buf:
                frame[reset_mask] = 0.0

    def _ensure_ppo_history_seeded(self, obs: dict) -> None:
        """If history buffers were cleared (e.g. :meth:`reset_open_loop_buffers`) but we are about to
        strip PPO obs, seed them from ``obs['policy']`` like :meth:`reset` does after warmup.
        """
        if not self._use_ppo_history:
            return
        raw = obs["policy"]
        if self._ppo_history_buf is None:
            self._update_ppo_history(raw)
        if self._use_action_history and self._ppo_n_obs_steps > 1 and self._ppo_past_action_buf is None:
            n_past = self._ppo_n_obs_steps - 1
            self._ppo_past_action_buf = deque(
                [torch.zeros(self.num_envs, self.cfm_action_dim, device=self.device) for _ in range(n_past)],
                maxlen=n_past,
            )

    def _strip_ppo_obs(self, obs: dict) -> dict:
        """Return obs stripped for PPO: remove seg_pc/rgb, strip ee_pose to 3D xyz.
        When ppo_history=True (symmetric) or asymmetric_ac/symmetric_pcd: replaces raw obs_keys
        with flattened agent_pos_history and past_actions_history tensors.
        self.last_obs is NOT modified — CFM still reads the full obs including seg_pc."""
        if self._use_ppo_history:
            self._ensure_ppo_history_seeded(obs)
        if self.asymmetric_ac:
            return self._asymmetric_ppo_obs(obs)
        if self.symmetric_pcd:
            return self._symmetric_pcd_obs(obs)
        policy = obs["policy"]
        stripped = {k: v for k, v in policy.items() if k not in self._SKIP_PPO_KEYS}
        if "ee_pose" in stripped:
            stripped["ee_pose"] = stripped["ee_pose"][..., :3]
        if self.ppo_history:
            for k in self._ppo_history_obs_keys:
                stripped.pop(k, None)
            stripped["agent_pos_history"] = self._get_ppo_agent_pos_history()
            if self._use_action_history and self._ppo_past_action_buf is not None:
                stripped["past_actions_history"] = self._get_ppo_past_actions()
        return {"policy": stripped}

    def _compute_pcd_embedding(self, noisy: bool = True) -> torch.Tensor:
        """Encode the current frame's PCD from self.last_obs without touching formatter state.
        In clean-base mode the actor embeds the noisy cloud (meta.noise.last_noisy) instead, unless noisy=False.
        In noisy-base mode (meta attached, base_clean_pc False) noisy=False embeds the clean cloud (meta.noise.last_clean)."""
        policy_obs = self.last_obs["policy"]
        for key in self.policy.obs_encoder.pcd_keys:
            pcd = policy_obs[key].float()  # (B, 3, N)
            if noisy and self.base_clean_pc and key == "seg_pc" and self.meta.noise.last_noisy is not None:
                pcd = self.meta.noise.last_noisy.float()
            elif (not noisy and not self.base_clean_pc and self.meta is not None and key == "seg_pc"
                  and self.meta.noise.last_clean is not None):
                pcd = self.meta.noise.last_clean.float()
            N = pcd.shape[-1]
            if N > self.formatter.downsample_points:
                perm = torch.randperm(N, device=self.device)[:self.formatter.downsample_points]
                pcd = pcd[:, :, perm]
            # normalizer expects (B, 1, 3, N); index back to (B, 3, N) after
            nobs_pcd = self.policy.normalizer[key].normalize(pcd.unsqueeze(1))
            pcd_obs = {key: nobs_pcd[:, 0]}
        with torch.inference_mode():
            return self.policy.obs_encoder.encode_pcd_only(pcd_obs).detach()

    def _asymmetric_ppo_obs(self, obs: dict) -> dict:
        """Build actor/critic obs dict for asymmetric AC.
        Actor sees what BC sees (non-privileged): PCD embedding + joint history + past actions.
        Critic sees privileged sim state (all non-PCD policy obs).
        """
        policy = obs["policy"]
        result = {
            "actor_pcd_emb":             self.last_pcd_embedding,
            "actor_agent_pos_history":   self._get_ppo_agent_pos_history(),
        }
        if self._use_action_history and self._ppo_past_action_buf is not None:
            result["actor_past_actions_history"] = self._get_ppo_past_actions()
        for k, v in policy.items():
            if k in self._SKIP_PPO_KEYS:
                continue
            if k == "ee_pose":
                v = v[..., :3]
            result[f"critic_{k}"] = v
        return {"policy": result}

    def _symmetric_pcd_obs(self, obs: dict) -> dict:
        """Build non-privileged obs dict for symmetric PCD mode.
        Both actor and critic see the same obs: PCD embedding + joint history + past actions.
        """
        result = {
            "pcd_emb":             self.last_pcd_embedding,
            "agent_pos_history":   self._get_ppo_agent_pos_history(),
        }
        if self._use_action_history and self._ppo_past_action_buf is not None:
            result["past_actions_history"] = self._get_ppo_past_actions()
        return {"policy": result}

    def decode_ppo_to_env_action(
        self, ppo_actions: torch.Tensor, substep: int = 0
    ) -> torch.Tensor:
        """CFM decode + residual / clip / finger filter for one substep **without** ``env.step``.

        Requires ``self.last_obs`` to be set with a full ``policy`` dict (including ``seg_pc``)
        so ``formatter.format`` matches training. Does **not** advance formatter or PPO history;
        call :meth:`open_loop_after_decode` after open-loop scripts that skip the simulator.

        For ``residual_step > 1``, defaults to ``substep=0`` (first executed env action in the chunk).

        Args:
            ppo_actions: (B, total_ppo_dim) same layout as :meth:`step`.
            substep: Which chunk index along ``residual_step`` to decode (default 0).

        Returns:
            (B, ``cfm_action_dim``) tensor that would be passed to ``env.step`` at that substep.
        """
        ppo_out = ppo_actions.clamp(-3.0, 3.0)

        residual_flat = ppo_out[:, : self.n_residual_flat]
        noise_flat = ppo_out[:, self.n_residual_flat :]

        self.last_noise_flat = noise_flat.detach()
        if self.n_residual > 0:
            residual = residual_flat.reshape(
                self.num_envs, self.residual_step, self.n_residual
            )
            self.last_residual = residual.detach()
        else:
            residual = None
            self.last_residual = None

        if self.noise_slice is not None and self.n_noise > 0:
            noise = torch.zeros(self.num_envs, self.policy_horizon, self.cfm_action_dim, device=self.device)
            noise[:, :, self.noise_slice] = noise_flat.reshape(
                self.num_envs, self.policy_horizon, self.n_noise
            )
            if self.noise_map == "gauss_to_ball":
                noise = gauss_to_ball(noise, self.policy.noise_radius)
        else:
            noise = None

        diffusion_obs = self.formatter.format(self.last_obs["policy"])
        with torch.inference_mode():
            cfm_result = self.policy.predict_action(diffusion_obs, noise=noise)
        base_actions = cfm_result["action_pred"]

        ss = int(substep)
        if ss < 0 or ss >= self.residual_step:
            raise ValueError(f"substep must be in [0, {self.residual_step}), got {substep}")
        ss = min(ss, base_actions.shape[1] - 1)

        action = base_actions[:, ss].clone()

        if residual is not None and self.residual_slice is not None:
            action[:, self.residual_slice] += residual[:, ss] * self.residual_scale

        if self.clip_actions:
            action[:, :3].clamp_(-0.03, 0.03)
            action[:, 3:6].clamp_(-0.05, 0.05)

        if self.finger_filter is not None:
            action[:, self.finger_start_dim :] = self.finger_filter(action[:, self.finger_start_dim :])

        self.last_action = action.detach()
        return self.last_action

    def open_loop_after_decode(self, roll_ppo_obs: bool = False) -> None:
        """Called after :meth:`decode_ppo_to_env_action` in open-loop scripts.

        Past actions are **not** updated from the decoded action (they come from the logged episode).
        When ``roll_ppo_obs`` is True, append ``last_obs['policy']`` to the PPO agent-pos deque so
        observation history rolls (sim branch, or real branch without full zarr obs seeding).
        When False, the next step will re-seed obs from the trajectory (full real eval).
        """
        if roll_ppo_obs and self._use_ppo_history:
            self._update_ppo_history(self.last_obs["policy"])
        if self._needs_pcd_embedding and roll_ppo_obs:
            self.last_pcd_embedding = self._compute_pcd_embedding()

    def seed_ppo_past_actions_only(self, past_frames: Optional[List[torch.Tensor]]) -> None:
        """Replace PPO past-action deque only (logged actions at chunk boundaries)."""
        if not self._use_ppo_history or not self._use_action_history or self._ppo_n_obs_steps <= 1:
            self._ppo_past_action_buf = None
            return
        need = self._ppo_n_obs_steps - 1
        if past_frames is None or len(past_frames) != need:
            raise ValueError(
                f"Expected {need} past_action frames, got "
                f"{None if past_frames is None else len(past_frames)}"
            )
        self._ppo_past_action_buf = deque([t.clone() for t in past_frames], maxlen=need)

    def seed_ppo_obs_frames_only(self, agent_pos_frames: List[torch.Tensor]) -> None:
        """Replace PPO agent-pos history deque only (full ``n_obs_steps`` frames, oldest→newest)."""
        if not self._use_ppo_history:
            return
        n = self._ppo_n_obs_steps
        if len(agent_pos_frames) != n:
            raise ValueError(f"Expected {n} agent_pos frames, got {len(agent_pos_frames)}")
        self._ppo_history_buf = deque([t.clone() for t in agent_pos_frames], maxlen=n)

    def seed_ppo_open_loop_from_trajectory(
        self,
        agent_pos_frames: List[torch.Tensor],
        past_action_frames: Optional[List[torch.Tensor]] = None,
    ) -> None:
        """Set PPO actor history deques from logged data before :meth:`_strip_ppo_obs`.

        ``agent_pos_frames`` length ``n_obs_steps``: concat of ``_ppo_history_obs_keys`` per frame,
        oldest→newest (newest = current). ``past_action_frames`` length ``n_obs_steps-1``: actions
        aligned with training past-action buffer (zeros before episode start). No-op if not
        ``_use_ppo_history``.
        """
        if not self._use_ppo_history:
            return
        n = self._ppo_n_obs_steps
        if len(agent_pos_frames) != n:
            raise ValueError(
                f"Expected {n} agent_pos frames (n_obs_steps), got {len(agent_pos_frames)}"
            )
        self._ppo_history_buf = deque([t.clone() for t in agent_pos_frames], maxlen=n)
        if self._use_action_history and n > 1:
            need = n - 1
            if past_action_frames is None or len(past_action_frames) != need:
                raise ValueError(
                    f"Expected {need} past_action frames, got "
                    f"{None if past_action_frames is None else len(past_action_frames)}"
                )
            self._ppo_past_action_buf = deque(
                [t.clone() for t in past_action_frames],
                maxlen=need,
            )
        else:
            self._ppo_past_action_buf = None

    def reset_open_loop_buffers(self):
        """Clear CFM formatter and PPO history deques for a new open-loop pass without ``env.reset()``."""
        self.formatter.reset()
        self._ppo_history_buf = None
        self._ppo_past_action_buf = None

    def _evt(self) -> "torch.cuda.Event":
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        return e

    def _prof_record(self, timings: dict, mem: dict):
        """Accumulate one step's timings and memory; print summary every profile_interval steps."""
        for k, v in timings.items():
            if k not in self._prof_accum:
                self._prof_accum[k] = []
            self._prof_accum[k].append(v)
        for k, v in mem.items():
            mkey = f"mem_{k}"
            if mkey not in self._prof_accum:
                self._prof_accum[mkey] = []
            self._prof_accum[mkey].append(v)
        self._prof_step += 1
        if self._prof_step % self.profile_interval == 0:
            import statistics
            timing_keys = [k for k in self._prof_accum if not k.startswith("mem_")]
            mem_keys    = [k for k in self._prof_accum if k.startswith("mem_")]
            lines = [f"[PROFILE] RFSWrapper.step — mean over {self.profile_interval} steps:"]
            lines.append("  --- timing (ms) ---")
            for k in timing_keys:
                vals = self._prof_accum[k]
                mean = statistics.mean(vals)
                stdev = statistics.stdev(vals) if len(vals) > 1 else 0.0
                lines.append(f"  {k:35s} {mean:7.2f} ± {stdev:5.2f} ms")
            lines.append("  --- peak GPU memory (MB) ---")
            for k in mem_keys:
                vals = self._prof_accum[k]
                mean = statistics.mean(vals)
                lines.append(f"  {k:35s} {mean:7.0f} MB")
            print("\n".join(lines))
            self._prof_accum.clear()

    def step(self, ppo_actions: torch.Tensor):
        profiling = self.profile_interval > 0
        if profiling:
            e_step_start = self._evt()
            torch.cuda.reset_peak_memory_stats()
            _mb = 1 / (1024 ** 2)
            mem_baseline = torch.cuda.memory_allocated() * _mb

        #ppo_out = ppo_actions.clamp(-1.0, 1.0)
        ppo_out = ppo_actions.clamp(-3.0, 3.0)

        residual_flat = ppo_out[:, : self.n_residual_flat]
        noise_flat = ppo_out[:, self.n_residual_flat :]

        self.last_noise_flat = noise_flat.detach()
        if self.n_residual > 0:
            residual = residual_flat.reshape(
                self.num_envs, self.residual_step, self.n_residual
            )
            self.last_residual = residual.detach()
        else:
            residual = None
            self.last_residual = None

        if self.noise_slice is not None and self.n_noise > 0:
            noise = torch.zeros(self.num_envs, self.policy_horizon, self.cfm_action_dim, device=self.device)
            noise[:, :, self.noise_slice] = noise_flat.reshape(self.num_envs, self.policy_horizon, self.n_noise)
            if self.noise_map == "gauss_to_ball":
                noise = gauss_to_ball(noise, self.policy.noise_radius)
        else:
            noise = None

        if profiling:
            e_format_start = self._evt()
        diffusion_obs = self.formatter.format(self.last_obs["policy"])
        if profiling:
            e_format_end = self._evt()
            torch.cuda.reset_peak_memory_stats()

        with torch.inference_mode():
            cfm_result = self.policy.predict_action(diffusion_obs, noise=noise, do_profile=profiling)
        if profiling:
            e_cfm_end = self._evt()
            mem_cfm_peak = torch.cuda.max_memory_allocated() * _mb
            torch.cuda.reset_peak_memory_stats()
        base_actions = cfm_result["action_pred"]

        rewards = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        any_reset = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        metric_keys = tuple(self.unwrapped.metrics._specs.keys())
        metrics_seen: dict[str, torch.Tensor] | None = None
        if self.enable_metrics_cache:
            metrics_seen = {
                k: torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
                for k in metric_keys
            }
        # Apply γ^k discounting within the chunk so the accumulated reward is the
        # correct multi-step discounted return, not an undiscounted sum.
        discount = 1.0

        if self._collect_substep_frames:
            self.last_substep_frames = []
        else:
            self.last_substep_frames = None

        if profiling:
            e_physics_start = self._evt()
        for substep in range(self.residual_step):
            action = base_actions[:, substep].clone()

            if residual is not None and self.residual_slice is not None:
                action[:, self.residual_slice] += residual[:, substep] * self.residual_scale

            if self.clip_actions:
                action[:, :3].clamp_(-0.03, 0.03)
                action[:, 3:6].clamp_(-0.05, 0.05)

            if self.finger_filter is not None:
                action[:, self.finger_start_dim:] = self.finger_filter(action[:, self.finger_start_dim:])

            if metrics_seen is not None:
                for k, v in self.unwrapped.metrics.get_metrics_tensors().items():
                    metrics_seen[k] |= v

            self.last_action = action.detach()
            if self._skip_intermediate_obs:
                self.unwrapped._skip_obs_compute = substep < self.residual_step - 1
            obs, step_rewards, terminated, truncated, info = self.env.step(action)
            if self._collect_substep_frames:
                self.last_substep_frames.append(self.env.render())
            rewards += discount * step_rewards
            discount *= self.gamma
            self.last_obs = obs
            any_reset |= terminated | truncated
            if self.outcome is not None:
                self.outcome.update(terminated | truncated, self.meta.meta_start)
        if self._skip_intermediate_obs:
            self.unwrapped._skip_obs_compute = False
        if profiling:
            e_physics_end = self._evt()
            mem_physics_peak = torch.cuda.max_memory_allocated() * _mb
            torch.cuda.reset_peak_memory_stats()

        # Publish cached metrics for downstream logging/eval.
        self._metrics_seen = metrics_seen

        # Reset formatter history for envs that auto-reset during this PPO step.
        # Use zeros for their past_actions update to match episode-start behavior.
        has_reset = bool(any_reset.any())  # single GPU->CPU sync, reused below
        if has_reset and self.env_factors is not None:
            self.env_factors.dirty = True  # dynamics are redrawn at resets
        warmed = False
        if has_reset and self.warmup_on_auto_reset:
            warmed = self._warmup_after_auto_reset(any_reset)
        if has_reset:
            self.formatter.reset_envs(any_reset, self.last_obs["policy"])
            masked_action = self.last_action.clone()
            masked_action[any_reset] = 0.0
            self.formatter.update_action(masked_action)
            if self._use_ppo_history:
                self._reset_ppo_history_for_envs(any_reset, self.last_obs["policy"])
        else:
            self.formatter.update_action(self.last_action)

        # Advance PPO history and past-action buffers once per chunk.
        # Both update at chunk-boundary cadence, matching CFM's formatter cadence.
        # For reset envs, _reset_ppo_history_for_envs already filled their buffers;
        # appending one more copy of the same obs/zero is a no-op for those envs.
        # Use masked action for reset envs to match formatter.update_action() behavior.
        if self._use_ppo_history:
            self._update_ppo_history(self.last_obs["policy"])
            ppo_action = self.last_action
            if has_reset:
                ppo_action = self.last_action.clone()
                ppo_action[any_reset] = 0.0
            self._update_ppo_past_actions(ppo_action)

        # Update pcd embedding: reuse the pcd_feat already computed inside predict_action
        # rather than running a second PointNet forward pass via _compute_pcd_embedding().
        if self._needs_pcd_embedding:
            if profiling:
                e_pcd_emb_start = self._evt()
            self.last_pcd_embedding = cfm_result["pcd_feat"].detach()
            # teacher: what the flat policy's actor_pcd_emb would be (None after a warmup: recomputed from the clean cloud)
            # (also None in noisy-base mode: the CFM's pcd_feat is the noisy cloud's)
            self._teacher_pcd_embedding = None if (warmed or not self.base_clean_pc) else self.last_pcd_embedding
            if warmed or self.base_clean_pc:  # post-warmup cloud / actor sees the noisy cloud (CFM saw the clean one)
                self.last_pcd_embedding = self._compute_pcd_embedding()
            if profiling:
                e_pcd_emb_end = self._evt()

        self._ep_rewards += rewards
        # Use any_reset (not just last-substep dones) so mid-chunk resets are logged.
        # rewards[i] may be slightly contaminated by post-reset substeps for mid-chunk
        # resets, but this is the standard frame-skip approximation and far better than
        # silently dropping completed episodes from ep_rew_mean.
        log_done = any_reset | terminated | truncated
        if has_reset or bool(log_done.any()):
            if not isinstance(info, list):
                info = [{} for _ in range(self.num_envs)]
            done_idx = log_done.nonzero(as_tuple=True)[0]
            done_rewards = self._ep_rewards[done_idx].cpu().tolist()  # one transfer, not one .item() per env
            for i, r in zip(done_idx.cpu().tolist(), done_rewards):
                info[i]["episode"] = {"r": r, "l": 0}
            self._ep_rewards[done_idx] = 0.0

        # Ensure termination flags align with any mid-chunk resets.
        # With meta-episodes only a reset that starts a new meta-episode is terminal (inner resets bootstrap through).
        self.last_inner_reset = any_reset
        self._last_step_reward = rewards
        terminated = any_reset & self.meta.meta_start if self.meta is not None else any_reset
        truncated = torch.zeros_like(any_reset)

        if profiling:
            e_step_end = self._evt()
            torch.cuda.synchronize()
            mem_total_peak = torch.cuda.max_memory_allocated() * _mb
            timings = {
                "formatter_format_ms":  e_format_start.elapsed_time(e_format_end),
                "cfm_predict_ms":       e_format_end.elapsed_time(e_cfm_end),
                "physics_step_ms":      e_physics_start.elapsed_time(e_physics_end),
                "total_step_ms":        e_step_start.elapsed_time(e_step_end),
            }
            if self._needs_pcd_embedding:
                timings["pcd_emb_ms"] = e_pcd_emb_start.elapsed_time(e_pcd_emb_end)
            # CFM breakdown: PointNet encode vs UNet denoising
            if hasattr(self.policy, "_last_profile"):
                for k, v in self.policy._last_profile.items():
                    timings[f"cfm_{k}"] = v
            # PCD breakdown: per-phase timings from CachedSamplePC
            for pcd_term in self._pcd_terms:
                if pcd_term._last_timing:
                    for k, v in pcd_term._last_timing.items():
                        timings[f"pcd_{k}"] = v
                    break  # only report once (all terms share same timing)
            mem = {
                "baseline_MB":     mem_baseline,
                "cfm_peak_MB":     mem_cfm_peak,
                "physics_peak_MB": mem_physics_peak,
                "total_peak_MB":   mem_total_peak,
            }
            self._prof_record(timings, mem)

        return self._add_meta_obs(self._strip_ppo_obs(self.last_obs)), rewards, terminated, truncated, info

    def _warmup_after_auto_reset(self, any_reset: torch.Tensor) -> bool:
        """Same warmup as reset() (the env's internal num_warmup_steps, then ours) after an auto-reset. Episodes are
        timeout-only and all envs reset together, so this runs for all envs at once; with a partial reset it is skipped
        (warmup actions would disturb the envs that did not reset)."""
        if not bool(any_reset.all()):
            if not self._warned_partial_reset:
                print("[RFSWrapper] warmup_on_auto_reset: partial reset, skipping warmup (episodes not in lockstep)")
                self._warned_partial_reset = True
            return False
        env = self.env.unwrapped
        n = int(getattr(env.cfg, "num_warmup_steps", 0)) + int(self.num_warmup_steps)
        if n <= 0:
            return False
        warmup_act = env.cfg.warmup_action(env)
        for _ in range(n):
            obs, _, _, _, _ = self.env.step(warmup_act)
            self.last_obs = obs
        if self.finger_filter is not None:
            self.finger_filter.reset()
            self.finger_filter(env.scene["robot"].data.joint_pos[:, 7:])
        return True

    def _do_warmup(self):
        if self.num_warmup_steps <= 0:
            return
        warmup_act = self.env.unwrapped.cfg.warmup_action(self.env.unwrapped)
        for _ in range(self.num_warmup_steps):
            obs, _, _, _, _ = self.env.step(warmup_act)
            self.last_obs = obs

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        if self.env_factors is not None:
            self.env_factors.dirty = True
        self.last_obs = obs
        self._last_step_reward = None
        self._ep_rewards.zero_()
        self._metrics_seen = None
        self.formatter.reset()
        self._ppo_history_buf = None      # clear so _update_ppo_history re-initializes below
        self._ppo_past_action_buf = None  # clear so _update_ppo_past_actions re-initializes below

        if self.finger_filter is not None:
            self.finger_filter.reset()
            current_finger = self.env.unwrapped.scene["robot"].data.joint_pos[:, 7:]
            self.finger_filter(current_finger)

        self._do_warmup()
        if self.outcome is not None:
            self.outcome.clear_all()
        if self._needs_pcd_embedding:
            self.last_pcd_embedding = self._compute_pcd_embedding()
        # Initialize PPO history with post-warmup obs (fills all n_obs_steps frames).
        # Also initialize past_action_buf with zeros so _strip_ppo_obs always finds it.
        if self._use_ppo_history:
            self._update_ppo_history(self.last_obs["policy"])
            if self._use_action_history and self._ppo_n_obs_steps > 1:
                n_past = self._ppo_n_obs_steps - 1
                self._ppo_past_action_buf = deque(
                    [torch.zeros(self.num_envs, self.cfm_action_dim, device=self.device)
                     for _ in range(n_past)],
                    maxlen=n_past,
                )
        return self._add_meta_obs(self._strip_ppo_obs(self.last_obs)), info

    def reset_to_spawn(self, spawn_pose, info=None):
        obs, info = self.reset()  # includes _do_warmup()

        isaac_env = self.env.unwrapped
        obj = isaac_env.scene["grasp_object"]
        defaults = isaac_env.cfg.object_spawn_defaults

        default_pos = torch.tensor(defaults["default_pos"], dtype=torch.float32, device=self.device)
        default_rot = torch.tensor(defaults["default_rot"], dtype=torch.float32, device=self.device)

        new_pos = default_pos.clone()
        new_pos[0] += spawn_pose.x
        new_pos[1] += spawn_pose.y

        root_state = obj.data.default_root_state.clone()
        root_state[:, :3] = new_pos.unsqueeze(0) + isaac_env.scene.env_origins
        root_state[:, 3:7] = default_rot.unsqueeze(0)
        root_state[:, 7:] = 0.0

        obj.write_root_state_to_sim(root_state)
        isaac_env.sim.step()

        obs = {"policy": isaac_env.observation_manager.compute()["policy"]}
        self.last_obs = obs
        if self._use_ppo_history:
            self._ppo_history_buf = None
            self._ppo_past_action_buf = None
            self._update_ppo_history(self.last_obs["policy"])
            if self._use_action_history and self._ppo_n_obs_steps > 1:
                n_past = self._ppo_n_obs_steps - 1
                self._ppo_past_action_buf = deque(
                    [torch.zeros(self.num_envs, self.cfm_action_dim, device=self.device)
                     for _ in range(n_past)],
                    maxlen=n_past,
                )
        if self._needs_pcd_embedding:
            self.last_pcd_embedding = self._compute_pcd_embedding()
        return self._add_meta_obs(self._strip_ppo_obs(self.last_obs)), info

    def render(self):
        return self.env.render()

    def close(self):
        return self.env.close()
