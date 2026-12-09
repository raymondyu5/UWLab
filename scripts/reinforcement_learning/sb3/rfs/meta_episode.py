"""
Meta-episodes (RL^2-style) and point-cloud observation noise for the grasp tasks.

A meta-episode is ``n_episodes`` consecutive env episodes that share
  - the object's start pose (sampled by the env's own reset event at the first episode, re-applied at the next ones), and
  - one point-cloud noise level ``base_alpha`` (sampled per meta-episode, or set from outside); with
    ``per_episode_alpha`` it is resampled at every attempt instead.

Noise curriculum (``set_curriculum(c)``, c in [0, 1]): attempt k (0-based) of n gets
    alpha = base_alpha * (1 - c * (n - 1 - k) / (n - 1)),
i.e. with c = 1 the noise ramps up over the attempts (0, base/2, base for n = 3): early attempts see the cube more
clearly, so the policy succeeds more often early in training and later attempts reward remembering where the cube was.
Training decays c from 1 to 0 (MetaTrainLogCallback); c = 0 (the default, and in evaluation) is a fixed level.

Also held for the whole meta-episode (``pin_table`` / ``pin_physics``, both on by default):
  - the table height (``reset_table_block`` event): redrawn only at a meta-episode start, re-applied at the next attempts,
    so the pinned cube pose (which includes its height) rests on the same table in every attempt;
  - the object's mass and friction (``randomize_object_mass`` / ``randomize_object_material`` events): their
    ``min_step_count_between_reset`` throttle is replaced by "redraw exactly at meta-episode starts", so they never
    change between attempts.

Everything is driven from inside the env reset (the ``reset_object`` event term func is wrapped), so the observations
computed right after a reset, including the warmup frames, already see the pinned pose and the new noise level, for both
explicit ``env.reset()`` and the auto-resets inside ``env.step``. All buffers are per env.

``PcNoise`` wraps the policy ``seg_pc`` observation term: x' = (1 - a) x + a * eps, eps ~ N(0, I) redrawn every call, a per
env; with ``cube_only`` only the object's points are changed (needs ``CachedSamplePC.track_object_mask``, which labels the
points without changing them).
With ``fixed_eps`` (MetaEpisodeManager(fixed_noise=True)), eps is one N(0, I) draw per object-mesh vertex, held for the
whole meta-episode (redrawn at each new meta-episode, or each attempt with per_episode_alpha): the cloud is still
re-subsampled every step, but each sampled cube point keeps its vertex's eps, so the noisy cube is a consistent blob and
averaging over time does not remove the noise.
"""

from __future__ import annotations

import torch


class _MetaStartOnly:
    """Wraps a reset event term (function or ManagerTermBase instance) to run only for envs starting a meta-episode."""

    def __init__(self, func, meta):
        self._func, self._meta = func, meta

    def __call__(self, env, env_ids, **kw):
        ids = MetaEpisodeManager._as_ids(env, env_ids)
        ids = ids[self._meta.meta_start[ids]]
        if ids.numel() > 0:
            self._func(env, ids, **kw)

    def __getattr__(self, name):  # reset() etc. of class-based terms
        return getattr(self._func, name)


class PcNoise:
    """Per-env point-cloud observation noise on the ``seg_pc`` policy term."""

    def __init__(self, isaac_env, cube_only: bool = True, group: str = "policy", term: str = "seg_pc"):
        om = isaac_env.observation_manager
        names = om._group_obs_term_names[group]
        if term not in names:
            raise RuntimeError(f"{group} obs has no {term} term")
        cfg = om._group_obs_term_cfgs[group][names.index(term)]
        orig = cfg.func
        self.sampler = getattr(orig, "__self__", None)  # CachedSamplePC instance
        if self.sampler is not None and hasattr(self.sampler, "track_object_mask"):
            self.sampler.track_object_mask = True  # label tracking only; output points and RNG use unchanged
        self.cube_only = cube_only
        # return_clean: the obs term returns the clean cloud (what the CFM base policy sees) and the noisy one is only
        # kept in last_noisy (RFSWrapper embeds it for the actor). Set by RFSWrapper.attach_meta(base_clean_pc=True).
        self.return_clean = False
        self.alpha = torch.zeros(isaac_env.num_envs, device=isaac_env.device)
        self.last_clean = self.last_noisy = self.last_objmask = None
        # fixed_eps: per-env, per-object-vertex eps (N, V, 3), redrawn for envs flagged in eps_stale (resample_eps)
        self.fixed_eps = False
        self.eps = None
        self.eps_stale = torch.ones(isaac_env.num_envs, dtype=torch.bool, device=isaac_env.device)

        # pre: optional callable (env, pc, objmask) -> (pc, objmask) applied to the sampled cloud before anything else,
        # e.g. eval-time sensor artifacts (scripts/eval/pc_artifacts.py); both the clean and the noisy cloud include it
        self.pre = None

        def noisy_pc(env, **kw):
            pc = orig(env, **kw)  # (N, 3, P)
            objmask = getattr(self.sampler, "last_object_mask", None)
            if self.pre is not None:
                pc, objmask = self.pre(env, pc, objmask)
            self.last_clean = pc
            self.last_objmask = objmask
            if not bool((self.alpha > 0).any()):
                out = pc
            else:
                a = self.alpha.view(-1, 1, 1).to(pc.dtype)
                noisy = (1 - a) * pc + a * (self._fixed_eps(pc) if self.fixed_eps else torch.randn_like(pc))
                if self.cube_only:
                    if objmask is None:
                        raise RuntimeError("cube-only noise needs CachedSamplePC.track_object_mask")
                    out = torch.where(objmask[:, None, :], noisy, pc)  # only the object's points change
                else:
                    out = noisy
            self.last_noisy = out
            return pc if self.return_clean else out

        cfg.func = noisy_pc

    def resample_eps(self, env_ids: torch.Tensor) -> None:
        """fixed_eps: draw new per-vertex eps for these envs at their next observation."""
        self.eps_stale[env_ids] = True

    def _fixed_eps(self, pc: torch.Tensor) -> torch.Tensor:
        """(N, 3, P) eps for the sampled points: each point gets its source vertex's held eps (robot points get
        vertex 0's, but cube_only masks them out)."""
        idx = getattr(self.sampler, "last_object_index", None)
        n_v = int(getattr(self.sampler, "num_object_points", 0))
        if idx is None or n_v <= 0:
            raise RuntimeError("fixed_eps needs CachedSamplePC.track_object_mask (vertex indices)")
        n = pc.shape[0]
        if self.eps is None or self.eps.shape[1] != n_v:
            self.eps = torch.randn(n, n_v, 3, device=pc.device, dtype=pc.dtype)
            self.eps_stale.zero_()
        elif bool(self.eps_stale.any()):
            ids = self.eps_stale.nonzero(as_tuple=True)[0]
            self.eps[ids] = torch.randn(len(ids), n_v, 3, device=pc.device, dtype=pc.dtype)
            self.eps_stale.zero_()
        g = self.eps.gather(1, idx.clamp(min=0).unsqueeze(-1).expand(-1, -1, 3))  # (N, P, 3)
        return g.permute(0, 2, 1).to(pc.dtype)


class MetaEpisodeManager:
    """Groups ``n_episodes`` env episodes into one meta-episode with a pinned object pose and one noise level.

    Attributes (all per env, on the env device):
        inner_idx:     attempt index within the current meta-episode (0 .. n_episodes-1); -1 before the first reset
        base_alpha:    point-cloud noise level of the current meta-episode
        alpha:         noise level of the current attempt (= base_alpha when the curriculum is off)
        meta_start:    True if the most recent reset of that env started a new meta-episode
        inner_reset:   True from a reset until the consumer clears it (RFSWrapper clears it after building an obs)
        pose:          pinned object root pose (world frame, pos + wxyz quat)
    """

    def __init__(
        self,
        isaac_env,
        n_episodes: int = 3,
        alpha_range: tuple[float, float] = (0.0, 1.0),
        cube_only: bool = True,
        pin_pose: bool = True,
        per_episode_alpha: bool = False,
        fixed_noise: bool = False,
        object_name: str = "grasp_object",
        reset_term: str = "reset_object",
        pin_table: bool = True,
        table_term: str = "reset_table_block",
        table_name: str = "table_block",
        pin_physics: bool = True,
        physics_terms: tuple[str, ...] = ("randomize_object_material", "randomize_object_mass"),
    ):
        self.env = isaac_env
        self.n_episodes = int(n_episodes)
        self.alpha_range = (float(alpha_range[0]), float(alpha_range[1]))
        self.pin_pose = pin_pose
        self.per_episode_alpha = per_episode_alpha  # resample alpha at every attempt instead of once per meta-episode
        self.object_name = object_name
        n, dev = isaac_env.num_envs, isaac_env.device
        self.inner_idx = torch.full((n,), -1, dtype=torch.long, device=dev)
        self.meta_start = torch.ones(n, dtype=torch.bool, device=dev)
        self.inner_reset = torch.ones(n, dtype=torch.bool, device=dev)
        self.pose = torch.zeros(n, 7, device=dev)
        self.noise = PcNoise(isaac_env, cube_only=cube_only)
        self.noise.fixed_eps = bool(fixed_noise)  # eps held per meta-episode (per attempt with per_episode_alpha)
        self.alpha = self.noise.alpha  # same tensor: updated in place
        self.base_alpha = torch.zeros_like(self.alpha)
        self.curriculum = 0.0
        # Optional override: callable(env_ids tensor) -> alpha tensor, e.g. fixed per-env levels for evaluation.
        self.alpha_fn = None
        self.table_pose = torch.zeros(n, 7, device=dev)
        # order matters: the event manager runs reset terms in cfg order (reset_table_block, reset_object, then the
        # material/mass terms), so the table is pinned before the cube is placed, and the physics filters see the
        # meta_start flags that the reset_object hook has just updated.
        self._wrap_reset_event(reset_term)
        self.pinned_table = pin_table and self._wrap_table_event(table_term, table_name)
        # n_episodes == 1: every reset starts a meta-episode; keep the env's own throttle there
        self.pinned_physics = self._wrap_physics_events(physics_terms) if (pin_physics and self.n_episodes > 1) else []

    def sample_alpha(self, env_ids: torch.Tensor) -> torch.Tensor:
        if self.alpha_fn is not None:
            return self.alpha_fn(env_ids).to(self.alpha.device, self.alpha.dtype)
        lo, hi = self.alpha_range
        return lo + (hi - lo) * torch.rand(len(env_ids), device=self.alpha.device)

    def set_curriculum(self, c: float) -> None:
        """Strength of the per-attempt noise ramp (0 = off). Takes effect at the next reset."""
        self.curriculum = float(min(max(c, 0.0), 1.0))

    def attempt_scale(self, idx: torch.Tensor) -> torch.Tensor:
        n = self.n_episodes
        if n <= 1 or self.curriculum == 0.0:
            return torch.ones_like(idx, dtype=self.alpha.dtype)
        return 1.0 - self.curriculum * (n - 1 - idx).to(self.alpha.dtype) / (n - 1)

    def force_new_meta(self) -> None:
        """Make the next reset of every env start a new meta-episode (e.g. at the start of an eval trial)."""
        self.inner_idx.fill_(-1)

    def _wrap_reset_event(self, reset_term: str) -> None:
        em = self.env.event_manager
        names = em._mode_term_names["reset"]
        if reset_term not in names:
            raise RuntimeError(f"no reset event term {reset_term!r}; have {names}")
        cfg = em._mode_term_cfgs["reset"][names.index(reset_term)]
        orig = cfg.func
        obj = self.env.scene[self.object_name]

        def hooked(env, env_ids, **kw):
            # record the pose the original event writes, so it can be pinned for the following attempts
            captured = {}
            write = obj.write_root_pose_to_sim

            def recording_write(pose, env_ids=None, **k):
                captured["pose"] = pose.clone()
                return write(pose, env_ids=env_ids, **k)

            obj.write_root_pose_to_sim = recording_write
            try:
                orig(env, env_ids, **kw)
            finally:
                del obj.write_root_pose_to_sim  # back to the class method
            ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else torch.as_tensor(
                env_ids, device=env.device, dtype=torch.long)
            if ids.numel() == 0:
                return
            idx = (self.inner_idx[ids] + 1) % self.n_episodes
            self.inner_idx[ids] = idx
            new = idx == 0
            self.meta_start[ids] = new
            self.inner_reset[ids] = True
            new_ids, cont_ids = ids[new], ids[~new]
            if new_ids.numel() > 0 and "pose" in captured:
                self.pose[new_ids] = captured["pose"][new]
            samp_ids = ids if self.per_episode_alpha else new_ids
            if samp_ids.numel() > 0:
                self.base_alpha[samp_ids] = self.sample_alpha(samp_ids)
                self.noise.resample_eps(samp_ids)
            self.alpha[ids] = self.base_alpha[ids] * self.attempt_scale(idx)
            if self.pin_pose and cont_ids.numel() > 0:
                write(self.pose[cont_ids], env_ids=cont_ids)  # velocities were already zeroed by the original event

        cfg.func = hooked

    def _reset_term_cfg(self, name: str):
        em = self.env.event_manager
        names = em._mode_term_names.get("reset", [])
        return em._mode_term_cfgs["reset"][names.index(name)] if name in names else None

    @staticmethod
    def _as_ids(env, env_ids) -> torch.Tensor:
        if env_ids is None or isinstance(env_ids, slice):
            return torch.arange(env.num_envs, device=env.device)
        return torch.as_tensor(env_ids, device=env.device, dtype=torch.long)

    def _wrap_table_event(self, term: str, table_name: str) -> bool:
        """Table height: drawn by the env's own event at a meta-episode start, re-applied for attempts 2..N.

        Runs before the reset_object hook, so inner_idx still holds the previous attempt: an env continues its
        meta-episode iff (inner_idx + 1) % n != 0."""
        cfg = self._reset_term_cfg(term)
        if cfg is None:
            return False
        orig = cfg.func
        block = self.env.scene[table_name]

        def hooked(env, env_ids, **kw):
            captured = {}
            write = block.write_root_pose_to_sim

            def recording_write(pose, env_ids=None, **k):
                captured["pose"] = pose.clone()
                return write(pose, env_ids=env_ids, **k)

            block.write_root_pose_to_sim = recording_write
            try:
                orig(env, env_ids, **kw)
            finally:
                del block.write_root_pose_to_sim
            ids = self._as_ids(env, env_ids)
            if ids.numel() == 0:
                return
            cont = (self.inner_idx[ids] + 1) % self.n_episodes != 0
            if "pose" in captured and bool((~cont).any()):
                self.table_pose[ids[~cont]] = captured["pose"][~cont]
            if bool(cont.any()):
                write(self.table_pose[ids[cont]], env_ids=ids[cont])

        cfg.func = hooked
        return True

    def _wrap_physics_events(self, terms) -> list[str]:
        """Mass/friction randomization: applied at every meta-episode start and never between attempts."""
        done = []
        for term in terms:
            cfg = self._reset_term_cfg(term)
            if cfg is None:
                continue
            cfg.min_step_count_between_reset = 0  # the throttle could fire between attempts; meta starts replace it
            cfg.func = _MetaStartOnly(cfg.func, self)
            done.append(term)
        return done

    # -- observation helpers ---------------------------------------------------
    def ep_onehot(self) -> torch.Tensor:
        idx = self.inner_idx.clamp(min=0)
        return torch.nn.functional.one_hot(idx, self.n_episodes).float()
