"""
RMA (Rapid Motor Adaptation, Kumar et al. 2021) on top of RFS, for the cube task with --dyn_rand.

Phase 1 (train.py --rma): the RFS actor additionally gets a latent z = mu(e) of the true dynamics e (EnvFactors), where
mu (MLP) is trained end to end by PPO. The critic, which is privileged anyway, sees e directly. Everything else is the
asymmetric RFS recipe.
Phase 2 (train.py --rma_adapt <phase-1 zip>): policy and mu are frozen; the adaptation module phi regresses z from the
last K steps of proprioception and actions of the current episode, on rollouts driven by its own z_hat.
Deployment: the actor runs on z_hat = phi(history) and never sees e.

Network sizes follow the paper (mu [256, 128] -> 8; phi: per-step embedding to 32, three 1D convs, linear to 8; K = 50).
phi lives inside the policy, so one .zip holds everything (in phase-1 checkpoints phi is untrained).
"""

from __future__ import annotations

import json
import os
import time

import gymnasium as gym
import torch as th
import torch.nn as nn
from stable_baselines3.common.callbacks import BaseCallback
from torch.nn import functional as F

from asymmetric_policy import AsymmetricActorCriticPolicy, AsymmetricMlpExtractor
from regularized_ppo import RegularizedPPO

ENV_FACTOR_KEY = "critic_env_factors"  # critic_*: the plain critic feature extractor picks it up; the actor only via mu
ENV_FACTORS = ("mass", "static_friction", "dynamic_friction", "arm_gain", "delay")
# (center, half range) of the default training ranges (cube.py, dynamics_rand.DYN_RAND_DEFAULTS): e is in [-1, 1] there
# and leaves it for out-of-range dynamics.
_CENTER = (2.0, 0.45, 0.45, 0.95, 0.5)
_HALF = (1.0, 0.15, 0.15, 0.35, 0.5)
Z_DIM = 8
HISTORY = 50


class EnvFactors:
    """Normalized true dynamics per env, read back from the simulator (so it is right whoever set them: reset events
    in training, the Perturber in evaluation). Cached; set ``dirty`` after anything that may change the dynamics."""

    def __init__(self, isaac_env, object_name: str = "grasp_object"):
        self.env = isaac_env
        self.obj = isaac_env.scene[object_name]
        self.robot = isaac_env.scene["robot"]
        self.arm_id = self.robot.find_joints("panda_joint.*")[0][0]  # one gain scale is shared by all arm joints
        dev = isaac_env.device
        self.center, self.half = th.tensor(_CENTER, device=dev), th.tensor(_HALF, device=dev)
        m0 = self.obj.data.default_mass[:, 0]
        self.mass0 = float(m0.median())
        self.extra_delay = 0  # eval only: control steps of delay added by a delay_<k> condition
        self.dirty, self._e = True, None
        print(f"[rma] env factors {ENV_FACTORS}; object default mass {self.mass0:.4f} kg "
              f"(min {float(m0.min()):.4f}, max {float(m0.max()):.4f})", flush=True)

    def raw(self) -> th.Tensor:
        """(N, 5): mass / nominal mass, static and dynamic friction, arm PD gain scale, action delay in steps."""
        dev = self.env.device
        view = self.obj.root_physx_view
        mass = view.get_masses()[:, 0].to(dev) / self.mass0
        mat = view.get_material_properties().mean(1).to(dev)
        gain = self.robot.data.joint_stiffness[:, self.arm_id] / self.robot.data.default_joint_stiffness[:, self.arm_id]
        st = getattr(self.env, "_dyn_rand", None)
        delay = st["delay"].float() if st is not None else th.zeros_like(gain)
        return th.stack([mass, mat[:, 0], mat[:, 1], gain, delay + float(self.extra_delay)], 1).float()

    def get(self) -> th.Tensor:
        if self.dirty or self._e is None:
            self._e = (self.raw() - self.center) / self.half
            self.dirty = False
        return self._e.clone()


class History:
    """Last K steps of [q_t, a_{t-1}, q_t - a_{t-1}] of each env's current episode (absolute joint targets, so the last
    part is the tracking error; 0 on the first step of an episode, which has no previous action)."""

    def __init__(self, n: int, feat_dim: int, k: int, device):
        self.buf = th.zeros(n, k, feat_dim, device=device)
        self.count = th.zeros(n, dtype=th.long, device=device)
        self.k = k

    @staticmethod
    def features(obs: dict, dof: int) -> th.Tensor:
        q = obs["actor_agent_pos_history"][:, -dof:].float()      # latest frame (histories are oldest first)
        a = obs["actor_past_actions_history"][:, -dof:].float()
        return th.cat([q, a, (q - a) * (a != 0).any(1, keepdim=True)], 1)

    def push(self, feat: th.Tensor, new_episode: th.Tensor) -> None:
        self.count = th.where(new_episode, 0, self.count).add(1).clamp(max=self.k)
        self.buf = th.cat([self.buf[:, 1:], feat[:, None]], 1)

    def clear(self) -> None:
        self.count.zero_()


def valid_mask(count: th.Tensor, k: int) -> th.Tensor:
    """(B, K) True for the newest `count` steps of a window."""
    return th.arange(k - 1, -1, -1, device=count.device)[None] < count[:, None]


class AdaptationModule(nn.Module):
    def __init__(self, feat_dim: int, z_dim: int = Z_DIM, k: int = HISTORY):
        super().__init__()
        assert k == 50, "conv sizes are the paper's, for K = 50"
        self.register_buffer("mean", th.zeros(feat_dim))
        self.register_buffer("std", th.ones(feat_dim))
        self.embed = nn.Sequential(nn.Linear(feat_dim, 64), nn.ELU(), nn.Linear(64, 32), nn.ELU())
        self.conv = nn.Sequential(nn.Conv1d(32, 32, 8, stride=4), nn.ELU(), nn.Conv1d(32, 32, 5), nn.ELU(),
                                  nn.Conv1d(32, 32, 5), nn.ELU(), nn.Flatten())
        self.out = nn.Linear(32 * 3, z_dim)

    def forward(self, hist: th.Tensor, count: th.Tensor) -> th.Tensor:
        x = (hist - self.mean) / self.std * valid_mask(count, hist.shape[1])[..., None]
        return self.out(self.conv(self.embed(x).transpose(1, 2)))


class _ActorFeatures(nn.Module):
    """Plain actor features + z = mu(e). Not registered as a parameter owner of mu (the policy owns it)."""

    def __init__(self, base: nn.Module, encoder: nn.Module):
        super().__init__()
        self.base, self.encoder = base, encoder
        self.features_dim = base.features_dim + Z_DIM

    def forward(self, obs: dict) -> th.Tensor:
        return th.cat([self.base(obs), self.encoder(obs[ENV_FACTOR_KEY])], 1)


class RMAPolicy(AsymmetricActorCriticPolicy):
    """AsymmetricActorCriticPolicy whose actor also gets z. SB3's forward / evaluate_actions / predict use the true
    z = mu(e) (phase 1, oracle eval); act_with_z takes any z (phase 2, deployment)."""

    def __init__(self, observation_space: gym.spaces.Dict, action_space, lr_schedule, **kwargs):
        assert ENV_FACTOR_KEY in observation_space.spaces, f"RMAPolicy needs obs key {ENV_FACTOR_KEY}"
        super().__init__(observation_space, action_space, lr_schedule, **kwargs)
        e_dim = observation_space[ENV_FACTOR_KEY].shape[0]
        self.dof = action_dof(observation_space)
        env_encoder = nn.Sequential(nn.Linear(e_dim, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, Z_DIM))
        self.pi_features_extractor = _ActorFeatures(self.pi_features_extractor, env_encoder)
        self.adaptation = AdaptationModule(3 * self.dof)
        self.to(self.device)
        # the base class built its optimizer before mu existed
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = AsymmetricMlpExtractor(self._pi_feat_dim + Z_DIM, self._vf_feat_dim, self.net_arch,
                                                    self.activation_fn)

    def true_z(self, obs: dict) -> th.Tensor:
        return self.pi_features_extractor.encoder(obs[ENV_FACTOR_KEY].float())

    def act_with_z(self, obs: dict, z: th.Tensor, deterministic: bool = False) -> th.Tensor:
        x = th.cat([self.pi_features_extractor.base({k: v.float() for k, v in obs.items()}), z], 1)
        dist = self._get_action_dist_from_latent(self.mlp_extractor.forward_actor(x))
        return dist.get_actions(deterministic=deterministic)


def action_dof(space: gym.spaces.Dict) -> int:
    """Joint count, from the (privileged) current joint positions; the actor histories are stacks of this many dims."""
    d = space["critic_joint_pos"].shape[0]
    assert space["actor_agent_pos_history"].shape[0] % d == 0 and space["actor_past_actions_history"].shape[0] % d == 0
    return d


class RMAAdapt(RegularizedPPO):
    """Phase 2: on-policy regression of z by the adaptation module. Only policy.adaptation is trained."""

    adapt_lr = 5e-4  # as in the paper
    adapt_epochs = 4

    def _excluded_save_params(self) -> list[str]:
        return super()._excluded_save_params() + ["_hist", "_roll", "_phi_opt", "adapt_stats"]

    def init_from_phase1(self, path: str) -> None:
        self.set_parameters(path, exact_match=True, device=self.device)
        for p in self.policy.parameters():
            p.requires_grad_(False)
        for p in self.policy.adaptation.parameters():
            p.requires_grad_(True)
        self._phi_opt = th.optim.Adam(self.policy.adaptation.parameters(), lr=self.adapt_lr)
        self._hist, self._roll, self._normalized = None, None, False
        self.adapt_stats = {}

    def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps) -> bool:
        pol, T, N, dev = self.policy, n_rollout_steps, env.num_envs, self.device
        pol.set_training_mode(False)
        callback.on_rollout_start()
        if self._hist is None:
            self._hist = History(N, 3 * pol.dof, HISTORY, dev)
        feats = th.zeros(T, N, 3 * pol.dof, device=dev)
        count = th.zeros(T, N, dtype=th.long, device=dev)
        z_true = th.zeros(T, N, Z_DIM, device=dev)
        z_hat = th.zeros(T, N, Z_DIM, device=dev)
        e = th.zeros(T, N, len(ENV_FACTORS), device=dev)
        before = self._hist.buf.clone()
        low, high = (th.as_tensor(x, device=dev) for x in (self.action_space.low, self.action_space.high))
        t0 = time.perf_counter()
        for t in range(T):
            obs = self._last_obs
            with th.no_grad():
                f = History.features(obs, pol.dof)
                self._hist.push(f, th.as_tensor(self._last_episode_starts, device=dev).bool())
                zh = pol.adaptation(self._hist.buf, self._hist.count)
                feats[t], count[t], z_hat[t], z_true[t], e[t] = f, self._hist.count, zh, pol.true_z(obs), obs[ENV_FACTOR_KEY]
                actions = pol.act_with_z(obs, zh).clamp(low, high)
            new_obs, rewards, dones, infos = env.step(actions)
            self.num_timesteps += N
            callback.update_locals(locals())
            if not callback.on_step():
                return False
            self._last_obs, self._last_episode_starts = new_obs, dones
        # seq[:, i] for i in t+1 .. t+K is the window ending at step t
        self._roll = {"seq": th.cat([before, feats.transpose(0, 1)], 1), "count": count, "z": z_true, "z_hat": z_hat, "e": e}
        print(f"[collect_rollouts] {int(T * N / (time.perf_counter() - t0))} steps/sec  rma_adapt", flush=True)
        callback.update_locals(locals())
        callback.on_rollout_end()
        return True

    def train(self) -> None:
        r, phi = self._roll, self.policy.adaptation
        T, N, K = *r["count"].shape, HISTORY
        self._on_policy_stats(r)
        if not self._normalized:  # input statistics from the first rollout, then fixed
            x = r["seq"][:, K:].reshape(-1, r["seq"].shape[-1])
            phi.mean.copy_(x.mean(0))
            phi.std.copy_(x.std(0).clamp(min=1e-3))
            self._normalized = True
        phi.train()
        win = th.arange(1, K + 1, device=self.device)
        losses = []
        for _ in range(self.adapt_epochs):
            for idx in th.randperm(T * N, device=self.device).split(self.batch_size):
                t, n = idx // N, idx % N
                zh = phi(r["seq"][n[:, None], t[:, None] + win], r["count"][t, n])
                loss = F.mse_loss(zh, r["z"][t, n])
                self._phi_opt.zero_grad()
                loss.backward()
                self._phi_opt.step()
                losses.append(loss.detach())
        self._n_updates += self.adapt_epochs
        self.adapt_stats["train_mse"] = float(th.stack(losses[-200:]).mean())
        print(f"[rma_adapt] {json.dumps({k: round(v, 4) for k, v in self.adapt_stats.items()})}", flush=True)

    @th.no_grad()
    def _on_policy_stats(self, r: dict) -> None:
        """How well the z_hat that drove this rollout matched z, by steps into the episode; and how well each factor
        can be read linearly from it (R^2 at >= 20 steps). Upper bound for the latter: same from the true z."""
        var = r["z"].flatten(0, 1).var(0).sum()
        err = ((r["z_hat"] - r["z"]) ** 2).sum(-1)
        s = {"z_var": float(var)}
        for name, lo, hi in (("1-4", 1, 4), ("5-19", 5, 19), ("20+", 20, HISTORY)):
            m = (r["count"] >= lo) & (r["count"] <= hi)
            s[f"z_r2_step{name}"] = float(1 - err[m].mean() / var) if bool(m.any()) else float("nan")
        m = r["count"] >= 20
        if int(m.sum()) > 1000:
            y = r["e"][m]
            for src in ("z_hat", "z"):
                x = r[src][m]
                x = th.cat([x, th.ones_like(x[:, :1])], 1).double()
                gram = x.T @ x + 1e-6 * len(x) * th.eye(x.shape[1], device=x.device, dtype=x.dtype)
                res = y - (x @ th.linalg.solve(gram, x.T @ y.double())).float()
                for i, k in enumerate(ENV_FACTORS):
                    s[f"{k}_r2_from_{src}"] = float(1 - res[:, i].var() / y[:, i].var().clamp(min=1e-8))
        self.adapt_stats = s


class RMAAdaptCallback(BaseCallback):
    """Saves model_<rollout>.zip and logs any-step success of finished episodes to rma_adapt.jsonl (no env resets)."""

    def __init__(self, rfs_env, log_dir: str, save_interval: int):
        super().__init__()
        self.rfs_env, self.log_dir, self.save_interval = rfs_env, log_dir, save_interval
        self.ever = th.zeros(rfs_env.num_envs, dtype=th.bool, device=rfs_env.device)
        self.n = self.s = self.rollouts = 0

    def _on_step(self) -> bool:
        self.ever |= self.rfs_env._metrics_seen["is_success"].bool()
        d = self.locals["dones"].bool()
        self.n += int(d.sum())
        self.s += int((d & self.ever).sum())
        self.ever &= ~d
        return True

    def _on_rollout_end(self) -> None:
        # adapt_stats are from the previous rollout's update
        row = {"rollout": self.rollouts, "success_ever": self.s / max(self.n, 1), "episodes": self.n,
               "prev_rollout": dict(self.model.adapt_stats)}
        with open(os.path.join(self.log_dir, "rma_adapt.jsonl"), "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"[rma_adapt] rollout {self.rollouts}: success_ever {row['success_ever']:.3f} ({self.n} episodes)", flush=True)
        if self.rollouts and self.rollouts % self.save_interval == 0:
            self.model.save(os.path.join(self.log_dir, f"model_{self.rollouts:06d}"))
        self.rollouts += 1
        self.n = self.s = 0


class RMAModel:
    """Evaluation (eval_rfs_robustness.py). mode: 'adapt' = deployable, z_hat from history; 'oracle' = z from the true
    dynamics; 'mean' = z of mid-range dynamics for every env (how much does the actor use z at all?)."""

    def __init__(self, model, mode: str = "adapt"):
        assert mode in ("adapt", "oracle", "mean"), mode
        self.policy, self.mode = model.policy, mode
        self.policy.set_training_mode(False)
        self.keys = set(model.observation_space.spaces)
        self.hist = None

    def begin_meta(self):
        if self.hist is not None:
            self.hist.clear()

    def begin_attempt(self, att):  # training clears the history at every episode
        self.begin_meta()

    @th.no_grad()
    def predict(self, obs, deterministic=False):
        p = self.policy
        obs = {k: th.as_tensor(v, device=p.device).float() for k, v in obs.items() if k in self.keys}
        if self.mode == "adapt":
            f = History.features(obs, p.dof)
            if self.hist is None:
                self.hist = History(len(f), f.shape[1], HISTORY, p.device)
            self.hist.push(f, th.zeros(len(f), dtype=th.bool, device=p.device))
            z = p.adaptation(self.hist.buf, self.hist.count)
        else:
            e = obs[ENV_FACTOR_KEY]
            z = p.pi_features_extractor.encoder(e if self.mode == "oracle" else th.zeros_like(e))
        low, high = (th.as_tensor(x, device=p.device) for x in (p.action_space.low, p.action_space.high))
        return p.act_with_z(obs, z, deterministic).clamp(low, high).cpu().numpy(), {}
