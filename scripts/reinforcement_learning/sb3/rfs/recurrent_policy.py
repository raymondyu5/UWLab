"""
Recurrent asymmetric actor-critic for RFS (LSTM memory in the actor, which outputs both residual and CFM noise, and in
the critic).

Actor:  f_a = CombinedExtractor(actor_*)                    (same features as the flat AsymmetricActorCriticPolicy)
        h_a = LSTM_a(LayerNorm([f_a, meta_ep_onehot, meta_inner_reset]))        memory_inputs="features"
        h_a = LSTM_a(LayerNorm([meta_proprio, meta_prev_action, symlog(meta_prev_reward), meta_ep_onehot,
                                meta_inner_reset]))                             memory_inputs="proprio" (no point cloud)
        z   = pi_mlp[0](f_a) + g_a * h_proj_a(h_a)              (h_proj_a zero-initialized, gate g_a fixed at 1)
        action mean = action_net(pi_mlp[1:](z)), state-independent log_std
Critic: same with f_c = CombinedExtractor(critic_*), LSTM_c input also gets meta_alpha (privileged), gate g_c.

LSTM states are reset where ``episode_starts`` is 1 (start of a meta-episode). ``load_flat_ppo`` copies a flat RFS PPO
checkpoint into the MLP heads; with zero h_proj the initial actions and values equal the flat policy's exactly.

Init history (see docs/claude/implementations/recurrent-rfs.md):
  v1 zero weight columns for h in pi_mlp[0]: drifted (approx_kl > 9), but the cause was the stale warm-started critic
     (fixed by the critic warm-up in recurrent_ppo.py), not the columns.
  v2/v3 h_proj random + scalar gate at 0: chicken-and-egg. With the gate at 0 the LSTM and h_proj get no gradient,
     and the gate's gradient only sees random LSTM features; the actor gate stayed ~0 for 150 updates (critic gate
     opened to 0.25, since even random critic features carry alpha). The actor never used memory.
  v4 ControlNet-style: h_proj zero-initialized, gate 1. h_proj gets gradient from the first step (delta * h),
     and the LSTM gets gradient as soon as h_proj is nonzero. But the gate was still trainable: under Adam a scalar
     moves ~lr per step whenever its gradient sign is consistent, and the actor gate went 1 -> 0.001 by rollout 50
     (h_proj_actor std 0.003, actor LSTM still at init), closing the memory path again. Critic gate stayed 0.91.
  v5 (now) same as v4 with the gates frozen at 1: the only route to switch memory off is shrinking h_proj elementwise.

States are a tuple (h_pi, c_pi, h_vf, c_vf), each (1, B, H).
"""

from __future__ import annotations

import io
import zipfile

import gymnasium as gym
import numpy as np
import torch as th
import torch.nn as nn
from stable_baselines3.common.torch_layers import CombinedExtractor
from stable_baselines3.common.utils import obs_as_tensor

from asymmetric_policy import ACTOR_PREFIX, CRITIC_PREFIX, AsymmetricActorCriticPolicy, AsymmetricMlpExtractor

META_ACTOR_KEYS = ("meta_ep_onehot", "meta_inner_reset")
# memory_inputs="proprio": the actor LSTM sees only these (no point cloud); the reward is symlog-squashed.
META_PROPRIO_KEYS = ("meta_proprio", "meta_prev_action", "meta_prev_reward", "meta_ep_onehot", "meta_inner_reset")
META_CRITIC_KEYS = ("meta_ep_onehot", "meta_inner_reset", "meta_alpha")
# memory_inputs="proprio_outcome": proprio memory + explicit attempt outcomes (outcome_obs.py), for actor and critic.
META_OUTCOME_KEYS = META_PROPRIO_KEYS + ("meta_outcome",)


def lstm_masked(lstm: nn.LSTM, x: th.Tensor, state: tuple, starts: th.Tensor):
    """Run ``lstm`` over x (T, B, D) from state ((1,B,H),(1,B,H)), zeroing the state before step t where starts[t]=1.
    Runs maximal start-free spans in one cuDNN call (meta-episodes are aligned across envs, so spans are long)."""
    T = x.shape[0]
    h, c = state
    ts = [0] + [int(t) for t in th.nonzero(starts.any(dim=1)).flatten().tolist() if t > 0] + [T]
    outs = []
    for t0, t1 in zip(ts[:-1], ts[1:]):
        if t1 <= t0:
            continue
        keep = (1.0 - starts[t0].float()).view(1, -1, 1)
        h, c = h * keep, c * keep
        o, (h, c) = lstm(x[t0:t1], (h, c))
        outs.append(o)
    return th.cat(outs, 0), (h, c)


class RecurrentAsymmetricPolicy(AsymmetricActorCriticPolicy):
    def __init__(self, observation_space: gym.spaces.Dict, action_space, lr_schedule, lstm_hidden: int = 256,
                 memory_adam_eps: float | None = None, memory_inputs: str = "features", **kwargs):
        self.lstm_hidden = int(lstm_hidden)
        self.memory_adam_eps = memory_adam_eps
        assert memory_inputs in ("features", "proprio", "proprio_outcome"), memory_inputs
        self.memory_inputs = memory_inputs
        self._meta_actor_keys = {"features": META_ACTOR_KEYS, "proprio": META_PROPRIO_KEYS,
                                 "proprio_outcome": META_OUTCOME_KEYS}[memory_inputs]
        self._meta_critic_keys = META_CRITIC_KEYS + (("meta_outcome",) if memory_inputs == "proprio_outcome" else ())
        missing = [k for k in set(self._meta_critic_keys) | set(self._meta_actor_keys) if k not in observation_space.spaces]
        assert not missing, f"recurrent policy needs meta obs keys {missing} (RFSWrapper.attach_meta)"
        self._meta_actor_dim = sum(int(np.prod(observation_space[k].shape)) for k in self._meta_actor_keys)
        self._meta_critic_dim = sum(int(np.prod(observation_space[k].shape)) for k in self._meta_critic_keys)
        super().__init__(observation_space, action_space, lr_schedule, **kwargs)
        if memory_adam_eps is not None:
            # The memory parameters' gradients are ~1e-7..1e-10 (actor LSTM), far below Adam's eps (1e-5), so Adam's
            # update lr * m / (sqrt(v) + eps) is ~0 for them. Give them their own group with a small eps.
            mem = [p for n, p in self.named_parameters() if p.requires_grad and n.split(".")[0] in self.MEMORY_MODULES]
            mem_ids = {id(p) for p in mem}
            rest = [p for p in self.parameters() if id(p) not in mem_ids]
            kw = dict(self.optimizer_kwargs)
            self.optimizer = self.optimizer_class(
                [{"params": rest}, {"params": mem, "eps": float(memory_adam_eps)}], lr=lr_schedule(1), **kw)

    MEMORY_MODULES = ("lstm_norm_actor", "lstm_norm_critic", "lstm_actor", "lstm_critic", "h_proj_actor", "h_proj_critic")

    def _get_constructor_parameters(self) -> dict:
        data = super()._get_constructor_parameters()
        data["lstm_hidden"] = self.lstm_hidden
        data["memory_adam_eps"] = self.memory_adam_eps
        data["memory_inputs"] = self.memory_inputs
        return data

    def _build_mlp_extractor(self) -> None:
        # Called from ActorCriticPolicy._build before the optimizer is created, so the LSTMs are optimized too.
        H = self.lstm_hidden
        in_a = self._meta_actor_dim + (self._pi_feat_dim if self.memory_inputs == "features" else 0)
        in_c = self._vf_feat_dim + self._meta_critic_dim
        self.lstm_norm_actor, self.lstm_norm_critic = nn.LayerNorm(in_a), nn.LayerNorm(in_c)
        self.lstm_actor = nn.LSTM(in_a, H)
        self.lstm_critic = nn.LSTM(in_c, H)
        self.mlp_extractor = AsymmetricMlpExtractor(
            pi_feature_dim=self._pi_feat_dim,
            vf_feature_dim=self._vf_feat_dim,
            net_arch=self.net_arch,
            activation_fn=self.activation_fn,
        )
        pi0 = self.mlp_extractor.policy_net[0].out_features
        vf0 = self.mlp_extractor.value_net[0].out_features
        self.h_proj_actor, self.h_proj_critic = nn.Linear(H, pi0), nn.Linear(H, vf0)
        # Gates are fixed at 1 (requires_grad False) since v5; kept as parameters so v2-v4 checkpoints still load
        # (with their learned gate values).
        self.h_gate_actor = nn.Parameter(th.ones(1), requires_grad=False)
        self.h_gate_critic = nn.Parameter(th.ones(1), requires_grad=False)
        self._zero_h_proj()

    def _zero_h_proj(self) -> None:
        with th.no_grad():
            for m in (self.h_proj_actor, self.h_proj_critic):
                m.weight.zero_()
                m.bias.zero_()

    # -- state helpers -----------------------------------------------------------
    def initial_state(self, n: int, device=None) -> tuple:
        device = device or self.device
        z = th.zeros(1, n, self.lstm_hidden, device=device)
        return (z, z.clone(), z.clone(), z.clone())

    # -- core --------------------------------------------------------------------
    def _features(self, obs: dict):
        f_a = self.pi_features_extractor({k: obs[k].float() for k in self._actor_space.spaces})
        f_c = self.vf_features_extractor({k: obs[k].float() for k in self._critic_space.spaces})
        m_a = th.cat([self._meta_in(obs, k) for k in self._meta_actor_keys], -1)
        m_c = th.cat([obs[k].float().flatten(1) for k in self._meta_critic_keys], -1)
        return f_a, f_c, m_a, m_c

    @staticmethod
    def _meta_in(obs: dict, k: str) -> th.Tensor:
        x = obs[k].float().flatten(1)
        return th.sign(x) * th.log1p(x.abs()) if k == "meta_prev_reward" else x

    def _latents_seq(self, obs: dict, states: tuple, starts: th.Tensor, T: int, B: int):
        """obs tensors flattened to (T*B, ...); starts (T, B). Returns latent_pi, latent_vf (T*B, ...) and new states."""
        f_a, f_c, m_a, m_c = self._features(obs)
        x_a = self.lstm_norm_actor(th.cat([f_a, m_a], -1) if self.memory_inputs == "features" else m_a).view(T, B, -1)
        x_c = self.lstm_norm_critic(th.cat([f_c, m_c], -1)).view(T, B, -1)
        h_a, st_a = lstm_masked(self.lstm_actor, x_a, (states[0], states[1]), starts)
        h_c, st_c = lstm_masked(self.lstm_critic, x_c, (states[2], states[3]), starts)
        pn, vn = self.mlp_extractor.policy_net, self.mlp_extractor.value_net
        z_a = pn[0](f_a) + self.h_gate_actor * self.h_proj_actor(h_a.reshape(T * B, -1))
        z_c = vn[0](f_c) + self.h_gate_critic * self.h_proj_critic(h_c.reshape(T * B, -1))
        latent_pi, latent_vf = pn[1:](z_a), vn[1:](z_c)
        return latent_pi, latent_vf, (st_a[0], st_a[1], st_c[0], st_c[1])

    def forward_recurrent(self, obs: dict, states: tuple, episode_starts: th.Tensor, deterministic: bool = False):
        """One step for B envs. Returns actions, values (B,1), log_probs (B,), new states."""
        B = episode_starts.shape[0]
        latent_pi, latent_vf, new_states = self._latents_seq(obs, states, episode_starts.view(1, B).float(), 1, B)
        dist = self._get_action_dist_from_latent(latent_pi)
        actions = dist.get_actions(deterministic=deterministic)
        return actions, self.value_net(latent_vf), dist.log_prob(actions), new_states

    def evaluate_actions_seq(self, obs: dict, actions: th.Tensor, states: tuple, episode_starts: th.Tensor):
        """obs tensors (T*B, ...) in time-major order, actions (T*B, A), episode_starts (T, B).
        Returns values (T*B,), log_prob (T*B,), entropy (T*B,)."""
        T, B = episode_starts.shape
        latent_pi, latent_vf, _ = self._latents_seq(obs, states, episode_starts.float(), T, B)
        dist = self._get_action_dist_from_latent(latent_pi)
        return self.value_net(latent_vf).flatten(), dist.log_prob(actions), dist.entropy()

    def mean_values_seq(self, obs: dict, states: tuple, episode_starts: th.Tensor):
        """Like evaluate_actions_seq, but returns the action mean (T*B, A) and values (T*B,) (for distillation)."""
        T, B = episode_starts.shape
        latent_pi, latent_vf, _ = self._latents_seq(obs, states, episode_starts.float(), T, B)
        return self.action_net(latent_pi), self.value_net(latent_vf).flatten()

    def forward_recurrent_mean(self, obs: dict, states: tuple, episode_starts: th.Tensor):
        """One step for B envs. Returns the action distribution, values (B,1), new states."""
        B = episode_starts.shape[0]
        latent_pi, latent_vf, new_states = self._latents_seq(obs, states, episode_starts.view(1, B).float(), 1, B)
        return self._get_action_dist_from_latent(latent_pi), self.value_net(latent_vf), new_states

    def predict_values_recurrent(self, obs: dict, states: tuple, episode_starts: th.Tensor) -> th.Tensor:
        B = episode_starts.shape[0]
        _, latent_vf, _ = self._latents_seq(obs, states, episode_starts.view(1, B).float(), 1, B)
        return self.value_net(latent_vf)

    def predict(self, observation, state=None, episode_start=None, deterministic: bool = False):
        """SB3-style predict for eval loops: numpy or tensor obs dict; returns (actions numpy, new state).
        Pass the returned state back next step, and episode_start=1 where a new meta-episode begins."""
        self.set_training_mode(False)
        obs = obs_as_tensor(observation, self.device) if not isinstance(next(iter(observation.values())), th.Tensor) \
            else {k: v.to(self.device) for k, v in observation.items()}
        B = next(iter(obs.values())).shape[0]
        if state is None:
            state = self.initial_state(B)
            episode_start = np.ones(B, dtype=np.float32)
        if episode_start is None:
            episode_start = np.zeros(B, dtype=np.float32)
        starts = th.as_tensor(np.asarray(episode_start) if not isinstance(episode_start, th.Tensor) else episode_start,
                              device=self.device).float()
        with th.no_grad():
            actions, _, _, state = self.forward_recurrent(obs, state, starts, deterministic=deterministic)
        return actions.cpu().numpy(), state

    # -- warm start ----------------------------------------------------------------
    def load_flat_ppo(self, zip_path: str) -> None:
        """Copy a flat (AsymmetricActorCriticPolicy) RFS PPO checkpoint into this policy (all shapes match). With h_proj
        zero this policy initially computes exactly the flat policy's outputs. A recurrent checkpoint (e.g. a distilled
        student) is copied whole, h_proj included."""
        with zipfile.ZipFile(zip_path) as z:
            sd = th.load(io.BytesIO(z.read("policy.pth")), map_location=self.device)
        own = self.state_dict()
        loaded = []
        with th.no_grad():
            for k, v in sd.items():
                if k not in own:
                    continue
                tgt = own[k]
                if tgt.shape == v.shape:
                    tgt.copy_(v)
                else:
                    raise ValueError(f"shape mismatch for {k}: ckpt {tuple(v.shape)} vs policy {tuple(tgt.shape)}")
                loaded.append(k)
        self.load_state_dict(own)
        if "h_proj_actor.weight" not in sd:
            self._zero_h_proj()  # flat ckpt: ortho_init in ActorCriticPolicy._build does not touch h_proj; be explicit
        skipped = sorted(set(own) - set(loaded))
        print(f"[RecurrentAsymmetricPolicy] warm start from {zip_path}: {len(loaded)} tensors copied; "
              f"not in ckpt (fresh): {skipped}")
