"""
Asymmetric on-policy distillation (DAgger) for the recurrent RFS policy on meta-episodes (ASTEROID-style warm start).

Student: RecurrentAsymmetricPolicy. Its actor sees the noisy cube point cloud (actor_pcd_emb) and carries LSTM memory
across the attempts of a meta-episode. Teacher: a flat RFS PPO policy (e.g. cube ckpt 150) evaluated at the same states
on the clean cloud (obs key teacher_pcd_emb from RFSWrapper.attach_meta(teacher_obs=True); the rest of its obs, including
the joint/action history, is the student's own). With base_clean_pc the base CFM sees the clean cloud, so the teacher's
(residual, steering noise) labels decode to the teacher's executed action exactly. Without it (noisy-base ablation) the
base sees the noisy cloud: the labels are still the teacher's clean-cloud outputs, but decode through the noisy base.

Rollouts: the student acts (sampled from its Gaussian, log_std frozen at the teacher's). With ``dagger_beta`` > 0 an env
executes the teacher's sampled action instead for a whole meta-episode with probability beta, decaying linearly to 0 over
``dagger_beta_rollouts`` rollouts. Every step is labelled with the teacher's action mean (clipped to the env's [-3, 3]).

Update: per minibatch of whole ``seq_len`` segments (truncated BPTT from the stored LSTM states, as RecurrentRFSPPO),
    loss = bc_coef * mean((mu_student - mu_teacher)^2) + vf_coef * mse(V, returns)
(the actor and critic share no parameters, so the critic is fitted on the student's returns alongside, ready for PPO
fine-tuning). No KL early stop.

Per-step distillation error ``self._last_bc_step`` (B,) is published for MetaTrainLogCallback, which logs it per attempt
and noise bin: lower error on later attempts at high noise = the student uses its memory.
"""

import copy
import time

import numpy as np
import torch as th
from torch.nn import functional as F
from stable_baselines3.common.utils import explained_variance

from recurrent_ppo import RecurrentRFSPPO

ACT_CLIP = 3.0  # RFSWrapper.step clamps PPO actions to [-3, 3]


class RecurrentDistill(RecurrentRFSPPO):

    def __init__(self, *args, bc_coef: float = 1.0, dagger_beta: float = 0.0, dagger_beta_rollouts: int = 0,
                 **kwargs):
        self.bc_coef = float(bc_coef)
        self.dagger_beta = float(dagger_beta)
        self.dagger_beta_rollouts = int(dagger_beta_rollouts)
        self.teacher = None
        self._rollouts_done = 0
        self._last_bc_step = None
        super().__init__(*args, **kwargs)

    def _excluded_save_params(self) -> list[str]:
        return super()._excluded_save_params() + ["teacher", "_last_bc_step", "_use_teacher"]

    def set_teacher_from_student(self) -> None:
        """Freeze a copy of the current (flat-warm-started, h_proj = 0) student as the teacher: it computes exactly
        the flat policy. Also freezes the student's log_std at the teacher's."""
        assert float(self.policy.h_proj_actor.weight.abs().max()) == 0.0, "teacher copy needs h_proj = 0 (flat init)"
        self.teacher = copy.deepcopy(self.policy)
        self.teacher.set_training_mode(False)
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.policy.log_std.requires_grad_(False)

    def beta(self) -> float:
        if self.dagger_beta <= 0:
            return 0.0
        if self.dagger_beta_rollouts <= 0:
            return self.dagger_beta
        return self.dagger_beta * max(0.0, 1.0 - self._rollouts_done / self.dagger_beta_rollouts)

    def _teacher_dist(self, obs: dict):
        tobs = dict(obs)
        tobs["actor_pcd_emb"] = obs["teacher_pcd_emb"]
        B = obs["teacher_pcd_emb"].shape[0]
        dist, _, _ = self.teacher.forward_recurrent_mean(tobs, self.teacher.initial_state(B),
                                                         th.ones(B, device=self.device))
        return dist

    def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps) -> bool:
        assert self._last_obs is not None, "No previous observation was provided"
        assert self.teacher is not None, "call set_teacher_from_student() first"
        self.policy.set_training_mode(False)
        n_steps = 0
        rollout_buffer.reset()
        callback.on_rollout_start()
        if getattr(self, "_last_lstm_states", None) is None:
            self._last_lstm_states = self.policy.initial_state(env.num_envs)
        if getattr(self, "_use_teacher", None) is None:
            self._use_teacher = th.zeros(env.num_envs, dtype=th.bool, device=self.device)
        beta = self.beta()

        _t0 = time.perf_counter()
        low = th.as_tensor(self.action_space.low, device=self.device)
        high = th.as_tensor(self.action_space.high, device=self.device)
        bc_sum = 0.0
        teacher_frac = 0.0
        while n_steps < n_rollout_steps:
            starts = self._starts_tensor(self._last_episode_starts)
            states_in = self._last_lstm_states
            with th.inference_mode():
                dist, values, new_states = self.policy.forward_recurrent_mean(self._last_obs, states_in, starts)
                actions = dist.get_actions(deterministic=False)
                log_probs = dist.log_prob(actions)
                tdist = self._teacher_dist(self._last_obs)
                t_mean = tdist.distribution.mean.clamp(-ACT_CLIP, ACT_CLIP)
                s_mean = dist.distribution.mean
                self._last_bc_step = ((s_mean.clamp(-ACT_CLIP, ACT_CLIP) - t_mean) ** 2).mean(-1)
                bc_sum += float(self._last_bc_step.mean())
                if beta > 0:
                    new_meta = starts > 0.5
                    if bool(new_meta.any()):
                        self._use_teacher[new_meta] = th.rand(int(new_meta.sum()), device=self.device) < beta
                    actions = th.where(self._use_teacher[:, None], tdist.get_actions(deterministic=False), actions)
                    teacher_frac += float(self._use_teacher.float().mean())
            clipped_actions = th.clamp(actions, low, high)

            new_obs, rewards, dones, infos = env.step(clipped_actions)
            self.num_timesteps += env.num_envs

            callback.update_locals(locals())
            if not callback.on_step():
                return False

            ep_info = infos["episode"]
            done_idx = ep_info["mask"].nonzero(as_tuple=True)[0]
            if done_idx.numel() > 0:
                ep_r = ep_info["r"][done_idx].cpu().tolist()
                ep_l = ep_info["l"][done_idx].cpu().tolist()
                self.ep_info_buffer.extend([{"r": r, "l": int(l)} for r, l in zip(ep_r, ep_l)])

            n_steps += 1
            rollout_buffer.add_recurrent(self._last_obs, actions, rewards, starts, values, log_probs, states_in,
                                         teacher_action=t_mean)
            self._last_obs = new_obs
            self._last_episode_starts = dones
            self._last_lstm_states = tuple(s.clone() for s in new_states)

        secs = time.perf_counter() - _t0
        print(f"[collect_rollouts] {int(n_rollout_steps * env.num_envs / secs)} steps/sec  "
              f"({n_rollout_steps} steps x {env.num_envs} envs in {secs:.2f}s)  distill  "
              f"rollout bc={bc_sum / n_rollout_steps:.4g}  beta={beta:.3f}  teacher_frac={teacher_frac / n_rollout_steps:.3f}")
        self.logger.record("distill/rollout_bc", bc_sum / n_rollout_steps)
        self.logger.record("distill/beta", beta)

        with th.no_grad():
            values = self.policy.predict_values_recurrent(
                new_obs, self._last_lstm_states, self._starts_tensor(dones))
        rollout_buffer.compute_returns_and_advantage(last_values=values, dones=dones)
        self._rollouts_done += 1

        callback.update_locals(locals())
        callback.on_rollout_end()
        return True

    def train(self) -> None:
        _t0 = time.perf_counter()
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        bc_losses, value_losses = [], []
        params = [p for p in self.policy.parameters() if p.requires_grad]
        for epoch in range(self.n_epochs):
            for data in self.rollout_buffer.get(self.batch_size):
                mean, values = self.policy.mean_values_seq(data.observations, data.states, data.episode_starts)
                bc = ((mean.clamp(-ACT_CLIP, ACT_CLIP) - data.teacher_actions) ** 2).mean()
                value_loss = F.mse_loss(data.returns, values)
                loss = self.bc_coef * bc + self.vf_coef * value_loss
                if not th.isfinite(loss):
                    print(f"[WARNING] NaN/Inf loss at epoch {epoch}, skipping minibatch")
                    continue
                self.policy.optimizer.zero_grad()
                loss.backward()
                th.nn.utils.clip_grad_norm_(params, self.max_grad_norm)
                self.policy.optimizer.step()
                bc_losses.append(bc.item())
                value_losses.append(value_loss.item())
            self._n_updates += 1

        explained_var = explained_variance(self.rollout_buffer.values.flatten().cpu().numpy(),
                                           self.rollout_buffer.returns.flatten().cpu().numpy())
        self.logger.record("distill/bc_loss", np.mean(bc_losses))
        self.logger.record("train/value_loss", np.mean(value_losses))
        self.logger.record("train/explained_variance", explained_var)
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        hp = self.policy.h_proj_actor.weight
        print(f"[train] distill update {time.perf_counter() - _t0:.2f}s  ({self._n_updates} epochs total)  "
              f"bc first/last epoch={np.mean(bc_losses[:max(1, len(bc_losses) // self.n_epochs)]):.4g}/"
              f"{np.mean(bc_losses[-max(1, len(bc_losses) // self.n_epochs):]):.4g}  value_loss={np.mean(value_losses):.4g}  "
              f"h_proj_actor std={float(hp.std()):.4f}")
