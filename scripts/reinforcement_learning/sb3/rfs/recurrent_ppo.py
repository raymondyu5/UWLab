"""
Recurrent PPO for RFS (RL^2-style meta-episodes).

Same clipped PPO objective and GPU-resident rollout as RegularizedPPO, but:
  - the policy is RecurrentAsymmetricPolicy; LSTM states are carried across steps and reset at meta-episode starts
    (``dones`` from RFSWrapper with a MetaEpisodeManager attached are meta-episode ends);
  - the buffer stores segment-start LSTM states and the update runs truncated BPTT over ``seq_len`` segments;
  - real-data KL regularization is not supported.
Critic warm-up: for the first ``critic_warmup`` updates only the critic (its LSTM, gate, MLP) is trained and the actor is
frozen. Warm-starting from a flat checkpoint changes the critic's targets (gamma 0.99 -> 0.995 and bootstrapping across
inner episodes roughly doubles the returns); with a stale critic the advantages are biased and coherent, and the first
4096-env runs drifted to approx_kl > 9 within ~1 epoch (the flat reference resumed from ckpt 150 never early-stops).
Logged extra: train/critic_warmup (1 during warm-up), train/ratio_dev_first_mb = mean |ratio - 1| on the first minibatch of the first epoch (should be ~0:
checks that stored states + masks reproduce the rollout log-probs).
"""

import time

import numpy as np
import torch as th
from torch.nn import functional as F
from stable_baselines3.common.utils import explained_variance

from recurrent_buffer import GpuRecurrentRolloutBuffer
from regularized_ppo import RegularizedPPO


class RecurrentRFSPPO(RegularizedPPO):

    def __init__(self, *args, critic_warmup: int = 0, **kwargs):
        self.critic_warmup = int(critic_warmup)
        super().__init__(*args, **kwargs)

    def _setup_model(self) -> None:
        super()._setup_model()
        assert isinstance(self.rollout_buffer, GpuRecurrentRolloutBuffer), "use GpuRecurrentRolloutBuffer"
        self._last_lstm_states = self.policy.initial_state(self.n_envs)

    def _excluded_save_params(self) -> list[str]:
        return super()._excluded_save_params() + ["_last_lstm_states"]

    def set_real_regularization(self, *args, **kwargs):
        raise NotImplementedError("real-data KL regularization is not supported for the recurrent policy")

    def _starts_tensor(self, starts) -> th.Tensor:
        return th.as_tensor(starts, device=self.device).float().flatten()

    def reset_recurrent_state(self) -> None:
        """Call after anything resets the env outside the rollout loop."""
        self._last_lstm_states = self.policy.initial_state(self.n_envs)
        self._last_episode_starts = th.ones(self.n_envs, device=self.device)

    def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps) -> bool:
        assert self._last_obs is not None, "No previous observation was provided"
        self.policy.set_training_mode(False)
        n_steps = 0
        rollout_buffer.reset()
        callback.on_rollout_start()
        if getattr(self, "_last_lstm_states", None) is None:
            self._last_lstm_states = self.policy.initial_state(env.num_envs)

        _t0 = time.perf_counter()
        low = th.as_tensor(self.action_space.low, device=self.device)
        high = th.as_tensor(self.action_space.high, device=self.device)
        while n_steps < n_rollout_steps:
            starts = self._starts_tensor(self._last_episode_starts)
            states_in = self._last_lstm_states
            with th.inference_mode():
                actions, values, log_probs, new_states = self.policy.forward_recurrent(self._last_obs, states_in, starts)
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
            # RFSWrapper never reports time-limit truncation (truncated is all False), so no bootstrap term here.

            n_steps += 1
            rollout_buffer.add_recurrent(self._last_obs, actions, rewards, starts, values, log_probs, states_in)
            self._last_obs = new_obs
            self._last_episode_starts = dones
            self._last_lstm_states = tuple(s.clone() for s in new_states)  # inference tensors -> normal tensors

        secs = time.perf_counter() - _t0
        print(f"[collect_rollouts] {int(n_rollout_steps * env.num_envs / secs)} steps/sec  "
              f"({n_rollout_steps} steps x {env.num_envs} envs in {secs:.2f}s)  recurrent")

        with th.no_grad():
            values = self.policy.predict_values_recurrent(
                new_obs, self._last_lstm_states, self._starts_tensor(dones))
        rollout_buffer.compute_returns_and_advantage(last_values=values, dones=dones)

        callback.update_locals(locals())
        callback.on_rollout_end()
        return True

    def train(self) -> None:
        _t0 = time.perf_counter()
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip_range = self.clip_range(self._current_progress_remaining)

        entropy_losses, pg_losses, value_losses, clip_fractions = [], [], [], []
        approx_kl_divs = []
        ratio_dev_first = None
        warmup = self._n_updates < self.critic_warmup * self.n_epochs  # _n_updates counts epochs
        continue_training = True
        loss = th.zeros(())
        for epoch in range(self.n_epochs):
            approx_kl_divs = []
            for data in self.rollout_buffer.get(self.batch_size):
                values, log_prob, entropy = self.policy.evaluate_actions_seq(
                    data.observations, data.actions, data.states, data.episode_starts)
                advantages = data.advantages
                if self.normalize_advantage and len(advantages) > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                ratio = th.exp(log_prob - data.old_log_prob)
                if ratio_dev_first is None:
                    ratio_dev_first = (ratio - 1).abs().mean().item()
                policy_loss = -th.min(advantages * ratio,
                                      advantages * th.clamp(ratio, 1 - clip_range, 1 + clip_range)).mean()
                pg_losses.append(policy_loss.item())
                clip_fractions.append(th.mean((th.abs(ratio - 1) > clip_range).float()).item())

                value_loss = F.mse_loss(data.returns, values)
                value_losses.append(value_loss.item())
                entropy_loss = -th.mean(entropy) if entropy is not None else -th.mean(-log_prob)
                entropy_losses.append(entropy_loss.item())
                loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss
                if warmup:  # critic only: actor params get no gradient (Adam skips them), no KL early stop
                    loss = value_loss

                with th.no_grad():
                    log_ratio = log_prob - data.old_log_prob
                    approx_kl_div = th.mean((th.exp(log_ratio) - 1) - log_ratio).cpu().numpy()
                    approx_kl_divs.append(approx_kl_div)
                if not np.isfinite(approx_kl_div):
                    print(f"[WARNING] NaN/Inf KL at epoch {epoch}, stopping update")
                    continue_training = False
                if not warmup and self.target_kl is not None and approx_kl_div > 1.5 * self.target_kl:
                    continue_training = False
                if not continue_training:
                    print(f"Early stopping at step {epoch} due to reaching max kl: {approx_kl_div:.2f}")
                    break
                if not th.isfinite(loss):
                    print(f"[WARNING] NaN/Inf loss at epoch {epoch}, skipping minibatch")
                    continue

                self.policy.optimizer.zero_grad()
                loss.backward()
                th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()
            self._n_updates += 1
            if not continue_training:
                break

        explained_var = explained_variance(self.rollout_buffer.values.flatten().cpu().numpy(),
                                           self.rollout_buffer.returns.flatten().cpu().numpy())
        self.logger.record("train/entropy_loss", np.mean(entropy_losses))
        self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
        self.logger.record("train/value_loss", np.mean(value_losses))
        self.logger.record("train/approx_kl", np.mean(approx_kl_divs))
        self.logger.record("train/clip_fraction", np.mean(clip_fractions))
        self.logger.record("train/loss", loss.item())
        self.logger.record("train/explained_variance", explained_var)
        self.logger.record("train/std", th.exp(self.policy.log_std).mean().item())
        self.logger.record("train/ratio_dev_first_mb", ratio_dev_first)
        self.logger.record("train/critic_warmup", int(warmup))
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/clip_range", clip_range)
        print(f"[train] update {time.perf_counter() - _t0:.2f}s  ({self._n_updates} updates total)  "
              f"value_loss={np.mean(value_losses):.4g}  approx_kl={np.mean(approx_kl_divs):.4g}  "
              f"ratio_dev_first_mb={ratio_dev_first:.2e}" + ("  [critic warm-up]" if warmup else ""))
