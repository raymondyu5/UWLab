"""
GPU rollout buffer for the recurrent RFS policy.

Same storage and GAE as GpuDictRolloutBuffer (episode_starts are meta-episode starts), plus the LSTM states at the start
of each ``seq_len`` segment. ``get()`` yields minibatches of whole segments (truncated BPTT from the stored, rollout-time
states), time-major: tensors are (seq_len * n_seq, ...) with row t * n_seq + j = step t of sequence j.
"""

from typing import NamedTuple

import torch as th

from buffers import GpuDictRolloutBuffer


class RecurrentSamples(NamedTuple):
    observations: dict
    actions: th.Tensor
    old_values: th.Tensor
    old_log_prob: th.Tensor
    advantages: th.Tensor
    returns: th.Tensor
    episode_starts: th.Tensor  # (T, n_seq)
    states: tuple              # 4 x (1, n_seq, H)
    teacher_actions: th.Tensor | None = None  # distillation: teacher action means (T*n_seq, A)


class GpuRecurrentRolloutBuffer(GpuDictRolloutBuffer):
    def __init__(self, buffer_size, observation_space, action_space, device="auto", gae_lambda=1, gamma=0.99,
                 n_envs=1, seq_len: int = 50, lstm_hidden: int = 256, **kwargs):
        assert buffer_size % seq_len == 0, f"n_steps ({buffer_size}) must be a multiple of seq_len ({seq_len})"
        self.seq_len = seq_len
        self.lstm_hidden = lstm_hidden
        kwargs["gpu_buffer"] = True
        super().__init__(buffer_size, observation_space, action_space, device=device, gae_lambda=gae_lambda,
                         gamma=gamma, n_envs=n_envs, **kwargs)

    def reset(self) -> None:
        super().reset()
        n_seg = self.buffer_size // self.seq_len
        self.seg_states = [th.zeros(n_seg, self.n_envs, self.lstm_hidden, device=self.device) for _ in range(4)]
        self.teacher_actions = None  # allocated on the first add with a teacher action

    def add_recurrent(self, obs, action, reward, episode_start, value, log_prob, states, teacher_action=None) -> None:
        """``states``: the LSTM states fed to the policy at this step (before the episode-start mask).
        ``teacher_action``: (n_envs, A) teacher action mean for distillation (optional)."""
        if teacher_action is not None:
            if self.teacher_actions is None:
                self.teacher_actions = th.zeros(self.buffer_size, self.n_envs, teacher_action.shape[-1],
                                                device=self.device)
            self.teacher_actions[self.pos] = teacher_action
        if self.pos % self.seq_len == 0:
            seg = self.pos // self.seq_len
            for buf, s in zip(self.seg_states, states):
                buf[seg] = s[0]
        self.add(obs, action, reward, episode_start, value, log_prob)

    def get(self, batch_size: int):
        assert self.full, "rollout buffer not full"
        T, n_seg, E = self.seq_len, self.buffer_size // self.seq_len, self.n_envs
        n_seq_total = n_seg * E
        n_seq = max(1, batch_size // T)
        perm = th.randperm(n_seq_total, device=self.device)
        t_off = th.arange(T, device=self.device)
        for start in range(0, n_seq_total, n_seq):
            idx = perm[start:start + n_seq]
            seg, env = idx // E, idx % E
            t_idx = (seg * T)[None, :] + t_off[:, None]          # (T, n)
            e_idx = env[None, :].expand(T, -1)                    # (T, n)
            flat = lambda x: x[t_idx, e_idx].reshape(T * len(idx), *x.shape[2:])
            yield RecurrentSamples(
                observations={k: flat(v) for k, v in self.observations.items()},
                actions=flat(self.actions),
                old_values=flat(self.values),
                old_log_prob=flat(self.log_probs),
                advantages=flat(self.advantages),
                returns=flat(self.returns),
                episode_starts=self.episode_starts[t_idx, e_idx],
                states=tuple(buf[seg, env].unsqueeze(0).contiguous() for buf in self.seg_states),
                teacher_actions=flat(self.teacher_actions) if self.teacher_actions is not None else None,
            )
