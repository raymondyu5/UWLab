"""
Training-time logging for meta-episode (recurrent) RFS runs.

RFSEvalCallback resets the env and calls ``model.predict`` without recurrent state, which would break the running
meta-episodes and LSTM states, so recurrent runs use this callback instead:
  - saves ``model_<rollout:06d>.zip`` every ``save_interval`` rollouts (same naming as RFSEvalCallback);
  - from the training rollouts, logs any-step success per attempt (1..n) and per noise-level bin, and per (attempt, bin),
    to wandb (if active), stdout and ``<log_dir>/meta_train.jsonl``.
"""

import json
import os

import torch
import wandb
from stable_baselines3.common.callbacks import BaseCallback

ALPHA_BINS = (0.0, 0.05, 0.1, 0.2, 0.5, 1.0 + 1e-6)


class MetaTrainLogCallback(BaseCallback):
    def __init__(self, rfs_env, log_dir: str, save_interval: int, verbose: int = 1):
        super().__init__(verbose)
        self.rfs_env = rfs_env
        self.meta = rfs_env.meta
        self.log_dir = log_dir
        self.save_interval = save_interval
        self._rollouts = 0
        n, dev = rfs_env.num_envs, rfs_env.device
        self.n_att = self.meta.n_episodes
        self.n_bins = len(ALPHA_BINS) - 1
        self.bins = torch.tensor(ALPHA_BINS, device=dev)
        self.succ_ever = torch.zeros(n, dtype=torch.bool, device=dev)
        self.att = self.meta.inner_idx.clamp(min=0).clone()
        self.alpha = self.meta.alpha.clone()
        self._zero_counts()

    def _zero_counts(self):
        dev = self.rfs_env.device
        self.cnt = torch.zeros(self.n_att, self.n_bins, device=dev)
        self.suc = torch.zeros(self.n_att, self.n_bins, device=dev)

    def _on_step(self) -> bool:
        seen = self.rfs_env._metrics_seen  # per-step "seen during this PPO step" metrics (pre-reset state)
        if seen is None:
            return True
        self.succ_ever |= seen["is_success"].bool()
        reset = self.rfs_env.last_inner_reset
        if reset is not None and bool(reset.any()):
            ids = reset.nonzero(as_tuple=True)[0]
            b = (torch.bucketize(self.alpha[ids], self.bins, right=True) - 1).clamp(0, self.n_bins - 1)
            flat = self.att[ids] * self.n_bins + b
            self.cnt.view(-1).index_add_(0, flat, torch.ones_like(flat, dtype=torch.float))
            self.suc.view(-1).index_add_(0, flat, self.succ_ever[ids].float())
            self.succ_ever[ids] = False
            self.att[ids] = self.meta.inner_idx[ids].clamp(min=0)
            self.alpha[ids] = self.meta.alpha[ids]
        return True

    def _on_rollout_end(self) -> None:
        self._rollouts += 1
        if self._rollouts % self.save_interval == 0:
            path = os.path.join(self.log_dir, f"model_{self._rollouts:06d}")
            self.model.save(path)
            print(f"[MetaTrainLogCallback] saved {path}.zip", flush=True)
        if float(self.cnt.sum()) == 0:
            return
        cnt, suc = self.cnt.cpu(), self.suc.cpu()
        rate = lambda s, c: float(s / c) if c > 0 else None
        log = {"rollout": self._rollouts, "timesteps": self.num_timesteps}
        for a in range(self.n_att):
            log[f"meta/success_att{a + 1}"] = rate(suc[a].sum(), cnt[a].sum())
            for j in range(self.n_bins):
                tag = f"{ALPHA_BINS[j]:g}-{min(ALPHA_BINS[j + 1], 1.0):g}"
                log[f"meta/success_att{a + 1}_a{tag}"] = rate(suc[a, j], cnt[a, j])
        for j in range(self.n_bins):
            tag = f"{ALPHA_BINS[j]:g}-{min(ALPHA_BINS[j + 1], 1.0):g}"
            log[f"meta/success_a{tag}"] = rate(suc[:, j].sum(), cnt[:, j].sum())
        log["meta/success"] = rate(suc.sum(), cnt.sum())
        log["meta/episodes"] = int(cnt.sum())
        self._zero_counts()
        with open(os.path.join(self.log_dir, "meta_train.jsonl"), "a") as f:
            f.write(json.dumps(log) + "\n")
        if self.verbose:
            att = "  ".join(f"att{a + 1}={log[f'meta/success_att{a + 1}']}" for a in range(self.n_att)
                            if log[f"meta/success_att{a + 1}"] is not None)
            print(f"[meta] rollout {self._rollouts}: success={log['meta/success']:.3f}  {att}  "
                  f"(n={log['meta/episodes']})", flush=True)
        if wandb.run is not None:
            wandb.log({k: v for k, v in log.items() if v is not None and k.startswith("meta/")},
                      step=self.num_timesteps)
