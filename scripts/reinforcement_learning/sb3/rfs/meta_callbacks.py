"""
Training-time logging for meta-episode (recurrent) RFS runs.

RFSEvalCallback resets the env and calls ``model.predict`` without recurrent state, which would break the running
meta-episodes and LSTM states, so recurrent runs use this callback instead:
  - saves ``model_<rollout:06d>.zip`` every ``save_interval`` rollouts (same naming as RFSEvalCallback);
  - from the training rollouts, logs any-step success per attempt (1..n) and per noise-level bin, and per (attempt, bin),
    to wandb (if active), stdout and ``<log_dir>/meta_train.jsonl``;
  - also per attempt (and per (attempt, bin)): grasp rate and policy steps to the first grasp (``is_grasped`` metric;
    mean over episodes that grasped, counted from the attempt's first policy step, 1-based), and steps to the first
    success (mean over successful episodes);
  - noise curriculum: if ``curriculum_rollouts`` > 0, sets ``meta.set_curriculum(c)`` at every rollout start with c
    decaying linearly from 1 (rollout 0) to 0 (rollout ``curriculum_rollouts``); logged as meta/curriculum.
Bins use the noise level of the attempt itself (``meta.alpha``), which under the curriculum is below the meta-episode's.
Distillation (model has ``_last_bc_step``, RecurrentDistill): also the mean per-step student-teacher action error per
attempt and per (attempt, bin), ``meta/bc_att<k>[_a<bin>]`` (mean over the attempt's steps, then over attempts).
"""

import json
import os

import torch
import wandb
from stable_baselines3.common.callbacks import BaseCallback

ALPHA_BINS = (0.0, 0.05, 0.1, 0.2, 0.5, 1.0 + 1e-6)


class MetaTrainLogCallback(BaseCallback):
    def __init__(self, rfs_env, log_dir: str, save_interval: int, curriculum_rollouts: int = 0, verbose: int = 1):
        super().__init__(verbose)
        self.rfs_env = rfs_env
        self.meta = rfs_env.meta
        self.log_dir = log_dir
        self.save_interval = save_interval
        self.curriculum_rollouts = int(curriculum_rollouts)
        self._rollouts = 0
        n, dev = rfs_env.num_envs, rfs_env.device
        self.n_att = self.meta.n_episodes
        self.n_bins = len(ALPHA_BINS) - 1
        self.bins = torch.tensor(ALPHA_BINS, device=dev)
        self.succ_ever = torch.zeros(n, dtype=torch.bool, device=dev)
        self.att = self.meta.inner_idx.clamp(min=0).clone()
        self.alpha = self.meta.alpha.clone()
        self.t = torch.zeros(n, dtype=torch.long, device=dev)            # policy steps into the current attempt
        self.first_grasp = torch.zeros(n, dtype=torch.long, device=dev)  # 0 = not grasped yet
        self.first_succ = torch.zeros(n, dtype=torch.long, device=dev)   # 0 = no success yet
        self.bc_ep = torch.zeros(n, device=dev)                           # sum of per-step distillation error
        self._zero_counts()

    def _zero_counts(self):
        dev = self.rfs_env.device
        self.cnt = torch.zeros(self.n_att, self.n_bins, device=dev)
        self.suc = torch.zeros(self.n_att, self.n_bins, device=dev)
        self.gr = torch.zeros(self.n_att, self.n_bins, device=dev)       # episodes with a grasp
        self.gsteps = torch.zeros(self.n_att, self.n_bins, device=dev)   # sum of steps to first grasp over those
        self.ssteps = torch.zeros(self.n_att, self.n_bins, device=dev)   # sum of steps to first success (successes)
        self.bc = torch.zeros(self.n_att, self.n_bins, device=dev)       # sum over attempts of mean per-step bc error
        self.has_bc = False

    def curriculum_value(self) -> float:
        if self.curriculum_rollouts <= 0:
            return 0.0
        return max(0.0, 1.0 - self._rollouts / self.curriculum_rollouts)

    def _on_training_start(self) -> None:
        # learn() resets the env after this callback was built: take the first attempt's index / noise level now
        self.att = self.meta.inner_idx.clamp(min=0).clone()
        self.alpha = self.meta.alpha.clone()

    def _on_rollout_start(self) -> None:
        if self.curriculum_rollouts > 0:
            self.meta.set_curriculum(self.curriculum_value())

    def _on_step(self) -> bool:
        seen = self.rfs_env._metrics_seen  # per-step "seen during this PPO step" metrics (pre-reset state)
        if seen is None:
            return True
        self.succ_ever |= seen["is_success"].bool()
        self.t += 1
        bc = getattr(self.model, "_last_bc_step", None)
        if bc is not None:
            self.bc_ep += bc.float()
            self.has_bc = True
        newly_s = self.succ_ever & (self.first_succ == 0)
        self.first_succ[newly_s] = self.t[newly_s]
        if "is_grasped" in seen:
            newly = seen["is_grasped"].bool() & (self.first_grasp == 0)
            self.first_grasp[newly] = self.t[newly]
        reset = self.rfs_env.last_inner_reset
        if reset is not None and bool(reset.any()):
            ids = reset.nonzero(as_tuple=True)[0]
            b = (torch.bucketize(self.alpha[ids], self.bins, right=True) - 1).clamp(0, self.n_bins - 1)
            flat = self.att[ids] * self.n_bins + b
            self.cnt.view(-1).index_add_(0, flat, torch.ones_like(flat, dtype=torch.float))
            self.suc.view(-1).index_add_(0, flat, self.succ_ever[ids].float())
            fg = self.first_grasp[ids]
            self.gr.view(-1).index_add_(0, flat, (fg > 0).float())
            self.gsteps.view(-1).index_add_(0, flat, fg.float())
            self.ssteps.view(-1).index_add_(0, flat, self.first_succ[ids].float())
            self.bc.view(-1).index_add_(0, flat, self.bc_ep[ids] / self.t[ids].clamp(min=1).float())
            self.bc_ep[ids] = 0
            self.first_succ[ids] = 0
            self.succ_ever[ids] = False
            self.first_grasp[ids] = 0
            self.t[ids] = 0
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
        cnt, suc, gr, gs, ss = self.cnt.cpu(), self.suc.cpu(), self.gr.cpu(), self.gsteps.cpu(), self.ssteps.cpu()
        bcs, has_bc = self.bc.cpu(), self.has_bc
        rate = lambda s, c: float(s / c) if c > 0 else None
        log = {"rollout": self._rollouts, "timesteps": self.num_timesteps,
               "meta/curriculum": self.meta.curriculum}
        for a in range(self.n_att):
            log[f"meta/success_att{a + 1}"] = rate(suc[a].sum(), cnt[a].sum())
            log[f"meta/grasp_att{a + 1}"] = rate(gr[a].sum(), cnt[a].sum())
            log[f"meta/first_grasp_steps_att{a + 1}"] = rate(gs[a].sum(), gr[a].sum())
            log[f"meta/first_success_steps_att{a + 1}"] = rate(ss[a].sum(), suc[a].sum())
            for j in range(self.n_bins):
                tag = f"{ALPHA_BINS[j]:g}-{min(ALPHA_BINS[j + 1], 1.0):g}"
                log[f"meta/success_att{a + 1}_a{tag}"] = rate(suc[a, j], cnt[a, j])
                log[f"meta/first_grasp_steps_att{a + 1}_a{tag}"] = rate(gs[a, j], gr[a, j])
                log[f"meta/first_success_steps_att{a + 1}_a{tag}"] = rate(ss[a, j], suc[a, j])
                if has_bc:
                    log[f"meta/bc_att{a + 1}_a{tag}"] = rate(bcs[a, j], cnt[a, j])
            if has_bc:
                log[f"meta/bc_att{a + 1}"] = rate(bcs[a].sum(), cnt[a].sum())
        for j in range(self.n_bins):
            tag = f"{ALPHA_BINS[j]:g}-{min(ALPHA_BINS[j + 1], 1.0):g}"
            log[f"meta/success_a{tag}"] = rate(suc[:, j].sum(), cnt[:, j].sum())
        log["meta/success"] = rate(suc.sum(), cnt.sum())
        log["meta/episodes"] = int(cnt.sum())
        self._zero_counts()
        with open(os.path.join(self.log_dir, "meta_train.jsonl"), "a") as f:
            f.write(json.dumps(log) + "\n")
        if self.verbose:
            att = "  ".join(f"att{a + 1}={log[f'meta/success_att{a + 1}']:.3f}"
                            f" (grasp {log[f'meta/grasp_att{a + 1}']:.3f}, first grasp "
                            f"{log[f'meta/first_grasp_steps_att{a + 1}'] or float('nan'):.1f}, first success "
                            f"{log[f'meta/first_success_steps_att{a + 1}'] or float('nan'):.1f} steps)"
                            for a in range(self.n_att) if log[f"meta/success_att{a + 1}"] is not None)
            print(f"[meta] rollout {self._rollouts}: success={log['meta/success']:.3f}  {att}  "
                  f"(n={log['meta/episodes']}, curriculum {self.meta.curriculum:.3f})", flush=True)
            if has_bc:
                hi = [log.get(f"meta/bc_att{a + 1}_a0.2-0.5") for a in range(self.n_att)]
                print(f"[meta] rollout {self._rollouts}: bc by attempt " +
                      " ".join(f"att{a + 1}={log[f'meta/bc_att{a + 1}']:.4f}" for a in range(self.n_att)
                               if log.get(f"meta/bc_att{a + 1}") is not None) +
                      "  | a 0.2-0.5: " + " ".join("nan" if v is None else f"{v:.4f}" for v in hi), flush=True)
        if wandb.run is not None:
            wandb.log({k: v for k, v in log.items() if v is not None and k.startswith("meta/")},
                      step=self.num_timesteps)
