# Plan: ASTEROID-style warm start for the recurrent cube policy (2026-12-04)

Proposed by the user after v8 (recurrent PPO from flat ckpt 150) showed no memory use: its gain was within-attempt
noise robustness, not faster later attempts.

## Idea
Asymmetric DAgger / on-policy distillation on meta-episodes:
- Student pi_s(a | noisy obs, history): the recurrent RFS actor, which sees the noisy cube point cloud and carries
  memory across the 3 attempts. It is rolled out in the env.
- Teacher pi_t(a | clean obs): flat RFS ckpt 150 (the MDP RL policy), evaluated on the clean cloud at the student's
  states.
- Label every step of every attempt with the teacher's action; regress the student onto it. Noise α ~ U[0,1] per
  meta-episode (cube points only, redrawn every step), so at high α the student can only match the teacher by using
  history.
- Then PPO fine-tune from the distilled student.

## Design
1. **Teacher obs** (wrapper): `attach_meta(..., teacher_obs=True)` adds `teacher_pcd_emb` = PointNet embedding of the
   clean cloud, computed the same way as the flat policy's `actor_pcd_emb`. The `teacher_` prefix keeps it out of the
   extractors. Teacher obs = student obs with `actor_pcd_emb` swapped for it; joint/action history is the student's
   own (DAgger). Costs one extra PointNet pass per step.
2. **Base policy sees the clean cloud** (`--base_clean_pc`). Then teacher and student share the same CFM input, so
   matching the teacher's (steering noise, residual) reproduces its executed action exactly. With a noisy base the
   same label would decode to a different action.
3. **Teacher module**: a second `RecurrentAsymmetricPolicy` loaded with `load_flat_ppo(ckpt 150)`, frozen. h_proj is
   0, so it computes exactly the flat policy. No new loading code.
4. **Loss**: MSE between the student's action mean and the teacher's mean in PPO action space (steering noise +
   residual, clipped to the action bounds). log_std is frozen at the teacher's during distillation. The critic is
   trained on the student-rollout returns at the same time (vf_coef), so PPO fine-tuning starts with a fitted critic.
5. **Rollouts / DAgger mixing**: the student acts. Option `--dagger_beta b0`: per meta-episode, with probability β
   execute the teacher's action instead (β linearly b0 -> 0 over the first K rollouts). Default b0 = 0 (pure
   on-policy).
6. **Code**:
   - `recurrent_buffer.py` stores `teacher_actions` (B, A) per step.
   - New `distill.py`, `RecurrentDistill(RecurrentRFSPPO)`, overrides `collect_rollouts` (teacher forward under
     inference_mode, β mixing) and `train()` (BC + value loss over whole segments, truncated BPTT as now).
   - `train.py`: `--distill_teacher <flat zip>`, `--dagger_beta`, `--dagger_beta_rollouts`. Phase 2 = the existing
     recurrent PPO with `--init_from <distilled zip>`. `load_flat_ppo` must keep h_proj when the checkpoint has it;
     today it re-zeroes it.
7. **Logging** (MetaTrainLogCallback): success / first-success steps as now, plus the BC loss per attempt and per α
   bin. Key diagnostic: at high α, BC loss on attempts 2-3 below attempt 1 means the student uses memory.

## Open choice: memory inputs
v8's actor LSTM sees only proprio, last action and reward, not the cloud. With that it can carry "where I touched the
cube" across attempts, but cannot average the per-step noise within an attempt. Option `memory_inputs: features` adds
the noisy pcd embedding to the LSTM input. Recommendation: features (the teacher signal can then pull out either cue).

## Checks before the full run
- At α = 0 and init, student and teacher actions are identical (both ckpt 150, h_proj 0), so rollout-1 BC loss is
  about 0 in the α ≈ 0 bin.
- `teacher_pcd_emb == actor_pcd_emb` when α = 0.
- Smoke: 256 envs, 3 rollouts, BC loss decreasing, checkpoint reloads into phase-2 PPO.

## Run and eval
- Distill: 4096 envs, about 150-200 rollouts (about 4-5 h locally at about 90 s/rollout).
- Eval the distilled checkpoint with metacube (c = 0, equal-length attempts, `--base_clean_pc`): success and paired
  steps to first success, attempt 3 vs attempt 1, vs flat ckpt 150 and v8@150. Use more meta-episodes at α 0.2-0.5.
- Then PPO fine-tune (critic warm-up 10, optionally a decaying BC term) and eval again.

## Caveat
At high α in attempt 1 the cube location is unobservable to the student. Regressing onto the teacher there gives the
average teacher action (hedging), not search. Memory can only help from attempt 2 on, or via within-attempt averaging
at intermediate α. The RL phase is what can turn that hedging into search.
