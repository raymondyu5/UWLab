# Recurrent cube RFS on meta-episodes with cube point-cloud noise (2026-12-03/04)

Design and code: docs/claude/implementations/recurrent-rfs.md. Base: flat cube RFS ckpt 150
(`logs/rfs/GraspCube-JointAbs_0509_0950_e7765f/model_000150.zip`). Training: 4096 envs, meta-episode = 3 attempts with
the same cube pose and cube-only noise a ~ U[0,1], gamma 0.995, critic warm-up 10 updates.

## Runs
| run | where | init of memory path | status |
|---|---|---|---|
| `RecurrentCube_meta3_noise0-1_local_1203_2129` (v3) | local 5090 | h_proj random, gate 0 | stopped at rollout ~153; actor gate stayed ~0, LSTM weights unchanged -> **no-memory control** (flat policy fine-tuned on noise) |
| `RecurrentCube_v4_meta3_noise0-1_local_1204_0123` (v4) | local 5090 | h_proj 0, trainable gate at 1 | stopped at rollout 50: Adam drove the actor gate 1 -> 0.001 (memory off again) |
| `RecurrentCube_v5_meta3_noise0-1_local_1204_0241` (v5) | local 5090 | h_proj 0, gates frozen at 1 | stopped at rollout 206 (ckpts 50-200) for v6 |
| `RecurrentCube_v6_meta3_noise0-1_curric500_local_1204_0756` (v6) | local 5090 | v5 + equal-length attempts + noise curriculum over 500 rollouts | stopped at rollout 134 (ckpts 50, 100): memory not training (Adam eps) |
| `RecurrentCube_v7_meta3_noise0-1_curric500_local_1204_1136` (v7) | local 5090 | v6 + `memory_adam_eps` 1e-8 | stopped at rollout 70 (ckpt 50) for v8: memory weights moving, no success gain yet |
| `RecurrentCube_v8_cleanbase_local_1204_1328` | local 5090 | per-episode noise (misread spec) | stopped at rollout 4 |
| `RecurrentCube_v8_cleanbase_curric500_local_1204_1347` (v8) | local 5090 | per-meta-episode noise + curriculum over 500 rollouts (as v6), base sees clean cloud, actor LSTM = proprio/action/reward, memory Adam eps 1e-8, no wrist reward | running |
| `RecurrentCube_v8_noisybase_meta3_noise0-1_curric500_h200_567541` (v8, seed 1) | Tillicum H200 | same, but the base policy sees the noisy cloud | cancelled after 1 h of running (per-episode-noise job 567444 cancelled before starting) |
| `RecurrentCube_v7_meta3_noise0-1_curric500_h200_566975` (v7, seed 1) | Tillicum H200, job 566975 | v6 + `memory_adam_eps` 1e-8 | submitted (replaced the still-pending v6 seed-1 job 566517) |

## Eval: v3 @ rollout 150 vs flat ckpt 150 (Tillicum MIG job 565153)
`metacube`, 300 envs x 4 trials, levels 0..1, 120 meta-episodes per level. Results:
`logs/eval/recurrent_cube/local_v3_150/` (report + `meta_cube_noise.png` in `report/`).

Any-step success, attempt 1 / attempt 3:

| a | v3 (no memory, noise-trained) | flat ckpt 150 |
|---|---|---|
| 0 | 0.67 / 0.73 | 0.73 / 0.77 |
| 0.02 | 0.74 / 0.83 | 0.78 / 0.79 |
| 0.05 | 0.79 / 0.85 | 0.53 / 0.59 |
| 0.075 | 0.78 / 0.75 | 0.33 / 0.39 |
| 0.1 | 0.49 / 0.66 | 0.13 / 0.18 |
| 0.2 | 0.28 / 0.38 | 0.08 / 0.10 |
| 0.3 | 0.17 / 0.18 | 0.03 / 0.02 |
| >= 0.5 | ~0 | 0 |

- Fine-tuning on noise alone moves the collapse point from a ~0.05 to a ~0.1-0.2 (3-5x success at a 0.075-0.3).
- Nominal cost: at a=0 end-of-episode success 0.53 vs 0.68 and more reach attempts (1.33 vs 1.01); any-step is about the
  same. Partly drops / regrasps.
- Nothing above a=0.5 for either policy: with the cloud uninformative neither searches.
- Attempt 3 > attempt 1 for v3 at a 0.1-0.2, but v3 has no memory, and the flat policy also rises a little: attempt 1
  has 128 policy steps (after warmup), attempts 2-3 have 148. Compare attempts at equal length (truncate to 128) before
  reading this as learning across attempts.

## Eval: v5 @ rollout 150 vs v3 @ 150 vs flat ckpt 150 (Tillicum MIG job 566296)
Same metacube settings. `scripts/eval/compare_metacube.py` -> `logs/eval/recurrent_cube/compare_v5_v3_flat/`
(`compare_metacube.{png,md}`). Attempt 1 records 123 steps, attempts 2-3 143; "trunc" = first 123 steps of every attempt.

Any-step success, mean over the 10 levels (full / trunc):

| policy | att1 | att2 | att3 | att3 - att1, trunc, paired |
|---|---|---|---|---|
| v5@150 | 0.404 | 0.445 / 0.426 | 0.420 / 0.400 | -0.004 |
| v3@150 | 0.393 | 0.419 / 0.375 | 0.440 / 0.386 | -0.007 |
| flat ckpt 150 | 0.259 | 0.276 / 0.262 | 0.283 / 0.272 | +0.013 |

- **No learning across attempts for any policy.** With equal lengths, the attempt 1 -> 3 gain vanishes (it was the
  20 extra steps). Per-level paired gains are within +-2 standard errors of 0.
- v5 vs v3: at a = 0.1-0.2, v5 is somewhat better on attempts 1-2 (a=0.1: 0.60/0.73 vs 0.49/0.62); elsewhere they are about equal. Both are 1.5x flat on average.
  Nominal (a=0) is still 0.66 at attempt 1 vs flat 0.72.
- Memory weights at rollout 150 barely moved: h_proj_actor std 0.0065 (init 0), actor LSTM W_ih std 0.0378 (init
  0.0361), W_hh unchanged. The memory path is open but the actor isn't using it yet.

## v6 (2026-12-04, user request)
- All attempts the same length (warmup after auto-resets, 128 policy steps each). Smoke test: Tillicum job 566496
  (`check_meta_episodes.py` PASS: lengths [128]*4, ramp exact, pose pinned within 0.73 cm after warmup).
- Noise ramps up over the attempts (0, base/2, base at c = 1), decaying to fixed noise over 500 rollouts.
- Steps to first grasp logged per attempt (training: `meta/first_grasp_steps_att<k>`; eval: compare_metacube.py).

## Why the actor ignores memory: Adam eps (found at v6 rollout 100)
Adam state in `model_000100.zip`, gradient RMS sqrt(v): actor LSTM W_ih median 8e-8, W_hh 1e-10, h_proj_actor.weight 7e-7,
all below SB3's Adam eps 1e-5, so Adam's step lr * m / (sqrt(v) + eps) is about 0 for them. The actor W_hh moved 2.6e-5 rms
between rollouts 50 and 100 (critic W_hh: 2.2e-2). The main actor MLP has grads 3e-4..1e-2 and trains normally.
Fix: `memory_adam_eps` puts the LSTM/LayerNorm/h_proj params in their own Adam group (cfg
`arm_rfs_joint_recurrent_memeps_cfg.yaml`, eps 1e-8). Run as v7 on Tillicum.

## v8 (user spec, 2026-12-04)
See docs/claude/implementations/recurrent-rfs.md "v8 design". Noise: one level per meta-episode (U[0,1], cube points
only), with the v6 curriculum (early attempts cleaner, decaying over 500 rollouts) to warm-start the memory
conditioning. The per-episode-noise variant (`--per_episode_noise`) was a misreading and stays only as an option.
At init (rollout 1) the clean base made no difference: success by noise bin matched v5's (0.73/0.40/0.11/0.04/0), so
the steering decides where the base goes. The cube task's wrist reward term was removed:
`rew_wrist_penalty` returns -1 on table contact and was registered with weight -2, so pressing the wrist into the
table was rewarded. Local env check (`check_meta_episodes.py --curriculum 0 --per_episode --base_clean_pc`) PASS:
attempts of 128 steps, noise resampled each episode, CFM input equals the clean cloud exactly, noise only on cube
points. Goal metric: steps to first success per attempt (`meta/first_success_steps_att<k>`).

### v8 at rollout 50 (local)
- Memory weights moving faster than v7: h_proj_actor std 0.044 (v7 0.034), actor LSTM W_ih std 0.118 (init ~0.036; v7 0.055).
- Training success over rollouts 41-50, by attempt (1/2/3): v8 0.729/0.208/0.112, v6 0.704/0.181/0.099, v7 0.693/0.172/0.093.
  Attempt 3 by noise bin (0-.05/.05-.1/.1-.2/.2-.5/.5-1): v8 0.78/0.61/0.26/0.06/0.00, v6 0.79/0.57/0.20/0.04/0.00.
  Curriculum is still 0.9 here, so attempt 1 is nearly clean; per-attempt rates are not yet comparable across attempts.
- Steps to first success (successful episodes), by attempt: 49.8/57.9/58.3. Attempt 3 by bin: 48/54/70/68/80. No sign yet
  of later attempts being faster at a fixed noise level (needs the metacube eval with c = 0).
- Curves: `logs/eval/recurrent_cube/curves/v8_learning_curve.png`.

### v8 at rollout 100 (local)
- h_proj_actor std 0.060, actor LSTM W_ih 0.137, W_hh 0.039 (still moving).
- Rollouts 91-100, success by attempt: v8 0.70/0.31/0.19, v6 0.57/0.22/0.13. Attempt 3 by bin: v8 0.81/0.80/0.58/0.15/0.00,
  v6 0.79/0.71/0.32/0.07/0.00, so v8 is about 1.8x v6 at a 0.1-0.2 and 2x at 0.2-0.5.
- Steps to first success, attempt 2 vs 3 at the same bin (the bin is the attempt's own alpha): 51/50/63/72/70 vs
  50/52/61/71/76. Later attempts are not yet faster at matched noise.

### v8 at rollout 150 (local)
- h_proj_actor std 0.075, actor LSTM W_ih 0.150. Success by attempt (rollouts 141-150) 0.66/0.34/0.22; attempt 3 by bin
  0.84/0.82/0.67/0.20/0.01. Steps to first success, attempt 2 vs 3 by bin: 49/49/58/66/68 vs 48/49/57/67/66 (no gain).
- Metacube evals (c = 0, equal-length attempts) submitted on Tillicum MIG: v8@150 with `--base_clean_pc` (job 568337,
  `logs/eval/recurrent_cube/v8_150`), flat ckpt 150 re-run with equal lengths (job 568338, `.../flat_150_eqlen`).

## Eval: v8 @ 150 (clean base) vs flat ckpt 150, equal-length attempts (Tillicum MIG jobs 568337/568338)
metacube, c = 0, 300 envs x 4 trials, 120 meta-episodes per level, every attempt 123 recorded steps. Pose pinned
(attempt 1 vs 3 start xy: median 0.13 cm, 9/1200 > 1 cm). `scripts/eval/compare_metacube.py` ->
`logs/eval/recurrent_cube/compare_v8_flat/` (traces in `v8_150/`, `flat_150_eqlen/`).
- Success, attempt 1, a = 0/0.05/0.1/0.2/0.3/0.5: v8 0.81/0.88/0.79/0.54/0.30/0.07, flat 0.71/0.60/0.18/0.04/0.03/0.
  Mean over levels 0.517 vs 0.268. v8 is also better at a = 0 (0.81-0.86 vs 0.71-0.72).
- Across attempts, paired success change att3 - att1: about 0 for both (v8 -0.002, flat -0.002 mean over levels).
- Steps to first success, paired on meta-episodes that succeeded on both attempts 1 and 3 (att3 - att1):
  a <= 0.1: within +-5 steps, noise. a = 0.2: -5.6 +- 4.5 (n=48); a = 0.3: -21.9 +- 10.4 (n=13); pooled a >= 0.1:
  -3.8 +- 2.2 (n=153). Attempt 2 shows no gain (a = 0.3: -1.1 +- 9.0). A weak hint of faster attempt 3 at high noise,
  not significant yet. Flat has too few successes at a >= 0.1 to compare (n=10).

## Next
- If memory stays unused: higher LR for the actor's LSTM + h_proj (e.g. 10x), small random h_proj init, or a sanity
  baseline with an explicit temporal average of cube points (tests whether memory helps here at all; noise is redrawn
  every step, so averaging should denoise).
- Evaluate later v5 checkpoints (local and Tillicum).

## Distillation warm start (ASTEROID-style, 2026-12-04 late)
Design: docs/claude/implementations/recurrent-rfs.md "Asymmetric distillation warm start". Teacher = flat ckpt 150 on the
clean cloud; student = v8 architecture (memory = proprio/action/reward, no point cloud); base sees the clean cloud;
cube noise a ~ U[0,1] per meta-episode with eps fixed per meta-episode (`--fixed_noise`); 150 rollouts.
- Local check (`check_meta_episodes.py --fixed_noise --teacher_obs --base_clean_pc --curriculum 0`): PASS. Cube residual =
  a * held vertex eps (err 1e-7), eps table constant within a meta-episode and redrawn at the next. The cube mesh is
  cached as 128 vertices, about 70 of them per frame.
- Smoke (256 envs, `logs/checks/DistillSmoke_local_1204_2311*.log`): at init the distillation error per noise bin is
  0.0007 / 0.004 / 0.013 / 0.055 / 0.22 (a 0-0.05 ... 0.5-1). After one update it is about 0.01 in every bin. PPO from
  the distilled zip loads (h_proj kept) with ratio_dev 8.5e-5.

| run | where | DAgger beta | status |
|---|---|---|---|
| `RecurrentCube_distill_beta0_s0_local_1204_2313` | local 5090 | 0 | running |
| `RecurrentCube_distill_beta0.5_s1_h200_569065` | Tillicum H200, job 569065 | 0.5 -> 0 over 50 rollouts | submitted |
| `RecurrentCube_distill_beta0_s2_a40_25001397` | Delta A40, job 25001397 | 0 | submitted |

### Distillation, local β=0, rollouts 1–50 (2026-12-05)
Averaged over rollouts 30–50 (training rollouts, α ~ U[0,1], fixed per-meta-episode noise):

| attempt | success, α 0–.05 | success, α .5–1 | distill error, α 0–.05 | distill error, α .5–1 |
|---|---|---|---|---|
| 1 | 0.22 | 0.16 | 0.0081 | 0.0107 |
| 2 | 0.32 | 0.25 | 0.0057 | 0.0084 |
| 3 | 0.35 | 0.29 | 0.0049 | 0.0068 |

- Later attempts beat attempt 1 at every noise level, with lower distillation error. This is the first run where attempts differ, so memory is being used.
- But low-noise success fell from the teacher's 0.65 to about 0.22, at the same error at all α: the student mostly ignores the noisy cloud (useless for most α ~ U[0,1]) and locates the cube from memory of earlier attempts, plus the clean base.
- Possible cause: the unweighted MSE is dominated by the 368 steering dims; the 23 residual dims get little weight.
- Plot: logs/eval/recurrent_cube/distill_local_r50.png. Tillicum 569065 running; Delta 25001397 pending.

### Distillation final (rollout 150) and metacube eval (2026-12-05)
- Training, rollout 150: local s0 att2/att3 success 0.56/0.63; Tillicum (β 0.5→0, s1) 0.42/0.54. The local run overtook Tillicum in rollouts 100–150, so no evidence yet that the β warm-up helps.
- Metacube eval of the local ckpt 150 (`--base_clean_pc --fixed_noise`, 300 envs × 4 trials, flat ckpt 150 re-run with fixed noise): logs/eval/recurrent_cube/compare_distill_local/ (v8 row is from the older per-step-noise eval).

| policy | att1, α=0 | att3, α=0 | att1, α=1 | att3, α=1 | mean att1 | mean att3 | att3−att1 (paired, mean) |
|---|---|---|---|---|---|---|---|
| distill (local s0) | 0.27 | 0.57 | 0.42 | 0.57 | 0.32 | 0.51 | +0.19 (every level +0.14 to +0.30, ±0.05) |
| flat ckpt 150 | 0.69 | 0.70 | 0 | 0 | 0.29 | 0.29 | −0.01 |
| v8 PPO | 0.81 | 0.86 | 0 | 0 | 0.52 | 0.52 | 0.00 |

- First policy with a real memory effect: attempt 3 beats attempt 1 by about 0.19 at every noise level, and is about 8 steps faster to first success (56.7 vs 64.4).
- But the student is fully noise-invariant: success is flat in α, so it ignores the cloud even at α=0 (0.27 vs flat 0.69). Its cube information comes from the clean base and from memory of earlier attempts.
- Next: PPO fine-tune from the distilled ckpt (`RecurrentCube_ppo_from_distill_s0_local_1205_0315`, no curriculum, fixed noise, 300 rollouts). Tillicum ckpt eval: job 569241.

### Tillicum distilled ckpt eval and PPO fine-tune to rollout 50 (2026-12-05)
- Metacube eval of the Tillicum distilled ckpt 150 (β 0.5→0, s1), logs/eval/recurrent_cube/compare_distill_seeds/: mean att1 0.22, att3 0.38, att3−att1 +0.16 (positive at every level, weakest at α ≥ 0.75). The memory effect replicates across seeds; this seed is weaker overall than local s0 (0.32/0.51).
- PPO fine-tune from local distilled ckpt (`RecurrentCube_ppo_from_distill_s0_local_1205_0315`), training success over rollouts 31–50:

| attempt | α 0–.05 | .05–.1 | .1–.2 | .2–.5 | .5–1 |
|---|---|---|---|---|---|
| 1 | 0.60 | 0.62 | 0.62 | 0.53 | 0.46 |
| 2 | 0.66 | 0.69 | 0.69 | 0.64 | 0.61 |
| 3 | 0.66 | 0.68 | 0.68 | 0.63 | 0.61 |

  Steps to first success: att1 57–66, att3 51–54. Attempt 1 is recovering fast (0.28 → 0.60 at low α); the gap from attempt 1 to attempt 3 is shrinking at low α (+0.06) but holds at high α (+0.15). Metacube eval of ckpt 50: Tillicum job 569535.
- Metacube eval of PPO fine-tune ckpt 50 (logs/eval/recurrent_cube/compare_ppo_distill_50/): mean att1 0.59, att3 0.63 (flat 0.29/0.29, distill-only 0.32/0.51). At α ≤ 0.05 att1 is 0.61–0.68, about flat level (0.62–0.78); at α = 0.2 it is 0.56 vs flat 0.08; at α = 1, 0.44 vs 0. Paired att3−att1: about 0 for α ≤ 0.3, +0.09/+0.12/+0.14 (±0.05) at α = 0.5/0.75/1. RL mostly raised attempt 1; the memory gain now shows only at high noise.
- Metacube eval of PPO fine-tune ckpts 100/150 (logs/eval/recurrent_cube/compare_ppo_distill_150/):

| ckpt | mean att1 | mean att3 | att1 α=0 | att1 α=0.2 | att1 α=1 | paired att3−att1 (mean; α ≥ 0.5) | steps to 1st success att1 → att3 |
|---|---|---|---|---|---|---|---|
| 50 | 0.59 | 0.63 | 0.66 | 0.56 | 0.44 | +0.04; +0.09..+0.14 | 57.3 → 53.7 |
| 100 | 0.65 | 0.67 | 0.72 | 0.66 | 0.54 | +0.02; +0.01..+0.05 | 56.0 → 48.6 |
| 150 | 0.68 | 0.69 | 0.74 | 0.67 | 0.56 | +0.01; +0.03..+0.05 | 53.5 → 47.6 |
| flat 150 | 0.32 | 0.30 | 0.73 | 0.12 | 0 | −0.01 | — |

  With more PPO, attempt-1 success rises to about the flat policy's level at α ≤ 0.05 and stays far above it at higher noise. The success gain from memory fades to within noise, but later attempts stay about 6 steps faster to first success (unpaired, successful episodes only).

### Memory ablations: why steps to first success drop on later attempts (2026-12-06)
Paired over the same meta-episode (distill + PPO, local s0, metacube eval, 1200 meta-episodes, `--base_clean_pc --fixed_noise`). New eval flag `--memory_ablation` changes only what is carried into attempts 2-3: `reset` (zero LSTM state), `shuffle` (LSTM state of another meta-episode at the same noise level, different cube pose), `onehot1` (keep memory, feed the attempt-1 one-hot). Runs on klone L40 (`scripts/cluster/eval_recurrent_meta.sbatch`), dirs logs/eval/recurrent_cube/memabl_{reset,shuffle,onehot1}; ckpt 300 baseline logs/eval/recurrent_cube/ppo_distill_300.

ckpt 300, attempt 2 − attempt 1 (all noise levels; steps over meta-episodes where both succeeded):

| carried into attempt 2 | att1 → att2 success | Δ steps to first success | Δ first touch |
|---|---|---|---|
| full memory | 0.75 → 0.82 | −7.2 ± 0.8 | −5.6 |
| memory, told "attempt 1" | 0.77 → 0.83 | −6.1 ± 0.9 | −4.4 |
| memory reset | 0.76 → 0.71 | +2.1 ± 1.0 | +2.6 |
| another meta-episode's memory | 0.76 → 0.28 | +14.3 ± 1.9 | +8.6 |

At α ≥ 0.5: full memory 0.66 → 0.79 success and −10.8 steps; reset 0.69 → 0.59; shuffle 0.69 → 0.23. ckpt 150 shows the same pattern (shuffle 0.64 → 0.23, reset +1.6 steps, onehot1 −4.4).
- The speedup comes from the content of the memory, not the attempt counter: resetting it removes the gain, and the attempt-1 one-hot keeps most of it.
- The memory is specific to the meta-episode: another meta-episode's memory (same noise, other cube pose) collapses success to about 0.25 even at α ≤ 0.05, where the student's cloud and the base's clean cloud both show the true cube. The policy trusts its memory of where things were over the current cloud.
- Memory inputs are proprio, last action and reward only, so what it carries is where the hand went or touched and whether it was rewarded, which (with the cube pinned) locates the cube.
- ckpt 300 regains a success gain from memory at high noise (0.66 → 0.79/0.82 on attempts 2/3; touch 0.84 → 0.92, success given touch 0.78 → 0.89, first touch 43 → 34 steps). The ckpt 150 picture of a fading gain did not last.
- Plots: memory_ablation_ckpt{300,150}.png, attempt_mechanism_ckpt300.png, attempts12_final_{success,steps}.png in logs/eval/recurrent_cube/.

### Noisy-base ablation: distill + PPO without `--base_clean_pc` (2026-12-06)
Question: is the clean base (which leaks the cube location even at α = 1) what makes distill + PPO work? Same two-stage recipe and settings as `RecurrentCube_distill_beta0_s0_local_1204_2313` → `RecurrentCube_ppo_from_distill_s0_local_1205_0315` (seed 0, 4096 envs, v8 cfg, fixed noise, α ~ U[0,1], 150 distill + 300 PPO rollouts, local 5090), except the CFM base sees the same noisy cube cloud as the steering/residual actor. The teacher (flat ckpt 150) still sees the clean cloud; its labels now decode through a noisy base, so they no longer reproduce its executed action exactly.
- Code: teacher_pcd_emb is computed from `meta.noise.last_clean` when the base is noisy (commit 1798e77). Launcher: `scripts/local/noisybase_distill_ppo.sh`; runs `RecurrentCube_noisybase_distill_beta0_s0_local_*` and `RecurrentCube_noisybase_ppo_from_distill_s0_local_*`.
- Env check (`check_meta_episodes.py --fixed_noise --teacher_obs --curriculum 0`, logs/checks/check_noisybase_teacher.log): PASS; base cloud = noisy (max dev 0); |teacher − actor emb| / |actor| ≈ 0.03–0.14 at α < 0.05, 0.7 at α > 0.5.
- Eval plan: metacube without `--base_clean_pc`, against flat ckpt 150 with a noisy base (its original collapse setting).
- Done (2026-12-07). Training, last 20 rollouts, success att1 by noise bin (0-.05 / .05-.1 / .1-.2 / .2-.5 / .5-1): noisy base 0.82 / 0.77 / 0.63 / 0.35 / 0.12 vs clean base 0.84 / 0.85 / 0.81 / 0.72 / 0.66. The noisy-base run is still rising at rollout 300. Plot: logs/eval/recurrent_cube/noisybase/train_ppo_noisy_vs_clean.png.
- Metacube eval, all policies with a noisy base and fixed noise (logs/eval/recurrent_cube/noisybase/, run locally):

| policy | att1 mean | att1 α ≤ .05 | att1 α .075–.3 | att1 α ≥ .5 | paired att2−att1 success (all; α ≥ .5) | paired att2−att1 steps (all) |
|---|---|---|---|---|---|---|
| flat 150, noisy base | 0.27 | 0.70 | 0.15 | 0 | +0.00; n/a | +0.5 ± 1.1 |
| distill 150, noisy base | 0.30 | 0.48 | 0.33 | 0.07 | +0.03; +0.00 | −8.3 ± 2.0 |
| distill + PPO 300, noisy base | 0.52 | 0.81 | 0.60 | 0.12 | +0.02; +0.06 ± 0.02 | −4.3 ± 1.1 |
| distill + PPO 300, clean base | 0.75 | 0.85 | 0.74 | 0.66 | +0.06; +0.13 ± 0.03 | −7.2 ± 0.8 |
| flat 150, clean base | 0.27 | 0.69 | 0.15 | 0 | −0.00; n/a | −0.8 ± 1.3 |

- Conclusions: (1) Most of the clean-base run's high-noise success came from the clean base: at α ≥ 0.5 attempt 1 drops 0.66 → 0.12. (2) A clean base alone does nothing for the flat policy (identical with either base), so the clean-base run had learned to exploit it. (3) Without the leak, distill + PPO is still far more noise-robust than flat at moderate noise (α 0.1–0.3: 0.66 / 0.55 / 0.38 vs 0.09 / 0.04 / 0.05) and nonzero at α ≥ 0.5 (0.09–0.16 vs 0). (4) The memory effect survives but is smaller: paired steps −4.3 (vs −7.2), success +0.06 at α ≥ 0.5 (vs +0.13); att3 is −19 ± 7 steps faster at α ≥ 0.5 but on only 23 paired episodes.
- Plots: noisybase_vs_clean_{success,steps}.png, attempt_speedup_noisybase.png.
