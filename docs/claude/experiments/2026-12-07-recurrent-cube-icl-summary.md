# In-context learning across attempts: recurrent cube RFS (summary, 2026-12-03 to 12-07)

Self-contained write-up of the recurrent ("ICL") cube RFS experiments. The chronological log, with every intermediate
run, is docs/claude/experiments/2026-12-04-recurrent-cube-rfs.md; the code design is
docs/claude/implementations/recurrent-rfs.md.

## Question
Flat cube RFS (ckpt 150) collapses when the cube's points in the point cloud are noisy: any-step success 0.7 at α = 0,
under 0.2 at α = 0.1, 0 at α ≥ 0.5. It retries but never searches. Can a recurrent RFS policy, given several attempts at
the same cube, use what earlier attempts revealed (in-context, without weight updates) to do better on later attempts?

## Setup

### Task and base policy
- Isaac Lab task `UW-FrankaLeap-GraspCube-JointAbs-v0` (Franka arm + LEAP hand, grasp and lift a cube).
- RFS = PPO on top of a frozen CFM (flow-matching) base policy
  `logs/base/bc_cfm_pcd_cube_base70_retry40_0508_absjoint_h16_hist4_extnoise_fast`: the PPO actor outputs the base's
  initial noise (368 dims = 23 × 16 horizon, "steering") plus a 23-dim residual.
- Teacher / flat baseline: flat RFS ckpt 150, `logs/rfs/GraspCube-JointAbs_0509_0950_e7765f/model_000150.zip`.

### Meta-episodes
- A meta-episode is 3 attempts (episodes) with the **same cube start pose** (pinned by `MetaEpisodeManager`, which
  re-writes the stored pose at each inner reset) and the **same noise level α**.
- Every attempt has the same length: 128 policy steps after a warmup (the warmup runs after every reset).
- Only the end of the meta-episode is terminal; values bootstrap across inner resets. γ = 0.995.

### Point-cloud noise
- Cube points only: x' = (1 − α) x + α ε, ε ~ N(0, I); other points unchanged.
- α ~ U[0, 1], drawn once per meta-episode.
- `--fixed_noise`: ε is held per cube mesh vertex for the whole meta-episode (a consistent distorted blob, so averaging
  over time does not denoise), redrawn at the next meta-episode. Used for all distillation runs and their evals.

### Recurrent policy (v8 spec)
- Actor and critic each have their own LSTM (hidden 256). The LSTM output enters the first MLP layer through `h_proj`,
  initialized to zero, so at init the policy equals the flat checkpoint exactly.
- **Actor memory inputs: proprio, previous action, symlog previous reward, attempt one-hot, reset flag. No point cloud
  in memory** (user decision). The actor's MLP still sees the current (noisy) point-cloud embedding.
- The critic LSTM additionally sees α (privileged).
- Truncated BPTT over 50-step segments; memory parameters in their own Adam group with eps 1e-8 (with the default 1e-5
  their gradients, 1e-7 to 1e-10, produced no updates; this is why the early PPO-only runs never used memory).
- Config `configs/rl/arm_rfs_joint_recurrent_v8_cfg.yaml`: 4096 envs, n_steps 200, batch 4096, 8 epochs, lr 3e-4,
  clip 0.2.

### Training recipe: distillation, then PPO
1. **Asymmetric on-policy distillation (ASTEROID-style), 150 rollouts.** Teacher = flat ckpt 150 on the **clean** cloud;
   student = recurrent policy on the **noisy** cloud plus memory. The student acts (DAgger β = 0); every step is
   labelled with the teacher's action mean. Loss = MSE(student mean, teacher mean) + value loss. Student log_std frozen
   at the teacher's. Code: `scripts/reinforcement_learning/sb3/rfs/distill.py`.
2. **Recurrent PPO fine-tune, 300 rollouts**, from the distilled ckpt 150, same meta-episode and noise setup.

Command (clean-base version; the noisy-base ablation drops `--base_clean_pc`):
```
train.py --task UW-FrankaLeap-GraspCube-JointAbs-v0 --num_envs 4096 --diffusion_path <base> \
  --cfg configs/rl/arm_rfs_joint_recurrent_v8_cfg.yaml --asymmetric_ac --recurrent --meta_episodes 3 \
  --cube_noise 0:1 --base_clean_pc --fixed_noise --seed 0 \
  [--distill --dagger_beta 0 --init_from <flat ckpt 150>  |  --init_from <distilled ckpt 150>]
```

### Base-cloud variants
- **Clean base** (`--base_clean_pc`): the CFM base sees the clean cloud; only the PPO actor sees the noisy one. This
  leaks the cube location to the system at every α. Main runs.
- **Noisy base**: the base sees the same noisy cloud as the actor. Ablation of the leak.

### Runs (all seed 0, local RTX 5090, about 90 s per rollout)

| stage | clean base | noisy base |
|---|---|---|
| distill (150 rollouts) | `RecurrentCube_distill_beta0_s0_local_1204_2313` | `RecurrentCube_noisybase_distill_beta0_s0_local_1206_1530` |
| PPO (300 rollouts) | `RecurrentCube_ppo_from_distill_s0_local_1205_0315` | `RecurrentCube_noisybase_ppo_from_distill_s0_local_1206_1922` |

Extra distillation seeds (clean base): Tillicum H200 `RecurrentCube_distill_beta0.5_s1_h200_569065` (β 0.5 → 0 over 50
rollouts); Delta job 25001397 (s2) never started.

### Evaluation (`metacube` condition)
- `scripts/eval/eval_rfs_robustness.py --conditions metacube --num_envs 300 --num_trials 4 --fixed_noise
  [--base_clean_pc]`: 1200 meta-episodes per policy; α levels 0, .02, .05, .075, .1, .2, .3, .5, .75, 1 (120
  meta-episodes each, env i gets level i mod 10).
- Each attempt is scored on its first 123 recorded steps: success at any step, steps to first success, first finger
  contact.
- **Paired** comparisons: attempt k vs attempt 1 of the same meta-episode (same cube pose, same noise draw).
- Flat ckpt 150 is evaluated in the same mode as the no-memory baseline (its attempts are independent).
- Memory ablations (`--memory_ablation`) change only what is carried into attempts 2–3: `reset` (zero LSTM state),
  `shuffle` (LSTM state from another meta-episode at the same α, different cube pose), `onehot1` (keep memory, feed the
  attempt-1 one-hot).

## Results

### 1. Before distillation: PPO alone never used memory (v3–v8)
Recurrent PPO warm-started from flat ckpt 150 learned noise robustness (collapse moved from α ≈ 0.05 to 0.1–0.2) but no
difference between attempts once attempts had equal length. Causes found along the way: a gate initialized at 0 (no
gradient to memory), a trainable gate Adam drove to 0, Adam eps larger than memory gradients. Even after fixing these
(v8), paired attempt 3 − attempt 1 success was about 0.

### 2. Distillation produces the first memory effect (clean base)
Distilled student, metacube eval: mean success 0.32 on attempt 1 → 0.51 on attempt 3, paired gain +0.14 to +0.30 at
every α, about 8 steps faster. But it ignores the cloud (success flat in α; 0.27 at α = 0 vs flat 0.69): its cube
information comes from the clean base and from memory. A second seed (Tillicum, β 0.5 → 0) replicates: 0.22 → 0.38.

### 3. Distill + PPO (clean base)

| policy (clean base) | att1 mean | att1 α = 0 | att1 α ≥ 0.5 | att2 mean | att3 mean |
|---|---|---|---|---|---|
| flat ckpt 150 | 0.27 | 0.71 | 0 | 0.27 | 0.27 |
| distill only | 0.32 | 0.27 | ~0.4 | — | 0.51 |
| distill + PPO ckpt 150 | 0.68 | 0.74 | ~0.56 | — | 0.69 |
| distill + PPO ckpt 300 | 0.75 | 0.82 | 0.66 | 0.82 | 0.84 |

Later attempts are faster. Paired attempt 2 − attempt 1 at ckpt 300, both attempts successful: −7.2 ± 0.8 steps overall,
−10.8 at α ≥ 0.5. At high noise almost all of it is reaching the cube sooner (first touch 43 → 34 steps); the fingers
also touch more often (0.84 → 0.92) and more touches become successes (0.78 → 0.89).

### 4. Memory ablations (clean base, ckpt 300): the speedup comes from what memory holds

| carried into attempt 2 | success att1 → att2 | Δ steps to first success | Δ first touch |
|---|---|---|---|
| full memory | 0.75 → 0.82 | −7.2 ± 0.8 | −5.6 |
| memory, told "attempt 1" | 0.77 → 0.83 | −6.1 ± 0.9 | −4.4 |
| memory reset | 0.76 → 0.71 | +2.1 ± 1.0 | +2.6 |
| another meta-episode's memory | 0.76 → 0.28 | +14.3 ± 1.9 | +8.6 |

- Not the attempt counter: keeping memory with the attempt-1 one-hot keeps most of the speedup; resetting removes it.
- Meta-episode specific: another meta-episode's memory collapses success even at α ≤ 0.05, where the cloud shows the
  true cube. The policy trusts memory over the current cloud.
- With only proprio/action/reward in memory and the cube pinned, the remembered content is where the hand went and
  whether it was rewarded. This looks like remembering where the cube was rather than exploratory search.
- ckpt 150 shows the same pattern.

### 5. Noisy-base ablation: the clean base was carrying the high-noise result
Same recipe, base sees the noisy cloud. All rows evaluated with the noisy base except the clean-base reference rows.

| policy | att1 mean | att1 α ≤ .05 | att1 α .075–.3 | att1 α ≥ .5 | paired att2 − att1 success (all; α ≥ .5) | paired att2 − att1 steps |
|---|---|---|---|---|---|---|
| flat 150, noisy base | 0.27 | 0.70 | 0.15 | 0 | +0.00; n/a | +0.5 ± 1.1 |
| distill only, noisy base | 0.30 | 0.48 | 0.33 | 0.07 | +0.03; +0.00 | −8.3 ± 2.0 |
| distill + PPO 300, noisy base | 0.52 | 0.81 | 0.60 | 0.12 | +0.02; +0.06 ± 0.02 | −4.3 ± 1.1 |
| distill + PPO 300, clean base | 0.75 | 0.85 | 0.74 | 0.66 | +0.06; +0.13 ± 0.03 | −7.2 ± 0.8 |
| flat 150, clean base | 0.27 | 0.69 | 0.15 | 0 | −0.00; n/a | −0.8 ± 1.3 |

- High-noise attempt-1 success drops 0.66 → 0.12 without the clean base.
- A clean base alone does nothing for flat ckpt 150 (identical either way); only the policy trained with it exploits it.
- Without the leak, distill + PPO is still far more robust than flat at moderate noise (α 0.1 / 0.2 / 0.3: 0.66 / 0.55 /
  0.38 vs 0.09 / 0.04 / 0.05), mostly as attempt-1 robustness from training on noise.
- The memory effect survives but is smaller (−4.3 vs −7.2 steps; +0.06 vs +0.13 success at α ≥ 0.5). Attempt 3 is
  19 ± 7 steps faster than attempt 1 at α ≥ 0.5, on only 23 paired episodes.
- The noisy-base PPO run was still improving at rollout 300.

## Conclusions
1. Distillation from a clean-cloud teacher is what got the recurrent policy to use memory at all; PPO alone did not.
2. With distill + PPO, later attempts are faster, mainly by reaching the cube sooner, and the gain comes from the
   memory's meta-episode-specific content.
3. Most of the headline high-noise robustness came from the clean base leaking the cube location. With an honest noisy
   base, the policy is clearly more noise-robust than flat at moderate noise and keeps a smaller cross-attempt speedup.

## Caveats and open items
- One seed per configuration for PPO (distillation has a second seed).
- Teacher labels in the noisy-base run decode through a noisy base, so they no longer match the teacher's executed
  action; this was left as is to change only one variable.
- In noisy-base training, attempt 3 at α ≤ 0.05 is below attempt 1 (0.73 vs 0.82); not yet understood.
- Not yet checked: hand-path plots per attempt (exploration on attempt 1 vs direct approach later), longer noisy-base PPO.
- The (1 − α) factor also shrinks cube coordinates toward the origin, not only adds noise.

## Pointers
- Training logs: `logs/rfs/<run>/meta_train.jsonl` (success, steps, distill error per attempt and α bin).
- Evals: `logs/eval/recurrent_cube/` — `flat_150_eqlen`, `distill_local_150`, `ppo_distill_{50,150,300}`,
  `memabl_{reset,shuffle,onehot1}`, `noisybase/`.
- Plots (`logs/eval/recurrent_cube/`): `attempts12_final_{success,steps}.png`, `attempts123_final_steps.png`,
  `attempt_mechanism_ckpt300.png`, `attempt_speedup_ckpt300.png`, `memory_ablation_ckpt{150,300}.png`;
  `noisybase/`: `ppo_noisy_vs_clean_success.png`, `noisybase_vs_clean_{success,steps}.png`,
  `attempt_speedup_noisybase.png`, `train_ppo_noisy_vs_clean.png`.
- Plot scripts: `scripts/eval/plot_{metacube_attempts,attempt_speedup,attempt_mechanism,memory_ablation,meta_train}.py`.
- Videos: `logs/eval/recurrent_cube/videos_ppo_distill/` (annotated with `scripts/eval/annotate_meta_video.py`).
- Attempt-speedup videos (2026-12-08), clean-base distill + PPO ckpt 300:
  - Recording: 32 meta-episodes, seed 1, α ∈ {0.3, 0.5, 0.75, 1}, warp 400×300
    (`eval_rfs_robustness.py --video --video_envs 32 --video_res 400x300`), in `logs/eval/recurrent_cube/videos_speedup/`.
  - Composited by `scripts/eval/make_attempt_compare_video.py`: one row per cube; attempts 1/2/3 side by side, starting
    together.
  - `attempts_speedup_big.mp4`: hand-picked large speedups, envs 0/21/24 (81→31→30, 77→33→35, 81→36→39 steps).
  - `attempts_speedup_mild.mp4`: hand-picked typical speedups, envs 18/9/3/7.
  - All 32 meta-episodes, paired: attempt 2 − attempt 1 = −5.5 mean / −5 median steps (19 faster, 5 slower, n = 24);
    attempt 3 − attempt 1 = −9.4 / −5 (18 faster, 4 slower, n = 25). Success 27/26/27 of 32.

## Caveat: table height and physics within meta-episodes (fixed 2026-12-09, commit 3f724fd)
All ICL runs and evals listed above were made before this fix.

**Table height.** It was redrawn at every reset (U[0, 0.05] m), including between attempts. Meanwhile the cube pose was
pinned from attempt 1, including its height, so on attempts 2 and 3 the cube started up to 5 cm above or inside the
table and settled during warmup. Measured effect in the eval traces:
- the cube's start xy moved by a median of 1.3 mm from attempt 1, with a 95th percentile of 5 mm;
- about 1% of attempts shifted by more than 1 cm, up to about 5 cm;
- the resting height varied by up to ±5 cm.

The effect was the same for every policy.

**Mass and friction in training.** They followed the env's 800-step throttle, so they could be redrawn between attempts.
In eval they were already drawn once per meta-episode (by the Perturber).

**The fix** (`MetaEpisodeManager`, on by default):
- the table height is pinned along with the cube;
- mass and friction are redrawn only at meta-episode starts.

`scripts/eval/check_meta_episodes.py` verifies both and passes (`logs/checks/meta_pin_table_physics.log`). The
reference policies are being re-evaluated with the fix (`scripts/local/eval_pinned_refs.sh`, output in
`logs/eval/recurrent_cube/pinned/`).
