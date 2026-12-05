# Recurrent RFS with meta-episodes (2026-12-03)

Goal: an RFS policy whose actor (which outputs both the CFM noise steering and the residual) and critic carry LSTM memory,
trained RL²-style on meta-episodes. A meta-episode is 3 consecutive episodes with the same cube start pose and the same
cube point-cloud noise level a ~ U[0, 1] (cube points only: x' = (1-a) x + a N(0, I), redrawn every step). The hope is
that it learns to search for the cube when the cloud is uninformative, and to reuse what earlier attempts revealed.
Motivation: flat ckpt 150 collapses under cube-only noise (docs/claude/experiments/2026-12-03-cube-rfs-pc-noise.md).

## Code (scripts/reinforcement_learning/sb3/rfs/)
- **meta_episode.py**
  - `MetaEpisodeManager` wraps the env's `reset_object` event func, so everything happens inside the env reset, before
    the post-reset and warmup observations:
    - Attempt index `inner_idx = (inner_idx + 1) % 3`.
    - At a new meta-episode it stores the pose the original event wrote (captured by intercepting
      `write_root_pose_to_sim`) and samples alpha. At attempts 2-3 it re-writes the stored pose.
    - `alpha_fn` overrides the sampler (the eval uses it for fixed levels); `force_new_meta()` restarts every env's
      meta-episode.
  - `PcNoise` wraps the `seg_pc` obs term (moved from the eval's Perturber). It uses `CachedSamplePC.track_object_mask`
    to find cube points.
- **wrapper.py**: `RFSWrapper.attach_meta(meta)`
  - `terminated` fires only for resets that start a new meta-episode. Inner resets bootstrap through; `last_inner_reset`
    holds all resets.
  - Adds obs keys `meta_ep_onehot` (3), `meta_inner_reset` (1) and `meta_alpha` (1). The `meta_` prefix keeps them out
    of the actor_/critic_ CombinedExtractors, so the flat-policy inputs are unchanged.
  - The default path (no meta) is unchanged.
- **recurrent_policy.py** (`RecurrentAsymmetricPolicy`, subclass of `AsymmetricActorCriticPolicy`)
  - Actor: `h_a = LSTM_a(LayerNorm([f_a, ep_onehot, inner_reset]))`, then
    `pi_mlp[1:](pi_mlp[0](f_a) + g_a * h_proj_a(h_a))`.
  - Critic: the same, with `alpha` added to the LSTM input.
  - Hidden size 256, separate LSTMs. State resets at meta-episode starts by masking.
  - `load_flat_ppo(zip)` copies a flat checkpoint (every shape matches). Because `h_proj` starts at 0, the initial
    outputs equal the flat policy's exactly (verified: max diff 0.0).
  - **How the memory path is initialized** (see the docstring in recurrent_policy.py):
    - **v1:** zero weight columns for `h` in `pi_mlp[0]`. The run drifted (approx_kl above 9). The cause was the stale
      warm-started critic, now fixed by the critic warm-up, not the columns.
    - **v2/v3:** `h_proj` random and a scalar gate starting at 0. This is a chicken-and-egg design: with the gate at
      0, the LSTM and `h_proj` get no gradient.
      - Over 150 updates the actor gate stayed at about 0 and the actor LSTM weights stayed at their initial values.
        The critic gate opened to 0.25.
      - So the local v3 run (`RecurrentCube_meta3_noise0-1_local_1203_2129`) is effectively a flat policy fine-tuned
        on cube noise, and it is kept as the no-memory control.
    - **v4:** `h_proj` starts at 0 and the gate is 1 (the zero-init trick from ControlNet). `h_proj` gets
      gradient from the first step, and the LSTM as soon as `h_proj` is nonzero (checked). But the gate stayed
      trainable, and under Adam a scalar moves about lr per step whenever its gradient sign is consistent: by rollout 50
      the actor gate was 0.001 (h_proj_actor std 0.003, actor LSTM still at init). Critic gate 0.91, critic memory in use.
    - **v5 (current):** v4 with both gates frozen at 1 (`requires_grad=False`, still saved so older checkpoints load).
    - v6 runs = v5 policy + equal-length attempts + noise curriculum.
- **recurrent_buffer.py / recurrent_ppo.py**
  - Critic warm-up (`ppo.critic_warmup: 10`): the first 10 updates train only the critic. The flat reference
    resumed from ckpt 150 never early-stops, while without warm-up the recurrent run reached KL above 9 within an epoch.
  - The buffer stores LSTM states at the start of each 50-step segment. Minibatches are whole segments (4096
    samples = 81 segments), so the update is truncated BPTT.
  - `RecurrentRFSPPO` uses the same clipped loss as RegularizedPPO; real-data KL regularization isn't supported.
  - Logs `train/ratio_dev_first_mb` (mean |ratio - 1| on the first minibatch), which should be about 1e-4.
- **meta_callbacks.py** (`MetaTrainLogCallback`)
  - Replaces `RFSEvalCallback`, which resets the env and is stateless.
  - Saves `model_<rollout>.zip` every `eval.interval` (50) rollouts.
  - Logs any-step success per attempt and per alpha bin to wandb, stdout and `<run>/meta_train.jsonl`.
- **train.py**: `--recurrent --meta_episodes 3 --cube_noise 0:1 --init_from <flat zip>`; config
  `configs/rl/arm_rfs_joint_recurrent_cfg.yaml` (gamma 0.995, lstm_hidden 256, seq_len 50; rest as arm_rfs_joint_cfg).

## Episode structure
- Episodes end only on timeout, and all envs reset in lockstep, so meta-episodes are aligned.
- Since 2026-12-04 (`RFSWrapper.warmup_on_auto_reset`, turned on by `attach_meta`) every auto-reset is followed by the
  same warmup as an explicit `reset()` (15 internal + 5 external steps, holding the reset pose). Every attempt is
  128 policy steps; a meta-episode is 384. Before that, attempt 1 had 128 steps and auto-reset attempts 148, which
  confounded attempt-vs-attempt comparisons (v3-v5 runs and their evals).
- With a partial reset (not in lockstep) the warmup is skipped with a one-time warning.

## Noise curriculum (`--noise_curriculum N`)
- `MetaEpisodeManager.base_alpha` ~ U[lo, hi] per meta-episode; attempt k (0-based) of n gets
  `alpha = base * (1 - c (n-1-k)/(n-1))`, so with c = 1 the three attempts get 0, base/2, base.
- Early attempts see the cube more clearly, so the policy succeeds more often early in training, and later attempts
  reward remembering where the cube was.
- `MetaTrainLogCallback` sets c = max(0, 1 - rollout/N) at every rollout start. c = 0 in evaluation.
- The critic's `meta_alpha` is the attempt's alpha. Success bins in `meta_train.jsonl` also use the attempt's alpha.
- Also logged per attempt (and per bin): grasp rate and policy steps to the first grasp (`is_grasped`).

## v8 design (2026-12-04, user spec)
- Meta-episode = 3 episodes, cube pose pinned.
- Noise: one level per meta-episode, α ~ U[0, 1], cube points only, with `--noise_curriculum 500`: early attempts
  are cleaner at the start of training, to warm-start the memory conditioning. The ramp decays to a fixed level.
  `--per_episode_noise` (resample at every attempt) exists but is not used.
- `--base_clean_pc`: the CFM base policy sees the clean cloud; the PPO actor (steering noise + residual) gets the
  embedding of the noisy cloud. The idea is to separate motor control (base) from mode selection (steering), like
  picking a class in Fashion-MNIST.
  - Alternative: the base sees the noisy cloud too. That gives it more behaviors, but it's worse at the task and
    harder to search; it's the default without the flag.
- `memory_inputs: proprio` (cfg `arm_rfs_joint_recurrent_v8_cfg.yaml`):
  - The actor LSTM sees only `meta_proprio` (joint pos), `meta_prev_action` (last executed action), symlog
    `meta_prev_reward`, the attempt one-hot and the reset flag. It does not see the point cloud.
  - Its output still enters the actor MLP through the zero-initialized `h_proj`.
  - The memory params use Adam eps 1e-8.
  - The critic LSTM is unchanged.
- Goal metric: fewer steps to first success on later attempts. Logged as `meta/first_success_steps_att<k>`; also in
  `compare_metacube.py`.

## Eval
- `scripts/eval/eval_rfs_robustness.py` detects recurrent zips (lstm_* keys) and threads the state through.
- Condition `metacube`: each trial is one meta-episode of 3 attempts, with a fixed per env from `--meta_levels`. Traces
  are saved per attempt (`metacube_att<k>`).
- Flat policies run in the same mode as the no-memory baseline (`FlatModel` drops the meta_ keys).
- `analyze_rfs_robustness.py --meta_dir ... --main model_000150` writes `meta_cube_noise.png` (attempts in light-to-dark
  blue for recurrent, grey for flat).
- `--record_pc K` records the whole meta-episode, with `attempt_start` marking each attempt.

## Checks done
- Torch-only test against ckpt 150:
  - Warm-start outputs are identical.
  - Re-evaluating the buffered sequences reproduces the rollout log-probs and values (max diff 4e-4, with resets at
    random times and aligned ones). Ignoring the resets gives a diff of 0.95, so the test is sensitive.
- `scripts/eval/check_meta_episodes.py` (Isaac, 16 envs): PASS.
  - The pinned pose matches exactly for attempts 1-3 and is resampled for the next meta-episode.
  - alpha is constant within a meta-episode and resampled with the next.
  - done fires only at step 424.
  - Points outside the cube change by exactly 0; the cube residual std is 0.89-1.09 x alpha.
- Local smoke train (256 envs, 5 rollouts): about 2.9k steps/s; ratio_dev_first_mb 1-2e-4; checkpoints reload in the
  eval.

## Notes / caveats
- RFSEvalCallback isn't used in meta mode, so there is no eval during training. Evaluate checkpoints offline with
  `metacube`.
- The (1-a) factor also shrinks cube coordinates toward the robot base; see the pc-noise experiment caveat.
- The actor doesn't see alpha (only the critic does). It sees the attempt index and the reset flag, both of which are
  available on a real robot.

## Asymmetric distillation warm start (2026-12-04, user request; plan in docs/claude/ideas/asteroid-recurrent-distill.md)
After v8 showed no memory use, the student is warm-started by on-policy DAgger from the flat teacher (ASTEROID-style).
- `distill.py` `RecurrentDistill(RecurrentRFSPPO)`, enabled with `train.py --distill` (needs `--recurrent
  --base_clean_pc --init_from <flat zip>`):
  - The teacher is a frozen copy of the student right after `load_flat_ppo` (h_proj = 0, so it is exactly the flat
    policy). Its obs are the student's, with `actor_pcd_emb` replaced by `teacher_pcd_emb`.
  - The student acts, sampling from its Gaussian; its log_std is frozen at the teacher's.
  - `--dagger_beta b --dagger_beta_rollouts K`: an env executes the teacher's sampled action for a whole meta-episode
    with probability beta, decaying linearly to 0 over K rollouts.
  - Every step is labelled with the teacher's mean action (clipped to [-3, 3]).
  - Loss: `bc_coef * MSE(mu_s, mu_t) + vf_coef * value MSE`, computed over whole seq_len segments with truncated BPTT.
    No KL stop.
- `RFSWrapper.attach_meta(teacher_obs=True)` adds `teacher_pcd_emb`: the CFM's `pcd_feat`, i.e. the clean cloud in
  clean-base mode, exactly what the flat policy's `actor_pcd_emb` is in flat training. After a warmup it is recomputed
  from the clean cloud.
- `--fixed_noise` (train and eval):
  - `CachedSamplePC` labels each sampled object point with its source vertex (`last_object_index`).
  - `PcNoise.fixed_eps` holds one N(0, I) eps per vertex for the whole meta-episode, redrawn at the next one.
  - The cube cloud is still re-subsampled every step, but its noise is a consistent distortion, so averaging over time
    gains nothing. The point cloud is not in the actor's memory (`memory_inputs: proprio`, user decision).
- `MetaTrainLogCallback` also logs `meta/bc_att<k>[_a<bin>]`: the mean per-step student-teacher action error per attempt
  and noise bin. At high noise, a lower error on attempts 2-3 than on attempt 1 means the memory is used.
- PPO fine-tuning afterwards: `--init_from <distilled zip>` (`load_flat_ppo` keeps h_proj when the checkpoint has it).
- Cluster: `scripts/cluster/{tillicum,delta}/distill_recurrent_cube.sbatch` (SEED, BETA, BETA_ROLLOUTS, ROLLOUTS).
