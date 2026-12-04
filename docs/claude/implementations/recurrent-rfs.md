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
    `pi_mlp[1:](pi_mlp[0](f_a) + g_a * h_proj_a(h_a))`, where `g_a` is a scalar gate initialized to 0.
  - Critic: the same, with `alpha` added to the LSTM input and its own gate `g_c`.
  - Hidden size 256, separate LSTMs. State resets at meta-episode starts by masking.
  - `load_flat_ppo(zip)` copies a flat checkpoint (every shape matches). With the gates at 0, the initial outputs equal
    the flat policy's exactly (verified: max diff 0.0).
  - **Why a gate (v2, 2026-12-03).** The first version fed `[f, h]` into `pi_mlp` and zero-filled the h columns.
    - A freshly initialized LSTM's output is nearly constant across samples, and Adam moves each of the 256 new
      columns by about lr per step. Together they act like a bias with about 256x the step size.
    - The first 4096-env run drifted: approx_kl above 10 within a few minibatches of the second update, and attempt-1
      success fell from 0.08 to 0.02 by rollout 3. It was stopped (`logs/rfs/ABANDONED_RecurrentCube_local_1203_2104_zerocols`).
    - A single gate opens the memory path at the speed of one parameter.
- **recurrent_buffer.py / recurrent_ppo.py**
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
- The first episode after an explicit `reset()` runs 128 policy steps after warmup (15 internal plus 5 external).
- Auto-reset episodes have no warmup and run the full 148 steps. A meta-episode is therefore 424 steps at the start,
  444 after that.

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
