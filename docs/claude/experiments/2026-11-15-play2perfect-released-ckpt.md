# Released Play2Perfect Kuka+Sharpa play checkpoint, run in UWLab's Isaac Lab (2026-11-15)

**Result: the released checkpoint loads and works in our local Isaac Sim 5.1 / Isaac Lab 0.54 (UWLab's `_isaaclab`) with the unmodified reference code. No porting needed.**

## What was run
- Reference repo (read-only copy of `/gscratch/weirdlab/will/explorations/play2perfect`) at `~/research/play2perfect_ref/repo`; checkpoint `pretrained/play/model.pth` (HF `Kushal20/play2perfect-checkpoints`, no config.yaml).
- Task `Isaacsimenvs-Play-Direct-v0`, agent `rl_games_sapg_cfg_entry_point`, `--test`, 24 envs, `expl_coef_block_size=4` (6 blocks), local venv `~/.venvs/uwlab`, RTX 5090.
- Extra deps (yourdfpy, viser, tyro, termcolor) installed to `~/research/play2perfect_ref/deps` via `uv pip --target`, not into the venv.
- Scripts: `scripts/play2perfect_ref/run_diag.sh` + `diag_wrapper.py` (hooks `log_step_metrics` at `gym.make` time; reference code untouched). Log: `~/research/play2perfect_ref/run/diag2.log`.

## Gotchas found (why earlier klone attempts failed)
- Checkpoint is a SAPG policy (`coef_cond` sigma, `extra_params` (6,32), obs 140, actions 29, LSTM input 172 = 140 + 32). PPO cfg (`rl_games_cfg_entry_point`) is wrong; use the SAPG cfg and set `expl_coef_block_size = num_envs / 6`.
- Must run with cwd = repo root (asset URDF paths are relative: `assets/urdf/...`).
- In the container, bare `python` is not on PATH: use `./uwlab.sh -p`. (Container route was not completed; klone job 43276843 cancelled once local worked.)
- Scene creation takes ~30 s to ~5 min (asset spawning), then steps fast.

## Behaviour (3000 policy steps, 24 envs, averaged over 100-step windows)
- Closest-fingertip to object distance: ~0.066 m mean (0.16 at the first 100 steps, ~0.06 after).
- Mean object lift: ~0.063 m; fraction of envs that have lifted the object: ~0.67.
- Successes (consecutive goals hit per env): ~4 mean (3-6.6 range).
- Compare our Franka+LEAP Play2Perfect runs: successes 0, fingertip distance 0.18 -> 0.38 m (withdrawing), no grasp.

## Port into UWLab's task layout (stage 3), commits 90d633c onward
- New task `UW-KukaSharpa-Play2Perfect-Play-Direct-v0`: `source/uwlab_tasks/uwlab_tasks/direct/play2perfect_kuka/` (vendored reference `tasks/play`: `play_env.py`,
  `play_env_cfg.py`, `robots.py`, `utils/`; MIT licence file included; `pose_viewer.py` not vendored). `KukaSharpaPlayEnvCfg` bakes in `cfg/Play.yaml`
  (the reference's task overlay) via `__post_init__`; asset paths derive from the repo root. SAPG yaml `agents/rl_games_sapg_cfg.yaml` (identical to the reference's
  apart from the run name).
- Assets: `assets/play2perfect/urdf/{kuka_sharpa_description,table_narrow.urdf}` (16 MB, gitignored like all of `assets/`; rsynced to klone).
- Loader: UWLab's own `uwlab_rl.rl_games_sapg` Runner restores the released `model.pth` unchanged (no key/shape mismatches).
- Script `scripts/reinforcement_learning/rl_games_sapg/play_ckpt_diag.py`. Run: `logs/run_kuka_ckpt_local.sh` style command
  `./uwlab.sh -p .../play_ckpt_diag.py --headless --checkpoint <model.pth> env.scene.num_envs=24 agent.params.config.expl_coef_block_size=4`.
- Local result (5090, 24 envs, 1500 steps): first 200 steps match the reference run exactly (minFtDist 0.163 -> 0.062, lift -0.072 -> 0.006); summary
  minFtDist 0.067 m, meanLift 0.066 m, successes ~2.1 (mean over the ramp; 3-3.5 by step 1000-1500). Same behaviour as the unmodified reference.

- **Container (klone, L40) result, job 43277727** (`scripts/cluster/play2perfect_kuka_ckpt.sbatch`, log `logs/slurm/p2p_kuka_ckpt-43277727.out` on klone):
  same task/runner/checkpoint inside the UWLab Apptainer image. Step 100 identical (0.163 / -0.072); summary over 1500 steps minFtDist 0.071 m, meanLift 0.032 m,
  successes ~2.5 (4.5 by step 1500). Differences from the local run are sim/RNG noise (different GPU, 24 envs).

## 64-env verification (klone container, L40, 1500 steps each)
- Job 43277884: 64 envs, `expl_coef_block_size=64` (one SAPG block): minFtDist 0.065 m, meanLift 0.064 m, successes ~2.6 mean (5.0 at step 1500), lifted ~0.65.
- Job 43277885: 66 envs, block 11 (the 6 blocks the checkpoint was trained with; 64 is not divisible by 6): minFtDist 0.062 m, meanLift 0.073 m, successes ~2.8 mean
  (6.0 at step 1500), lifted ~0.7. Logs `logs/slurm/p2p_k64-43277884.out`, `p2p_k66-43277885.out` on klone.
- Consistent with the 24-env runs: fingertips ~6 cm from the object, objects lifted, goals hit repeatedly.

## Numeric observation comparison (reference env vs UWLab port)
- `scripts/play2perfect_ref/obs_dump.py` (+ `obs_compare.py`): both envs, 8 envs, `cfg.seed=42`, same scripted random actions (torch Generator seed 123, scale 0.5),
  dump policy (8x140) and critic (8x162) obs plus reward at steps 0/1/5/20/40/60. Run locally (5090); outputs `logs/obs_{ref,port}.npz`, `logs/obs_compare.txt`.
- Result: max|diff| = 0.0 for every tensor (policy, critic, reward) at every step. Sanity: data is non-trivial (all 1120 policy_0 entries non-zero, std 0.56,
  obs move 0.29 mean over 60 steps, envs differ by up to 4.3). So the port reproduces the reference env bit-for-bit on the same seed and reset.

## Follow-up (separate task, not part of this goal)
- Diff the reference env against our Franka+LEAP port (obs/reward/goal volume/reach pose/object spawn) to find why Franka runs do not learn.
