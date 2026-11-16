# Play2Perfect Stage 2: tight-insertion finetune from the released Kuka+Sharpa play checkpoint (2026-11-15)

## Port (UWLab task layout)
- Task `UW-KukaSharpa-Play2Perfect-TightInsertion-Direct-v0`: `source/uwlab_tasks/uwlab_tasks/direct/play2perfect_kuka_assembly/` (vendored reference
  `isaacsimenvs/tasks/precise_assembly` + a trimmed `evaluation/` with only the L-peg `tight_insertion` problem; imports the vendored play env/utils from
  `direct/play2perfect_kuka/`). `KukaSharpaAssemblyEnvCfg` bakes in `cfg/PreciseAssembly.yaml`. Assets: `assets/play2perfect/urdf/peg_in_hole/` (gitignored, rsynced).
- Numeric check vs the reference env (`scripts/play2perfect_ref/obs_dump.py --assembly`, 8 envs, seed 42, scripted actions, steps 0/1/5/20/40/60): policy (8x140),
  critic (8x162) and reward max|diff| = 0.0 everywhere; confirmed the dumps are the assembly task (differ from the play dumps by up to 4.7, logs show lpeg_matchedmass).
- `scripts/reinforcement_learning/rl_games_sapg/train.py` gained `--checkpoint_load_mode {resume,weights}`; finetune uses `weights` (fresh optimizer/rollout, model + critic weights).
- Use the SAPG agent cfg, not the PPO one the reference README shows: the released play ckpt has per-block `sigma` (6,29) and a (6,32) block embedding, so env count must be 6 x block.
- Local smoke (24 envs, 5 epochs, from the play ckpt): weights + critic load, epochs run.

## klone attempt (failed: quota)
- Job 43279099 (`scripts/cluster/play2perfect_kuka_tight_insertion.sbatch`, 24576 envs x block 4096, 48h) died at startup (exit 0:53, no log): weirdlab group fileset at 100% of files
  (17.0M). With permission I deleted ~79k old files in `UWLab_Docker/tmp` (claude-0, wandb, torchinductor cache, 148 finished-job dirs); other lab users refilled it within minutes
  (live: 16,991,649/17,000,000; 20/20 writes failed). Remaining large file counts are not scratch (venvs 96k, polaris 86k, UWLab 19k) and were not touched. The sbatch is validated
  except at scale; resubmit once quota is freed.

## Local run (5090)
- Probe (30 epochs, weights-only from the play ckpt): 1536 envs 72k fps (policy-inclusive), 11.8 GB GPU, host RAM min-available 5.7 GB; 3072 envs 112k fps, 13.5 GB GPU, host min-available 4.4 GB
  (31 GB host RAM is the limit; ~1.3 GB per extra 1536 envs, so 6144 was not tried).
- Real run: `NENV=3072 scripts/play2perfect_ref/finetune_local.sh` (6 blocks x 512, minibatch 12288), detached; log `logs/tight_insertion_local.log`,
  checkpoints `logs/rl_games_sapg/0_kuka_tight_insertion_sapg/<run>/nn/` (save every 3000 epochs, ~22 min each at ~0.44 s/epoch).
- Run dir: `logs/rl_games_sapg/0_kuka_tight_insertion_sapg/0_2026-11-15_19-38-47/` (nn/ checkpoints incl. periodic `last_*_ep_*` every 3000 epochs, summaries/ tensorboard). ~0.66 s/epoch, ~74k fps overall.

## Results (training curves, 3072 envs, ~4.9 h, epoch 23.6k; `scripts/cluster/simtoolreal_tb_summary.py`)
| epoch | rewards/step | episode successes (goals/episode) | all_goals_hit (full insertion) |
|---|---|---|---|
| ~60 | 544 | 0.51 | 0.8% |
| 2.2k | 892 | 0.80 | 1.6% |
| 5.9k | 934 | 0.82 | 1.3% |
| 8.5k | 1084 | 0.87 | 4.4% |
| 10.6k | 1976 | 1.03 | 20.4% |
| 12.7k | 3512 | 1.31 | 45.4% |
| 14.9k | 4569 | 1.46 | 62.4% |
| 17.0k | 5036 | 1.54 | 69.6% |
| 19.2k | 5590 | 1.64 | 79.4% |
| 21.4k | 5808 | 1.68 | 83.6% |
| 23.6k | 5826 | 1.65 | 82.2% |
- Plateaued at ~82-84% full insertion (both goals: pre-insert and final, tolerance 0.01 m scaled) after a ~8k-epoch flat period (all_goals_hit 1-2%) then a rapid rise between epochs ~8k and ~19k.
- Caveats: `all_goals_hit` is the env's training-time success flag (stochastic policy, training randomization), not a separate deterministic eval; no eval against the released tight_insertion assembly checkpoint yet.

## Follow-up (2026-11-16): stop, deterministic eval, video
- Stopped the local run after epoch ~48,000 (plateau ~84-85% all_goals_hit, rewards/step ~5.9k). Curve: logs/plots/tight_insertion_curve.png. Checkpoint: `.../nn/last_0_kuka_tight_insertion_sapg_ep_48000_rew_5996.126.pth`.
- Deterministic eval (192 envs, 1500 steps, `play_ckpt_diag.py --deterministic`): all_goals_hit ~0.82-0.86 from step 500 on (matches training); mean successes ~0.2/step.
- Video: `play_ckpt_diag.py --video` now records with a TiledCamera into logs/play_ckpt_videos/<dir>/rollout.mp4 (env 0). The old RecordVideo/replicator crash ("Unable to write from unknown dtype") was numpy 2.x vs the omni.graph binaries (built for numpy 1): run with numpy 1.26.4 on PYTHONPATH (`~/research/play2perfect_ref/np1`, installed via `uv pip install --target`), venv untouched.
- Run long jobs via `systemd-run --user -p MemoryMax=22G -p MemorySwapMax=0 ...`: a host OOM earlier killed the terminal (job shared its cgroup) and the Claude session.
