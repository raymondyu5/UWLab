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
- Results: see below (to be filled in as the run progresses).
