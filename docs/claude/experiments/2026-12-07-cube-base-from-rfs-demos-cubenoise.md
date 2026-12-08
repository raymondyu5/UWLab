# Cube CFM base retrained on RFS demos, with interpolated cube-point noise (2026-12-07)

## Why
The original cube base (`bc_cfm_pcd_cube_base70_retry40_0508_absjoint_h16_hist4_extnoise_fast`) was trained on
`/gscratch/weirdlab/raymond/05_08/{base_cube_70,retry_cube_40}`, which no longer exist on klone (searched Raymond's
and Will's gscratch, uwlab_docker/data_storage, scrubbed). So: new demos from RFS ckpt 150, then a base trained
with the same point-cloud noise model as the ICL experiments.

## Demos
- `scripts/imitation_learning/collect_rfs_demos.py` (commit 27f94ce): RFS ckpt 150 (`logs/rfs/GraspCube-JointAbs_0509_0950_e7765f/model_000150.zip`)
  on the original base, RL_MODE, default env randomization (mass/friction events on), stochastic actions, clean cloud.
  128 envs, lockstep 123-step episodes; keep envs with `is_success` at the last step.
- Kept 100 of 256 rollouts (2 trials: success at last step 0.70 / 0.72, success ever 0.77). 281 MB.
- `logs/demos/cube_rfs150_100/` (local and klone). Keys: seg_pc (T,2048,3), seg_pc_objmask (T,2048) (about 72 cube
  points per frame), arm/hand_joint_pos, arm_joint_pos_target (7), hand_action (16) (the env action = base + residual),
  is_success, cube_pos. Stats: `collect_stats.json`.

## Training
- `ZarrDataset(cube_noise_alpha=[lo, hi])`: per sample a ~ U[lo, hi]; the cube's points in every frame become
  (1 - a) x + a N(0, I), the same model as the RL / metacube evals (cube only, fresh eps). The mask rides
  as a 4th point channel through the sampler (downsample, extrinsic noise on xyz) and is dropped before the PointNet.
  Checked: a=1 replaces all 76 cube points of a frame and none of the 1972 robot points; a=0 is the identity.
- Everything else matches the original base: `train_cfm_pcd_absjoint_h16_hist4_fast`, noise_extrinsic, 1000 epochs.
- `scripts/cluster/train_cfm_cube_noisy.sbatch`, klone job 43920179 ->
  `logs/base/bc_cfm_pcd_cube_rfs150demos100_cubenoise01_absjoint_h16_hist4_extnoise_fast` (wandb off).
- BC training cannot run in the local venv (numba needs numpy <= 1.26).

(The user calls this recipe **context-smoothed pretraining**.)

## Results
### Training (job 43920179, 1000 epochs, 68 min on one L40, exit 0)
- train_loss 1.24 -> 0.028 (final).
- val_mse bottoms around 0.0025 at epochs 280-440, then rises slowly to about 0.0028 (mild overfit on 100 demos).
- best.ckpt (selected by val_mse, about epoch 440) is what `cfm_loading` picks by default, same as the original base.
  latest.ckpt is also kept.
- Both checkpoints are pulled to the local `logs/base/...`.

### Cube-noise robustness, base only (pending)
- `eval_rfs_robustness.py --policies base --conditions cubenoise`, levels 0,.05,.1,.2,.3,.5,.75,1, 512 envs x 2 trials
  (128 episodes per level).
- Original base: `configs/eval/cube_grasp_rfs_joint_abs.yaml`. Smoothed base: `configs/eval/cube_grasp_base_smoothed.yaml`.
- Output: `logs/eval/smoothed_base/{orig,smoothed}`.
