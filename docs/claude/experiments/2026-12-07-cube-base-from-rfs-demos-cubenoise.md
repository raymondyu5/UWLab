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

## Results
(pending)
