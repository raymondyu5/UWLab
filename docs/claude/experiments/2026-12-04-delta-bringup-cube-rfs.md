# Delta (NCSA) bring-up: cube RFS eval + training (2026-12-04)

Setup in docs/claude/info/delta.md (`CLUSTER=delta`, scripts in `scripts/cluster/delta/`). Image, overlay and
`home/` copied from Tillicum (md5 match). `--fakeroot` works on Delta without a subuid entry (root-mapped namespace).

- Eval, job 24991970 (`delta/eval_cube_rfs.sbatch`, 1 A40, 3 min 25 s, billing 0.5 GPU-hr/hr):
  `GraspCube-JointAbs_0509_0950_e7765f/model_000150.zip`, 64 envs x random_5_trials: success_rate **0.681**
  (218/320), success_ever 0.734. Tillicum H200 0.688 / klone L40 0.703: same within noise. Warp video renders on A40.
  Results: `logs/eval/cube_rfs_delta/eval/step_0000000000/` on Delta.
- Training, job 24992016 (`delta/train_rfs_cube.sbatch`, flat RFS, 4096 envs, 1 A40, 2 h limit as a bring-up test).
  Runs on gpub066: step-0 eval 2.4% success (untrained PPO head), then rollout 1: 200 steps x 4096 envs in 163.5 s
  (5010 env-steps/s) + 16.4 s PPO update, so ~3 min per rollout and ~38 rollouts in 2 h. Run dir
  `logs/rfs/RFSCube_flat_s1_delta_24992016/` on Delta. Cancelled by request after 29.7 min (bring-up only). 150 rollouts would take ~7.5 h on an A40 (~3.8 GPU-hr).
