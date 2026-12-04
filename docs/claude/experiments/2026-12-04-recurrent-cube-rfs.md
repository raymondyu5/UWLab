# Recurrent cube RFS on meta-episodes with cube point-cloud noise (2026-12-03/04)

Design and code: docs/claude/implementations/recurrent-rfs.md. Base: flat cube RFS ckpt 150
(`logs/rfs/GraspCube-JointAbs_0509_0950_e7765f/model_000150.zip`). Training: 4096 envs, meta-episode = 3 attempts with
the same cube pose and cube-only noise a ~ U[0,1], gamma 0.995, critic warm-up 10 updates.

## Runs
| run | where | init of memory path | status |
|---|---|---|---|
| `RecurrentCube_meta3_noise0-1_local_1203_2129` (v3) | local 5090 | h_proj random, gate 0 | stopped at rollout ~153; actor gate stayed ~0, LSTM weights unchanged -> **no-memory control** (flat policy fine-tuned on noise) |
| `RecurrentCube_v4_meta3_noise0-1_local_1204_0123` (v4) | local 5090 | h_proj 0, gate 1 (ControlNet) | running, ~90 s/rollout; log `logs/recurrent_rfs/<run>.log` |
| `RecurrentCube_meta3_noise0-1_h200_565152` (v4) | Tillicum H200, job 565152 | v4 | queued |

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

## Next
- v4: check at model_000050 that h_proj_actor / lstm_actor moved; metacube-eval v4 checkpoints against this v3 control
  and flat ckpt 150 (`scripts/cluster/tillicum/eval_recurrent_meta.sbatch` on gpu-h200-mig).
- Add the equal-length (128-step) attempt metric to analyze_rfs_robustness.py.
