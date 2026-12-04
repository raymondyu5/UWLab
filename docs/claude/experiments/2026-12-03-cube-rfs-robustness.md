# Cube RFS policies: success, first-try success, dynamics perturbations (2026-12-03)

Policies: GraspCube RFS run `logs/rfs/GraspCube-JointAbs_0509_0950_e7765f` (checkpoints 50..700, residual + noise PPO on the
`bc_cfm_pcd_cube_base70_retry40_0508` CFM) and the base CFM alone (zero residual, N(0, I) noise). Task
`UW-FrankaLeap-GraspCube-JointAbs-v0`. Ran locally (RTX 5090), 512 envs x 2 trials = **1024 episodes per cell**, seed 1, stochastic PPO actions
(same as `play_rfs_wrapper.py`).

Code: `scripts/eval/eval_rfs_robustness.py` (one Isaac process, policies x conditions), `scripts/eval/robustness_metrics.py`
(metrics from per-step traces), `scripts/eval/analyze_rfs_robustness.py` (tables/plots). Outputs (gitignored):
`logs/eval/cube_robustness/{ckpt_sweep,perturb}/traces__<policy>__<cond>.npz` + `results.jsonl`, report in
`logs/eval/cube_robustness/report/{summary.md,summary.json,ckpt_sweep.png,perturbations_success.png,perturbations_first_try.png}`.

## Metric definitions
- success: cube within 15 cm of the target (0.55, 0, 0.35) at the end of the episode; success_ever: at any step.
- **first_try**: success_ever with exactly one reach and no drop before the first success. A reach starts when the mean
  fingertip-to-cube distance < 0.12 m and ends when it is > 0.20 m while the cube is not lifted (> 3 cm), i.e. the hand backed
  off without the cube. Calibrated on ckpt 150 traces: hand starts ~0.37 m away, holds the cube at ~0.06 m, first contact median
  0.065 m; failed reaches dip to 0.08-0.13 m and back off to > 0.25 m. `palm_lower`'s origin is 0.11-0.15 m from a held cube,
  so it is not usable. Sensitivity (ckpt 150): reach_near 0.10/0.12/0.15 -> first_try 0.77/0.75/0.72; reach_far 0.16-0.25 changes nothing.
- Mid-episode resets: the training env (`params/env.yaml`) and live env have no interval events, only `time_out`. Guard: episodes
  are excluded from the step the env episode counter goes backwards, or a cube resting on the table (3 steps) with fingertips
  > 15 cm away moves > 5 cm in one step. 0 episodes flagged in all runs. A first, cruder jump rule (>10 cm/step while z < 2 cm)
  fired on dropped cubes bouncing on landing (verified in traces: continuous trajectories), so it was replaced.
- End-of-episode success < success_ever is mostly real late drops (cube released while held, falls and rolls), not resets.

## Checkpoint sweep (nominal dynamics; training mass x U(1,2), friction U(0.3,0.6))
| policy | success | success_ever | first_try | first_try / success_ever | mean reaches | steps to success |
|---|---|---|---|---|---|---|
| base CFM | 0.088 | 0.148 | 0.136 | 0.91 | 0.83 | 51.7 |
| 50 | 0.167 | 0.250 | 0.206 | 0.82 | 1.22 | 52.8 |
| 100 | 0.539 | 0.655 | 0.597 | 0.91 | 1.09 | 47.9 |
| **150** (current) | 0.727 | 0.790 | 0.736 | 0.93 | 1.09 | 47.5 |
| 200 | 0.797 | 0.850 | 0.797 | 0.94 | 1.14 | 43.9 |
| 300 | 0.875 | 0.937 | 0.888 | 0.95 | 1.15 | 40.8 |
| 400 | 0.945 | 0.986 | 0.941 | 0.95 | 1.10 | 36.1 |
| 500 | 0.951 | 0.990 | 0.956 | 0.97 | 1.09 | 31.3 |
| 550 | 0.968 | 0.999 | 0.973 | 0.97 | 1.06 | 28.7 |
| **600** | 0.980 | 1.000 | **0.983** | 0.98 | 1.04 | 26.8 |
| 650 | **0.988** | 1.000 | 0.973 | 0.97 | 1.05 | 25.6 |
| 700 | 0.956 | 0.997 | 0.940 | 0.94 | 1.11 | 24.1 |
95% CI half-width at n=1024 is <= 3.1 pp. Training keeps improving through ~600-650; the ckpt 150 chosen on 10-30 is far from the best.

## Perturbation sweep (ckpt 150, ckpt 600, base; success / first_try)
| condition | ckpt 150 | ckpt 600 | base |
|---|---|---|---|
| nominal | 0.72 / 0.73 | 0.98 / 0.98 | 0.09 / 0.14 |
| mass x0.5 (below train) | 0.58 / 0.67 | 0.91 / 0.95 | 0.07 / 0.12 |
| mass x3 | 0.59 / 0.71 | 0.89 / 0.95 | 0.05 / 0.09 |
| mass x5 (1 kg) | 0.33 / 0.55 | 0.22 / 0.68 | 0.03 / 0.07 |
| friction 0.1 | 0.55 / 0.66 | 0.93 / 0.96 | 0.05 / 0.10 |
| friction 1.0 | 0.77 / 0.74 | 0.99 / 0.98 | 0.13 / 0.17 |
| arm gains x0.5 / x1.5 | 0.73 / 0.68 succ | 0.96 / 0.97 succ (first_try 0.92 at x0.5) | ~0.09 |
| hand gains x0.5 | 0.65 / 0.71 | 0.96 / 0.98 | 0.08 / 0.13 |
| delay 1 / 2 / 3 steps | 0.72 / 0.69 / 0.66 succ | 0.97 / 0.95 / 0.93 succ | ~0.09 |
| push 0.5 x weight | 0.70 / 0.72 | 0.98 / 0.97 | 0.08 / 0.13 |
| push 1 x weight | 0.60 / 0.62 | 0.91 / 0.87 | 0.06 / 0.11 |
Full tables: `logs/eval/cube_robustness/report/summary.md`.

Takeaways
- Both RFS checkpoints degrade gracefully on friction, arm/hand gains and latency (<= 7 pp for ckpt 600 across the tested range).
- Heaviest failure mode is cube mass: at 5x (1 kg) ckpt 600 still lifts (success_ever 0.91) but cannot hold it (end success 0.22;
  hand effort limit is 0.95 Nm); it also needs more reaches (1.9 mean). Light cubes (0.5x) mostly cost end-of-episode holding
  (ckpt 600: success_ever 0.99 -> end 0.91), not grasping.
- 1x-weight random pushes are the second-worst (ckpt 600: success -7 pp, first_try -11 pp).
- Failures are mostly retries: for ckpt 600, 98% of successes are first-reach; under mass x5 only 75%.

Videos: local RTX rendering of this env's cameras fails (`LdrColorSD` missing in omni.syntheticdata, both Camera and
TiledCamera, also with rendering_mode=balanced), so `--video` is being tested on klone (job 43794169, `rob_video_smoke`, 8 envs,
ckpt 150 nominal -> `logs/eval/cube_robustness/video_smoke/videos/`).
