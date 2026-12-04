# Cube RFS ckpt 150: point-cloud observation noise (2026-12-03)

Policy: `logs/rfs/GraspCube-JointAbs_0509_0950_e7765f/model_000150.zip` (user: use ckpt 150 for all cube tests). Nominal
dynamics (mass x U(1,2), friction U(0.3,0.6)). Ran locally, 512 envs x 8 trials = 4096 episodes, ~370 per noise level.

Noise: the `seg_pc` observation term (3 x 2048 xyz, env frame, already includes the env's +-2 cm uniform noise) is wrapped so
`x' = (1 - a) x + a * eps`, eps ~ N(0, I) in metres, redrawn every step; one a per episode (env i -> levels[i % 11]), set before
reset so the warmup / observation-history frames are noisy too. Verified: std of (x' - (1-a) x) equals a at every level.
For scale, the clean cloud's per-coordinate std is ~0.27 m. ckpt 150's actor sees only the PointNet embedding of this cloud plus
joint history (no privileged object state), and the CFM base policy reads the same cloud, so the noise reaches both.

Run: `eval_rfs_robustness.py --conditions pcnoise --num_envs 512 --num_trials 8 --record_pc 11` (default levels
0,0.005,0.01,0.02,0.03,0.05,0.075,0.1,0.2,0.5,1). Outputs: `logs/eval/cube_pcnoise/run/` (traces with per-episode `pc_alpha`,
`pcrec__*.npz` = clean + noisy clouds, cube pose, hand bodies for envs 0-10 in trial 0); report
`logs/eval/cube_pcnoise/report/{pc_noise.png,pc_noise_snapshots.png,viser_grid_step55.png,summary.md}`.

| a | success (end) | success any step | first-try | first-try / any-step | mean reaches |
|---|---|---|---|---|---|
| 0 | 0.713 | 0.798 | 0.734 | 0.92 | 1.06 |
| 0.005 | 0.702 | 0.774 | 0.710 | 0.92 | 1.12 |
| 0.01 | 0.707 | 0.782 | 0.707 | 0.91 | 1.12 |
| 0.02 | 0.649 | 0.755 | 0.691 | 0.92 | 1.13 |
| 0.03 | 0.564 | 0.668 | 0.559 | 0.84 | 1.28 |
| 0.05 | 0.332 | 0.471 | 0.364 | 0.77 | 1.47 |
| 0.075 | 0.054 | 0.177 | 0.141 | 0.80 | 0.96 |
| 0.1 | 0.011 | 0.101 | 0.090 | 0.89 | 0.61 |
| 0.2 | 0.000 | 0.024 | 0.016 | 0.67 | 0.49 |
| 0.5 | 0 | 0 | 0 | - | 0.14 |
| 1 | 0 | 0 | 0 | - | 0.03 |
95% CI half-width ~ +-4.5 pp at n = 370.

- Flat up to a = 0.01 (1 cm per-point noise), small drop at 0.02, collapse between 0.03 and 0.075, ~0 from 0.2.
- In the 0.03-0.05 band failures are retries (reaches per episode rise to 1.3-1.5, first-try share of successes 0.92 -> 0.77).
  From 0.075 up the hand mostly stops reaching the cube at all (reaches < 1): it goes to the wrong place. Side views
  (`pc_noise_snapshots.png`) show the fingertips closing ~0.3 m from the true cube at a = 0.1.
- End-of-episode success falls faster than any-step success at a >= 0.05: lifted cubes are not held to the end.

Viewer (both recordings, `recording` dropdown switches whole-cloud / cube-only; `--share` for a public 24 h link): `~/.venvs/viser/bin/python scripts/eval/viz_pc_noise_viser.py --rec logs/eval/cube_pcnoise/run/pcrec__model_000150__pcnoise.npz logs/eval/cube_pcnoise/run_cube/pcrec__model_000150__cubenoise.npz --port 8080 --share`
(viser 1.1.1 lives in its own venv `~/.venvs/viser`: installing it into `~/.venvs/uwlab` bumped websockets 12 -> 16, which
isaacsim-kernel pins, so it was removed there and websockets restored to 12.0). Grid of the 11 recorded rollouts (one per a),
synced timeline, noisy (orange) vs clean (grey) cloud, true cube + trail, palm/fingertips, target; `show` dropdown focuses one
tile. Static snapshots: `scripts/eval/plot_pc_noise_snapshots.py`.

## Cube points only (`--conditions cubenoise`, same levels, 4096 episodes; `logs/eval/cube_pcnoise/run_cube/`)
Only the cube's points are interpolated toward N(0, I); arm/hand points stay clean. Needed an opt-in label channel in
`CachedSamplePC` (`track_object_mask`, exposes `last_object_mask`; same points and RNG use, off by default). Verified: non-cube
points change by exactly 0, cube points get residual std = a, masked points lie within ~7 cm of the true cube centre. The cube is
only ~71 of the 2048 points (3.5%).

| a | any step: cube-only / whole | first-try: cube-only / whole | end: cube-only / whole | reaches: cube-only / whole |
|---|---|---|---|---|
| 0 | 0.80 / 0.80 | 0.73 / 0.73 | 0.72 / 0.71 | 1.09 / 1.06 |
| 0.02 | 0.79 / 0.76 | 0.72 / 0.69 | 0.75 / 0.65 | 1.09 / 1.13 |
| 0.03 | 0.73 / 0.67 | 0.64 / 0.56 | 0.65 / 0.56 | 1.24 / 1.28 |
| 0.05 | 0.60 / 0.47 | 0.48 / 0.36 | 0.49 / 0.33 | 1.53 / 1.47 |
| 0.075 | 0.37 / 0.18 | 0.23 / 0.14 | 0.21 / 0.05 | 1.83 / 0.96 |
| 0.1 | 0.21 / 0.10 | 0.14 / 0.09 | 0.08 / 0.01 | 1.58 / 0.61 |
| 0.2 | 0.07 / 0.02 | 0.05 / 0.02 | 0.01 / 0 | 0.66 / 0.49 |
| 0.5, 1 | 0 / 0 | 0 / 0 | 0 / 0 | 0.45, 0.10 / 0.14, 0.03 |

- Noising just the cube's 3.5% of points does most of the damage: the collapse happens at the same scale (0.03-0.1); clean
  arm/hand points only buy ~1.5x more tolerated noise (e.g. any-step 0.60 vs 0.47 at a = 0.05).
- Failure mode differs: with clean robot points the hand keeps reaching (1.5-1.8 reaches per episode at a = 0.05-0.1, retries)
  instead of stopping (whole-cloud noise: < 1 reach at a >= 0.075).
- Side views (`cube_noise_snapshots.png`): at a = 0.1 the noisy cube points are still centred on the true cube (x ~ 0.33) but the
  hand goes to x ~ 0.6 (typical spawn region): the policy needs a dense cube cluster, it does not use the centroid of a sparse one.
- Caveat on the interpolation: (1-a) x also shrinks coordinates toward the env origin (robot base) by a factor a (e.g. ~3 cm at
  a = 0.05 for x ~ 0.6), so part of the effect is a position bias, not pure noise. An additive x + a N(0, I) variant would
  separate the two.
