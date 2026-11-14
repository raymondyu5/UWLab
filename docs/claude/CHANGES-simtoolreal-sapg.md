# SimToolReal + SAPG on Franka+LEAP: summary of changes

Goal: reproduce simtoolreal's training run (goal-pose tracking of procedurally generated handle/head tools,
rl_games SAPG, 24576 envs, expl block 4096) in UWLab with the Franka+LEAP robot. All commits are local and
unpushed. Status: the env builds and trains end to end at scale, but the agent does **not** learn the task (see
Results). Details: `implementations/simtoolreal-sapg.md`, `experiments/2026-11-12-simtoolreal-sapg-bringup.md`.

## What was added
- `source/uwlab_rl/uwlab_rl/rl_games_sapg/`: vendored SAPG rl_games fork (renamed package, pruned to the continuous
  A2C/SAPG path). `glue.py` adds `EnvStatsAlgoObserver`, `MultiObserver`, `register_rlgames_env` and a local vecenv
  class (the isaaclab one resolves the upstream registry) with no-op `set_train_info`/env-state hooks.
- `source/uwlab_tasks/uwlab_tasks/direct/__init__.py`: package marker so `import_packages` registers direct envs.
- `source/uwlab_tasks/uwlab_tasks/direct/simtoolreal/`: the task `UW-FrankaLeap-SimToolReal-Direct-v0`
  (`simtoolreal_env.py`, `simtoolreal_env_cfg.py`, `agents/rl_games_sapg_cfg.yaml`, `utils/*`). 23 DOF (7 arm
  velocity-delta + 16 hand absolute), 4 fingertips, palm `palm_lower`, 119 actor / 140 critic obs, 600-step
  episodes, 600 procedurally generated URDF objects via `MultiUsdFileCfg`. Reward terms, goal-tolerance curriculum
  and domain randomization follow the source.
- `scripts/reinforcement_learning/rl_games_sapg/`: `train.py` (experiment dir is prefixed `0_` because SAPG parses a
  leading int), plus diagnostics `debug_env.py`, `search_arm_pose.py` (CEM start-pose search), `rollout_diag.py`.
- `scripts/cluster/`: sbatch files for smoke, scale, full runs (`simtoolreal_sapg*.sbatch`, v1/v2/v3), debug, pose
  search (`..._search_arm_pose.sbatch`, `..._low.sbatch`), rollout diag, and `simtoolreal_tb_summary.py`.

## Fixes made while bringing it up
- Task registration needed `direct/__init__.py`.
- URDF to USD for jointless objects needs `UrdfConverterCfg.joint_drive=None`.
- Franka USD ships `panda_joint7` with +/-FLT_MAX limits, which gave NaN actions. Limits are forced to +/-2.8973 in
  `utils/reset_utils.py` and the joint-position normalization denominator is clamped (`utils/obs_utils.py`).
- Arm start pose changed to a CEM-found fingers-down pose; `table_object_z_offset` 0.25 -> 0.18 so objects spawn
  resting on the table (the old spawn height made the lift and fingertip reward baselines a dead zone).

## Results
- Scale: about 100k fps at 24576 envs, startup about 21 min.
- v1/v2 plateaued at lifting_rew ~9, lift_bonus ~30, successes ~0.001.
- v3 (spawn fix): lifting_rew ~210, lift_bonus ~100, rewards/step ~305 by ~760 epochs and flat to ~3,700 epochs;
  successes ~0, all_goals_hit 0. Rollout diagnostic on the v3 checkpoint: the fingertips never approach the object
  (mean distance grows 0.23 -> 0.49 m), max lift reaches 0.48 m while fingertips stay >10 cm away, so the lift
  reward is obtained by batting the object, not grasping it. The palm starts ~0.33 m above the object.

## Tried and removed
- An optional fingertip-proximity gate on the lift reward (anti-batting) was added and then reverted at the user's
  request (reward shaping is not the direction). v4a/v4b were never submitted. Commits 47a5304 and 2ae975b.

## Not done / open
- Palm and fingertip offsets are still (0, 0, 0), uncalibrated for LEAP.
- Lower-palm start pose: the pose search (palm target z=0.78) was submitted but cancelled before it ran.
- Arm gains vs velocity-delta control, and LEAP grasp physics (friction, contact offsets), are unchecked.
- Container logs show `panda_hand_joint ... points to a non existent prim` errors from the Franka+LEAP USD; not
  investigated.
- All jobs (v3 43205003 and the pose search 43248839) were cancelled; v3's checkpoint is on klone under
  `logs/rl_games_sapg/0_simtoolreal_sapg/0_2026-11-12_21-58-55/nn/`.
