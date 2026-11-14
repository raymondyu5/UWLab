# Play2Perfect Stage 1 (Play) on Franka+LEAP: summary of changes

Goal: port Play2Perfect's Stage 1 play env (`/gscratch/weirdlab/will/explorations/play2perfect`, `isaacsimenvs/tasks/play/`) to Franka+LEAP.
Stage 2 (precise assembly) was out of scope. All commits are local and unpushed. Status: the env builds and trains at 24576 envs, but the agent does
**not** learn the task (see Results). Details: `implementations/play2perfect.md`, `experiments/2026-11-14-play2perfect-play-bringup.md`.

## What was added
- Play2Perfect's Play env is SimToolReal's goal-pose task plus a robot abstraction and opt-in extras, so the existing SimToolReal port
  (`CHANGES-simtoolreal-sapg.md`) already covers it. No second env copy.
- `direct/simtoolreal/`: opt-in `reset.use_goal_table_clearance` / `goal_table_clearance_m` (`utils/goal_table_clearance.py`),
  `reset.table_reset_xy`, `table_reset_xy_range_m`, `table_reset_yaw_range_deg`. Defaults leave SimToolReal unchanged.
- `direct/play2perfect/`: task `UW-FrankaLeap-Play2Perfect-Play-Direct-v0`, reusing `SimToolRealEnv`; cfg sets initial success tolerance 0.02 and a lowered arm
  start pose; own SAPG yaml (`0_play2perfect_sapg`).
- `scripts/cluster/`: `play2perfect_{smoke,debug_env,sapg,rollout_diag}.sbatch`, `play2perfect_search_arm_pose_{66,72}.sbatch`.
- Not ported: student camera/distillation, fixed-trajectory ablation, Kuka/Flexiv RobotSpecs, `fingertip_distance_from_pad`.
- Assets: none copied; tools are procedural URDFs generated at runtime and the table is a box.

## Results
- Pose search (jobs 43250700/43250706): both converge to palm z ~0.77, fingers down, fingertip body z 0.58-0.61 (thumb 0.73).
- Debug (64 envs) and smoke (256 envs, 5 epochs) clean, no non-finite obs.
- Scale: the full run (job 43251083, 24576 envs, expl block 4096) is the scale test: ~118k fps, no OOM or crashes (epoch ~2700 at 3 h).
- Learning: rewards/step flat at ~285 from epoch ~140, successes 0 (same plateau as SimToolReal v3).
- rollout_diag (epoch 1135, run locally, 24 envs): fingertips do not approach the object (mean distance 0.18 -> 0.38 m, palm rises 0.80 -> 0.91);
  max lift is mostly <0.2 m while the closest fingertip distance is 0.07-0.27 m, i.e. batting, not grasping.
  The pose search's "fingertips near the table" is a height statement only; the real start distance is ~0.18 m (xy spawn noise, zero pad offsets).

## Open
- Validation step (fingertips approach the object) is NOT met. Not changed further pending the user's decision; no reward gating.
- Candidates: LEAP palm/fingertip pad offsets, object xy spawn vs hand, LEAP friction/contact offsets, arm gains vs velocity-delta control.
- Job 43251083 is still running on klone (48 h limit); checkpoints under
  `logs/rl_games_sapg/0_play2perfect_sapg/0_2026-11-14_09-27-21/nn/`.
- Syncing: `push.sh` is slow (full checksum); rsync `source/uwlab_tasks/` and `scripts/cluster/` directly for iterations.
