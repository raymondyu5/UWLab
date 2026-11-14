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

## Later additions (all committed locally)
- Measured LEAP pad/palm offsets from the robot USD (fingertip far-end centroid (-0.002, -0.047, 0.015), thumb (-0.002, -0.053, -0.014), palm centroid
  (0.015, 0.007, 0.075)); per-fingertip `fingertip_offset`; opt-in `reward.fingertip_distance_from_pad` (on for the Play2Perfect task).
- Scripts: `arm_track_test.py` (arm gain check), `scripted_grasp_test.py` (policy-free grasp check), `search_arm_pose_pocket.py` (pocket-targeted CEM).
- Start pose is now a side-on pose (`Play2PerfectRobotCfg.arm_default_pos`) from the pocket-targeted search; it replaces the fingers-down pose.

## Results
- Scale: full runs at 24576 envs, ~118k fps, no crashes. Debug/smoke clean (no non-finite obs).
- Learning: five variants (baseline, pad offsets, low spawn noise, faster arm via `arm_moving_average` 0.5, side-on start) all plateau at ~280-295 reward/step,
  lifting_rew ~200 (mostly a resting baseline, not batting), lift_bonus ~100, successes 0, all_goals_hit 0, by epoch ~500 (baseline checked to ~2700).
- Diagnostics: baseline/fast-arm policies drift away from the object (fingertip distance 0.18 -> 0.38, 0.19 -> 0.58 m); the side-on start holds at ~0.2-0.25 m
  without closing in. Arm gains are fine (80% tracking); the arm is slow by recipe (~0.15 rad/s). Scripted grasp: when an object is placed in the closed-hand
  pocket (6 cm from the palm origin) it is gripped and carried (~12/16 envs), so physics, friction, hand mapping and arm lift work.

## Open
- Validation step (fingertips approach the object, a learning agent) is NOT met. The remaining gap looks like exploration/reward: nothing rewards getting the
  palm to the pocket, and the policy never discovers approach-and-close.
- Untried: pocket-distance reward (reward shaping; the user rejected shaping earlier, so needs approval), longer training / more SAPG exploration, an
  object-in-hand curriculum, comparing against the Kuka+Sharpa SimToolReal curve at equal epochs.
- Two stray `p2p_rdiag` jobs (43254115, 43254154) are still pending on klone (cancel was denied). No training jobs are running.
- Syncing: `push.sh` is slow (full checksum); rsync `source/uwlab_tasks/` and `scripts/cluster/` directly for iterations.
