# Play2Perfect Stage 1 (Play) on Franka+LEAP

Source: `/gscratch/weirdlab/will/explorations/play2perfect` on klone (`isaacsimenvs/tasks/play/`). Stage 2 (precise assembly) is not ported.

Key finding: Play2Perfect's Play env is SimToolReal's goal-pose tracking with a robot abstraction and a few opt-in extras, so the existing
SimToolReal port (`direct/simtoolreal/`, see `implementations/simtoolreal-sapg.md`) already implements it. No second env copy was made.

- Task `UW-FrankaLeap-Play2Perfect-Play-Direct-v0` (`direct/play2perfect/`): reuses `SimToolRealEnv`, cfg `Play2PerfectEnvCfg` = SimToolReal cfg +
  initial success tolerance 0.02 (Play.yaml) + lowered arm start pose. SAPG yaml: `agents/rl_games_sapg_cfg.yaml` (name `0_play2perfect_sapg`).
- Added to `direct/simtoolreal/` (all opt-in, defaults unchanged): `reset.use_goal_table_clearance` / `goal_table_clearance_m`
  (`utils/goal_table_clearance.py`, raises goal z so the object clears the table at the goal orientation), `reset.table_reset_xy`,
  `table_reset_xy_range_m`, `table_reset_yaw_range_deg`.
- Not ported: student camera/distillation, fixed-trajectory ablation, fixed start/goal pose debug hooks, Kuka/Flexiv RobotSpecs, `fingertip_distance_from_pad`.
- Low start pose: CEM (`search_arm_pose.py`, palm target z 0.66 and 0.72, jobs 43250700/43250706) both gave palm z ~0.77, fingers straight down,
  fingertips z 0.58-0.61 (thumb 0.73), 2-4 cm above objects at rest. q = (0.4955, 0.3251, -0.2187, -2.1869, -1.037, 1.4135, 0.4764).
  The fingertip floor (z>=0.58) in the cost stops the palm from going lower.
- Assets: Play objects are procedural URDFs generated at runtime and the table is a box primitive, so no asset copy from play2perfect was needed.
- sbatch: `scripts/cluster/play2perfect_{smoke,debug_env,sapg}.sbatch`, `play2perfect_search_arm_pose_{66,72}.sbatch`.
- Sync tip: `scripts/cluster/push.sh` checksums the whole tree and can take >10 min; rsync `source/uwlab_tasks/` and `scripts/cluster/` directly for quick iterations.
