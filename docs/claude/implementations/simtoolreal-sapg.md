# SimToolReal + SAPG (Franka+LEAP)

Port of simtoolreal (goal-pose tracking of procedural handle/head tools) trained with SAPG.

- Env: `source/uwlab_tasks/uwlab_tasks/direct/simtoolreal/` (task `UW-FrankaLeap-SimToolReal-Direct-v0`), thin `DirectRLEnv` + `utils/`.
- Algo: vendored SAPG rl_games fork `source/uwlab_rl/uwlab_rl/rl_games_sapg/` (imports renamed; only continuous A2C/SAPG kept). `glue.py` wraps the Lab env (`RlGamesVecEnvWrapper`) and registers it in the *vendored* registry (own vecenv class, since isaaclab_rl's looks up upstream rl_games).
- Train: `scripts/reinforcement_learning/rl_games_sapg/train.py` (hydra overrides, e.g. `env.scene.num_envs=24576 agent.params.config.expl_coef_block_size=4096`). Experiment dir must be `0_<timestamp>` (SAPG parses the leading int as policy idx).
- Debug: `debug_env.py` + `scripts/cluster/simtoolreal_debug_env.sbatch` (random actions, NaN report, joint limit dump).
- Sbatch: `simtoolreal_sapg_smoke.sbatch` (256 envs, 5 epochs), `simtoolreal_sapg_scale.sbatch` (24576 envs, 3 epochs), `simtoolreal_sapg.sbatch` (full, 48h).

## Franka+LEAP specifics / gotchas
- 23 DOF: arm = velocity-delta (7), hand = absolute (16); obs 119 (actor) / 140 (critic); 4 fingertips.
- `franka_right_leap_long_finger_sensor.usd` ships `panda_joint7` with +-FLT_MAX limits (and reset noise scales with the range) -> NaN obs. `reset_utils` forces +-2.8973 on it.
- `panda_hand_joint ... non existent prim` physicsschema errors are benign (also in older runs).
- URDF converter for objects needs `joint_drive=None`; `direct/__init__.py` is required for auto-registration.
- Startup at 24576 envs: ~14 min scene creation (600 URDF->USD) + ~7 min sim start.

## Untuned (guesses)
Robot base pose (-0.5,0,0.47), table, goal volume, palm/fingertip offsets (0), arm default pose (from grasp ARM_RESET). Check learning curves before trusting.
