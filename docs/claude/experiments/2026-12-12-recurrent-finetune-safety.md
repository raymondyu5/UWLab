# Recurrent fine-tune (ASTEROID distill + recurrent PPO) of the dyn-rand + safety-stop ReFORM ckpt 700 (2026-12-12)

## Setup
- Teacher / init: `logs/rfs/PriorCube_reformppo_dynrand_uball_safetystop_s1_h200_614040/model_000700.zip`
  (flat ReFORM-PPO, uniform-ball base, safety stop + dyn rand; see 2026-12-10-sim2real-safety.md).
- Recipe as in 2026-12-07-recurrent-cube-icl-summary.md: 3-attempt meta-episodes, cube point-cloud noise a ~ U[0,1]
  per meta-episode with eps fixed per meta-episode, **clean base** (user choice), memory = proprio/action/reward.
  Stage 1: on-policy distillation (DAgger beta 0) 150 rollouts. Stage 2: recurrent PPO 300 rollouts from distill ckpt 150.
- **Safety stop and dyn rand kept on** (user choice). Arm gains, action delay, mass, friction drawn once per
  meta-episode (`randomize_arm_gain_delay` added to MetaEpisodeManager physics_terms in train.py).
- Safety stops cause partial resets, so envs leave lockstep and the wrapper skips warmup after auto-resets (as in the
  flat ckpt 700 training); attempts no longer have equal length.
- Config `configs/rl/arm_reform_ppo_joint_recurrent_cfg.yaml` (v8 recurrent + noise_map gauss_to_ball).
  Sbatch `scripts/cluster/tillicum/finetune_recurrent_safety.sbatch`.

## Runs
- Smoke (tillicum 623877, 256 envs, 2 rollouts): at a < 0.05 student = teacher (success 0.92, bc 0.005); pinned terms
  printed; stops fire. OK.
- Distill: tillicum 623883 -> `logs/rfs/RecurrentCubeSafety_dyn700_distill_s1_h200_623883`.
- PPO: tillicum 623884 (afterok 623883), init distill model_000150.zip -> `logs/rfs/RecurrentCubeSafety_dyn700_ppo_s1_h200_623884`.
