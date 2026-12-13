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
- Job 623884 was meant to be the PPO stage, but submit.sh did not forward MODE/INIT (fixed), so it ran a second
  **300-rollout distillation** from ckpt 700 (same seed): `logs/rfs/RecurrentCubeSafety_dyn700_distill_s1_h200_623884`.
- PPO: tillicum 626625, init 623883 model_000150.zip -> `logs/rfs/RecurrentCubeSafety_dyn700_ppo_s1_h200_626625`.

## Distillation results (training rollouts, mean of last 10; success att1/att2/att3)
| run | all | a<.05 | .05-.1 | .1-.2 | .2-.5 | .5-1 | steps to success |
|---|---|---|---|---|---|---|---|
| rollout 1 (= ckpt 700 on noisy cloud) | .08 att1 | .84 | .42 | .07 | .02 | .00 | 50 |
| distill 150 (623883) | .76/.84/.87 | .86/.89/.89 | .83/.86/.89 | .79/.87/.88 | .76/.84/.87 | .74/.83/.86 | 57/49/47 |
| distill 300 (623884) | .84/.92/.94 | .94/.94/.95 | .91/.96/.96 | .88/.93/.94 | .83/.92/.94 | .82/.91/.93 | 57/47/44 |

- Nearly flat in a: the clean base carries the cube location (as in the earlier ICL runs), so high-noise numbers are
  not honest robustness.
- Clear cross-attempt gain (+8-10 points, ~10 fewer steps by attempt 3), much larger than the earlier ICL distill
  (0.32 -> 0.51). Training stats only; no held-out metacube eval yet.
- Safety stops: 2.8% (distill 150) / 2.4% (distill 300) of attempt ends over the last 10 rollouts, vs ~0.5% for the
  flat ckpt 700 at the end of its training.
