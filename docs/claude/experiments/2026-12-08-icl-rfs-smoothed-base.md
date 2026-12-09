# ICL-RFS on the context-smoothed cube base (2026-12-08)

## Why
The context-smoothed base (docs/claude/experiments/2026-12-07-cube-base-from-rfs-demos-cubenoise.md) holds about 0.1
success at every cube-noise level. The original base falls to about 0.03 by α ≥ 0.1. Question: does it make a better
foundation for ICL-RFS when the base sees the same noisy cloud as the actor? The comparison is the noisy-base ICL
row of docs/claude/experiments/2026-12-07-recurrent-cube-icl-summary.md (att1 0.52 mean, 0.12 at α ≥ 0.5).

## Setup
Same recipe and settings as the noisy-base ICL runs, seed 0, 4096 envs. Only the base changes, which also forces a new
teacher: flat ckpt 150's steering and residual were learned for the original base.
1. **flat**: flat RFS on the smoothed base. Clean cloud, `arm_rfs_joint_cfg.yaml`, 150 rollouts. Teacher = its
   ckpt 150 (`logs/rfs/GraspCube_flat_smoothed_s0`).
2. **distill**: on-policy distillation (β = 0) into the recurrent v8 student, 150 rollouts
   (`logs/rfs/RecurrentCube_smoothed_s0_noisybase_distill_beta0`).
3. **ppo**: recurrent PPO from the distilled ckpt 150, 300 rollouts
   (`logs/rfs/RecurrentCube_smoothed_s0_noisybase_ppo_from_distill`).

Noise and meta-episodes for stages 2 and 3:
- Meta-episodes of 3 attempts, cube pose pinned.
- Cube-point noise α ~ U[0,1] per meta-episode, `--fixed_noise`.
- No `--base_clean_pc`: the base sees the noisy cloud.

Script: `scripts/cluster/train_icl_smoothed.sbatch` (STAGE=flat|distill|ppo), chained on klone gpu-l40 with afterok.

## Jobs
- klone: flat 43929652 (time limit cut to 12 h to fit before the Dec 8 09:00 to Dec 9 09:00 maintenance),
  distill 43929653 and ppo 43929654 (afterok chain, 24 h each; they start after maintenance).

## Results
**flat (done, 6.3 h).** Periodic eval on a clean cloud with 4096 episodes; success last/ever:

| rollout | smoothed base | original base (for reference) |
|---|---|---|
| 0 | .075 / .10 | .022 |
| 50 | .16 / .21 | .15 |
| 100 | .37 / .43 | .52 |
| 150 | .55 / .65 | .71 |

At rollout 0 it starts higher, but it learns more slowly and ends below the original flat run. The ckpt 150 teacher is about 0.16 weaker.

**distill (running, rollout 109/150 as of Dec 8 21:45, about 2.6 min per rollout).** Training-rollout success with noisy α ~ U[0,1]:
- att1 stays flat at about 0.15–0.22. At α < 0.05 it is noisy, around 0.2–0.6.
- att2 rises from 0.19 to about 0.26, and att3 from 0.18 to about 0.32.
- So the memory is learning the attempt speedup during distillation.

The bc loss holds at about 0.01. PPO 43929654 is queued on afterok.

