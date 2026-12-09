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


**PPO done (job 43929654, 300 rollouts). Metacube eval** (local, table pinned, base sees the noisy cloud, 1200 meta-episodes,
`logs/eval/recurrent_cube/smoothed/`). It is compared with the noisy-base ICL on the original base, re-evaluated with the same code
(`logs/eval/recurrent_cube/pinned/noisybase/`). Columns: success on attempts 1/2/3, mean steps to success, and the paired steps change
from attempt 1 to attempt 3.

| α | original base: succ | steps | Δ3 | smoothed base: succ | steps | Δ3 |
|---|---|---|---|---|---|---|
| ≤ .05 | .80/.78/.78 | 48/43/46 | −3.6 | .58/.57/.56 | 60/50/48 | −15.3 |
| .075–.3 | .61/.60/.60 | 51/48/49 | −4.3 | .57/.59/.61 | 61/49/49 | −15.3 |
| ≥ .5 | .13/.18/.17 | 66/55/53 | −13.4 | .25/.34/.35 | 77/52/53 | −33.2 |
| all | .52/.53/.53 | 51/46/48 | −4.5±1.2 | .47/.51/.52 | 63/50/49 | −17.9±1.4 |

The smoothed-base distill ckpt 150 reaches 0.25/0.24/0.23 overall, so PPO roughly doubles it.

Takeaways:
- **Speedup across attempts is about 4× larger** with the smoothed base. After attempt 1, it is as fast as the original-base
  policy.
- **About 2× the success at high α.** For α ≥ .5, success is .25 → .35 against .13 → .17.
- **Worse at low α** (.58 against .80). This is inherited from the weaker flat teacher (.55 against .71 clean). Overall
  success is about even by attempt 3.
- **Attempt 1 is slow** (about 63 steps). The base hesitates when it cannot trust the cloud.
- **For reference, the clean-base ICL** (base sees the clean cloud, which leaks the cube's location) reaches
  .78/.84/.84 overall with the same eval.

Plot: `logs/eval/recurrent_cube/smoothed/attempt_improvement_smoothed_vs_orig.png`.
