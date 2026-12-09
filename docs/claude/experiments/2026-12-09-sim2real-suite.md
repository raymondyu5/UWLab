# Sim-to-real proxy suite: flat RFS vs ICL-RFS (2026-12-09)

## What
These are realistic test shifts for the cube policies. They are composable conditions in `scripts/eval/eval_rfs_robustness.py`
(point-cloud artifacts are in `scripts/eval/pc_artifacts.py`).

The artifacts are applied to the sampled cloud before the clean/noisy split, so the CFM base and the actor both see them.

Point cloud:
- **camera view + occlusion (`pcview`):** one fixed camera at the sim fixed_camera eye. The cube's back half is removed, and so are
  cube points within 1.2 cm of the ray to the camera behind arm or hand points. On average about 24 of 72 cube points stay visible,
  and about 10–20% while the hand is at the cube.
- **dropout (`pcdrop_k`):** each cube point is kept with probability k.
- **outliers (`pcoutlier_f`):** a fraction f of all points is replaced by uniform points in the crop box.
- **calibration error (`pcoffset_m`):** the cube's points are shifted m metres in a random horizontal direction, fixed per
  meta-episode.
- **cloud latency (`pclag_k`):** the cloud is k control steps old.
- **camera rate (`pcstale_k`):** the cloud is refreshed every k control steps.

Dynamics (already supported): action delay, arm/hand PD gains, cube mass, friction.

Combined:
- mild: `pcview+pcdrop_0.5+pcoutlier_0.005+pcoffset_0.01+pclag_1+delay_1`
- hard: `pcview+pcdrop_0.5+pcoutlier_0.01+pcoffset_0.03+pclag_2+delay_1+armgain_0.7+mass_2.5`

## Run
`scripts/local/eval_sim2real.sh` ran locally, with the table pinned per meta-episode.
- Policies: flat RFS ckpt 150 (`GraspCube-JointAbs_0509_0950_e7765f`) and ICL-RFS trained with cube noise (clean-base
  distill+PPO ckpt 300, `RecurrentCube_ppo_from_distill_s0_local_1205_0315`).
- Every condition runs as 3-attempt meta-episodes (`--meta_all`) with the cube pinned and no synthetic cube noise.
- 600 meta-episodes per (policy, condition).
- Success is counted at any step of an attempt. "Any of 3" is the fraction of meta-episodes solved in at least one attempt;
  RFS also gets 3 tries, but they are independent.

Output: `logs/eval/sim2real/main/` (results.jsonl, traces, pcrec for 4 envs, `sim2real.png`, `sim2real.md`).

## Results
| condition | ICL-RFS att1 / att3 / any of 3 | RFS att1 / att3 / any of 3 |
|---|---|---|
| nominal (sim) | 0.83 / 0.87 / 0.96 | 0.76 / 0.73 / 0.82 |
| camera view + occlusion | 0.83 / 0.85 / 0.96 | 0.76 / 0.76 / 0.82 |
| 50% cube points dropped | 0.84 / 0.85 / 0.97 | 0.75 / 0.77 / 0.83 |
| 80% cube points dropped | 0.82 / 0.86 / 0.96 | 0.73 / 0.76 / 0.83 |
| 0.5% outliers | 0.74 / 0.81 / 0.92 | 0.60 / 0.61 / 0.77 |
| 2% outliers | 0.38 / 0.43 / 0.57 | 0.28 / 0.25 / 0.49 |
| 2 cm calibration offset | 0.79 / 0.83 / 0.96 | 0.71 / 0.71 / 0.82 |
| 4 cm calibration offset | 0.68 / 0.76 / 0.91 | 0.56 / 0.51 / 0.69 |
| 200 ms cloud latency | 0.83 / 0.88 / 0.97 | 0.77 / 0.77 / 0.83 |
| 3.3 Hz cloud rate | 0.84 / 0.87 / 0.96 | 0.75 / 0.77 / 0.82 |
| 100 ms action latency | 0.82 / 0.84 / 0.94 | 0.75 / 0.76 / 0.81 |
| 200 ms action latency | 0.78 / 0.79 / 0.93 | 0.76 / 0.74 / 0.81 |
| arm gains x0.5 | 0.81 / 0.85 / 0.97 | 0.77 / 0.77 / 0.83 |
| hand gains x0.5 | 0.84 / 0.86 / 0.97 | 0.75 / 0.76 / 0.82 |
| cube mass x3 | 0.82 / 0.86 / 0.96 | 0.75 / 0.72 / 0.84 |
| friction 0.2 | 0.79 / 0.81 / 0.95 | 0.74 / 0.72 / 0.81 |
| realistic (mild) | 0.68 / 0.78 / 0.89 | 0.60 / 0.61 / 0.75 |
| realistic (hard) | 0.54 / 0.64 / 0.77 | 0.44 / 0.45 / 0.65 |

- **ICL-RFS is better than RFS in every condition.** By attempt 1 it is ahead by 0.05–0.14, and by any of 3 by 0.08–0.22. It also
  improves from attempt 1 to attempt 3 in almost every condition; RFS stays flat.
- **Outliers are by far the worst artifact for both policies.** At 2% outliers (about 40 stray points), success is .38 → .43 for
  ICL-RFS and .28 for RFS. Even 0.5% costs RFS 0.16. A few far-away points probably move the PointNet max-pool features. A real
  pipeline would filter outliers (statistical removal, cube-mask erosion), or training could add outlier augmentation.
- **Calibration offset is the next worst, and the clearest case of in-context correction.**
  - At 4 cm: ICL-RFS goes .68 → .76 (any of 3: .91), while RFS goes .56 → .51 (any of 3: .69).
  - The feedback from attempt 1 lets ICL-RFS correct a systematic perception bias.
- **Barely matters for either policy:** camera view with occlusion, 50–80% dropout, cloud latency or slow camera rate, action
  latency up to 200 ms, gains ×0.5, mass ×3, friction 0.2. Each costs at most about 0.05. A partial, sparse, slightly
  stale cloud is not a problem.
- **Combined conditions:** mild gives ICL-RFS .68 → .78 (any of 3: .89) against RFS .60 (.75). Hard gives .54 → .64 (.77) against .44 (.65).
  Most of the combined drop comes from the outliers and the offset.

Caveat: the camera view is geometric (front-facing half plus ray occlusion by robot points), not a rendered depth image.
