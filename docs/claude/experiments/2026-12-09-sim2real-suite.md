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

### Steps to success, attempt 1 → 3 (`sim2real_steps.png`, `--metric steps`)

| condition | ICL-RFS steps att1 / att3 / paired Δ | RFS steps att1 / att3 / paired Δ |
|---|---|---|
| nominal (sim) | 48 / 42 / -6.6±1.1 | 50 / 49 / -0.4±0.9 |
| camera view + occlusion | 47 / 42 / -5.1±1.1 | 51 / 50 / -1.2±0.9 |
| 50% cube points dropped | 47 / 40 / -6.2±1.0 | 49 / 51 / +1.8±1.0 |
| 80% cube points dropped | 49 / 41 / -7.9±1.0 | 50 / 49 / -0.6±0.9 |
| 0.5% outliers | 52 / 43 / -9.8±1.2 | 57 / 58 / +1.8±1.8 |
| 2% outliers | 61 / 51 / -12.6±2.5 | 68 / 65 / -1.2±3.9 |
| 2 cm calibration offset | 48 / 43 / -4.9±1.2 | 52 / 51 / -1.3±1.1 |
| 4 cm calibration offset | 50 / 43 / -6.6±1.4 | 54 / 52 / -0.4±1.3 |
| 200 ms cloud latency | 47 / 43 / -5.5±1.0 | 48 / 48 / +0.1±0.7 |
| 3.3 Hz cloud rate | 49 / 42 / -7.8±1.1 | 48 / 49 / -0.1±0.7 |
| 100 ms action latency | 50 / 44 / -6.7±1.0 | 50 / 50 / -0.3±0.7 |
| 200 ms action latency | 52 / 47 / -7.0±1.0 | 55 / 55 / +1.0±0.8 |
| arm gains x0.5 | 47 / 43 / -5.5±1.0 | 49 / 49 / +0.2±0.6 |
| hand gains x0.5 | 47 / 42 / -5.2±1.0 | 50 / 52 / +1.2±1.0 |
| cube mass x3 | 48 / 42 / -7.6±1.1 | 52 / 52 / +0.0±1.1 |
| friction 0.2 | 48 / 43 / -5.0±1.2 | 50 / 50 / -0.1±1.0 |
| realistic (mild) | 54 / 46 / -9.7±1.3 | 59 / 59 / +1.2±1.6 |
| realistic (hard) | 61 / 50 / -11.4±1.7 | 65 / 62 / -4.0±2.4 |

- ICL-RFS gets 5–13 steps faster from attempt 1 to attempt 3 in every condition (paired). The gain is largest where attempt 1 is hardest: outliers −10 to −13, the combined conditions −10 to −11. RFS stays flat (within about ±2, except −4±2 in the hard combined condition).

## No-noise ICL ablation on the same suite (`logs/eval/sim2real/nonoise/`; three-policy plots in `logs/eval/sim2real/combined/sim2real3{,_steps}.png`)

| condition | ICL (noise-trained) att1 / att3 / any of 3 | ICL (no noise) att1 / att3 / any of 3 | RFS att1 / att3 / any of 3 |
|---|---|---|---|
| no shift | 0.83 / 0.87 / 0.96 | 0.97 / 0.98 / 0.99 | 0.76 / 0.73 / 0.82 |
| camera view + occlusion | 0.83 / 0.85 / 0.96 | 0.98 / 0.98 / 1.00 | 0.76 / 0.76 / 0.82 |
| 50% cube points dropped | 0.84 / 0.85 / 0.97 | 0.97 / 0.98 / 1.00 | 0.75 / 0.77 / 0.83 |
| 80% cube points dropped | 0.82 / 0.86 / 0.96 | 0.97 / 0.97 / 1.00 | 0.73 / 0.76 / 0.83 |
| 0.5% outliers | 0.74 / 0.81 / 0.92 | 0.83 / 0.87 / 0.97 | 0.60 / 0.61 / 0.77 |
| 2% outliers | 0.38 / 0.43 / 0.57 | 0.39 / 0.45 / 0.67 | 0.28 / 0.25 / 0.49 |
| 2 cm calibration offset | 0.79 / 0.83 / 0.96 | 0.95 / 0.93 / 1.00 | 0.71 / 0.71 / 0.82 |
| 4 cm calibration offset | 0.68 / 0.76 / 0.91 | 0.79 / 0.76 / 0.94 | 0.56 / 0.51 / 0.69 |
| 200 ms cloud latency | 0.83 / 0.88 / 0.97 | 0.97 / 0.97 / 1.00 | 0.77 / 0.77 / 0.83 |
| 3.3 Hz cloud rate | 0.84 / 0.87 / 0.96 | 0.98 / 0.98 / 1.00 | 0.75 / 0.77 / 0.82 |
| 100 ms action latency | 0.82 / 0.84 / 0.94 | 0.98 / 0.97 / 1.00 | 0.75 / 0.76 / 0.81 |
| 200 ms action latency | 0.78 / 0.79 / 0.93 | 0.97 / 0.96 / 0.99 | 0.76 / 0.74 / 0.81 |
| arm gains x0.5 | 0.81 / 0.85 / 0.97 | 0.97 / 0.98 / 0.99 | 0.77 / 0.77 / 0.83 |
| hand gains x0.5 | 0.84 / 0.86 / 0.97 | 0.98 / 0.98 / 1.00 | 0.75 / 0.76 / 0.82 |
| cube mass x3 | 0.82 / 0.86 / 0.96 | 0.96 / 0.97 / 0.99 | 0.75 / 0.72 / 0.84 |
| friction 0.2 | 0.79 / 0.81 / 0.95 | 0.98 / 0.97 / 0.99 | 0.74 / 0.72 / 0.81 |
| realistic (mild) | 0.68 / 0.78 / 0.89 | 0.85 / 0.88 / 0.96 | 0.60 / 0.61 / 0.75 |
| realistic (hard) | 0.54 / 0.64 / 0.77 | 0.60 / 0.62 / 0.84 | 0.44 / 0.45 / 0.65 |

| condition | ICL (noise-trained) steps att1 / att3 / paired Δ | ICL (no noise) steps att1 / att3 / paired Δ | RFS steps att1 / att3 / paired Δ |
|---|---|---|---|
| no shift | 48 / 42 / -6.6±1.1 | 29 / 29 / -0.9±0.6 | 50 / 49 / -0.4±0.9 |
| camera view + occlusion | 47 / 42 / -5.1±1.1 | 30 / 29 / -1.3±0.7 | 51 / 50 / -1.2±0.9 |
| 50% cube points dropped | 47 / 40 / -6.2±1.0 | 28 / 28 / -0.2±0.6 | 49 / 51 / +1.8±1.0 |
| 80% cube points dropped | 49 / 41 / -7.9±1.0 | 31 / 28 / -2.6±0.7 | 50 / 49 / -0.6±0.9 |
| 0.5% outliers | 52 / 43 / -9.8±1.2 | 42 / 42 / -1.6±1.5 | 57 / 58 / +1.8±1.8 |
| 2% outliers | 61 / 51 / -12.6±2.5 | 57 / 57 / -1.7±3.1 | 68 / 65 / -1.2±3.9 |
| 2 cm calibration offset | 48 / 43 / -4.9±1.2 | 34 / 33 / -1.5±1.1 | 52 / 51 / -1.3±1.1 |
| 4 cm calibration offset | 50 / 43 / -6.6±1.4 | 41 / 41 / -0.2±1.5 | 54 / 52 / -0.4±1.3 |
| 200 ms cloud latency | 47 / 43 / -5.5±1.0 | 33 / 32 / -1.4±1.0 | 48 / 48 / +0.1±0.7 |
| 3.3 Hz cloud rate | 49 / 42 / -7.8±1.1 | 30 / 29 / -0.4±0.7 | 48 / 49 / -0.1±0.7 |
| 100 ms action latency | 50 / 44 / -6.7±1.0 | 32 / 31 / -0.7±0.6 | 50 / 50 / -0.3±0.7 |
| 200 ms action latency | 52 / 47 / -7.0±1.0 | 34 / 35 / -0.0±0.6 | 55 / 55 / +1.0±0.8 |
| arm gains x0.5 | 47 / 43 / -5.5±1.0 | 31 / 30 / -0.8±0.7 | 49 / 49 / +0.2±0.6 |
| hand gains x0.5 | 47 / 42 / -5.2±1.0 | 30 / 28 / -2.0±0.7 | 50 / 52 / +1.2±1.0 |
| cube mass x3 | 48 / 42 / -7.6±1.1 | 32 / 33 / +0.4±1.0 | 52 / 52 / +0.0±1.1 |
| friction 0.2 | 48 / 43 / -5.0±1.2 | 30 / 30 / -0.7±0.7 | 50 / 50 / -0.1±1.0 |
| realistic (mild) | 54 / 46 / -9.7±1.3 | 48 / 46 / -2.4±1.5 | 59 / 59 / +1.2±1.6 |
| realistic (hard) | 61 / 50 / -11.4±1.7 | 55 / 58 / +2.9±2.4 | 65 / 62 / -4.0±2.4 |

- **The no-noise ICL policy is best on attempt 1 almost everywhere.** It reaches 0.96–0.98 and about 30 steps on the nominal,
  view, dropout, latency and dynamics shifts, against about 0.83 and 48 steps for the noise-trained ICL. Training without noise
  makes it a sharper single-shot policy on realistic clouds. None of these shifts, except outliers and offset, push it far out of
  distribution.
- **It does not improve across attempts.** The paired step change is about 0 to −2.6, and success from attempt 1 to attempt 3 is flat. The
  noise-trained ICL improves by 5–13 steps and +0.02–0.10 in every condition.
- **Where the noise-trained ICL catches up:**
  - 2% outliers: attempt 3 is .43 against .45, and it is 6 steps faster (51 against 57).
  - 4 cm offset: attempt 3 is .76 against .76.
  - Hard combined: attempt 3 is .64 against .62 and 8 steps faster (50 against 58).

  These are the conditions where the cloud is most misleading. Even so, the no-noise policy solves more scenes within 3 attempts
  (.84 against .77 in the hard combined condition).
- **Net result:** cube-noise training buys in-context adaptation at the cost of first-attempt quality on clean or realistic clouds.
  On this suite, adaptation only pays off once the shift is severe.

## Videos: realistic (hard) (2026-12-09)
Recorded with `scripts/local/videos_sim2real_hard.sh`: 32 envs, seed 1, warp, one Isaac process at a time; the base run was redone after the
wrapper fix in 1754d9c. Output is in `logs/eval/sim2real/videos_hard/{icl,nonoise,base,rfs}/` and the cut videos are `hard_*_attempts.mp4`.
Success on attempts 1/2/3, over 32 meta-episodes:

| Policy | Attempts 1/2/3 |
|---|---|
| ICL (noise-trained) | .44/.63/.50 |
| ICL (no noise) | .50/.41/.56 |
| RFS | .56/.50/.47 |
| Base alone | 0/.03/.03 |

- The two ICL runs have identical scenes (envs 31/9/6/20), so the same rows in their videos show the same cubes.
- RFS and base drew different scenes.
- Base alone succeeds only twice in 96 attempts, so the residual and steering are what make the policies robust to this shift.

## Severity sweep of the hard combination (2026-12-09, tillicum 603638 / 603727_3)
Every component of HARD is scaled by s in {0.25, 0.5, 0.75, 1, 1.25, 1.5}; s = 0 is no shift. Sbatch:
`scripts/cluster/tillicum/eval_sim2real_severity.sbatch`; plot: `scripts/eval/plot_severity.py`. Each point is 600 meta-episodes.
Results are in `logs/eval/sim2real/severity/p{0..3}/` and the figure is `severity.png`. Success is per attempt (att1 → att3), plus the
fraction solved within 3 attempts:

| s | ICL noise-trained | ICL no-noise | RFS ckpt 150 |
|---|---|---|---|
| 0 | .84→.85 (.97) | .99→.96 (.99) | .73→.75 (.81) |
| .5 | .70→.77 (.89) | .81→.82 (.94) | .59→.60 (.77) |
| 1 | .52→.58 (.73) | .58→.58 (.80) | .40→.41 (.64) |
| 1.25 | .45→.55 (.68) | .47→.50 (.70) | .35→.34 (.57) |
| 1.5 | .33→.37 (.54) | .34→.33 (.56) | .22→.21 (.41) |

- On attempt 3, no-noise ICL's lead shrinks steadily with severity, from +.11 at s = 0 to 0 at s = 1. Noise-trained ICL then leads at
  s ≥ 1.25 (+.05 at 1.25, +.04 at 1.5).
- In this rerun the hard condition (s = 1) is a tie (.58 vs .58). The suite's .64 vs .62 is within run-to-run noise.
- On attempt 1, no-noise ICL is better or equal at every s. Within 3 attempts it is better or equal everywhere (its retries are more diverse).
- Steps: noise-trained ICL improves by 5–15 steps from att1 to att3 at every s. No-noise ICL starts much faster (28–39 steps at s ≤ .25), but the
  speed advantage disappears at s ≥ .5. At s ≥ .75 noise-trained ICL's att3 is the fastest of all (50 vs 54–62).

## Final flat RFS ckpt 700 (2026-12-09, tillicum 603728 suite, 603727_3 sweep)
ckpt 700 was trained for 573M env steps; ICL used 492M (ckpt 150's 123M + distill 123M + PPO 246M). Results are in `logs/eval/sim2real/rfs700/`
and `severity/p3/`, with plots in `combined/sim2real4{,_steps}.png` and `severity/severity4.png`. Success on att1 / att3 / any of 3:

| Condition | RFS ckpt 700 |
|---|---|
| no shift | 1.00 / 1.00 / 1.00 |
| single PC/dynamics shifts (except outliers and offset) | .98–1.00 |
| 0.5% outliers | .90 / .88 / .97 |
| 2% outliers | .40 / .38 / .60 |
| 4 cm offset | .79 / .81 / .93 |
| mild | .87 / .90 / .98 |
| hard | .59 / .58 / .82 |

- Steps: about 25 at no shift and 54 → 55 on hard. Its paired Δ is about 0 or positive everywhere, so there is no speedup across attempts.
- Severity sweep: ckpt 700 is about the same as or slightly better than no-noise ICL at every s, on success, steps and throughput.
- Noise-trained ICL's attempt 3 beats it only at s ≥ 1 on throughput (11.5 vs 10.3 at s = 1, 11.0 vs 8.5 at s = 1.25) and at s = 1.25–1.5 on
  success (.55 vs .49, .37 vs .31).
- A compute-matched flat policy is a stronger single-shot baseline than either ICL. Noise-trained ICL's adaptation only pays off beyond the hard
  level.
