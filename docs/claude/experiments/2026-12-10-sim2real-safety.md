# Sim2real safety proxies: speed and table force (2026-12-10)

**Motivation.** RFS ckpt 700 and the no-noise ICL policy do well in sim but fail on the real Franka. They move too fast and trip the safety
limits, and they press the hand into the table. The sim2real suite measured neither of these.

## What was added
- `scripts/eval/safety.py`, eval-only, with no change to the physics. At every 60 Hz physics substep it records the per-env peak since the
  previous policy step of:
  - arm |qd| / Panda datasheet velocity limit;
  - arm |qdd| / acceleration limit (finite difference);
  - end-effector speed (panda_link7 + 10.7 cm offset);
  - max contact force between the table block and any hand link, and between the table block and any arm link. This comes from one PhysX
    contact view on the table block, filtered by every robot link.
  - These are stored in the traces as `safety` with shape (T, N, 5). Steps that contain a reset are NaN.
- `ratelimit_<rad/s>` condition in `eval_rfs_robustness.py`: a deployment-style filter. Each arm joint target moves at most rate × 0.1 s
  per control step. It applies after `delay`.
- `scripts/eval/safety_report.py`: thresholds are 1.1 × the 95th percentile of the base policy's per-attempt peak on nominal. Safe success
  means the attempt succeeds with no violation at or before the first success step.
- `scripts/eval/plot_safety.py`.

## Run
Tillicum array 604638 (`scripts/cluster/tillicum/eval_safety.sbatch`).
- Policies: base alone, ICL noise-trained, ICL no-noise, RFS ckpt 150, RFS ckpt 700.
- Conditions: nominal; ratelimit 1.0 / 0.5 / 0.25; mild; mild + rl0.5; hard; hard + rl0.5.
- 600 meta-episodes per condition.
- Output: `logs/eval/safety/p{0..4}/`, `report.json`, `safety.png`.

Thresholds: EE speed 0.48 m/s, joint speed 0.78 × limit, hand–table force 58 N. Base medians are 0.32 m/s, 0.45 × limit and 24 N.

## Results (attempt 1 / attempt 3)

| Condition | Policy | Success | Safe success | Median peak EE speed (m/s) | Median peak hand–table force (N) |
|---|---|---|---|---|---|
| nominal | RFS 150 | .73/.75 | **.65/.66** | .36 | 28 |
| nominal | ICL noise | .82/.86 | .32/.23 | .47 | 32 |
| nominal | ICL no-noise | .98/.97 | 0/0 | 1.07 | 40 |
| nominal | RFS 700 | 1.0/1.0 | 0/0 | .67 | 38 |
| rl 0.5 | RFS 150 | .76/.76 | **.71/.69** | | |
| rl 0.5 | ICL noise | .81/.83 | .65/.64 | | |
| rl 0.5 | ICL no-noise | .97/.98 | .22/.15 | | |
| rl 0.5 | RFS 700 | .99/.99 | .11/.12 | | |
| hard + rl 0.5 | ICL noise | .52/.60 | **.40/.49** | | |
| hard + rl 0.5 | RFS 150 | .42/.40 | .41/.40 | | |
| hard + rl 0.5 | ICL no-noise | .55/.57 | .18/.16 | | |
| hard + rl 0.5 | RFS 700 | .53/.53 | .17/.15 | | |

- **The safety proxies reproduce the reported real-world failure.** RFS 700 and no-noise ICL violate a limit in nearly every attempt,
  almost always by EE speed. No-noise ICL's median peak EE speed is 1.07 m/s, about 3× the base policy.
- **Their hand–table force is also higher** (median peak about 40 N vs 24 N for base). It is above 58 N in only about 10% of attempts,
  rising to 20–30% under the rate limit, so the force threshold is lenient.
- **A joint-target rate limit does not make the fast policies safe.** The stiff PD controller still overshoots, so EE speed exceeds the
  limit at 0.5 rad/s. At 0.25 rad/s everything is slow but success drops.
- **The ICL policies were not trained under a rate limit.**
- **On safety-aware metrics the ranking flips.**
  - RFS 150 is best or tied in most conditions.
  - Noise-trained ICL is second, and is best on hard + rl0.5 (.49 at attempt 3, improving from .40).
- **Caveats.**
  - The base policy alone only succeeds in about 13% of attempts, so the thresholds come mostly from its failed attempts.
  - qdd is reported but not checked: even the base policy reaches 3–7× the datasheet limit, because the sim steps 10 Hz targets with no
    interpolation.

## Training with a safety stop (ReFORM-PPO, 2026-12-10)
User request: train under the limits, ending the episode on a violation as the real robot's safety stop does.
`train.py --safety_stop default` adds a `safety_stop` termination term (`scripts/eval/safety.py`) that checks the
per-physics-tick peaks of each env step: EE speed > 0.717 m/s, arm joint speed > 1.163x Panda limit (both 1.5x the
base-derived limits above), or hand/arm-table force > 58 N. The episode is terminal, with no bootstrap. Stop counts per
rollout are printed as `[safety_stop]` lines.
Run: tillicum job 608796 (`scripts/cluster/tillicum/train_rfs_safety_stop.sbatch`), ReFORM-PPO on the uball base,
seed 1. Same recipe as 605537 (2026-12-09-reform-ppo-cube.md) apart from the stop. Output: `logs/rfs/PriorCube_reformppo_uball_safetystop_s1_h200_608796`.
First rollout: 203 stops out of 4243 episode ends (4.8%): 130 force, 73 joint speed, 0 EE speed, none within 2 steps of a reset.

### Safety eval of the safety-stop run (tillicum 613803, full H200)
Ckpts 150/400 of 608796, eval as in eval_safety_prior.sbatch (no stop at eval; safe success under the old base-derived
limits). Traces: `logs/eval/safety_cmp/reformstop_{150,400}`; report `logs/eval/safety_cmp/report_stop.json`
(`safety_report.py --dir logs/eval/safety_cmp --policy ref_base:base_old --policy n3:ReFORM150 --policy reformstop_150:Stop150 --policy n6:ReFORM400 --policy reformstop_400:Stop400`).

Success a1/a3, safe success a1/a3 (ReFORM = 605537, no stop):

| condition | ReFORM 150 | Stop 150 | ReFORM 400 | Stop 400 |
|---|---|---|---|---|
| nominal | .88/.88, .70/.69 | .87/.88, .71/.73 | .96/.96, .62/.62 | .95/.95, .76/.72 |
| ratelimit 0.5 | .86/.87, .75/.72 | .85/.88, .76/.78 | .95/.95, .74/.73 | .93/.94, .82/.84 |
| mild | .69/.69, .60/.57 | .69/.71, .59/.62 | .76/.77, .56/.53 | .71/.70, .57/.57 |
| hard | .50/.50, .45/.45 | .50/.49, .45/.46 | .52/.48, .37/.34 | .41/.38, .32/.33 |
| hard + rl 0.5 | .48/.48, .44/.44 | .50/.47, .46/.44 | .49/.48, .41/.41 | .41/.40, .39/.37 |

At 150 the two runs are nearly identical (few stops fire that early). At 400 the stop keeps nominal success (.95) and
raises nominal safe success .62 -> .76/.72, mainly fewer joint-speed violations (.29 -> .16 of attempts). Under
the point-cloud + dynamics shifts it doesn't help: hard success drops .52 -> .41 and safe success is .32 vs .37.
Hard violations are mostly EE speed (.47 of attempts): the 0.717 m/s training stop never fired, so it doesn't push
EE speed below the 0.48 m/s eval limit when arm gain/mass change. Single seed.

## Safety stop + dynamics randomization (ReFORM-PPO, 2026-12-10)
The stop alone did not help under realistic hard, so 608796 was cancelled at ckpt 500 and replaced by tillicum 614040.
Same recipe plus `--dyn_rand default` (`scripts/reinforcement_learning/sb3/rfs/dynamics_rand.py`): per env at each reset,
arm PD stiffness and damping x U(0.6, 1.3), object mass x U(1, 3) (resampled every reset), and a 1-step (100 ms) action
delay in 50% of episodes. The realistic-hard dynamics (gain 0.7, mass 2.5, delay 1) are now inside the training range;
the point-cloud shifts are not trained on. Run dir: `logs/rfs/PriorCube_reformppo_dynrand_uball_safetystop_s1_h200_614040`.
Startup: rollout-0 eval 29.7% (no randomization: 30.8%). First rollouts: 5.2% / 4.3% of episode ends stopped (force and
joint speed, never EE speed), none within 2 steps of a reset.

### Safety eval of the dyn-rand run (tillicum 617515)
Traces `logs/eval/safety_cmp/reformdyn_{150,400}`, report `logs/eval/safety_cmp/report_dyn.json`. Success a1/a3, safe success a1/a3:

| condition | ReFORM 400 (no stop) | Stop 400 | Dyn+stop 150 | Dyn+stop 400 |
|---|---|---|---|---|
| nominal | .96/.96, .62/.62 | .95/.95, .76/.72 | .83/.84, .71/.69 | .95/.95, .69/.71 |
| ratelimit 0.5 | .95/.95, .74/.73 | .93/.94, .82/.84 | .83/.82, .76/.74 | .93/.94, .77/.80 |
| mild | .76/.77, .56/.53 | .71/.70, .57/.57 | .66/.68, .57/.60 | .72/.75, .59/.59 |
| hard | .52/.48, .37/.34 | .41/.38, .32/.33 | .47/.44, .42/.41 | .44/.43, .36/.36 |
| hard + rl 0.5 | .49/.48, .41/.41 | .41/.40, .39/.37 | .46/.47, .44/.44 | .45/.45, .40/.39 |

Dynamics randomization recovers part of the stop-only run's hard-condition loss (success .41 -> .44, safe .32 -> .36 at
400) but does not beat the run without either (.52, .37). The best safe success under hard (.42-.44) is the dyn-rand
ckpt 150. EE-speed violations under hard are still about half of attempts at 400 (median peak 0.46 m/s vs the 0.48 limit):
the 0.717 m/s training stop almost never fires, so nothing pushes EE speed below the eval limit. Hard also contains
the point-cloud shifts (not trained on), which probably cap success near .45-.5 for every run. Single seed.

### Correction: reset artifact in the violation rates (found 2026-12-11)
In meta-episode evals the last step of each attempt also contains the auto-reset warmup. Under delay_k the first warmup
step replays the last policy action on the freshly reset arm, which produces a fake speed spike. The 'any violation'
columns for the delay conditions (mild, hard and their +ratelimit variants) are inflated. Example, attempt 1, ignoring
the last step: stop 400 hard .57 -> .37, dyn 400 hard .51 -> .38, ReFORM 400 hard .59 -> .54, mild drops by .07-.16. Safe
success is unchanged, because it only counts violations up to the first success. The statement above that about half
of hard attempts break the EE-speed limit is too high, about 0.4 is closer. TODO: NaN that step in run_trial (or have
safety_report skip it). annotate_meta_video.py --safety_traces skips it.
Videos with violations marked: `logs/eval/safety_video/dyn400/dyn400_{noshift,hard}_safety.mp4` (tillicum 617569, 32 envs).

### Dyn-rand ckpt 550 (tillicum 617884)
Traces `logs/eval/safety_cmp/reformdyn_550`, report `report_dyn.json`. Success a1/a3, safe success a1/a3, with ckpt 400 for comparison:
nominal .98/.97, .60/.64 (400: .95/.95, .69/.71); rl 0.5 .96/.97, .71/.73 (.93/.94, .77/.80); mild .77/.79, .57/.60
(.72/.75, .59/.59); hard .48/.51, .35/.35 (.44/.43, .36/.36); hard+rl .48/.49, .36/.35 (.45/.45, .40/.39).
From 400 to 550 success rises everywhere (hard .44 -> .48/.51, now matching the no-stop run) but safe success falls
(nominal .69 -> .60), and the median peak EE speed rises (0.42 -> 0.44 nominal). The policy gets faster as it trains
because the 0.717 m/s stop rarely binds, so safe success drifts back toward the no-stop run (.62).

### Dyn-rand run finished (tillicum 614040)
Completed its full 600M steps (733 rollouts) in 16.9 h. Training eval success: 95.4% (600), 94.3% (650), 94.2% (700).
Safety stops ~0.5% of episodes at the end, all qd/force, none ee_v. Checkpoints up to model_000700.zip plus final model.zip.
Curves: `logs/eval/safety_train/train_curves.png`.

### Dyn-rand ckpt 700 videos (tillicum 623848)
`logs/eval/safety_video/dyn700/dyn700_{noshift,hard}_{attempts,safety}.mp4` (32 envs, seed 1). Envs with any violation
(reset step excluded) / successes, attempts 1/2/3, vs ckpt 400:
- no shift: 700 viol 9/6/9 (EE 7/2/3), succ 32/32/31; 400 viol 14/8/4 (EE 4/3/3), succ 31/31/30
- hard: 700 viol 14/10/15 (EE 13/9/9), succ 20/16/18; 400 viol 9/9/14 (EE 8/4/6), succ 16/16/15
No force violations. More EE-speed violations at 700, as expected from the loose 0.717 m/s training stop.
