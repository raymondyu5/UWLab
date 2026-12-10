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
