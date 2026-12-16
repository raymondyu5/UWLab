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

## Recurrent PPO results (tillicum 626625, 300 rollouts from distill 150, 7.6 h)
Training rollouts, mean of 10; success att1/att2/att3.
| rollouts | all | a<.05 | .2-.5 | .5-1 | steps | safety stops (50-rollout window) |
|---|---|---|---|---|---|---|
| distill 150 (start) | .76/.84/.87 | .86/.89/.89 | .76/.84/.87 | .74/.83/.86 | 57/49/47 | 2.8% |
| PPO 1-10 | .73/.65/.63 | .78/.73/.69 | .70/.61/.68 | .68/.60/.60 | 53/49/51 | 2.9% |
| PPO 46-55 | .81/.86/.88 | .90/.94/.92 | .80/.85/.88 | .77/.85/.87 | 55/47/45 | 2.5% |
| PPO 146-155 | .83/.86/.86 | .91/.92/.92 | .83/.85/.86 | .80/.83/.84 | 52/46/46 | 3.7% |
| PPO 291-300 | .85/.87/.87 | .93/.93/.91 | .84/.87/.87 | .83/.85/.85 | 50/44/45 | 6.0% |
| distill 300 (623884) | .84/.92/.94 | .94/.94/.95 | .83/.92/.94 | .82/.91/.93 | 57/47/44 | 2.4% |

- PPO raises attempt 1 (.76 -> .85) but the cross-attempt success gain shrinks (+11 -> +2 points); the step speedup
  stays (~6 steps). Initial dip in rollouts 1-10 (critic warmup / warm-start shift), recovered by ~50.
- Safety stops climb steadily, 2.9% -> 6.0% of attempt ends (last 50 rollouts: qd 3581, force 2062, ee_v 4).
- The accidental 300-rollout distillation beats PPO on attempts 2-3 with fewer stops.

## Recurrent PPO from distill 300 (tillicum 627833)
Same PPO stage (300 rollouts), init `RecurrentCubeSafety_dyn700_distill_s1_h200_623884/model_000300.zip`
-> `logs/rfs/RecurrentCubeSafety_dyn700d300_ppo_s1_h200_627833`.
Progress at rollout 244 (6.4 h; mean of 10 rollouts, success att1/2/3): .88/.91/.92, steps 51/45/44; a .5-1:
.86/.90/.90. vs distill 300 .84/.92/.94 and PPO-from-d150 at the same point .85/.86/.86. Safety stops 2.3% -> 3.4%
(rollouts 1-50 -> 201-250), vs 2.9% -> 5.3% for PPO-from-d150 over the same window.
Final (7.9 h, rollouts 291-300): .89/.91/.91, steps 50/44/44; a .5-1: .87/.90/.90. Flat since ~rollout 100
(.87/.91/.93). Safety stops 2.3% -> 3.7% (rollouts 251-300; last 50: qd 1299, force 2140, ee_v 2), vs 6.0% for
PPO-from-d150. Checkpoints every 50 rollouts + model.zip.

## Control: no observation noise (tillicum 630577 distill -> 630582 PPO)
Same pipeline and interaction budget as the main run (distill 300 rollouts from ckpt 700, then PPO 300 rollouts from
distill model_000300), but `--cube_noise 0:0`: actor and base see the clean cloud. Safety stop and dyn rand (pinned per
meta-episode) unchanged, so memory can only help by identifying dynamics or remembering the previous attempt.
Expectation: little cross-attempt speedup. Runs: `logs/rfs/RecurrentCubeSafety_dyn700nonoise_{distill,ppo}_s1_h200_<job>`.

## Held-out metacube eval (tillicum 630495) and video (630497)
`scripts/cluster/tillicum/eval_recurrent_safety.sbatch`: 300 envs x 4 trials = 1200 meta-episodes per policy, a level
fixed per env (0 .. 1, 10 levels), eps fixed per meta-episode, clean base, nominal dynamics, no safety stop.
Output `logs/eval/recurrent_safety/metacube/` (compare_metacube.md, heldout_{success,steps}.png).

| policy | success att1/2/3 (mean over levels) | att1 a>=.5 | paired steps att2-att1 / att3-att1 (all; a>=.5) |
|---|---|---|---|
| flat ckpt 700 | .32/.32/.32 | 0 | +0.1 / -0.2 |
| distill 300 | .88/.92/.94 | .84 | -7.0 / -8.1 (-11.6 / -12.6) |
| PPO (from d300) ckpt 100 | .89/.92/.94 | .84 | -6.5 / -7.2 (-6.6 / -9.2) |
| PPO (from d300) ckpt 300 | .91/.93/.93 | .86 | -6.1 / -6.3 (-7.0 / -5.8) |
(paired steps ± ~0.8 overall, ~1.7 at a>=.5)

- Held-out matches training: PPO trades cross-attempt gain for attempt-1 success; distill 300 has the biggest
  memory effect, especially at high noise.
- Flat ckpt 700 collapses past a = 0.05 even with the clean base (same as flat 150 earlier).
- Video: `logs/eval/recurrent_safety/video_ppo300/ppo300_{metacube_attempts,attempts_side_by_side}.mp4`
  (PPO ckpt 300, 32 meta-episodes; success 29/29/31).

## Held-out dynamics eval (tillicum 633741-3)
`eval_rfs_robustness.py --dyn_rand` (new): arm PD gain scale, cube mass scale and the 1-step action delay drawn once
per meta-episode (same for all 3 attempts). Metacube at a = 0 only (`LEVELS=0`), 300 envs x 4 trials, no safety stop.
Policies: flat ckpt 700, noisy distill 300, noisy PPO (d300) 300, no-noise distill 300, no-noise PPO 300.
- `dyn_indist` (633741): training ranges (gain 0.6-1.3, mass 1-3, delay p .5)
- `dyn_soft` (633742): held-out soft/heavy/delayed (gain 0.4-0.6, mass 3-4, delay always)
- `dyn_stiff` (633743): held-out stiff/light (gain 1.3-1.6, mass 0.5-1, no delay)
Outputs `logs/eval/recurrent_safety/dyn_{indist,soft,stiff}/`. Smoke 633740 (32 envs, soft, no-noise distill): ran
fine, success .84/.97/.88.

No-noise PPO final (rollouts 291-300, training): success .98/.98/.98, steps 32.5/33.0/33.7.

Results (any-step success; steps = first success; paired = same env, both attempts succeed, ± SE). Full tables
`logs/eval/recurrent_safety/dyn_heldout.md`, plot `logs/eval/recurrent_safety/dyn_heldout.png`
(`scripts/eval/plot_dyn_heldout.py`).

| policy | indist succ att1/3 | soft succ att1/3 | stiff succ att1/3 | att3-att1 steps indist / soft / stiff |
|---|---|---|---|---|
| flat 700 | .98/.97 | .96/.95 | .97/.97 | +0.4 / +0.1 / +0.5 |
| noisy distill 300 | .91/.95 | .82/.87 | .92/.94 | -4.5 / -4.0 / -3.6 |
| noisy PPO 300 | .91/.94 | .84/.88 | .91/.94 | -6.1 / -5.0 / -2.3 |
| no-noise distill 300 | .97/.97 | .94/.94 | .97/.97 | +2.5 / +0.0 / +2.1 |
| no-noise PPO 300 | .98/.99 | .96/.97 | .98/.98 | -0.1 / +0.8 / -0.3 |

- No-noise policies show no cross-attempt speedup under any dynamics, including held-out: memory isn't used for
  dynamics identification. No-noise PPO is the best policy overall (fastest, ~32-37 steps, highest success).
- Noisy policies still speed up across attempts at a = 0 (-2 to -6 steps), but start slower and less successful
  (att1 .82-.92): they search on attempt 1 even with a clean cloud, then remember where the cube is. The speedup
  comes from cube localization, not dynamics (no-noise policies get none).
- Held-out soft/heavy/always-delayed is the hardest: every policy loses some success; noisy policies lose most
  (.91 -> .82). Stiff/light is about the same as the training ranges.
- Caveat: dynamics are drawn after reset+warmup in the eval (at reset in training); no per-env breakdown by gain/delay.
- Takeaway: flat ckpt 700 barely degrades on these held-out dynamics (.98 -> .96), so they are too easy to show
  adaptation. Follow-up below uses the sim2real realistic shifts instead.

## Sim2real realistic shifts (tillicum 635867: nominal, mild, hard; 635868: severity 1.25x, 1.5x hard)
Same 5 policies, `CONDS=...` (`--meta_all`, a = 0, 3-attempt meta-episodes), 300 envs x 2 trials = 600 meta-episodes.
Conditions as in 2026-12-09-sim2real-suite.md / eval_sim2real_severity.sbatch. Outputs `logs/eval/recurrent_safety/s2r_{a,b}/`.
Jobs finished (28 / 19 min). Success att1/att3 (any of 3), 600 meta-episodes; table `logs/eval/recurrent_safety/s2r.md`,
plot `s2r_recurrent.png` (`scripts/eval/plot_s2r_recurrent.py`):

| condition | flat 700 | noisy distill | noisy PPO | no-noise distill | no-noise PPO |
|---|---|---|---|---|---|
| nominal | .99/.98 (.99) | .93/.96 (.99) | .94/.95 (.99) | .99/.97 (.99) | .99/.98 (.99) |
| mild | .77/.75 (.88) | .69/.72 (.84) | .71/.76 (.89) | .72/.72 (.90) | .78/.79 (.90) |
| hard | .51/.47 (.66) | .46/.54 (.67) | .50/.57 (.74) | .43/.41 (.60) | .56/.56 (.71) |
| hard x1.25 | .40/.38 (.59) | .43/.49 (.61) | .46/.50 (.69) | .34/.34 (.51) | .48/.46 (.66) |
| hard x1.5 | .30/.27 (.47) | .29/.33 (.46) | .32/.39 (.53) | .27/.24 (.41) | .35/.35 (.56) |

Paired att3-att1 steps (hard): flat -0.6, noisy distill -6.7, noisy PPO -11.0, no-noise distill -0.1, no-noise PPO -1.5 (± ~2).
- These shifts do break flat 700 (.99 -> .51 hard -> .30 at 1.5x). Only the noisy-trained policies improve across
  attempts (att1 -> att3 +.05-.08 under hard/1.25x, 8-11 steps faster); no-noise policies and flat stay flat.
- On attempt 1 no-noise PPO is the best or tied everywhere (.56 hard vs .50 noisy PPO); by attempt 3 noisy PPO
  catches up/passes (.57 vs .56 hard, .50 vs .46 at 1.25x, .39 vs .35 at 1.5x). Any-of-3: noisy PPO best through 1.25x.
- No-noise distill is the worst under shift (below flat). PPO matters a lot for the no-noise student.

### Videos: hard x1.25, distill students (tillicum 637500)
`CONDS=<hard x1.25> VIDEO=1`, 32 meta-episodes, seed 1. `logs/eval/recurrent_safety/video_s2r125_distill/`:
`{noisy,nonoise}_distill_h125_{grid,attempts}.mp4`. Attempts videos: noisy envs 22,25 (fail -> success on att 2/3), 0, 1;
no-noise envs 3,8 (fail, fail, success), 2, 0. In this 32-env sample (any-step success): noisy .56/.59/.56,
no-noise .28/.34/.47 (too few envs to read trends; use the 600-episode eval).
