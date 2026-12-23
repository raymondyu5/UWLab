# Retries per episode across meta-episode attempts (2026-12-23)

Question: how often do RFS and the ICL (recurrent) cube policies retry within an episode, and does ICL retry less on
later attempts? Goal: make later attempts retry less.

- Metric (`scripts/eval/retry_report.py`): a reach starts when the mean fingertip -> cube distance < 12 cm and ends when
  it is > 20 cm with the cube not lifted; retries = reaches - 1. Episodes are 123 steps, so ~3 reaches at most.
- Data: sim2real realistic shifts from 2026-12-12 (tillicum 635867/635868, `logs/eval/recurrent_safety/s2r_{a,b}`),
  600 3-attempt meta-episodes per policy x condition. Copied to `logs/eval/retries/src/`.
- New: no-history ablation of the noise-trained PPO (`--memory_ablation fresh`: LSTM reset + attempt-1 one-hot before
  attempts 2-3), tillicum 682165 -> `logs/eval/retries/nohist`.
- Policies: RFS 700 (flat), ICL noise-trained PPO (`RecurrentCubeSafety_dyn700d300_ppo_s1_h200_627833/model_000300`),
  ICL no-noise PPO (`..._dyn700nonoise_ppo_s1_h200_630582/model_000300`), noise-trained without history.
- Plot: `logs/eval/retries/retries_s2r_variants.png` (+ .json).

Mean retries per episode, attempt 1 / 2 / 3 (se ~.03):

| condition | RFS 700 | ICL noisy | ICL no-noise | ICL noisy, no history |
|---|---|---|---|---|
| nominal | .07/.08/.10 | .28/.26/.25 | .06/.05/.06 | .29/.37/.35 |
| mild | .47/.51/.52 | .73/.60/.52 | .51/.43/.43 | .70/.67/.68 |
| hard | .66/.67/.71 | .80/.70/.62 | .69/.77/.68 | .76/.72/.73 |
| hard x1.25 | .75/.71/.76 | .71/.69/.61 | .77/.84/.77 | .70/.67/.65 |
| hard x1.5 | .62/.64/.66 | .61/.64/.59 | .80/.78/.74 | .61/.60/.66 |

- Only the noise-trained ICL with memory retries less on later attempts (mild -.21, hard -.18, x1.25 -.10). Without
  history the same weights stay flat, so the drop comes from what memory carries across attempts.
- Noise training raises attempt-1 retries (nominal .28 vs .07 RFS / .06 no-noise); later attempts only bring it back to
  about RFS level under mild/hard.
- No-noise ICL behaves like RFS: flat across attempts, lowest retries without shift, highest under hard x1.25/x1.5.
- Feedback available to the memory: joint positions, previous action, symlog previous reward (grasp +1, lift +5,
  success +10), attempt one-hot, reset flag. No explicit retry penalty or attempt-outcome signal.

## Videos (tillicum 682129, 32 meta-episodes, seed 1, nominal + hard)
`logs/eval/retries/video/retries__{rfs,icl}__hard.mp4` (`scripts/eval/retry_clips.py`): 6 envs each (4 with the most
retries, 2 with none), all 3 attempts, half speed, labelled with reach count, live fingertip-cube distance, success.
Checked frames: misses are real (hand closes over the cube, lifts without it, re-approaches). Some counted retries come
after a success (lift, drop, re-grasp): nominal RFS 28% / ICL 14% of retries, hard RFS 15% / ICL 5%. Use
retries_to_succ (retries before the first success) to exclude them.

## Retrain with explicit outcome signals in memory (launched 2026-12-23)
`memory_inputs: proprio_outcome` (`scripts/reinforcement_learning/sb3/rfs/outcome_obs.py`, config
`configs/rl/arm_reform_ppo_joint_recurrent_outcome_cfg.yaml`, commit 2ff2f51): 22-dim meta_outcome for actor and critic
LSTMs (current grasp/lift/success state; miss/grasp/lift/success/drop events; miss count, closest distance and offset of
the last miss; previous-attempt summary). Miss distance/offset use the sim cube pose (privileged).
Otherwise identical to the noise-trained ICL: distill 300 rollouts from flat 700, then PPO 300 from distill ckpt 300.
- Smoke 682208 -> 682209 -> 682210 passed.
- Distill tillicum 682238 -> `logs/rfs/RecurrentCubeSafety_dyn700outcome_distill_s1_h200_682238`
- PPO 682239 (afterok) -> `logs/rfs/RecurrentCubeSafety_dyn700outcome_ppo_s1_h200_682239`
- Eval 682240 (afterok, `--outcome_obs`, 5 sim2real conditions, 600 meta-episodes) -> `logs/eval/retries/outcome`
