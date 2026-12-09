# ICL-RFS no-noise ablation (2026-12-08)

## Why
Does sampling cube-cloud noise during training cause the across-attempt speedup? The comparison is clean-base
distill+PPO: `RecurrentCube_distill_beta0_s0_local_1204_2313` → `RecurrentCube_ppo_from_distill_s0_local_1205_0315`
(ckpt 300; see 2026-12-07-recurrent-cube-icl-summary.md). Expected result: less improvement from attempt 1 to attempt 3.

## Setup
Commands are identical to the reference run except `--cube_noise 0:0`, so α = 0 always and the cloud is never noised.
These are all unchanged:
- `--base_clean_pc` and `--fixed_noise`
- 3-attempt meta-episodes with the cube pose pinned
- memory inputs: proprio, previous action, previous reward, attempt one-hot, reset flag
- teacher: flat ckpt 150
- distillation for 150 rollouts (β = 0), then PPO for 300 rollouts
- v8 cfg, seed 0, 4096 envs

The critic's `meta_alpha` input is constant 0.

Script: `scripts/local/nonoise_distill_ppo.sh`. Launched locally on the RTX 5090 at 21:48 Dec 8, about 90 s per rollout,
so about 11 h end to end. Chain log: `logs/rfs/nonoise_chain.log`.

Runs:
- distill: `logs/rfs/RecurrentCube_nonoise_distill_beta0_s0_local_1208_2148`
- PPO: `logs/rfs/RecurrentCube_nonoise_ppo_from_distill_s0_local_<stamp>`, which starts when distill ends

## Results
PPO finished at about 10:10 on Dec 9. During training, attempts 1/2/3 were equal throughout: distill 0.75/0.75/0.76, and PPO end
about 0.96 with about 33 steps on every attempt.

The metacube eval of ckpt 300 uses the same command as the reference run (`--fixed_noise --base_clean_pc`, 1200 meta-episodes,
`logs/eval/recurrent_cube/nonoise/`). In the table, success is any-step, and Δk is the paired steps change from attempt 1 to attempt k
(same meta-episode, both successful), ±1 SE.

| α | reference succ 1/2/3 | ref Δ2 / Δ3 | no-noise succ 1/2/3 | no-noise Δ2 / Δ3 |
|---|---|---|---|---|
| 0 | .82/.85/.84 | −8.7 / −8.7 | .97/.97/.98 | −0.7±1.3 / −1.6±1.1 |
| ≤.05 | .85/.84/.85 | −7.6 / −6.8 | .94/.93/.93 | −1.6 / −1.5 |
| .075–.3 | .75/.82/.85 | −4.4 / −7.4 | .26/.27/.27 | −0.1 / −5.5±3.9 (n≈75) |
| ≥.5 | .66/.79/.82 | −10.8 / −12.8 | .00/.00/.00 | — |
| all | .75/.82/.84 | −7.2±0.8 / −8.6±0.9 | .39/.39/.39 | −1.3±1.2 / −2.3±1.2 |

Findings:
- Without training noise there is no speedup across attempts; Δ is within about 1–2 SE of 0.
- The ablation also does not recover on later attempts once the cloud is noisy: .26 at α .075–.3 and 0 at α ≥ .5 on every attempt.
- At α = 0 it is faster and better (.97 success, 28 steps vs .82 and 50). Without noise the clean cloud gives the cube location
  directly on attempt 1, so memory has nothing to add. Noise during training is what makes the policy use memory.

Stats: paired first-success-step differences from the `traces__*_metacube_att{1,2,3}.npz` files.

Plot: `logs/eval/recurrent_cube/nonoise/attempt_improvement_noise_vs_nonoise.png` (`scripts/eval/plot_attempt_improvement.py`).

## Videos (2026-12-09)
Recorded with warp on 32 envs, seed 1, table pinned, ckpt 300 (`logs/eval/recurrent_cube/videos_nonoise/`, raw tiled videos and json in
`videos/`). Both use `make_attempt_compare_video.py --minimal`. Numbers are steps to first success on attempts 1/2/3.
- `nonoise_attempts_clean_minimal.mp4`: clean cloud, envs 1/5/17/28, 60 steps. Each env solves every attempt in about the same
  time: 26/24/25, 21/21/21, 21/21/20 and 20/20/20 steps.
- `nonoise_attempts_noisy_minimal.mp4`: envs 28/9/2/3 at α .1/.2/.3/.5, 123 steps. α .1 succeeds (22/25/22). α .2, .3 and .5 fail all
  3 attempts.

The recording run's own stats (32 meta-episodes): nominal success .94/1.0/.97. With α in {.1, .2, .3, .5} success is .19/.16/.16, and the
only successes are at α .1, plus single attempts of two envs at α .2.
