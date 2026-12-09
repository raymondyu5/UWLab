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
Distill rollout 1: success 0.76 on the clean cloud.

Pending: the `metacube` eval of ckpt 300 against the reference ckpt 300. The eval covers α levels 0–1 with paired
attempt-k vs attempt-1 success and steps to success. The key result is the speedup at α = 0, where both policies are
in distribution.
