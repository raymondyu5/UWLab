# ReFORM-PPO vs RFS on GraspCube, bases retrained with a Gaussian vs uniform-ball prior (2026-12-09)

Paper: ReFORM (Zhang et al., ICLR 2026, arXiv 2602.05051). It trains the BC flow from a bounded source
q_BC = U(B_l^d), then optimizes a noise generator whose samples stay in B_l. Every steered action is then the image
of a point in supp(q_BC), so the support constraint holds by construction, with no KL or noise-bound hyperparameter.

## Why PPO and not the paper's reflected flow
The user wants PPO for these envs. The paper's generator is a reflected flow trained by backprop through Q (off-policy,
no density). For PPO the noise policy needs a likelihood, so ReFORM-PPO here is:
- The PPO Gaussian head outputs u (the same head, size and init as RFS: 23 residual + 16x23 noise).
- The wrapper maps u into the ball with a fixed radial bijection, z = u/|u| * l * P(d/2, |u|^2/2)^(1/d), where P is the
  chi^2 CDF, d = 368 and l = sqrt(368) = 19.18 (the smallest ball containing the normalized action box [-1, 1]^d, as in
  the paper).
  - It pushes N(0, I) to U(B_l) exactly (checked: (|z|/l)^d quantiles 0.10/0.50/0.90 at 0.1/0.5/0.9). So at init the
    steered policy is the uniform-prior base, just as RFS at init is its Gaussian base.
  - Every u, however large, lands in B_l.
  - It has no parameters, so PPO ratios on u are exact.
- What this gives up compared with the paper: the noise distribution is a unimodal Gaussian pushed through a
  bijection, not a multimodal reflected flow. A possible follow-up is an FPO-style flow policy constrained to the ball.
- The residual is kept as in RFS (23 dims, scale 0.01). Like RFS, it can leave the BC support by up to about 0.03.

Code: `CFMPCDPolicy(noise_prior="uniform_ball")` (`policy.noise_prior` in the BC config, read by `cfm_loader`);
`RFSWrapper(noise_map="gauss_to_ball")` (`rfs.noise_map`); `configs/rl/arm_reform_ppo_joint_cfg.yaml` (=
`arm_rfs_joint_cfg.yaml` + noise_map).

## Data and bases
The original base's demos are gone, so both bases are trained on the same new data: `logs/demos/cube_rfs150_100` (100
successful RFS ckpt 150 rollouts; see 2026-12-07-cube-base-from-rfs-demos-cubenoise.md). Clean cloud, recipe
`train_cfm_pcd_absjoint_h16_hist4_fast`, noise_extrinsic, 1000 epochs, seed 42. The only difference is the prior.
- `logs/base/bc_cfm_pcd_cube_rfs150demos100_gauss_absjoint_h16_hist4_extnoise_fast` (PRIOR=gaussian)
- `logs/base/bc_cfm_pcd_cube_rfs150demos100_uball_absjoint_h16_hist4_extnoise_fast` (PRIOR=uniform_ball)
- sbatch: `scripts/cluster/train_cfm_cube_prior.sbatch` (klone L40).

## RL runs (tillicum H200, `scripts/cluster/tillicum/train_rfs_prior_cube.sbatch`)
| run | base | noise | cfg |
|---|---|---|---|
| RFS (baseline) | gauss | PPO Gaussian, unconstrained | arm_rfs_joint_cfg |
| ReFORM-PPO | uball | PPO Gaussian -> ball bijection | arm_reform_ppo_joint_cfg |
| ablation: RFS on the uball base | uball | PPO Gaussian, unconstrained (can leave B_l) | arm_rfs_joint_cfg |

Metric: eval/success_rate_end (and success_ever) on random_1_trial over all 4096 envs every 50 rollouts, from the slurm log.

## Results
Interim (2026-12-10, ~9 h into 24 h runs, seed 1). Eval on 4096 envs, random_1_trial; success_end / success_ever (%).
Logs on tillicum: `logs/slurm/rfs_prior_cube-<job>.out`, runs in `logs/rfs/PriorCube_*`.

| rollouts | RFS gauss base (605233) | ReFORM-PPO uball (605537) | RFS uball, no ball map (605538) |
|---|---|---|---|
| 0   | 32.6 / 40.7 | 31.5 / 39.1 | 30.3 / 38.3 |
| 50  | 67.7 / 75.5 | 67.5 / 76.3 | 68.3 / 76.2 |
| 100 | 77.7 / 83.2 | 76.4 / 82.8 | 75.9 / 82.2 |
| 150 | 81.5 / 86.8 | 83.8 / 88.3 | 79.8 / 84.9 |
| 200 | 87.2 / 90.6 | 86.5 / 91.0 | 85.8 / 89.9 |
| 250 | 90.8 / 93.6 | 89.8 / 93.1 | 90.0 / 93.3 |
| 300 | 93.5 / 97.4 | 93.2 / 96.1 | 91.5 / 95.2 |
| 350 | 94.1 / 96.9 | 93.3 / 95.9 | 93.3 / 96.0 |
| 400 | 96.0 / 98.5 | 94.9 / 96.9 | 94.9 / 97.6 |

Takeaway so far: no meaningful difference. Both bases start at ~31% and all three curves track within
~2 pts (single seed, so within noise). The uniform-ball prior costs nothing for the base policy, and the
support constraint (gauss_to_ball) neither helps nor hurts here: on this task RFS noise steering apparently
does not drift far off-support anyway (residual_scale 0.01, ±3 clamp).
