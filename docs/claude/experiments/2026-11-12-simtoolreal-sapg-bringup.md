# SimToolReal + SAPG bring-up (Franka+LEAP), 2026-11-12

Smoke (256 envs, 4 assets/type, block 64, 5 epochs, gpu-l40): job 43192895-era fixes -> final pass job after joint7 fix; ~16-20k fps, checkpoint saved.
Scale (24576 envs, block 4096, 3 epochs): job 43194135 passed, no PhysX overflow/OOM/NaN; ~100k fps total (step ~200k, +inference ~160k), ~4 s/epoch; startup ~21 min.
Bring-up bugs fixed: direct/__init__, URDF converter joint_drive, experiment name `0_`, vendored vecenv registry, no-op set_train_info, panda_joint7 unbounded limits (NaN std).
Full run: `scripts/cluster/simtoolreal_sapg.sbatch` (logs in klone `logs/rl_games_sapg/0_simtoolreal_sapg/`, slurm `logs/slurm/stp_sapg-*.out`). Results: see follow-up note once it has trained.
See docs/claude/implementations/simtoolreal-sapg.md.

## Full run status (job 43194989, ~1h of training, 1021 epochs)
Run dir (klone): `logs/rl_games_sapg/0_simtoolreal_sapg/0_2026-11-12_15-55-15/`; tb summary: `scripts/cluster/simtoolreal_tb_summary.py <events file>`.
- rewards/step 45 -> 69 (slow steady rise), episode length ~400/600.
- Not yet learning the task: successes ~0.001, all_goals_hit 0, lift_bonus_rew flat (~33/episode), lifting_rew flat (~9).
- Early (original run needs far more epochs). If still flat after several hours, retune the guessed placement (robot base pose, goal volume, palm/fingertip offsets, arm default pose).
- Known nuisance: `best/model.pth` removal raises a retried exception in the vendored saver (training continues).

## Update at ~2.4h / 1940 epochs
Plateau: rewards/step ~70, episode length ~415, successes ~0.001, lift_bonus ~32, lifting_rew ~8.5 (no further improvement since ~epoch 1000).
Geometry dump at reset (debug job 43197893): base (-0.5,0,0.47); palm z 0.89-0.98, objects z 0.60-0.65 (table top 0.53), goals z 0.62-0.90, palm-object 0.30 m, fingertip-object 0.22-0.50 m, goal-object 0.22 m. Placement is not obviously broken (goals within reach); the hand just starts far from the object.
Open suspects if it never lifts: early terminations (ep len ~415/600), arm default pose starting too high/far, untuned palm/fingertip offsets (0), reward scales vs. a different hand, needs far more epochs. Next: inspect termination causes and a rollout, try a lower/closer arm start.

## Update at ~3.4h / 2919 epochs
Still plateaued: rewards/step ~72, ep length ~400, successes ~0.001, lifting_rew ~9, lift_bonus ~29 (~10% of episodes cross the 0.15 m lift threshold, no sustained lifts), all_goals_hit 0.
Positive signs: fingertip_delta_rew 6 -> 49 (learns to approach), done_fall 93% -> 43%, done_timeout 55%; per-epoch max lifting_rew ~1700 and bonus_rew 1000, so goal hits are reachable in some envs.
Untried: lower/closer arm start pose (hand starts ~0.3 m above object), palm/fingertip offset calibration, rollout video to see what the policy does. Job 43194989 left running (48h limit).

## v2: fingers-down arm start (job 43201499, run 0_2026-11-12_19-40-20)
Found the inherited grasp-env ARM_RESET holds the hand ~horizontal (fingertips +0.13 m in x from palm). CEM in sim (`search_arm_pose.py`, jobs 43201186 and a z=0.92 rerun) gave arm q=[0.5094,0.1869,-0.1946,-2.0585,-0.963,1.1338,0.336]: palm (-0.03,0,0.89), fingers straight down, fingertips z 0.70-0.72 (objects z ~0.63). Now the default in `simtoolreal_env_cfg.py`.
At 622 epochs (~1h): rewards/step 42 (v1 at same epoch ~60), lifting_rew ~12 (v1 ~9), lift_bonus ~30 (same), successes ~0.001. No clear improvement yet; not conclusive this early. Compare again at ~3000 epochs against v1 (rewards ~72, lifting ~9, bonus ~29).
Next if both stay flat: palm/fingertip offset calibration, rollout video, reward-scale check, terminations (done_fall still ~40%).

## v1 vs v2 comparison (v1 5302 epochs / 5.7h, v2 1626 epochs / 2h)
v1: rewards/step ~74, lifting_rew ~9.8, lift_bonus ~30, successes ~0.0005, all_goals_hit 0 (flat since ~epoch 1000).
v2 (fingers-down start): rewards/step ~49 (lower), lifting_rew ~12.6, lift_bonus ~30, successes ~0, all_goals_hit 0.
Conclusion: arm start pose is NOT the bottleneck; both plateau identically (~10% of episodes cross the lift threshold, none sustained). Cancelled v2 (43201499) as redundant; v1 (43194989) left running.
Reward audit: lifting/fingertip/keypoint reward code and object init z / lift threshold match the original (table box identical; object spawns 0.1 m above the table top as in the original). No port bug found.
Remaining suspects: LEAP palm/fingertip offsets (0), real-robot (soft) arm gains vs velocity-delta control, grasp physics (friction/contact offsets for the LEAP hand), exploration; best next step is a policy rollout (play script on the v1 checkpoint) printing fingertip-object distance, contacts and object height, or a video.

## rollout_diag finding, spawn-height fix and v3 (job 43205003)
- rollout_diag on the v1 checkpoint: policy sat still; objects spawned above the table (offset 0.25) fell from 0.631 to ~0.55 after reset, so the lift (`z_lift` vs `_object_init_z`) and fingertip-delta baselines were taken from a non-resting state (reward dead zone).
- Fix: `table_object_z_offset` 0.25 -> 0.18 (commit 34ad6dc). v3 = `simtoolreal_sapg_v3.sbatch`, run dir `0_2026-11-12_21-58-55`.
- v3 at ~764 epochs (~55 min after startup): lifting_rew ~206 (v1/v2: ~9), lift_bonus ~100 (v1/v2: ~30), rewards/step ~291 (v1: ~70). Successes still ~0 and all_goals_hit 0, so goal tracking is not yet learned.
- Caveat: the big lift jump may partly be an easy lift (bumping/pushing) rather than a grasp; verify with rollout_diag on a v3 checkpoint. Next: re-check curves at ~3000 epochs; if successes stay 0, calibrate palm/fingertip offsets and grasp physics.
