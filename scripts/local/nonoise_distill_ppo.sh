#!/usr/bin/env bash
# No-noise ablation of RecurrentCube_distill_beta0_s0_local_1204_2313 -> RecurrentCube_ppo_from_distill_s0_local_1205_0315:
# identical commands except --cube_noise 0:0 (alpha = 0 always: the cube cloud is never noised in training; same
# meta-episodes, memory inputs, feedback, teacher and pipeline). Tests whether noise during training drives the attempt speedup.
# Stage 1: distill (150 rollouts) from flat ckpt 150 (teacher on the clean cloud). Stage 2: PPO (300 rollouts) from its ckpt 150.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=~/.venvs/uwlab/bin/python
STAMP=$(date +%m%d_%H%M)
D=RecurrentCube_nonoise_distill_beta0_s0_local_$STAMP
COMMON="--task UW-FrankaLeap-GraspCube-JointAbs-v0 --num_envs 4096 --diffusion_path logs/base/bc_cfm_pcd_cube_base70_retry40_0508_absjoint_h16_hist4_extnoise_fast --cfg configs/rl/arm_rfs_joint_recurrent_v8_cfg.yaml --asymmetric_ac --recurrent --meta_episodes 3 --cube_noise 0:0 --base_clean_pc --fixed_noise --seed 0 --no_eval_video --headless"
$PY scripts/reinforcement_learning/sb3/rfs/train.py $COMMON --distill --dagger_beta 0 --total_timesteps 122880000 \
    --init_from logs/rfs/GraspCube-JointAbs_0509_0950_e7765f/model_000150.zip --wandb_run_name $D > logs/rfs/$D.log 2>&1
test -f logs/rfs/$D/model_000150.zip
P=RecurrentCube_nonoise_ppo_from_distill_s0_local_$(date +%m%d_%H%M)
$PY scripts/reinforcement_learning/sb3/rfs/train.py $COMMON --total_timesteps 245760000 \
    --init_from logs/rfs/$D/model_000150.zip --wandb_run_name $P > logs/rfs/$P.log 2>&1
