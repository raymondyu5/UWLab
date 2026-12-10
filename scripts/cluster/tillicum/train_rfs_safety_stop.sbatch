#!/bin/bash
# RFS on GraspCube from scratch with the real-robot-style safety stop (train.py --safety_stop default): an episode ends
# (terminal) when EE speed > 0.717 m/s, arm joint speed > 1.163x Panda limit or hand/arm-table force > 58 N
# (1.5x the base-policy limits, 58 N force; docs/claude/experiments/2026-12-10-sim2real-safety.md).
# Otherwise the same recipe as GraspCube-JointAbs_0509_0950_e7765f (same base, cfg, asymmetric AC, 4096 envs).
# 24 h max; resume with EXTRA="--checkpoint <zip>".
# Smoke: NUM_ENVS=256 EXTRA="--total_timesteps 154000 --no_eval_at_start" CLUSTER=tillicum scripts/cluster/submit.sh \
#          scripts/cluster/tillicum/train_rfs_safety_stop.sbatch --partition=gpu-h200-mig --gres=gpu:h200_1g.18gb:1 -c 2 --mem=32G --time=1:00:00
# Full:  CLUSTER=tillicum scripts/cluster/submit.sh scripts/cluster/tillicum/train_rfs_safety_stop.sbatch
#SBATCH --job-name=rfs_safety_stop
#SBATCH --account=weirdlab
#SBATCH --partition=gpu-h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:h200:1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=/gpfs/scrubbed/wph52/UWLab/logs/slurm/%x-%j.out
cd /gpfs/scrubbed/wph52/UWLab
nvidia-smi --query-gpu=name,driver_version --format=csv
NUM_ENVS=${NUM_ENVS:-4096}
SEED=${SEED:-42}
EXTRA=${EXTRA:-}
RUN=GraspCube_safetystop_s${SEED}_h200_${SLURM_JOB_ID}
echo "-> logs/rfs/$RUN"
bash scripts/cluster/tillicum/run_in_container.sh "PYTHONUNBUFFERED=1 ./uwlab.sh -p scripts/reinforcement_learning/sb3/rfs/train.py \
  --task UW-FrankaLeap-GraspCube-JointAbs-v0 --num_envs $NUM_ENVS \
  --diffusion_path logs/base/bc_cfm_pcd_cube_base70_retry40_0508_absjoint_h16_hist4_extnoise_fast \
  --cfg configs/rl/arm_rfs_joint_cfg.yaml --eval_spawn random_1_trial --asymmetric_ac --seed $SEED \
  --safety_stop default $EXTRA \
  --no_eval_video --wandb_project rfs_uwlab --wandb_run_name $RUN --headless"
