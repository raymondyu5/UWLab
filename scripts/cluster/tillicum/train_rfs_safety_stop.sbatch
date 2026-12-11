#!/bin/bash
# ReFORM-PPO (default) or RFS on GraspCube from scratch with the real-robot-style safety stop (train.py --safety_stop default): an episode ends
# (terminal) when EE speed > 0.717 m/s, arm joint speed > 1.163x Panda limit or hand/arm-table force > 58 N
# (1.5x the base-policy limits, 58 N force; docs/claude/experiments/2026-12-10-sim2real-safety.md).
# Otherwise the same recipe as train_rfs_prior_cube.sbatch (ReFORM-PPO: uball base + arm_reform_ppo_joint_cfg;
# RFS: BASE=gauss CFG=configs/rl/arm_rfs_joint_cfg.yaml TAG=rfs), so it pairs with those runs at the same SEED.
# 24 h max; resume with EXTRA="--checkpoint <zip>".
# Smoke: NUM_ENVS=256 EXTRA="--total_timesteps 154000 --no_eval_at_start" CLUSTER=tillicum scripts/cluster/submit.sh \
#          scripts/cluster/tillicum/train_rfs_safety_stop.sbatch --partition=gpu-h200-mig --gres=gpu:h200_1g.18gb:1 -c 2 --mem=32G --time=1:00:00
# Dynamics randomization: TAG=reformppo_dynrand EXTRA="--dyn_rand default" CLUSTER=tillicum scripts/cluster/submit.sh <this>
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
SEED=${SEED:-1}
BASE=${BASE:-uball}
CFG=${CFG:-configs/rl/arm_reform_ppo_joint_cfg.yaml}
TAG=${TAG:-reformppo}
EXTRA=${EXTRA:-}
RUN=PriorCube_${TAG}_${BASE}_safetystop_s${SEED}_h200_${SLURM_JOB_ID}
echo "-> logs/rfs/$RUN"
bash scripts/cluster/tillicum/run_in_container.sh "PYTHONUNBUFFERED=1 ./uwlab.sh -p scripts/reinforcement_learning/sb3/rfs/train.py \
  --task UW-FrankaLeap-GraspCube-JointAbs-v0 --num_envs $NUM_ENVS \
  --diffusion_path logs/base/bc_cfm_pcd_cube_rfs150demos100_${BASE}_absjoint_h16_hist4_extnoise_fast \
  --cfg $CFG --eval_spawn random_1_trial --asymmetric_ac --seed $SEED \
  --safety_stop default $EXTRA \
  --no_eval_video --wandb_run_name $RUN --headless"
