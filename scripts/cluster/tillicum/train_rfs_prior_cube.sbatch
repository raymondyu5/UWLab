#!/bin/bash
# Flat RFS / ReFORM-PPO on GraspCube (H200), on the bases retrained from the RFS ckpt 150 demos (train_cfm_cube_prior.sbatch):
#   RFS:        BASE=gauss CFG=configs/rl/arm_rfs_joint_cfg.yaml        TAG=rfs
#   ReFORM-PPO: BASE=uball CFG=configs/rl/arm_reform_ppo_joint_cfg.yaml TAG=reformppo
#   ablation (uniform base, unconstrained Gaussian noise): BASE=uball CFG=configs/rl/arm_rfs_joint_cfg.yaml TAG=rfs_ubase
# Same recipe as GraspCube-JointAbs_0509_0950_e7765f (asymmetric AC, 4096 envs, eval every 50 rollouts on all envs).
# Physics-only, no eval video. 24 h max; resume with EXTRA="--checkpoint <zip>".
# Submit: BASE=uball CFG=... TAG=... SEED=1 CLUSTER=tillicum scripts/cluster/submit.sh scripts/cluster/tillicum/train_rfs_prior_cube.sbatch
#SBATCH --job-name=rfs_prior_cube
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
RUN=PriorCube_${TAG}_${BASE}_s${SEED}_h200_${SLURM_JOB_ID}
echo "base $BASE cfg $CFG -> logs/rfs/$RUN"
bash scripts/cluster/tillicum/run_in_container.sh "PYTHONUNBUFFERED=1 ./uwlab.sh -p scripts/reinforcement_learning/sb3/rfs/train.py \
  --task UW-FrankaLeap-GraspCube-JointAbs-v0 --num_envs $NUM_ENVS \
  --diffusion_path logs/base/bc_cfm_pcd_cube_rfs150demos100_${BASE}_absjoint_h16_hist4_extnoise_fast \
  --cfg $CFG --eval_spawn random_1_trial --asymmetric_ac --seed $SEED $EXTRA \
  --no_eval_video --wandb_run_name $RUN --headless"
