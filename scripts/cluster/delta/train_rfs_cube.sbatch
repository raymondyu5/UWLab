#!/bin/bash
# Flat RFS on GraspCube on one Delta A40: same recipe as GraspCube-JointAbs_0509_0950_e7765f (base
# bc_cfm_pcd_cube_base70_retry40_..., arm_rfs_joint_cfg.yaml, asymmetric AC, 4096 envs). Eval videos via Warp.
# No wandb credentials on Delta: progress in the slurm log; checkpoints in logs/rfs/<run>/.
# Submit: CLUSTER=delta scripts/cluster/submit.sh scripts/cluster/delta/train_rfs_cube.sbatch [--time=HH:MM:SS]
# Cost: 0.5 GPU-hr per hour of the 200 GPU-hr bkeu allocation; max --time 48h. Resume with --checkpoint (CFG/TAG/SEED env).
#SBATCH --job-name=train_rfs_cube
#SBATCH --account=bkeu-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH -c 16
#SBATCH --mem=60G
#SBATCH --time=02:00:00
#SBATCH --output=/work/nvme/bkeu/whuey/UWLab/logs/slurm/%x-%j.out
cd /work/nvme/bkeu/whuey/UWLab
nvidia-smi --query-gpu=name,driver_version --format=csv
NUM_ENVS=${NUM_ENVS:-4096}
SEED=${SEED:-1}
CFG=${CFG:-configs/rl/arm_rfs_joint_cfg.yaml}
TAG=${TAG:-flat}
RUN=RFSCube_${TAG}_s${SEED}_delta_${SLURM_JOB_ID}
bash scripts/cluster/delta/run_in_container.sh "PYTHONUNBUFFERED=1 ./uwlab.sh -p scripts/reinforcement_learning/sb3/rfs/train.py \
  --task UW-FrankaLeap-GraspCube-JointAbs-v0 --num_envs $NUM_ENVS \
  --diffusion_path logs/base/bc_cfm_pcd_cube_base70_retry40_0508_absjoint_h16_hist4_extnoise_fast \
  --cfg $CFG --eval_spawn random_1_trial --asymmetric_ac --seed $SEED \
  --wandb_run_name $RUN --headless"
