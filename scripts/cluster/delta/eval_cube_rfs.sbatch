#!/bin/bash
# RFS cube grasp eval (64 envs x random_5_trials) + Warp-rendered video on one Delta A40.
# Results: $OUT/eval/step_0000000000/{results.json,videos/}.
# Submit: CLUSTER=delta scripts/cluster/submit.sh scripts/cluster/delta/eval_cube_rfs.sbatch
# Cost: 1 A40 = 0.5 GPU-hr/hr of the 200 GPU-hr bkeu allocation (16 CPUs / <=62G RAM cost nothing extra).
#SBATCH --job-name=eval_cube_rfs
#SBATCH --account=bkeu-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH -c 16
#SBATCH --mem=60G
#SBATCH --time=00:30:00
#SBATCH --output=/work/nvme/bkeu/whuey/UWLab/logs/slurm/%x-%j.out
cd /work/nvme/bkeu/whuey/UWLab
nvidia-smi --query-gpu=name,driver_version --format=csv
RFS=${RFS:-logs/rfs/GraspCube-JointAbs_0509_0950_e7765f/model_000150.zip}
NUM_ENVS=${NUM_ENVS:-64}
OUT=${OUT:-logs/eval/cube_rfs_delta}
bash scripts/cluster/delta/run_in_container.sh "./uwlab.sh -p scripts/eval/play_rfs_wrapper.py --eval_cfg configs/eval/cube_grasp_rfs_joint_abs.yaml --rfs_cfg configs/rl/arm_rfs_joint_cfg.yaml --rfs_checkpoint $RFS --output_dir $OUT --headless --num_envs $NUM_ENVS"
