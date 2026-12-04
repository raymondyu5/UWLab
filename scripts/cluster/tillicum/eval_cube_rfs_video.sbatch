#!/bin/bash
# RFS cube grasp policy on one H200, with videos rendered by the Warp viewport (no --enable_cameras).
# Videos: logs/eval/cube_rfs_h200/eval/step_0000000000/videos/*.mp4, metrics: .../results.json
#SBATCH --job-name=uwlab_eval_cube_rfs_h200
#SBATCH --account=weirdlab
#SBATCH --partition=gpu-h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:h200:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/scrubbed/wph52/UWLab/logs/slurm/%x-%j.out
cd /gpfs/scrubbed/wph52/UWLab
nvidia-smi --query-gpu=name,driver_version --format=csv
RFS=${RFS:-logs/rfs/GraspCube-JointAbs_0509_0950_e7765f/model_000150.zip}
NUM_ENVS=${NUM_ENVS:-64}
OUT=${OUT:-logs/eval/cube_rfs_h200}
bash scripts/cluster/tillicum/run_in_container.sh "./uwlab.sh -p scripts/eval/play_rfs_wrapper.py --eval_cfg configs/eval/cube_grasp_rfs_joint_abs.yaml --rfs_cfg configs/rl/arm_rfs_joint_cfg.yaml --rfs_checkpoint $RFS --output_dir $OUT --headless --num_envs $NUM_ENVS"
