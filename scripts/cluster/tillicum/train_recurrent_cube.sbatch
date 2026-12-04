#!/bin/bash
# Recurrent RFS on GraspCube (H200): LSTM actor+critic, 3-episode meta-episodes (pinned cube pose), cube point-cloud
# noise a ~ U[0,1] per meta-episode, warm start from flat RFS ckpt 150. Same as scripts/cluster/train_recurrent_cube.sbatch.
# Physics-only (no cameras, no eval video). No wandb credentials here: progress in the log and <run>/meta_train.jsonl.
# 24 h max (weirdlab QoS: normal/debug/interactive); to continue, resubmit with train.py --checkpoint <last model_*.zip>.
# Submit: CLUSTER=tillicum scripts/cluster/submit.sh scripts/cluster/tillicum/train_recurrent_cube.sbatch
#SBATCH --job-name=rec_cube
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
RUN=RecurrentCube_v5_meta3_noise0-1_h200_${SLURM_JOB_ID}
bash scripts/cluster/tillicum/run_in_container.sh "PYTHONUNBUFFERED=1 ./uwlab.sh -p scripts/reinforcement_learning/sb3/rfs/train.py \
  --task UW-FrankaLeap-GraspCube-JointAbs-v0 --num_envs $NUM_ENVS \
  --diffusion_path logs/base/bc_cfm_pcd_cube_base70_retry40_0508_absjoint_h16_hist4_extnoise_fast \
  --cfg configs/rl/arm_rfs_joint_recurrent_cfg.yaml --asymmetric_ac \
  --recurrent --meta_episodes 3 --cube_noise 0:1 \
  --init_from logs/rfs/GraspCube-JointAbs_0509_0950_e7765f/model_000150.zip \
  --no_eval_video --wandb_run_name $RUN --headless"
