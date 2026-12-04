#!/bin/bash
# Recurrent RFS on GraspCube (H200): LSTM actor+critic, 3-episode meta-episodes (pinned cube pose, equal-length attempts),
# cube point-cloud noise a ~ U[0,1] per meta-episode ramped over the attempts early in training (CURRIC), warm start
# from flat RFS ckpt 150. Same as scripts/cluster/train_recurrent_cube.sbatch.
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
CURRIC=${CURRIC:-500}  # noise curriculum: per-attempt ramp decaying to 0 over this many rollouts (0 = off)
SEED=${SEED:-1}
CFG=${CFG:-configs/rl/arm_rfs_joint_recurrent_cfg.yaml}
TAG=${TAG:-v6}  # v7 = v6 + memory_adam_eps (configs/rl/arm_rfs_joint_recurrent_memeps_cfg.yaml)
EXTRA=${EXTRA:-}  # extra train.py flags, e.g. "--per_episode_noise --base_clean_pc" (v8)
RUN=RecurrentCube_${TAG}_meta3_noise0-1_curric${CURRIC}_h200_${SLURM_JOB_ID}
bash scripts/cluster/tillicum/run_in_container.sh "PYTHONUNBUFFERED=1 ./uwlab.sh -p scripts/reinforcement_learning/sb3/rfs/train.py \
  --task UW-FrankaLeap-GraspCube-JointAbs-v0 --num_envs $NUM_ENVS \
  --diffusion_path logs/base/bc_cfm_pcd_cube_base70_retry40_0508_absjoint_h16_hist4_extnoise_fast \
  --cfg $CFG --asymmetric_ac \
  --recurrent --meta_episodes 3 --cube_noise 0:1 --noise_curriculum $CURRIC --seed $SEED $EXTRA \
  --init_from logs/rfs/GraspCube-JointAbs_0509_0950_e7765f/model_000150.zip \
  --no_eval_video --wandb_run_name $RUN --headless"
