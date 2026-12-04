#!/bin/bash
# Recurrent RFS on GraspCube: LSTM actor+critic, 3-episode meta-episodes (pinned cube pose), cube point-cloud noise
# a ~ U[0,1] per meta-episode, warm start from the flat RFS ckpt 150. See docs/claude/implementations/recurrent-rfs.md.
# Submit: scripts/cluster/submit.sh scripts/cluster/train_recurrent_cube.sbatch
# Env overrides: NOISE (default 0:1), INIT (flat zip), NUM_ENVS (4096), EXTRA (extra train.py args)
#SBATCH --job-name=rec_cube
#SBATCH --account=weirdlab
#SBATCH --partition=gpu-l40
#SBATCH --gres=gpu:l40:1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --output=/mmfs1/gscratch/weirdlab/will/UWLab/logs/slurm/%x-%j.out
cd /mmfs1/gscratch/weirdlab/will/UWLab
NOISE=${NOISE:-0:1}
INIT=${INIT:-logs/rfs/GraspCube-JointAbs_0509_0950_e7765f/model_000150.zip}
NUM_ENVS=${NUM_ENVS:-4096}
RUN=${RUN:-RecurrentCube_meta3_noise${NOISE/:/-}_${SLURM_JOB_ID}}
bash scripts/cluster/run_in_container.sh "PYTHONUNBUFFERED=1 ./uwlab.sh -p scripts/reinforcement_learning/sb3/rfs/train.py \
  --task UW-FrankaLeap-GraspCube-JointAbs-v0 --num_envs $NUM_ENVS \
  --diffusion_path logs/base/bc_cfm_pcd_cube_base70_retry40_0508_absjoint_h16_hist4_extnoise_fast \
  --cfg configs/rl/arm_rfs_joint_recurrent_cfg.yaml --asymmetric_ac \
  --recurrent --meta_episodes 3 --cube_noise $NOISE --init_from $INIT \
  --no_eval_video --wandb_project rfs_uwlab --wandb_run_name $RUN --headless $EXTRA"
