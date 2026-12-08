#!/bin/bash
# ICL-RFS (recurrent cube RFS, noisy-base recipe) on the context-smoothed CFM base
# (logs/base/bc_cfm_pcd_cube_rfs150demos100_cubenoise01_..., trained with cube-point noise a ~ U[0,1]).
# Same recipe as the noisy-base runs in docs/claude/experiments/2026-12-07-recurrent-cube-icl-summary.md, except that
# flat ckpt 150 was trained on the original base, so the teacher is a new flat RFS trained on the smoothed base.
# STAGE=flat:    flat RFS on the smoothed base, clean cloud, 150 rollouts (the teacher; same cfg as GraspCube-JointAbs_0509_0950).
# STAGE=distill: on-policy distillation into the recurrent student, base AND actor see the cube-noised cloud
#                (a ~ U[0,1] per meta-episode, eps fixed per meta-episode), 150 rollouts.
# STAGE=ppo:     recurrent PPO from the distilled ckpt 150, same noise setup, 300 rollouts.
# Submit the chain (afterok dependencies): see docs/claude/experiments/2026-12-08-icl-rfs-smoothed-base.md.
#SBATCH --account=weirdlab
#SBATCH --partition=gpu-l40
#SBATCH --gres=gpu:l40:1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=/mmfs1/gscratch/weirdlab/will/UWLab/logs/slurm/%x-%j.out
cd /mmfs1/gscratch/weirdlab/will/UWLab
BASE=logs/base/bc_cfm_pcd_cube_rfs150demos100_cubenoise01_absjoint_h16_hist4_extnoise_fast
TAG=${TAG:-smoothed_s0}
FLAT=GraspCube_flat_${TAG}
DISTILL=RecurrentCube_${TAG}_noisybase_distill_beta0
PPO=RecurrentCube_${TAG}_noisybase_ppo_from_distill
R=4096; ROLL=$((200 * R))  # env steps per rollout (n_steps 200)
COMMON="--task UW-FrankaLeap-GraspCube-JointAbs-v0 --num_envs $R --diffusion_path $BASE --asymmetric_ac --seed 0 \
  --no_eval_video --wandb_project rfs_uwlab --headless"
META="--cfg configs/rl/arm_rfs_joint_recurrent_v8_cfg.yaml --recurrent --meta_episodes 3 --cube_noise 0:1 --fixed_noise"
case $STAGE in
  flat) ARGS="$COMMON --cfg configs/rl/arm_rfs_joint_cfg.yaml --eval_spawn random_1_trial \
          --total_timesteps $((150 * ROLL)) --wandb_run_name $FLAT" ;;
  distill) ARGS="$COMMON $META --distill --dagger_beta 0 --total_timesteps $((150 * ROLL)) \
          --init_from logs/rfs/$FLAT/model_000150.zip --wandb_run_name $DISTILL" ;;
  ppo) ARGS="$COMMON $META --total_timesteps $((300 * ROLL)) \
          --init_from logs/rfs/$DISTILL/model_000150.zip --wandb_run_name $PPO" ;;
  *) echo "STAGE must be flat|distill|ppo" >&2; exit 1 ;;
esac
echo "Job $SLURM_JOB_ID stage $STAGE on $SLURM_NODELIST ($(date)): $ARGS"
bash scripts/cluster/run_in_container.sh "PYTHONUNBUFFERED=1 ./uwlab.sh -p scripts/reinforcement_learning/sb3/rfs/train.py $ARGS"
echo "End: $(date)"
