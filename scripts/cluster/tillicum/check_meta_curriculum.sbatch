#!/bin/bash
# Smoke test for equal-length meta-episodes + noise curriculum + first-grasp logging:
#   1) scripts/eval/check_meta_episodes.py (16 envs, curriculum 0.5): pinned pose, alpha = base * ramp, equal lengths;
#   2) 3-rollout recurrent training run (256 envs, --noise_curriculum 4) to exercise MetaTrainLogCallback.
# CHECK_ARGS / TRAIN_ARGS / CFG override the defaults (v8: CHECK_ARGS='--curriculum 0 --per_episode --base_clean_pc'
#   TRAIN_ARGS='--per_episode_noise --base_clean_pc' CFG=configs/rl/arm_rfs_joint_recurrent_v8_cfg.yaml).
# Submit (MIG): CLUSTER=tillicum scripts/cluster/submit.sh scripts/cluster/tillicum/check_meta_curriculum.sbatch \
#   --partition=gpu-h200-mig --gres=gpu:h200_1g.18gb:1 --qos=normal -c 2 --mem=48G
#SBATCH --job-name=check_meta
#SBATCH --account=weirdlab
#SBATCH --partition=gpu-h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:h200:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/scrubbed/wph52/UWLab/logs/slurm/%x-%j.out
cd /gpfs/scrubbed/wph52/UWLab
bash scripts/cluster/tillicum/run_in_container.sh "PYTHONUNBUFFERED=1 ./uwlab.sh -p scripts/eval/check_meta_episodes.py --num_envs 16 ${CHECK_ARGS:---curriculum 0.5} --headless"
bash scripts/cluster/tillicum/run_in_container.sh "PYTHONUNBUFFERED=1 ./uwlab.sh -p scripts/reinforcement_learning/sb3/rfs/train.py \
  --task UW-FrankaLeap-GraspCube-JointAbs-v0 --num_envs 256 \
  --diffusion_path logs/base/bc_cfm_pcd_cube_base70_retry40_0508_absjoint_h16_hist4_extnoise_fast \
  --cfg ${CFG:-configs/rl/arm_rfs_joint_recurrent_cfg.yaml} --asymmetric_ac \
  --recurrent --meta_episodes 3 --cube_noise 0:1 ${TRAIN_ARGS:---noise_curriculum 4} --total_timesteps 153600 \
  --init_from logs/rfs/GraspCube-JointAbs_0509_0950_e7765f/model_000150.zip \
  --no_eval_video --wandb_run_name smoke_meta_curriculum_${SLURM_JOB_ID} --headless"
