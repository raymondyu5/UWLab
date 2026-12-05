#!/bin/bash
# Asymmetric on-policy distillation (ASTEROID-style warm start, distill.py) of flat cube RFS ckpt 150 (teacher, clean
# cloud) into the recurrent student (noisy cloud, memory = proprio/action/reward: arm_rfs_joint_recurrent_v8_cfg.yaml).
# 3-attempt meta-episodes, cube noise a ~ U[0,1] per meta-episode with eps fixed per meta-episode, base sees clean cloud.
# Progress in the slurm log and <run>/meta_train.jsonl (no wandb here). Checkpoints every 50 rollouts.
# Submit: CLUSTER=delta [SEED=1 BETA=0 BETA_ROLLOUTS=0 ROLLOUTS=150] scripts/cluster/submit.sh scripts/cluster/delta/distill_recurrent_cube.sbatch
#SBATCH --job-name=distill_cube
#SBATCH --account=bkeu-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH -c 16
#SBATCH --mem=60G
#SBATCH --time=12:00:00
#SBATCH --output=/work/nvme/bkeu/whuey/UWLab/logs/slurm/%x-%j.out
cd /work/nvme/bkeu/whuey/UWLab
nvidia-smi --query-gpu=name,driver_version --format=csv
NUM_ENVS=${NUM_ENVS:-4096}
SEED=${SEED:-1}
CFG=${CFG:-configs/rl/arm_rfs_joint_recurrent_v8_cfg.yaml}
BETA=${BETA:-0}                  # DAgger: P(teacher executes a whole meta-episode)
BETA_ROLLOUTS=${BETA_ROLLOUTS:-0}  # decay BETA to 0 over this many rollouts (0 = constant)
ROLLOUTS=${ROLLOUTS:-150}
TAG=${TAG:-distill}
EXTRA=${EXTRA:-}
TOTAL=$((ROLLOUTS * 200 * NUM_ENVS))
RUN=RecurrentCube_${TAG}_beta${BETA}_s${SEED}_a40_${SLURM_JOB_ID}
bash scripts/cluster/delta/run_in_container.sh "PYTHONUNBUFFERED=1 ./uwlab.sh -p scripts/reinforcement_learning/sb3/rfs/train.py \
  --task UW-FrankaLeap-GraspCube-JointAbs-v0 --num_envs $NUM_ENVS \
  --diffusion_path logs/base/bc_cfm_pcd_cube_base70_retry40_0508_absjoint_h16_hist4_extnoise_fast \
  --cfg $CFG --asymmetric_ac --recurrent --meta_episodes 3 --cube_noise 0:1 --base_clean_pc --fixed_noise \
  --distill --dagger_beta $BETA --dagger_beta_rollouts $BETA_ROLLOUTS --seed $SEED --total_timesteps $TOTAL $EXTRA \
  --init_from logs/rfs/GraspCube-JointAbs_0509_0950_e7765f/model_000150.zip \
  --no_eval_video --wandb_run_name $RUN --headless"
