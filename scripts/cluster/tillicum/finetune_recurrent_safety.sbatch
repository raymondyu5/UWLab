#!/bin/bash
# Recurrent fine-tune of a flat ReFORM-PPO cube checkpoint trained with the safety stop + dynamics randomization
# (default: PriorCube_reformppo_dynrand_uball_safetystop_s1_h200_614040 ckpt 700), keeping both on:
#   3-attempt meta-episodes, cube point-cloud noise a ~ U[0,1] per meta-episode (eps fixed per meta-episode),
#   base sees the clean cloud, safety stop (1.5x base limits, 58 N), dyn rand (gains/delay/mass drawn once per
#   meta-episode). Memory = proprio/action/reward (arm_reform_ppo_joint_recurrent_cfg.yaml).
# MODE=distill: ASTEROID-style on-policy distillation of the flat INIT (teacher, clean cloud) into the recurrent student.
# MODE=ppo:     recurrent PPO from INIT (a distilled recurrent .zip).
# Submit: MODE=distill|ppo INIT=<zip> [ROLLOUTS=150 NUM_ENVS=4096 SEED=1 TAG=...] CLUSTER=tillicum \
#         scripts/cluster/submit.sh scripts/cluster/tillicum/finetune_recurrent_safety.sbatch [--time=...]
#SBATCH --job-name=rec_safety
#SBATCH --account=weirdlab
#SBATCH --partition=gpu-h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:h200:1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH --time=20:00:00
#SBATCH --output=/gpfs/scrubbed/wph52/UWLab/logs/slurm/%x-%j.out
cd /gpfs/scrubbed/wph52/UWLab
nvidia-smi --query-gpu=name,driver_version --format=csv
NUM_ENVS=${NUM_ENVS:-4096}
SEED=${SEED:-1}
MODE=${MODE:-distill}
CFG=${CFG:-configs/rl/arm_reform_ppo_joint_recurrent_cfg.yaml}
INIT=${INIT:-logs/rfs/PriorCube_reformppo_dynrand_uball_safetystop_s1_h200_614040/model_000700.zip}
ROLLOUTS=${ROLLOUTS:-150}
# NOISE: cube point-cloud noise range lo:hi (0:0 = no observation noise, a control for the cross-attempt speedup)
TAG=${TAG:-dyn700}
EXTRA=${EXTRA:-}
TOTAL=$((ROLLOUTS * 200 * NUM_ENVS))
if [ "$MODE" = distill ]; then MODEARGS="--distill --dagger_beta 0 --dagger_beta_rollouts 0"; else MODEARGS=""; fi
RUN=RecurrentCubeSafety_${TAG}_${MODE}_s${SEED}_h200_${SLURM_JOB_ID}
echo "-> logs/rfs/$RUN  (init $INIT)"
bash scripts/cluster/tillicum/run_in_container.sh "PYTHONUNBUFFERED=1 ./uwlab.sh -p scripts/reinforcement_learning/sb3/rfs/train.py \
  --task UW-FrankaLeap-GraspCube-JointAbs-v0 --num_envs $NUM_ENVS \
  --diffusion_path logs/base/bc_cfm_pcd_cube_rfs150demos100_uball_absjoint_h16_hist4_extnoise_fast \
  --cfg $CFG --asymmetric_ac --recurrent --meta_episodes 3 --cube_noise ${NOISE:-0:1} --base_clean_pc --fixed_noise \
  --safety_stop default --dyn_rand default $MODEARGS --init_from $INIT \
  --seed $SEED --total_timesteps $TOTAL $EXTRA --no_eval_video --wandb_run_name $RUN --headless"
