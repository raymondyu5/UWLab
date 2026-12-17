#!/bin/bash
# RMA on RFS (scripts/reinforcement_learning/sb3/rfs/rma.py), same recipe as the RFS baseline
# PriorCube_reformppo_dynrand_uball_safetystop_s1_h200_614040 (uniform-ball base, safety stop, --dyn_rand default, seed 1).
# MODE=phase1: policy + dynamics encoder by PPO from scratch (600M steps = 733 rollouts, ~17-18 h; resume: EXTRA="--checkpoint <zip>").
# MODE=phase2 INIT=<phase-1 zip>: adaptation module on the frozen policy (ROLLOUTS, default 100 = 82M steps).
# MODE=smoke: tiny phase 1 -> phase 2 -> eval, on a MIG slice:
#   MODE=smoke CLUSTER=tillicum scripts/cluster/submit.sh scripts/cluster/tillicum/train_rma.sbatch \
#     --partition=gpu-h200-mig --gres=gpu:h200_1g.18gb:1 -c 2 --mem=32G --time=1:00:00
#SBATCH --job-name=rma
#SBATCH --account=weirdlab
#SBATCH --partition=gpu-h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:h200:1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=/gpfs/scrubbed/wph52/UWLab/logs/slurm/%x-%j.out
set -e
cd /gpfs/scrubbed/wph52/UWLab
nvidia-smi --query-gpu=name,driver_version --format=csv
SEED=${SEED:-1}
MODE=${MODE:-phase1}
NUM_ENVS=${NUM_ENVS:-4096}
train() {  # run name, extra args
  echo "-> logs/rfs/$1"
  bash scripts/cluster/tillicum/run_in_container.sh "PYTHONUNBUFFERED=1 ./uwlab.sh -p scripts/reinforcement_learning/sb3/rfs/train.py \
    --task UW-FrankaLeap-GraspCube-JointAbs-v0 --num_envs $NUM_ENVS \
    --diffusion_path logs/base/bc_cfm_pcd_cube_rfs150demos100_uball_absjoint_h16_hist4_extnoise_fast \
    --cfg configs/rl/arm_reform_ppo_joint_cfg.yaml --eval_spawn random_1_trial --asymmetric_ac --seed $SEED \
    --safety_stop default --dyn_rand default --no_eval_video --wandb_run_name $1 --headless $2"
}
case $MODE in
  phase1) train RMACube_phase1_s${SEED}_h200_$SLURM_JOB_ID "--rma $EXTRA" ;;
  phase2) train RMACube_phase2_s${SEED}_h200_$SLURM_JOB_ID \
            "--rma_adapt ${INIT:?set INIT} --total_timesteps $((${ROLLOUTS:-100} * 200 * NUM_ENVS)) $EXTRA" ;;
  smoke)
    NUM_ENVS=64; N=$((200 * NUM_ENVS))
    train RMACube_smoke1_$SLURM_JOB_ID "--rma --total_timesteps $((2 * N)) --eval_interval 1"
    test -f logs/rfs/RMACube_smoke1_$SLURM_JOB_ID/model.zip
    train RMACube_smoke2_$SLURM_JOB_ID "--rma_adapt logs/rfs/RMACube_smoke1_$SLURM_JOB_ID/model.zip --total_timesteps $((3 * N))"
    RMA=logs/rfs/RMACube_smoke2_$SLURM_JOB_ID/model.zip
    test -f $RMA
    RMA=$RMA NUM_ENVS=64 NUM_TRIALS=1 OUT=logs/eval/rma/smoke_$SLURM_JOB_ID \
      CONDS=dyn_indist,dyn_xsoft+delay_2,armgain_0.4,nominal bash scripts/cluster/tillicum/eval_rma.sbatch
    ;;
esac
