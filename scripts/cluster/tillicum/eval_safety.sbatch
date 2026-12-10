#!/bin/bash
# Safety-proxy eval (scripts/eval/safety.py traces: arm joint speed/accel, EE speed, hand/arm-table force) on Tillicum
# MIG slices, one array index per policy. Rate-limited controller conditions (ratelimit_<rad/s> per arm joint) plus
# the realistic combinations. 300 envs x 2 trials = 600 meta-episodes per condition.
# Submit: CLUSTER=tillicum scripts/cluster/submit.sh scripts/cluster/tillicum/eval_safety.sbatch --array=0-4
#SBATCH --job-name=s2r_safety
#SBATCH --account=weirdlab
#SBATCH --partition=gpu-h200-mig
#SBATCH --qos=normal
#SBATCH --gres=gpu:h200_1g.18gb:1
#SBATCH -c 2
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=/gpfs/scrubbed/wph52/UWLab/logs/slurm/%x-%A_%a.out
cd /gpfs/scrubbed/wph52/UWLab
R=logs/rfs
POLS=(base
      $R/RecurrentCube_ppo_from_distill_s0_local_1205_0315/model_000300.zip
      $R/RecurrentCube_nonoise_ppo_from_distill_s0_local_1209_0151/model_000300.zip
      $R/GraspCube-JointAbs_0509_0950_e7765f/model_000150.zip
      $R/GraspCube-JointAbs_0509_0950_e7765f/model_000700.zip)
P=${POLS[$SLURM_ARRAY_TASK_ID]}
MILD=pcview+pcdrop_0.5+pcoutlier_0.005+pcoffset_0.01+pclag_1+delay_1
HARD=pcview+pcdrop_0.5+pcoutlier_0.01+pcoffset_0.03+pclag_2+delay_1+armgain_0.7+mass_2.5
CONDS=nominal,ratelimit_1.0,ratelimit_0.5,ratelimit_0.25,$MILD,$MILD+ratelimit_0.5,$HARD,$HARD+ratelimit_0.5
OUT=logs/eval/safety/p$SLURM_ARRAY_TASK_ID
mkdir -p $OUT
bash scripts/cluster/tillicum/run_in_container.sh "PYTHONUNBUFFERED=1 ./uwlab.sh -p scripts/eval/eval_rfs_robustness.py \
  --eval_cfg configs/eval/cube_grasp_rfs_joint_abs.yaml --rfs_cfg configs/rl/arm_rfs_joint_recurrent_cfg.yaml \
  --policies $P --conditions $CONDS --meta_all --base_clean_pc --fixed_noise \
  --num_envs 300 --num_trials 2 --seed 1 --output_dir $OUT --headless"
