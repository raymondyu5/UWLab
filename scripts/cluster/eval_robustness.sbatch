#!/bin/bash
# Robustness eval (scripts/eval/eval_rfs_robustness.py). Submit with
#   scripts/cluster/submit.sh scripts/cluster/eval_robustness.sbatch --job-name=rob_<x> \
#     --export=ALL,POLICIES=<a+b>,CONDITIONS=<c+d>  ('+'-separated: sbatch --export splits on commas),OUT=<logs/...>,NUM_ENVS=512,NUM_TRIALS=2[,EXTRA=--video][,PC_LEVELS=0+0.1+1]
#SBATCH --account=weirdlab
#SBATCH --partition=gpu-l40
#SBATCH --gres=gpu:l40:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/mmfs1/gscratch/weirdlab/will/UWLab/logs/slurm/%x-%j.out
cd /mmfs1/gscratch/weirdlab/will/UWLab
POLICIES=${POLICIES//+/,}; CONDITIONS=${CONDITIONS//+/,}
[ -n "$PC_LEVELS" ] && EXTRA="$EXTRA --pc_noise_levels ${PC_LEVELS//+/,}"
EVAL_CFG=${EVAL_CFG:-configs/eval/cube_grasp_rfs_joint_abs.yaml}
bash scripts/cluster/run_in_container.sh "./uwlab.sh -p scripts/eval/eval_rfs_robustness.py --eval_cfg ${EVAL_CFG} --policies ${POLICIES} --conditions ${CONDITIONS} --num_envs ${NUM_ENVS:-512} --num_trials ${NUM_TRIALS:-2} --seed ${SEED:-1} --output_dir ${OUT} --headless ${EXTRA}"
