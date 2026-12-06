#!/bin/bash
# Meta-episode eval (condition metacube: 3 attempts, same cube pose, fixed cube-noise level per env) of recurrent RFS
# checkpoints vs flat ckpt 150. Physics only. Outputs: $OUT/{results.jsonl,traces__*__metacube_att*.npz,pcrec__*}.
# klone (L40) copy of scripts/cluster/tillicum/eval_recurrent_meta.sbatch.
# Submit: RFS=<comma list of zips> OUT=logs/eval/recurrent_cube/<tag> EXTRA="..." scripts/cluster/submit.sh \
#   scripts/cluster/eval_recurrent_meta.sbatch
#SBATCH --job-name=eval_rec_meta
#SBATCH --account=weirdlab
#SBATCH --partition=gpu-l40
#SBATCH --gres=gpu:l40:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/mmfs1/gscratch/weirdlab/will/UWLab/logs/slurm/%x-%j.out
cd /mmfs1/gscratch/weirdlab/will/UWLab
nvidia-smi --query-gpu=name --format=csv
RFS=${RFS:?set RFS to a comma list of PPO zips}
OUT=${OUT:-logs/eval/recurrent_cube/eval}
NUM_ENVS=${NUM_ENVS:-300}
# EXTRA: extra eval flags, e.g. --base_clean_pc (v8 clean-base runs)
bash scripts/cluster/run_in_container.sh "PYTHONUNBUFFERED=1 ./uwlab.sh -p scripts/eval/eval_rfs_robustness.py \
  --eval_cfg configs/eval/cube_grasp_rfs_joint_abs.yaml --rfs_cfg configs/rl/arm_rfs_joint_recurrent_cfg.yaml \
  --policies $RFS --conditions metacube --num_envs $NUM_ENVS --num_trials 4 --record_pc 10 --output_dir $OUT --headless ${EXTRA:-}"
