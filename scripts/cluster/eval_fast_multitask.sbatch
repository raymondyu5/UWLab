#!/bin/bash
# fast_substeps equivalence on more tasks: baseline vs fast RFS eval (same seed/spawns), 64 envs x random_5_trials.
# Submit: scripts/cluster/submit.sh scripts/cluster/eval_fast_multitask.sbatch
#SBATCH --job-name=eval_fast_multi
#SBATCH --account=weirdlab
#SBATCH --partition=gpu-l40
#SBATCH --gres=gpu:l40:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --output=/mmfs1/gscratch/weirdlab/will/UWLab/logs/slurm/%x-%j.out
cd /mmfs1/gscratch/weirdlab/will/UWLab
for NAME in credit_card plate_in_dishrack bottle_random_resets; do
  for V in base fast; do
    CFG=arm_rfs_joint_cfg.yaml; [ $V = fast ] && CFG=arm_rfs_joint_cfg_fast.yaml
    echo "=== EVAL $NAME $V ==="
    bash scripts/cluster/run_in_container.sh "./uwlab.sh -p scripts/eval/play_rfs_wrapper.py --eval_cfg configs/eval/${NAME}_rfs_joint_abs.yaml --rfs_cfg configs/rl/$CFG --output_dir logs/eval/multi_${NAME}_$V --headless --num_envs 64 record_video=false"
  done
done
