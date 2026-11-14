#!/bin/bash
# CEM arm start pose search for Play2Perfect, palm target z=0.72 (low start; objects rest at ~0.56).
# Submit: scripts/cluster/submit.sh scripts/cluster/play2perfect_search_arm_pose_72.sbatch
#SBATCH --job-name=p2p_srch72
#SBATCH --account=weirdlab
#SBATCH --partition=gpu-l40
#SBATCH --gres=gpu:l40:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=/mmfs1/gscratch/weirdlab/will/UWLab/logs/slurm/%x-%j.out
cd /mmfs1/gscratch/weirdlab/will/UWLab
bash scripts/cluster/run_in_container.sh "PYTHONUNBUFFERED=1 ./uwlab.sh -p scripts/reinforcement_learning/rl_games_sapg/search_arm_pose.py --task UW-FrankaLeap-Play2Perfect-Play-Direct-v0 --headless --target 0.0 0.0 0.72 env.scene.num_envs=256 env.assets.num_assets_per_type=4"
