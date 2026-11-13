#!/bin/bash
# Roll out the v1 SAPG checkpoint (24 envs, 6 blocks of 4) and print behaviour diagnostics.
#SBATCH --job-name=stp_roll
#SBATCH --account=weirdlab
#SBATCH --partition=gpu-l40
#SBATCH --gres=gpu:l40:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --output=/mmfs1/gscratch/weirdlab/will/UWLab/logs/slurm/%x-%j.out
cd /mmfs1/gscratch/weirdlab/will/UWLab
CKPT=${CKPT:-/workspace/uwlab/logs/rl_games_sapg/0_simtoolreal_sapg/0_2026-11-12_21-58-55/nn/0_simtoolreal_sapg.pth}
bash scripts/cluster/run_in_container.sh "PYTHONUNBUFFERED=1 ./uwlab.sh -p scripts/reinforcement_learning/rl_games_sapg/rollout_diag.py --task UW-FrankaLeap-SimToolReal-Direct-v0 --headless --checkpoint $CKPT env.scene.num_envs=24 env.assets.num_assets_per_type=4 agent.params.config.expl_coef_block_size=4"
