#!/bin/bash
# Smoke test: Play2Perfect Play (Franka+LEAP) + SAPG with few envs/assets and a few epochs.
# Submit: scripts/cluster/submit.sh scripts/cluster/play2perfect_smoke.sbatch
#SBATCH --job-name=p2p_smoke
#SBATCH --account=weirdlab
#SBATCH --partition=gpu-l40
#SBATCH --gres=gpu:l40:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --output=/mmfs1/gscratch/weirdlab/will/UWLab/logs/slurm/%x-%j.out
cd /mmfs1/gscratch/weirdlab/will/UWLab
bash scripts/cluster/run_in_container.sh "PYTHONUNBUFFERED=1 ./uwlab.sh -p scripts/reinforcement_learning/rl_games_sapg/train.py --task UW-FrankaLeap-Play2Perfect-Play-Direct-v0 --agent rl_games_sapg_cfg_entry_point --headless --max_iterations 5 env.scene.num_envs=256 env.assets.num_assets_per_type=4 agent.params.config.expl_coef_block_size=64 agent.params.config.minibatch_size=1024 agent.params.config.central_value_config.minibatch_size=1024"
