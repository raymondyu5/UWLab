#!/bin/bash
# SimToolReal (Franka+LEAP) + SAPG full run: 24576 envs, expl block size 4096.
# Submit: scripts/cluster/submit.sh scripts/cluster/simtoolreal_sapg.sbatch
# Add `--wandb_activate --wandb_project <p> --wandb_entity <e>` to the python args to log to W&B.
#SBATCH --job-name=p2p_nrow
#SBATCH --account=weirdlab
#SBATCH --partition=gpu-l40
#SBATCH --gres=gpu:l40:1
#SBATCH -c 8
#SBATCH --mem=192G
#SBATCH --time=48:00:00
#SBATCH --output=/mmfs1/gscratch/weirdlab/will/UWLab/logs/slurm/%x-%j.out
cd /mmfs1/gscratch/weirdlab/will/UWLab
bash scripts/cluster/run_in_container.sh "PYTHONUNBUFFERED=1 ./uwlab.sh -p scripts/reinforcement_learning/rl_games_sapg/train.py --task UW-FrankaLeap-Play2Perfect-Play-Direct-v0 --agent rl_games_sapg_cfg_entry_point --headless env.scene.num_envs=24576 agent.params.config.expl_coef_block_size=4096 env.reset.reset_position_noise_x=0.03 env.reset.reset_position_noise_y=0.03"
