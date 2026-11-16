#!/bin/bash
# Play2Perfect Stage 2: finetune the released Kuka+Sharpa play checkpoint on tight insertion (L-peg, 0.5 mm) with SAPG.
# 24576 envs = 6 blocks x 4096 (the play checkpoint has exactly 6 SAPG blocks, so env count must be 6 x block). Weights-only init.
# Needs assets/play2perfect (gitignored; rsync) and pretrained/play2perfect/play/model.pth.
#SBATCH --job-name=p2p_tight
#SBATCH --account=weirdlab
#SBATCH --partition=gpu-l40
#SBATCH --gres=gpu:l40:1
#SBATCH -c 8
#SBATCH --mem=192G
#SBATCH --time=48:00:00
#SBATCH --output=/mmfs1/gscratch/weirdlab/will/UWLab/logs/slurm/%x-%j.out
cd /mmfs1/gscratch/weirdlab/will/UWLab
NENV=${NENV:-24576}; BLK=${BLK:-4096}
export EXTRA_APPTAINER_BINDS="--bind /gscratch/weirdlab/will/UWLab/pretrained:/workspace/pretrained"
bash scripts/cluster/run_in_container.sh "PYTHONUNBUFFERED=1 ./uwlab.sh -p scripts/reinforcement_learning/rl_games_sapg/train.py --task UW-KukaSharpa-Play2Perfect-TightInsertion-Direct-v0 --agent rl_games_sapg_cfg_entry_point --headless --checkpoint /workspace/pretrained/play2perfect/play/model.pth --checkpoint_load_mode weights env.scene.num_envs=$NENV agent.params.config.expl_coef_block_size=$BLK"
