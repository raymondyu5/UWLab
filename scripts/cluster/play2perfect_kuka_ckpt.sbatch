#!/bin/bash
# Roll out the released Play2Perfect Kuka+Sharpa play checkpoint on the UWLab port (UW-KukaSharpa-Play2Perfect-Play-Direct-v0)
# with UWLab's rl_games_sapg runner, inside the UWLab container. Needs assets/play2perfect (gitignored; rsync it) and pretrained/play2perfect/play/model.pth.
#SBATCH --job-name=p2p_kuka_ckpt
#SBATCH --account=weirdlab
#SBATCH --partition=gpu-l40
#SBATCH --gres=gpu:l40:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/mmfs1/gscratch/weirdlab/will/UWLab/logs/slurm/%x-%j.out
cd /mmfs1/gscratch/weirdlab/will/UWLab
export EXTRA_APPTAINER_BINDS="--bind /gscratch/weirdlab/will/UWLab/pretrained:/workspace/pretrained"
bash scripts/cluster/run_in_container.sh "PYTHONUNBUFFERED=1 ./uwlab.sh -p scripts/reinforcement_learning/rl_games_sapg/play_ckpt_diag.py --headless --checkpoint /workspace/pretrained/play2perfect/play/model.pth --steps 1500 env.scene.num_envs=${NENV:-24} agent.params.config.expl_coef_block_size=${BLK:-4} 2>&1 | grep -v -E 'WARNING|\[Warning\]' | tail -80"
