#!/bin/bash
# Run the released Play2Perfect Stage-1 play checkpoint (Kuka+Sharpa) in the ORIGINAL play2perfect code, inside the UWLab container.
# Reference repo is bind-mounted read-only at /workspace/p2p; extra deps are pip-installed into a scratch dir.
#SBATCH --job-name=p2p_refplay
#SBATCH --account=weirdlab
#SBATCH --partition=gpu-l40
#SBATCH --gres=gpu:l40:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=/mmfs1/gscratch/weirdlab/will/UWLab/logs/slurm/%x-%j.out
cd /mmfs1/gscratch/weirdlab/will/UWLab
NENV=${NENV:-64}
export EXTRA_APPTAINER_BINDS="--bind /gscratch/weirdlab/will/explorations/play2perfect:/workspace/p2p:ro --bind /gscratch/weirdlab/will/UWLab/pretrained:/workspace/pretrained"
bash scripts/cluster/run_in_container.sh "
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y
./uwlab.sh -p -c 'import isaaclab,sys;print(\"isaaclab\",isaaclab.__file__)'
./uwlab.sh -p -m pip install --quiet --target /workspace/uwlab/outputs/p2p_deps yourdfpy trimesh viser 'gym==0.23.1' termcolor tyro 2>&1 | tail -3
export PYTHONPATH=/workspace/p2p:/workspace/p2p/rl_games:/workspace/uwlab/outputs/p2p_deps:\$PYTHONPATH
mkdir -p /workspace/uwlab/outputs/p2p_ref && cd /workspace/uwlab/outputs/p2p_ref
./uwlab.sh -p /workspace/p2p/isaacsimenvs/train.py --task Isaacsimenvs-Play-Direct-v0 --agent rl_games_sapg_cfg_entry_point --headless --test --checkpoint /workspace/pretrained/play2perfect/play/model.pth env.scene.num_envs=$NENV agent.params.config.expl_coef_block_size=$NENV 2>&1 | grep -v -E 'WARNING|\[Warning\]' | tail -150
"
