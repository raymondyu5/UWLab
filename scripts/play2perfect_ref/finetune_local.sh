#!/bin/bash
# Local (5090) finetune of the released Kuka+Sharpa play ckpt on tight insertion. Usage: NENV=3072 ITERS=30 TAG=probe finetune_local.sh
# NENV must be 6 x block (the play checkpoint has 6 SAPG blocks). minibatch = NENV*16/4.
source ~/.venvs/uwlab/bin/activate
cd /home/willhuey/research/UWLab
export PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y
NENV=${NENV:-3072}; BLK=$((NENV/6)); MB=$((NENV*16/4)); TAG=${TAG:-local}
ITERS=${ITERS:+--max_iterations $ITERS}
CKPT=${CKPT:-/home/willhuey/research/play2perfect_ref/pretrained/play/model.pth}
./uwlab.sh -p scripts/reinforcement_learning/rl_games_sapg/train.py --task UW-KukaSharpa-Play2Perfect-TightInsertion-Direct-v0 \
  --headless $ITERS --checkpoint $CKPT --checkpoint_load_mode weights \
  env.scene.num_envs=$NENV agent.params.config.expl_coef_block_size=$BLK \
  agent.params.config.minibatch_size=$MB agent.params.config.central_value_config.minibatch_size=$MB "$@"
