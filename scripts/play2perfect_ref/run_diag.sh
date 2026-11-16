#!/bin/bash
R=$HOME/research/play2perfect_ref
export PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y
cd $R/repo
NENV=${NENV:-24}; BLK=${BLK:-4}
timeout ${TMO:-1500} ~/.venvs/uwlab/bin/python $R/diag_wrapper.py --task Isaacsimenvs-Play-Direct-v0 \
  --agent rl_games_sapg_cfg_entry_point --headless --test --checkpoint $R/pretrained/play/model.pth \
  env.scene.num_envs=$NENV agent.params.config.expl_coef_block_size=$BLK
