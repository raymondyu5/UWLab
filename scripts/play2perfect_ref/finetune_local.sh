#!/bin/bash
# Local (5090) finetune of the released Kuka+Sharpa play ckpt on an assembly task. Usage: NENV=3072 ITERS=30 TASK=Screwing finetune_local.sh
# TASK: TightInsertion (default) | Screwing | ScrewingSparse | NeedleArc | NeedleArcSparse. The run dir name follows the task.
# NENV must be 6 x block (the play checkpoint has 6 SAPG blocks). minibatch = NENV*16/4.
source ~/.venvs/uwlab/bin/activate
cd /home/willhuey/research/UWLab
export PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y
NENV=${NENV:-3072}; BLK=$((NENV/6)); MB=$((NENV*16/4)); TASK=${TASK:-TightInsertion}
case $TASK in TightInsertion) NAME=0_kuka_tight_insertion_sapg;; Screwing) NAME=0_kuka_screwing_sapg;; ScrewingSparse) NAME=0_kuka_screwing_sparse_sapg;; NeedleArc) NAME=0_kuka_needle_arc_sapg;; NeedleArcSparse) NAME=0_kuka_needle_arc_sparse_sapg;; *) echo "unknown TASK $TASK"; exit 1;; esac
ITERS=${ITERS:+--max_iterations $ITERS}
CKPT=${CKPT:-/home/willhuey/research/play2perfect_ref/pretrained/play/model.pth}
./uwlab.sh -p scripts/reinforcement_learning/rl_games_sapg/train.py --task UW-KukaSharpa-Play2Perfect-$TASK-Direct-v0 \
  --headless $ITERS --checkpoint $CKPT --checkpoint_load_mode weights \
  env.scene.num_envs=$NENV agent.params.config.expl_coef_block_size=$BLK \
  agent.params.config.minibatch_size=$MB agent.params.config.central_value_config.minibatch_size=$MB agent.params.config.name=$NAME "$@"
