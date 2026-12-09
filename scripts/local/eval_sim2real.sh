#!/usr/bin/env bash
# Sim-to-real proxy suite (eval_rfs_robustness.py --meta_all): flat RFS ckpt 150 vs ICL-RFS trained with cube noise
# (clean-base distill+PPO ckpt 300). Every condition runs as 3-attempt meta-episodes (cube pose pinned, no synthetic
# cube noise), 300 envs x 2 trials = 600 meta-episodes per (policy, condition).
set -euo pipefail
cd "$(dirname "$0")/../.."
O=${OUT:-logs/eval/sim2real/main}
mkdir -p $O
R=logs/rfs
MILD=pcview+pcdrop_0.5+pcoutlier_0.005+pcoffset_0.01+pclag_1+delay_1
HARD=pcview+pcdrop_0.5+pcoutlier_0.01+pcoffset_0.03+pclag_2+delay_1+armgain_0.7+mass_2.5
CONDS=nominal,pcview,pcdrop_0.5,pcdrop_0.2,pcoutlier_0.005,pcoutlier_0.02,pcoffset_0.02,pcoffset_0.04,pclag_2,pcstale_3,delay_1,delay_2,armgain_0.5,handgain_0.5,mass_3,fric_0.2,$MILD,$HARD
~/.venvs/uwlab/bin/python scripts/eval/eval_rfs_robustness.py --eval_cfg configs/eval/cube_grasp_rfs_joint_abs.yaml \
  --rfs_cfg configs/rl/arm_rfs_joint_recurrent_cfg.yaml \
  --policies ${POLICIES:-$R/RecurrentCube_ppo_from_distill_s0_local_1205_0315/model_000300.zip,$R/GraspCube-JointAbs_0509_0950_e7765f/model_000150.zip} \
  --conditions $CONDS --meta_all --base_clean_pc --fixed_noise --num_envs 300 --num_trials 2 --record_pc 4 \
  --output_dir $O --headless > $O/eval.log 2>&1
