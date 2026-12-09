#!/usr/bin/env bash
# Re-run the metacube eval of the reference ICL policies with table height pinned per meta-episode (commit 3f724fd),
# so they are comparable with evals made after that fix. Waits for any running eval_rfs_robustness first (shared GPU).
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=~/.venvs/uwlab/bin/python
R=logs/rfs
O=logs/eval/recurrent_cube/pinned
EV="scripts/eval/eval_rfs_robustness.py --rfs_cfg configs/rl/arm_rfs_joint_recurrent_cfg.yaml --conditions metacube --num_envs 300 --num_trials 4 --record_pc 10 --headless --fixed_noise"
while ps aux | grep -v grep | grep -q 'python.*eval_rfs_robustness\|cube_grasp_base_smoothed'; do sleep 60; done
run() { mkdir -p $O/$1; $PY $EV --output_dir $O/$1 "${@:2}" > $O/$1/eval.log 2>&1; }
run clean_base --eval_cfg configs/eval/cube_grasp_rfs_joint_abs.yaml --base_clean_pc --policies $R/RecurrentCube_ppo_from_distill_s0_local_1205_0315/model_000300.zip
run nonoise --eval_cfg configs/eval/cube_grasp_rfs_joint_abs.yaml --base_clean_pc --policies $R/RecurrentCube_nonoise_ppo_from_distill_s0_local_1209_0151/model_000300.zip
run noisybase --eval_cfg configs/eval/cube_grasp_rfs_joint_abs.yaml --policies $R/RecurrentCube_noisybase_ppo_from_distill_s0_local_1206_1922/model_000300.zip
