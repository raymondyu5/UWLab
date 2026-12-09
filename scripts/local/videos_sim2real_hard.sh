#!/usr/bin/env bash
# Videos of the 'realistic (hard)' sim2real condition for 4 policies, run ONE AT A TIME (parallel Isaac runs exhaust the
# 30 GB local RAM). 32 envs, seed 1, 3-attempt meta-episodes, warp rendering.
set -uo pipefail
cd "$(dirname "$0")/../.."
HARD=pcview+pcdrop_0.5+pcoutlier_0.01+pcoffset_0.03+pclag_2+delay_1+armgain_0.7+mass_2.5
R=logs/rfs
B=logs/eval/sim2real/videos_hard
for spec in icl:$R/RecurrentCube_ppo_from_distill_s0_local_1205_0315/model_000300.zip \
            nonoise:$R/RecurrentCube_nonoise_ppo_from_distill_s0_local_1209_0151/model_000300.zip \
            base:base \
            rfs:$R/GraspCube-JointAbs_0509_0950_e7765f/model_000150.zip; do
  n=${spec%%:*}; p=${spec#*:}
  mkdir -p $B/$n
  UWLAB_RENDER_BACKEND=warp ~/.venvs/uwlab/bin/python scripts/eval/eval_rfs_robustness.py \
    --eval_cfg configs/eval/cube_grasp_rfs_joint_abs.yaml --rfs_cfg configs/rl/arm_rfs_joint_recurrent_cfg.yaml \
    --policies $p --conditions $HARD --meta_all --base_clean_pc --fixed_noise --num_envs 32 --num_trials 1 --seed 1 \
    --video --video_envs 32 --video_res 400x300 --output_dir $B/$n --headless > $B/$n/run.log 2>&1 < /dev/null
  echo "$n exit $?"
done
