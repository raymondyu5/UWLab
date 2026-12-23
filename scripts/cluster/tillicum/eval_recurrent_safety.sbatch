#!/bin/bash
# Held-out metacube eval (3 attempts, same cube pose, cube-noise level fixed per env: a = levels[i mod 10], eps fixed
# per meta-episode) of the recurrent fine-tunes of the dyn-rand + safety-stop ReFORM ckpt 700, uniform-ball base,
# base sees the clean cloud. No safety stop. Nominal dynamics unless DYN (eval --dyn_rand spec, drawn once per
# meta-episode: "default" or "gain_lo,gain_hi,mass_lo,mass_hi,delay_p"); LEVELS overrides the alpha levels (e.g. 0).
# CONDS=<comma list>: run those eval_rfs_robustness conditions as 3-attempt meta-episodes (--meta_all, a = 0)
# instead of metacube, e.g. the sim2real realistic mild/hard combos (docs/claude/experiments/2026-12-09-sim2real-suite.md).
# EXTRA: more eval flags, e.g. "--memory_ablation fresh".
# VIDEO=1: warp video of 32 meta-episodes (seed 1) instead of the 300 x NUM_TRIALS stats eval.
# Submit: RFS=<comma list of zips> OUT=<dir> [VIDEO=1] CLUSTER=tillicum \
#         scripts/cluster/submit.sh scripts/cluster/tillicum/eval_recurrent_safety.sbatch
#SBATCH --job-name=eval_rec_safety
#SBATCH --account=weirdlab
#SBATCH --partition=gpu-h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:h200:1
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/gpfs/scrubbed/wph52/UWLab/logs/slurm/%x-%j.out
cd /gpfs/scrubbed/wph52/UWLab
RFS=${RFS:?set RFS to a comma list of PPO zips}
OUT=${OUT:?set OUT}
COMMON="--eval_cfg configs/eval/cube_grasp_rfs_joint_abs.yaml --rfs_cfg configs/rl/arm_reform_ppo_joint_recurrent_cfg.yaml \
  --diffusion_path logs/base/bc_cfm_pcd_cube_rfs150demos100_uball_absjoint_h16_hist4_extnoise_fast \
  --policies $RFS --conditions ${CONDS:-metacube} ${CONDS:+--meta_all} --fixed_noise --base_clean_pc --output_dir $OUT --headless \
  ${DYN:+--dyn_rand $DYN} ${LEVELS:+--meta_levels $LEVELS} ${EXTRA}"
mkdir -p $OUT
if [ "${VIDEO:-0}" = 1 ]; then
  bash scripts/cluster/tillicum/run_in_container.sh "UWLAB_RENDER_BACKEND=warp PYTHONUNBUFFERED=1 ./uwlab.sh -p scripts/eval/eval_rfs_robustness.py \
    $COMMON --num_envs 32 --num_trials 1 --seed 1 --video --video_envs 32 --video_res 400x300"
else
  bash scripts/cluster/tillicum/run_in_container.sh "PYTHONUNBUFFERED=1 ./uwlab.sh -p scripts/eval/eval_rfs_robustness.py \
    $COMMON --num_envs ${NUM_ENVS:-300} --num_trials ${NUM_TRIALS:-4}"
fi
