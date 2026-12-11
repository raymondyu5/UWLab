#!/bin/bash
# Warp-rendered videos (32 envs, 3-attempt meta-episodes, seed 1) of one ReFORM-PPO / RFS checkpoint under no shift and
# realistic (hard), same eval setup as eval_safety_prior.sbatch. Annotate locally with scripts/eval/annotate_meta_video.py.
# Submit: RFS=<zip> OUT=<dir> [BASE=uball CFG=configs/rl/arm_reform_ppo_joint_cfg.yaml] CLUSTER=tillicum \
#         scripts/cluster/submit.sh scripts/cluster/tillicum/eval_safety_video.sbatch
#SBATCH --job-name=safety_video
#SBATCH --account=weirdlab
#SBATCH --partition=gpu-h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:h200:1
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/scrubbed/wph52/UWLab/logs/slurm/%x-%j.out
cd /gpfs/scrubbed/wph52/UWLab
BASE=${BASE:-uball}
CFG=${CFG:-configs/rl/arm_reform_ppo_joint_cfg.yaml}
HARD=pcview+pcdrop_0.5+pcoutlier_0.01+pcoffset_0.03+pclag_2+delay_1+armgain_0.7+mass_2.5
mkdir -p $OUT
echo "policy $RFS -> $OUT"
bash scripts/cluster/tillicum/run_in_container.sh "UWLAB_RENDER_BACKEND=warp PYTHONUNBUFFERED=1 ./uwlab.sh -p scripts/eval/eval_rfs_robustness.py \
  --eval_cfg configs/eval/cube_grasp_rfs_joint_abs.yaml --rfs_cfg $CFG \
  --diffusion_path logs/base/bc_cfm_pcd_cube_rfs150demos100_${BASE}_absjoint_h16_hist4_extnoise_fast \
  --policies $RFS --conditions nominal,$HARD --meta_all --base_clean_pc --fixed_noise --num_envs 32 --num_trials 1 \
  --seed 1 --video --video_envs 32 --video_res 400x300 --output_dir $OUT --headless"
