#!/bin/bash
# Full sim2real proxy suite (same conditions and protocol as scripts/local/eval_sim2real.sh) for one policy on a
# Tillicum H200 MIG slice. 300 envs x 2 trials = 600 meta-episodes per condition.
# Submit: RFS=<zip> OUT=logs/eval/sim2real/<tag> CLUSTER=tillicum scripts/cluster/submit.sh \
#   scripts/cluster/tillicum/eval_sim2real_suite.sbatch
#SBATCH --job-name=s2r_suite
#SBATCH --account=weirdlab
#SBATCH --partition=gpu-h200-mig
#SBATCH --qos=normal
#SBATCH --gres=gpu:h200_1g.18gb:1
#SBATCH -c 2
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/gpfs/scrubbed/wph52/UWLab/logs/slurm/%x-%j.out
cd /gpfs/scrubbed/wph52/UWLab
RFS=${RFS:?set RFS to a PPO zip}
OUT=${OUT:?set OUT}
mkdir -p $OUT
MILD=pcview+pcdrop_0.5+pcoutlier_0.005+pcoffset_0.01+pclag_1+delay_1
HARD=pcview+pcdrop_0.5+pcoutlier_0.01+pcoffset_0.03+pclag_2+delay_1+armgain_0.7+mass_2.5
CONDS=nominal,pcview,pcdrop_0.5,pcdrop_0.2,pcoutlier_0.005,pcoutlier_0.02,pcoffset_0.02,pcoffset_0.04,pclag_2,pcstale_3,delay_1,delay_2,armgain_0.5,handgain_0.5,mass_3,fric_0.2,$MILD,$HARD
bash scripts/cluster/tillicum/run_in_container.sh "PYTHONUNBUFFERED=1 ./uwlab.sh -p scripts/eval/eval_rfs_robustness.py \
  --eval_cfg configs/eval/cube_grasp_rfs_joint_abs.yaml --rfs_cfg configs/rl/arm_rfs_joint_recurrent_cfg.yaml \
  --policies $RFS --conditions $CONDS --meta_all --base_clean_pc --fixed_noise --num_envs 300 --num_trials 2 --seed 1 \
  --output_dir $OUT --headless"
