#!/bin/bash
# CFM base policy for the cube task trained on RFS ckpt 150 demos (collect_rfs_demos.py) with interpolated noise on
# the cube's points: per sample a ~ U[0, 1], cube points -> (1 - a) x + a N(0, I) (dataset.cube_noise_alpha).
# Everything else matches the original base (bc_cfm_pcd_cube_base70_retry40_0508_absjoint_h16_hist4_extnoise_fast).
# Demos must be copied to klone logs/demos/ first (logs/ is not pushed).
# Submit: scripts/cluster/submit.sh scripts/cluster/train_cfm_cube_noisy.sbatch [--export=ALL,DATA=...,RUN=...,ALPHA=...]
#SBATCH --job-name=cfm_cube_noisy
#SBATCH --account=weirdlab
#SBATCH --partition=gpu-l40
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:l40:1
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=/mmfs1/gscratch/weirdlab/will/UWLab/logs/slurm/%x-%j.out

DATA=${DATA:-logs/demos/cube_rfs150_100}
RUN=${RUN:-bc_cfm_pcd_cube_rfs150demos100_cubenoise01_absjoint_h16_hist4_extnoise_fast}
ALPHA=${ALPHA:-[0,1]}
echo "Job $SLURM_JOB_ID on $SLURM_NODELIST: data $DATA alpha $ALPHA -> logs/base/$RUN ($(date))"
cd /mmfs1/gscratch/weirdlab/will/UWLab
bash scripts/cluster/run_in_container.sh "./uwlab.sh -p scripts/imitation_learning/cfm_pcd/train_cfm_pcd.py \
  --config-name train_cfm_pcd_absjoint_h16_hist4_fast \
  '+dataset.data_paths=[/workspace/uwlab/$DATA]' \
  ++dataset.noise_extrinsic=true \
  '++dataset.cube_noise_alpha=$ALPHA' \
  training.use_wandb=false \
  hydra.run.dir=/workspace/uwlab/logs/base/$RUN"
echo "End: $(date)"
