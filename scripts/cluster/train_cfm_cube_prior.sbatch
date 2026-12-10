#!/bin/bash
# CFM cube base on the RFS ckpt 150 demos (logs/demos/cube_rfs150_100), clean cloud (no cube noise), with a chosen flow
# source distribution: PRIOR=gaussian (N(0, I), the RFS default) or PRIOR=uniform_ball (uniform in the ball of radius
# sqrt(16*23), ReFORM). Everything else matches the original base recipe (train_cfm_pcd_absjoint_h16_hist4_fast,
# noise_extrinsic, 1000 epochs, seed 42), so the two bases differ only in the prior.
# Submit: scripts/cluster/submit.sh scripts/cluster/train_cfm_cube_prior.sbatch --export=ALL,PRIOR=uniform_ball
#SBATCH --job-name=cfm_cube_prior
#SBATCH --account=weirdlab
#SBATCH --partition=gpu-l40
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:l40:1
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=/mmfs1/gscratch/weirdlab/will/UWLab/logs/slurm/%x-%j.out

DATA=${DATA:-logs/demos/cube_rfs150_100}
PRIOR=${PRIOR:-gaussian}
TAG=$([ "$PRIOR" = uniform_ball ] && echo uball || echo gauss)
RUN=${RUN:-bc_cfm_pcd_cube_rfs150demos100_${TAG}_absjoint_h16_hist4_extnoise_fast}
echo "Job $SLURM_JOB_ID on $SLURM_NODELIST: data $DATA prior $PRIOR -> logs/base/$RUN ($(date))"
cd /mmfs1/gscratch/weirdlab/will/UWLab
bash scripts/cluster/run_in_container.sh "./uwlab.sh -p scripts/imitation_learning/cfm_pcd/train_cfm_pcd.py \
  --config-name train_cfm_pcd_absjoint_h16_hist4_fast \
  '+dataset.data_paths=[/workspace/uwlab/$DATA]' \
  ++dataset.noise_extrinsic=true \
  ++policy.noise_prior=$PRIOR \
  training.use_wandb=false \
  hydra.run.dir=/workspace/uwlab/logs/base/$RUN"
echo "End: $(date)"
