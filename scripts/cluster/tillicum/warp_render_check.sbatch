#!/bin/bash
# Smoke test on one H200: Isaac Sim starts without RTX and the Warp viewport renders (prints WARP_RENDER_CHECK_OK).
#SBATCH --job-name=uwlab_warp_render_check
#SBATCH --account=weirdlab
#SBATCH --partition=gpu-h200
#SBATCH --qos=debug
#SBATCH --gres=gpu:h200:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=/gpfs/scrubbed/wph52/UWLab/logs/slurm/%x-%j.out
cd /gpfs/scrubbed/wph52/UWLab
nvidia-smi --query-gpu=name,driver_version --format=csv
bash scripts/cluster/tillicum/run_in_container.sh "./uwlab.sh -p scripts/tools/warp_render_check.py --out logs/warp_render_check --headless"
