#!/bin/bash
# In-range vs out-of-range dynamics eval: RFS baseline (dyn-rand + safety-stop ckpt 700) vs RMA. Single episodes, no
# safety stop (violations are recorded in the traces), no point-cloud shift of any kind.
# RMA=<phase-2 zip> is run three ways: adaptation module (deployable), @oracle (true dynamics), @mean (constant latent).
# Submit: RMA=<zip> OUT=<dir> CLUSTER=tillicum scripts/cluster/submit.sh scripts/cluster/tillicum/eval_rma.sbatch
#SBATCH --job-name=eval_rma
#SBATCH --account=weirdlab
#SBATCH --partition=gpu-h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:h200:1
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/gpfs/scrubbed/wph52/UWLab/logs/slurm/%x-%j.out
cd /gpfs/scrubbed/wph52/UWLab
RFS=${RFS:-logs/rfs/PriorCube_reformppo_dynrand_uball_safetystop_s1_h200_614040/model_000700.zip}
OUT=${OUT:-logs/eval/rma/main}
# joint ranges, then one factor at a time with the others nominal (gain 1, no delay, mass x1-2, friction .3-.6)
SETS=dyn_indist,dyn_soft,dyn_stiff,dyn_xsoft+delay_2
SWEEP=nominal,mass_3,mass_4,mass_5,armgain_0.6,armgain_0.4,armgain_0.25,armgain_1.3,armgain_2,delay_1,delay_2,delay_3,fric_0.3,fric_0.2,fric_0.1
bash scripts/cluster/tillicum/run_in_container.sh "PYTHONUNBUFFERED=1 ./uwlab.sh -p scripts/eval/eval_rfs_robustness.py \
  --eval_cfg configs/eval/cube_grasp_rfs_joint_abs.yaml --rfs_cfg configs/rl/arm_reform_ppo_joint_cfg.yaml \
  --diffusion_path logs/base/bc_cfm_pcd_cube_rfs150demos100_uball_absjoint_h16_hist4_extnoise_fast \
  --policies $RFS,$RMA,$RMA@oracle,$RMA@mean --conditions ${CONDS:-$SETS,$SWEEP} \
  --num_envs ${NUM_ENVS:-1024} --num_trials ${NUM_TRIALS:-2} --seed 1 --output_dir $OUT --headless"
# Isaac exits 0 even after a Python crash: fail the job if any policy x condition cell is missing
C=${CONDS:-$SETS,$SWEEP}; want=$((4 * $(echo "$C" | tr ',' '\n' | wc -l))); got=$(cat $OUT/results.jsonl 2>/dev/null | wc -l)
echo "[eval_rma] $got / $want cells"; [ "$got" -ge "$want" ]
