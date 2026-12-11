#!/bin/bash
# Safety-proxy eval of the prior-cube runs (docs/claude/experiments/2026-12-09-reform-ppo-cube.md): RFS on the new
# gauss base, ReFORM-PPO (gauss_to_ball noise) on the uball base, RFS on the uball base, plus both bases alone.
# Same conditions / episode counts as eval_safety.sbatch so scripts/eval/safety_report.py can reuse the original
# base thresholds (logs/eval/safety/p0). One array index per (policy, base, cfg).
# Submit: CLUSTER=tillicum scripts/cluster/submit.sh scripts/cluster/tillicum/eval_safety_prior.sbatch --array=0-7
# Checkpoint sweep: CKPTS="050 100 ..." -> index i = run (i / nckpt) in (gauss RFS, ReFORM, uball RFS, ReFORM + safety
#   stop), ckpt (i % nckpt); e.g. the safety-stop run at 150/400: CKPTS="150 400" --array=6-7; dyn-rand run: --array=8-9;
#   output logs/eval/safety_prior/<run>_<ckpt>. Submit with --array=0-$((3*nckpt-1)).
#SBATCH --job-name=s2r_safety_prior
#SBATCH --account=weirdlab
#SBATCH --partition=gpu-h200-mig
#SBATCH --qos=normal
#SBATCH --gres=gpu:h200_1g.18gb:1
#SBATCH -c 2
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=/gpfs/scrubbed/wph52/UWLab/logs/slurm/%x-%A_%a.out
cd /gpfs/scrubbed/wph52/UWLab
R=logs/rfs
B=logs/base/bc_cfm_pcd_cube_rfs150demos100
G=$R/PriorCube_rfs_gauss_s1_h200_605233
F=$R/PriorCube_reformppo_uball_s1_h200_605537
U=$R/PriorCube_rfs_ubase_uball_s1_h200_605538
S=$R/PriorCube_reformppo_uball_safetystop_s1_h200_608796  # ReFORM-PPO trained with --safety_stop default
D=$R/PriorCube_reformppo_dynrand_uball_safetystop_s1_h200_614040  # + --dyn_rand default
RFS=configs/rl/arm_rfs_joint_cfg.yaml
REF=configs/rl/arm_reform_ppo_joint_cfg.yaml
#       policy                  base   cfg
JOBS=("base                    gauss  $RFS"
      "base                    uball  $REF"
      "$G/model_000150.zip     gauss  $RFS"
      "$F/model_000150.zip     uball  $REF"
      "$U/model_000150.zip     uball  $RFS"
      "$G/model_000400.zip     gauss  $RFS"
      "$F/model_000400.zip     uball  $REF"
      "$U/model_000400.zip     uball  $RFS")
read -r P BASE CFG <<< "${JOBS[$SLURM_ARRAY_TASK_ID]}"
OUT=logs/eval/safety_prior/p$SLURM_ARRAY_TASK_ID
if [ -n "$CKPTS" ]; then
  CK=($CKPTS); N=${#CK[@]}; RI=$((SLURM_ARRAY_TASK_ID / N)); C=${CK[$((SLURM_ARRAY_TASK_ID % N))]}
  RUNS=("$G gauss $RFS rfsgauss" "$F uball $REF reform" "$U uball $RFS rfsuball" "$S uball $REF reformstop" "$D uball $REF reformdyn")
  read -r RD BASE CFG NAME <<< "${RUNS[$RI]}"
  P=$RD/model_000$C.zip; OUT=logs/eval/safety_prior/${NAME}_$C
fi
MILD=pcview+pcdrop_0.5+pcoutlier_0.005+pcoffset_0.01+pclag_1+delay_1
HARD=pcview+pcdrop_0.5+pcoutlier_0.01+pcoffset_0.03+pclag_2+delay_1+armgain_0.7+mass_2.5
CONDS=nominal,ratelimit_1.0,ratelimit_0.5,ratelimit_0.25,$MILD,$MILD+ratelimit_0.5,$HARD,$HARD+ratelimit_0.5
mkdir -p $OUT
echo "policy $P base $BASE cfg $CFG -> $OUT"
bash scripts/cluster/tillicum/run_in_container.sh "PYTHONUNBUFFERED=1 ./uwlab.sh -p scripts/eval/eval_rfs_robustness.py \
  --eval_cfg configs/eval/cube_grasp_rfs_joint_abs.yaml --rfs_cfg $CFG \
  --diffusion_path ${B}_${BASE}_absjoint_h16_hist4_extnoise_fast \
  --policies $P --conditions $CONDS --meta_all --base_clean_pc --fixed_noise \
  --num_envs 300 --num_trials 2 --seed 1 --output_dir $OUT --headless"
