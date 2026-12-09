#!/bin/bash
# Tillicum (H200 MIG slice) copy of scripts/cluster/eval_sim2real_severity.sbatch.
# Severity sweep of the 'realistic (hard)' sim2real combination: every component scaled by s in {0.25,...,1.5}
# (s=1 is HARD). One job per policy (array index -> policy). 300 envs x 2 trials = 600 meta-episodes per condition.
# Submit: CLUSTER=tillicum scripts/cluster/submit.sh scripts/cluster/tillicum/eval_sim2real_severity.sbatch --array=0-2
#SBATCH --job-name=s2r_sev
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
POLS=($R/RecurrentCube_ppo_from_distill_s0_local_1205_0315/model_000300.zip
      $R/RecurrentCube_nonoise_ppo_from_distill_s0_local_1209_0151/model_000300.zip
      $R/GraspCube-JointAbs_0509_0950_e7765f/model_000150.zip
      $R/GraspCube-JointAbs_0509_0950_e7765f/model_000700.zip)  # 3: final flat RFS ckpt
P=${POLS[$SLURM_ARRAY_TASK_ID]}
# s:   drop keep = 1-0.5s, outliers 0.01s, offset 0.03s, cloud lag round(2s), action delay round(s), arm gain 1-0.3s,
#      mass 1+1.5s (half-up rounding for the integer step delays; a zero delay is omitted). pcview at every s.
S025=pcview+pcdrop_0.875+pcoutlier_0.0025+pcoffset_0.0075+pclag_1+armgain_0.925+mass_1.375
S050=pcview+pcdrop_0.75+pcoutlier_0.005+pcoffset_0.015+pclag_1+delay_1+armgain_0.85+mass_1.75
S075=pcview+pcdrop_0.625+pcoutlier_0.0075+pcoffset_0.0225+pclag_2+delay_1+armgain_0.775+mass_2.125
S100=pcview+pcdrop_0.5+pcoutlier_0.01+pcoffset_0.03+pclag_2+delay_1+armgain_0.7+mass_2.5
S125=pcview+pcdrop_0.375+pcoutlier_0.0125+pcoffset_0.0375+pclag_3+delay_1+armgain_0.625+mass_2.875
S150=pcview+pcdrop_0.25+pcoutlier_0.015+pcoffset_0.045+pclag_3+delay_2+armgain_0.55+mass_3.25
OUT=logs/eval/sim2real/severity/p$SLURM_ARRAY_TASK_ID
mkdir -p $OUT
bash scripts/cluster/tillicum/run_in_container.sh "PYTHONUNBUFFERED=1 ./uwlab.sh -p scripts/eval/eval_rfs_robustness.py \
  --eval_cfg configs/eval/cube_grasp_rfs_joint_abs.yaml --rfs_cfg configs/rl/arm_rfs_joint_recurrent_cfg.yaml \
  --policies $P --conditions nominal,$S025,$S050,$S075,$S100,$S125,$S150 --meta_all --base_clean_pc --fixed_noise \
  --num_envs 300 --num_trials 2 --seed 1 --output_dir $OUT --headless"
