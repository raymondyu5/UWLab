#!/bin/bash
# Push, then sbatch on klone. Usage: submit.sh <sbatch file (repo-relative)> [sbatch args...]
source "$(dirname "$0")/config.sh"
[ $# -ge 1 ] || { echo "usage: $0 <sbatch file> [sbatch args]" >&2; exit 1; }
script=$1; shift
"$(dirname "$0")/push.sh" >/dev/null || exit $?
# Forward the per-job knobs the sbatch files read (unset ones stay unset).
fwd=""; for v in OUT NUM_ENVS RFS CURRIC SEED CFG TAG BASE EXTRA CHECK_ARGS TRAIN_ARGS BETA BETA_ROLLOUTS ROLLOUTS CKPTS MODE INIT VIDEO NUM_TRIALS NOISE DYN LEVELS CONDS RMA; do [ -n "${!v+x}" ] && fwd+="$v=$(printf %q "${!v}") "; done
ssh "$REMOTE_HOST" "cd $REMOTE_DIR && mkdir -p logs/slurm && $fwd ICL_ARGS=\"$ICL_ARGS\" sbatch --export=ALL $* $script"
