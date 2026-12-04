# Shared settings for the local <-> klone workflow. Sourced by the other scripts.
# CLUSTER=tillicum targets the Tillicum H200 cluster (no RTX/Vulkan: videos use UWLAB_RENDER_BACKEND=warp, see
# docs/claude/info/tillicum.md). CLUSTER=delta targets NCSA Delta (docs/claude/info/delta.md). Default: klone.
CLUSTER=${CLUSTER:-klone}
case $CLUSTER in
  klone) REMOTE_HOST=${REMOTE_HOST:-klone}; REMOTE_DIR=${REMOTE_DIR:-/mmfs1/gscratch/weirdlab/will/UWLab} ;;
  tillicum) REMOTE_HOST=${REMOTE_HOST:-tillicum}; REMOTE_DIR=${REMOTE_DIR:-/gpfs/scrubbed/wph52/UWLab} ;;
  delta) REMOTE_HOST=${REMOTE_HOST:-delta}; REMOTE_DIR=${REMOTE_DIR:-/work/nvme/bkeu/whuey/UWLab} ;;
  *) echo "unknown CLUSTER=$CLUSTER (klone|tillicum|delta)" >&2; exit 1 ;;
esac
LOCAL_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)

# Never pushed (and never deleted on the remote): results, container images, local-only junk.
# assets/ and third_party/ ARE pushed (bind-mounted into the container).
PUSH_EXCLUDES=(--exclude=.git --exclude=/logs/ --exclude=__pycache__ --exclude=.pytest_cache --exclude='*.egg-info'
  --exclude='*.sif' --exclude=overlay.img --exclude=wandb/ --exclude=/outputs/ --exclude=/data_storage/
  --exclude='commands/**/*.out' --exclude='commands/**/*.err' --exclude=.claude/settings.local.json)

# Fail fast (no hanging on a password/Duo prompt) if the ssh control socket is gone.
check_ssh() {
  if ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$REMOTE_HOST" true 2>/dev/null; then
    echo "ERROR: cannot reach $REMOTE_HOST non-interactively. Ask the user to run '! ssh $REMOTE_HOST' (Duo) to refresh the control socket." >&2
    exit 2
  fi
}
