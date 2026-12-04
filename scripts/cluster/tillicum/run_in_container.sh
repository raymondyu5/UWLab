#!/bin/bash
# Tillicum (H200) counterpart of scripts/cluster/run_in_container.sh: run a command in the UWLab apptainer image.
# Usage: run_in_container.sh "INNER_COMMAND"   (bash string evaluated in /workspace/uwlab)
# Same image and overlay as klone (copied to $B). The H200s have no RTX/Vulkan: never pass --enable_cameras; render
# videos with UWLAB_RENDER_BACKEND=warp (set here by default). Optional: EXTRA_APPTAINER_BINDS="--bind /a:/b".
B=${UWLAB_DOCKER_DIR:-/gpfs/scrubbed/wph52/UWLab_Docker}
R=${UWLAB_REMOTE_DIR:-/gpfs/scrubbed/wph52/UWLab}
JOB=${SLURM_JOB_ID:-interactive}
for d in home isaac-cache-kit isaac-sim-data isaac-cache-ov isaac-cache-pip isaac-cache-gl isaac-cache-compute \
         outputs data_storage hf_cache tmp/$JOB/isaaclab; do mkdir -p $B/$d; done
mkdir -p $R/logs $B/home/.cache/ov $B/home/.cache/pip $B/home/.cache/nvidia/GLCache $B/home/.nv/ComputeCache  # bind targets under /root
OVERLAY=(); [ "${USE_OVERLAY:-1}" != 0 ] && OVERLAY=(--overlay $B/overlay.img:ro)

# --fakeroot + --home $B/home:/root mirrors klone, where --fakeroot maps the klone home to /root: pip --user packages
# (torch_geometric, torch_cluster, zarr, ...) live in $B/home/.local, copied from klone's ~/.local/lib/python3.11.
apptainer exec --nv --fakeroot --home $B/home:/root "${OVERLAY[@]}" \
  --bind $R/source:/workspace/uwlab/source \
  --bind $R/scripts:/workspace/uwlab/scripts \
  --bind $R/assets:/workspace/uwlab/assets \
  --bind $R/third_party:/workspace/uwlab/third_party \
  --bind $R/configs:/workspace/uwlab/configs \
  --bind $R/logs:/workspace/uwlab/logs \
  --bind $B/isaac-cache-kit:/isaac-sim/kit/cache \
  --bind $B/isaac-sim-data:/isaac-sim/kit/data \
  --bind $B/isaac-cache-ov:/root/.cache/ov \
  --bind $B/isaac-cache-pip:/root/.cache/pip \
  --bind $B/isaac-cache-gl:/root/.cache/nvidia/GLCache \
  --bind $B/isaac-cache-compute:/root/.nv/ComputeCache \
  --bind $B/outputs:/workspace/uwlab/outputs \
  --bind $B/data_storage:/workspace/uwlab/data_storage \
  --bind $B/tmp/$JOB/isaaclab:/tmp/isaaclab \
  --bind $B/hf_cache:/hf_cache \
  ${EXTRA_APPTAINER_BINDS:-} \
  --pwd /workspace/uwlab \
  $B/uw-lab_latest.sif \
  /bin/bash -c '
    unset CONDA_PREFIX CONDA_DEFAULT_ENV
    export WANDB_INSECURE_DISABLE_SSL=true HF_HOME=/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    export UWLAB_RENDER_BACKEND=${UWLAB_RENDER_BACKEND:-warp}
    cd /workspace/uwlab
    eval "$1"
  ' -- "$1"
