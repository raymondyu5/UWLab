#!/bin/bash
# NCSA Delta counterpart of scripts/cluster/run_in_container.sh: same container setup as Tillicum
# (scripts/cluster/tillicum/run_in_container.sh, Warp video rendering by default), with Delta paths.
# Usage: run_in_container.sh "INNER_COMMAND"   (bash string evaluated in /workspace/uwlab)
export UWLAB_DOCKER_DIR=${UWLAB_DOCKER_DIR:-/work/nvme/bkeu/whuey/UWLab_Docker}
export UWLAB_REMOTE_DIR=${UWLAB_REMOTE_DIR:-/work/nvme/bkeu/whuey/UWLab}
exec bash "$(dirname "${BASH_SOURCE[0]}")/../tillicum/run_in_container.sh" "$1"
