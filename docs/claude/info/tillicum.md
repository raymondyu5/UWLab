# Tillicum (H200) workflow

Same local-edit / rsync / Slurm / Apptainer loop as klone ([remote-workflow.md](remote-workflow.md)), selected with
`CLUSTER=tillicum` on every `scripts/cluster/*.sh` command:

| Step | Command |
|---|---|
| Sync | `CLUSTER=tillicum scripts/cluster/push.sh` |
| Sync + sbatch | `CLUSTER=tillicum scripts/cluster/submit.sh scripts/cluster/tillicum/<file>.sbatch` |
| Queue / output | `CLUSTER=tillicum scripts/cluster/status.sh [--tail JOBID]` |
| Fetch results | `CLUSTER=tillicum scripts/cluster/pull.sh <run-name>` |

## Layout

- Repo: `/gpfs/scrubbed/wph52/UWLab` (logs inside). Image, overlay, caches: `/gpfs/scrubbed/wph52/UWLab_Docker`
  (`uw-lab_latest.sif` and `overlay.img` copied from klone's `UWLab_Docker`).
- Why scrubbed: home is 10 GB, and `/gpfs/projects/weirdlab` was full (5 GB free on 2026-12-03). **Scrubbed storage is
  purged when unused**: copy results you want to keep (`pull.sh`), and re-copy the image if it disappears:
  `scp -3 klone:/gscratch/weirdlab/will/UWLab_Docker/{uw-lab_latest.sif,overlay.img} tillicum:/gpfs/scrubbed/wph52/UWLab_Docker/`.
- `UWLab_Docker/home` is mounted as `/root` (with `--fakeroot`, as on klone). Its `.local/lib/python3.11/site-packages` is a copy of klone's `~/.local/lib/python3.11/site-packages` (torch_geometric, torch_cluster, zarr, ...): re-copy it after installing new `pip --user` packages on klone.
- Checkpoints are not pushed (logs/ is excluded): rsync the run dirs you need into `logs/` on Tillicum by hand.
- Slurm: `--account=weirdlab --partition=gpu-h200 --gres=gpu:h200:1`, QoS `normal` (24 h), `debug` (1 h), `long` (7 d).
- MIG slices (1/7 H200, 18 GB, ~1/7 the billing): partition `gpu-h200-mig` (one node, g024, 56 slices), max 2 CPUs
  per slice. Override the sbatch header on submit:
  `MIG="--partition=gpu-h200-mig --gres=gpu:h200_1g.18gb:1 --qos=normal -c 2 --mem=32G"`, then
  `OUT=logs/eval/cube_rfs_h200_mig CLUSTER=tillicum scripts/cluster/submit.sh scripts/cluster/tillicum/eval_cube_rfs_video.sbatch $MIG`.
  Measured 2026-12-03: Warp render 51.7 ms/frame (vs 18.6 on a full H200); the 64-env RFS cube eval fits in 18 GB and
  took 3 min 14 s of job time (vs 2 min 17 s), success 0.709 (full H200: 0.688).
- `submit.sh` forwards `OUT`, `NUM_ENVS`, `RFS` from your local shell to the job (other env vars are not sent).
- `sacct` / `scontrol` on Tillicum sometimes report stale states (a job shown COMPLETED that is still running): trust
  the job's log file.

## Rendering: no RTX on the H200s

The H200 nodes have no Vulkan and no RT cores, so Isaac Sim's RTX renderer (anything with `--enable_cameras`) does not
run. Physics-only Isaac Sim runs. For videos, `uwlab.render.warp_viewport` replaces `env.render()` by a Warp ray tracer
(USD render meshes posed from PhysX body poses each frame; shadows, simple shading). It is enabled by
`UWLAB_RENDER_BACKEND=warp`, which `scripts/cluster/tillicum/run_in_container.sh` sets by default; with it,
`play_rfs_wrapper.py` and `sb3/rfs/train.py` no longer turn on `--enable_cameras`. Never pass `--enable_cameras` here.

It is a port of the idea behind the Newton Warp/OptiX camera backend of the `optix-renderer` branch of
`~/research/h200_render/UWLab` (Isaac Lab 3 + Newton), adapted to this Isaac Lab 2.3 / PhysX stack. It renders
`env.render()` video only: scene `CameraCfg` sensors (train_camera / fixed_camera: distill mode, rendered seg_pc) still
need RTX.

Knobs (env vars): `UWLAB_WARP_RENDER_{WIDTH,HEIGHT,ENV,EYE,LOOKAT,HFOV,SPP,SHADOWS}`; eye/look-at are `x,y,z` relative
to the env origin. Wiring for other env classes: call `maybe_install_warp_viewport(env)` after the env is built (done
for `FrankaLeapGraspEnv`).

Smoke test: `CLUSTER=tillicum scripts/cluster/submit.sh scripts/cluster/tillicum/warp_render_check.sbatch` (prints
`WARP_RENDER_CHECK_OK`, PNGs in `logs/warp_render_check/`).

RFS cube eval + video: `CLUSTER=tillicum scripts/cluster/submit.sh scripts/cluster/tillicum/eval_cube_rfs_video.sbatch`.
