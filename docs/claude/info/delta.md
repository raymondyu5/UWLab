# NCSA Delta workflow

Same local-edit / rsync / Slurm / Apptainer loop as klone ([remote-workflow.md](remote-workflow.md)) and Tillicum
([tillicum.md](tillicum.md)), selected with `CLUSTER=delta` on every `scripts/cluster/*.sh` command:

| Step | Command |
|---|---|
| Sync | `CLUSTER=delta scripts/cluster/push.sh` |
| Sync + sbatch | `CLUSTER=delta scripts/cluster/submit.sh scripts/cluster/delta/<file>.sbatch [sbatch args]` |
| Queue / output | `CLUSTER=delta scripts/cluster/status.sh [--tail JOBID]` |
| Fetch results | `CLUSTER=delta scripts/cluster/pull.sh <run-name>` |

Login: `ssh delta` (user `whuey`, password + NCSA Duo, ControlMaster socket). If scripts say "cannot reach delta
non-interactively", the user must run `! ssh delta`.

## Allocation: small, GPU-only

- Account `bkeu-delta-gpu`, **200 GPU-hours total** (`ssh delta accounts`). No CPU account: every job must request a GPU.
- Charge per hour (MAX_TRES billing): A40 0.5, A100 1, H200 3 GPU-hr per GPU; `-preempt` partitions about half.
  Up to 16 CPUs and ~62 GB RAM per GPU are free on A40/A100; more raises the charge. 4096-env RFS uses ~20 GB RSS.
- So a full 48 h single-A40 training run costs 24 GPU-hr. Check cost before submitting long or multi-GPU jobs.

## Layout

- Repo: `/work/nvme/bkeu/whuey/UWLab` (logs inside). Image, overlay, caches: `/work/nvme/bkeu/whuey/UWLab_Docker`
  (`uw-lab_latest.sif`, `overlay.img`, `home/` copied from Tillicum's `UWLab_Docker`, which came from klone).
- Quotas: `/work/nvme/bkeu` 500 GB (fast), `/work/hdd/bkeu` 1 TB, `/projects/bkeu` 500 GB, home 100 GB.
- Checkpoints are not pushed (logs/ excluded): copy the run dirs you need into `logs/` by hand, e.g.
  `ssh tillicum "cd /gpfs/scrubbed/wph52/UWLab && tar cf - logs/rfs/<run>" | ssh delta "cd /work/nvme/bkeu/whuey/UWLab && tar xf -"`.
  Already there: `logs/rfs/GraspCube-JointAbs_0509_0950_e7765f`, `logs/base/bc_cfm_pcd_cube_base70_retry40_0508_absjoint_h16_hist4_extnoise_fast`.
- Container: `scripts/cluster/delta/run_in_container.sh` = the Tillicum wrapper with Delta paths (Warp video rendering
  via `UWLAB_RENDER_BACKEND=warp`; do not pass `--enable_cameras`).
- No wandb credentials: progress in the slurm log, checkpoints in `logs/rfs/<run>/`.

## Jobs

- Eval: `CLUSTER=delta scripts/cluster/submit.sh scripts/cluster/delta/eval_cube_rfs.sbatch` (64 envs, 1 A40, `OUT`, `RFS`, `NUM_ENVS` forwarded).
- Train (flat RFS cube, 4096 envs, 1 A40, default 2 h): `CLUSTER=delta scripts/cluster/submit.sh scripts/cluster/delta/train_rfs_cube.sbatch --time=24:00:00`.
