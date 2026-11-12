# SimToolReal + SAPG bring-up (Franka+LEAP), 2026-11-12

Smoke (256 envs, 4 assets/type, block 64, 5 epochs, gpu-l40): job 43192895-era fixes -> final pass job after joint7 fix; ~16-20k fps, checkpoint saved.
Scale (24576 envs, block 4096, 3 epochs): job 43194135 passed, no PhysX overflow/OOM/NaN; ~100k fps total (step ~200k, +inference ~160k), ~4 s/epoch; startup ~21 min.
Bring-up bugs fixed: direct/__init__, URDF converter joint_drive, experiment name `0_`, vendored vecenv registry, no-op set_train_info, panda_joint7 unbounded limits (NaN std).
Full run: `scripts/cluster/simtoolreal_sapg.sbatch` (logs in klone `logs/rl_games_sapg/0_simtoolreal_sapg/`, slurm `logs/slurm/stp_sapg-*.out`). Results: see follow-up note once it has trained.
See docs/claude/implementations/simtoolreal-sapg.md.
