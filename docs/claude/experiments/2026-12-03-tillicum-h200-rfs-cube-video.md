# RFS cube policy on Tillicum H200 with Warp-rendered video (2026-12-03)

First UWLab run on Tillicum. The H200s have no RTX renderer, so the video comes from the new Warp viewport
(`uwlab.render.warp_viewport`, `UWLAB_RENDER_BACKEND=warp`; see docs/claude/info/tillicum.md).

- Smoke test, job 562153 (`scripts/cluster/tillicum/warp_render_check.sbatch`): Isaac Sim 5.1 headless (no
  `--enable_cameras`) on an H200 (driver 620.70), 34 shapes / 708k triangles, 640x480 at 4 spp: **18.6 ms/frame**
  (RTX 5090: similar order); first frame 1.2 s (USD extraction + kernel compile).
- Eval, job 562165 (`scripts/cluster/tillicum/eval_cube_rfs_video.sbatch`, 2 min 17 s): `play_rfs_wrapper.py`,
  `GraspCube-JointAbs_0509_0950_e7765f/model_000150.zip`, base `bc_cfm_pcd_cube_base70_retry40_...`, 64 envs x
  `random_5_trials`. success_rate **0.688** (220/320), success_ever **0.747**. Klone L40 reference (same setup):
  0.703 / 0.744. Same within noise, so PhysX on the H200 reproduces the L40 results.
- Video: `logs/eval/cube_rfs_h200/eval/step_0000000000/videos/episode_000_success.mp4` (env 0, trial 1, 123 frames,
  10 Hz). Reach, grasp, lift; the hand lets the cube down near the end of the episode.
- Local check before Tillicum (RTX 5090, same flags, 4 envs): `logs/eval/warp_render_local/`.

## MIG slice (h200_1g.18gb), same day

Same eval on one MIG slice (job 562861, 2 CPUs, 32 GB RAM), 64 envs x 5 trials: success_rate 0.709 (227/320),
success_ever 0.772; job time 3 min 14 s (full H200: 2 min 17 s). Smoke test (562860): 51.7 ms/frame, 455 ms first
frame. The 18 GB slice holds the 64-env eval. Results/video: `logs/eval/cube_rfs_h200_mig/` (pulled locally; on
Tillicum this run wrote into `logs/eval/cube_rfs_h200/` because `OUT` was not forwarded yet; fixed in submit.sh).
