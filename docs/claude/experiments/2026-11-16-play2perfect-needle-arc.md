# Curved-needle arc task on Kuka+Sharpa (2026-11-16)

A rigid stand-in for driving a suture needle through tissue, built on the Play2Perfect assembly env (same env class, rewards and
`PreciseAssembly.yaml` as tight insertion; only the object, the receptacle and the goal sequence are new). Not trained yet.

## Design (all dimensions in `evaluation/problems/needle_arc/geometry.py`)
- Needle: half-circle arc, centreline radius 60 mm, 10 mm square rod (18 boxes, last two tapered to 8 and 6 mm), with a 120 x 28 x 28 mm handle
  perpendicular to the needle plane at the tail (needle-driver geometry, roughly 3-4x a real needle). 45 g. Object frame = handle centre, x along the handle.
- Pad: 150 x 80 mm plate, 6 mm thick, top 50 mm above the table on two side walls (open underneath), with two slots 96 mm apart on the stitch line.
  Slots are 12 mm wide (1 mm clearance per side) and 21 mm long (the rod crosses the plate at 37 deg from vertical).
- Stitch: the needle rotates about a horizontal axis 36 mm above the plate (106 deg of the circle is below the plate). Tip angle goes from 10 deg short of the
  entry slot to 15 deg (~16 mm of arc) past the exit slot, 131 deg in total. The handle points at the robot (+y), so the hand stays beside the pad.
- Problems: `needle_arc` (pre-insert + 6 equal steps along the arc, 7 subgoals) and `needle_arc_sparse` (pre-insert + final). Tolerance 0.005. Retract is disabled
  (`enable_retract=False`): released at the final pose the needle would not stay there, which the retract check requires.
- Tasks `UW-KukaSharpa-Play2Perfect-NeedleArc-Direct-v0`, `...-NeedleArcSparse-Direct-v0`; `finetune_local.sh TASK=NeedleArc|NeedleArcSparse`.
- Assets are generated, not copied: `~/.venvs/uwlab/bin/python scripts/play2perfect_ref/make_needle_arc_assets.py` writes
  `assets/play2perfect/urdf/needle_arc/` (gitignored; run it on klone too, or rsync). Without the URDFs the two problems are simply not registered.

## Checks
- Geometric (generator script, 1 mm surface samples, 400 stitch angles): 0 penetration of needle into pad on the nominal path; shifting the needle 2 mm gives
  1.0 mm (y), 0.60/0.45 mm (+x/-x), 0.15 mm (-z) penetration, so the slots constrain the path at about the intended clearance.
- Sim smoke (local, 24 envs, 5 epochs, weights from the released play ckpt): both tasks build and run. Logs `logs/smoke/needle_arc*_smoke.log`.
- Video of the released play ckpt on `NeedleArc` (6 envs, 300 steps, deterministic): `logs/play_ckpt_videos/needle_arc_playckpt/rollout.mp4`. Pad, slots, needle and
  goal marker render as designed; the hand reaches the handle but nothing is lifted in 300 steps (successes 0, min fingertip distance 0.06-0.07 m).

## Follow-up (same day): sim path check, spawn separation, throughput probe
- `scripts/play2perfect_ref/needle_arc_sim_check.py` (12 envs; needle teleported to 41 stitch angles, 2 physics steps each; logs `logs/smoke/needle_arc_sim_check*.log`):
  - nominal path: horizontal displacement max 0.12 mm, mean 0.02 mm; total displacement 2.0 mm = the free-fall of the lifted control group (2.0-2.4 mm). No solver push-out.
  - path shifted 3 mm / 5 mm along the pad's y (2 / 4 mm into the slot wall): pushed sideways at every in-pad angle (0.1-1.7 mm and 0.2-17 mm mean after 2 steps; the
    solver removes the overlap over several steps), with ejections up to 45 mm. So the slots do constrain the needle.
  - released (no hand) for 1 s: moves 62 mm at mid-stitch and 28 mm / 18 deg at the final pose. This is why retract is disabled.
- Spawn separation: new opt-in `precise_assembly.hole_min_object_distance` (0 = reference behaviour, used by all other tasks). Needle tasks use 0.18 m and
  `hole_x_range` +-0.16; measured pad-to-needle spawn distance min 0.184, mean 0.206 m over 12 envs.
- Throughput probe (`NENV=3072 ITERS=30 TASK=NeedleArc`, log `logs/smoke/needle_arc_probe3072.log`): runs, but sim step is ~29-33k fps vs ~132k for tight insertion
  at the same env count (total ~24k vs ~80k). GPU 10.7 GB, host RAM min available 2.8 GB (tight insertion: 4.4 GB). Cause not diagnosed; the needle has 19 collision
  boxes and the pad 7, against 2 and 5 for the L-peg task, which is the first thing to test (fewer, longer arc segments).
  At this speed a 20k-epoch finetune would take roughly 4-5x the tight-insertion run's time.

## Not checked / known issues
- The sim check teleports the needle; nothing has yet pushed it through the slots with contact forces (friction, jamming under a real grasp are untested).
- Whether the Kuka can reach the whole 131 deg stitch with a stable grasp is unknown; pad yaw is fixed (handle towards the robot).
- The needle can still tumble after spawning (random orientation, dropped) and reach the pad or the table edge; only the spawn positions are separated.
- The policy-facing object scale is the handle box only (the arc is ignored, like the L-peg's tab).

## Coarser-needle test (same day): no valid measurement
- Tried 9 arc segments (20 deg each, one tapered tip segment; analytic clearance check still 0 penetration, slots 1 mm longer). The 3072-env probe was OOM-killed after
  2 epochs (`logs/smoke/needle_arc_probe3072_seg9.log`): three ManiSkill `icl_transformer.py` jobs (not part of this work) had started at 15:41 and were using ~8.7 GB
  host RAM and ~9 GB GPU at 98% utilisation; swap was full.
- The GPU already showed 3.3 GB / 79% utilisation from another process before any of today's probes, so the earlier 18-segment number (29-33k step fps vs 132k for
  tight insertion) was also measured on a shared GPU and is not a clean comparison. Whether the needle task is intrinsically slower is still open.
- Code left at 18 segments (the configuration checked in sim). To redo: set `ARC_SEGMENTS`/`TIP_TAPER` in `geometry.py`, rerun `make_needle_arc_assets.py`, and probe
  TightInsertion and NeedleArc back to back on an idle GPU.

## Clean throughput comparison (same day, idle GPU, no other compute process during any probe)
3072 envs, 30 epochs, weights from the play ckpt; last epochs of each run. Logs `logs/smoke/probe_idle_{tight,needle18,needle9}.log`.

| task | sim step fps | total fps | host RAM min available |
|---|---|---|---|
| TightInsertion | 130-136k | 80-83k | 8.7 GB (shared figure for the first two, run in one unit) |
| NeedleArc, 18 arc segments | 104-108k | 69-72k | 8.7 GB |
| NeedleArc, 9 arc segments | 124-133k | 76-83k | 8.5 GB |

- The needle task is ~20% slower in sim step and ~13% slower overall than tight insertion with 18 segments, and on par with 9. The earlier "4.5x slower" was GPU contention.
- Kept 18 segments: the 9-segment arc has ~1 mm facets (about the slot clearance), which would make the needle ride unevenly through the slots, for a ~13% gain.
  The 9-segment variant was not checked in sim.
- A 20k-epoch NeedleArc finetune at 3072 envs should take roughly 5-6 h (tight insertion: ~0.66 s/epoch).

## Finetune launched (2026-11-16 16:53)
- `NENV=3072 TASK=NeedleArc scripts/play2perfect_ref/finetune_local.sh` as systemd user unit `p2p-needle-arc-ft` (MemoryMax 22G), git d69c5e2, weights from the released play ckpt,
  18-segment needle, retract off, pad spawn separation 0.18 m.
- Log `logs/needle_arc_local.log`; run dir `logs/rl_games_sapg/0_kuka_needle_arc_sapg/0_2026-11-16_16-53-38/` (checkpoints every 3000 epochs in nn/, tensorboard in summaries/).
- First 20 epochs: ~66-70k total fps, host RAM 12 GB available. No results yet.
- Status: `systemctl --user status p2p-needle-arc-ft`; stop: `systemctl --user stop p2p-needle-arc-ft` (Kit may need `kill -9`).
- Curves: `scripts/cluster/simtoolreal_tb_summary.py` on the run dir (watch all_goals_hit; tight insertion stayed flat for ~8k epochs before rising).

## Finetune result (stopped by request at 20:09, 3 h 15 min, 10,626 epochs, 522M steps)

Stopped with `systemctl --user stop p2p-needle-arc-ft`; no leftover processes. The task trains.

| epoch | all_goals_hit (episode_final) | successes (of 7) | success tolerance |
|---|---|---|---|
| ~2,650 | 0.75 | 5.5 | 0.024 |
| ~5,300 | 0.83 | 5.9 | 0.010 |
| ~7,970 | 0.87 | 6.1 | 0.010 |
| 10,626 | 0.88 | 6.2 | 0.010 |

- Curriculum tolerance reached its 0.01 floor; final-goal tolerance is 0.005 (keypoint distance), so "success" is 5 mm, not the 1 mm slot clearance.
- Still rising slowly when stopped. Much faster than tight insertion (flat ~8k epochs), probably because retract is off.
- Not done: no rollout video of the finetuned policy, so I have not seen the needle thread both slots (the goal poses should force it), and no eval at fixed tolerance.
- Checkpoints in `logs/rl_games_sapg/0_kuka_needle_arc_sapg/0_2026-11-16_16-53-38/nn/`: best `0_kuka_needle_arc_sapg.pth` (19:51) and `last_..._ep_3000`. Only one periodic checkpoint was written although epochs 6000 and 9000 passed; cause not investigated.
