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

## Not checked / known issues
- No physics check that the needle can be driven through the slots in sim (only the analytic clearance check and the box-primitive URDFs).
- Whether the Kuka can reach the whole 131 deg stitch with a stable grasp is unknown; pad yaw is fixed (handle towards the robot).
- The needle spawns with a random orientation anywhere within +-0.1 m of the table centre and the pad within x +-0.19, y +-0.1 m, as in tight insertion, so the
  needle sometimes starts on the pad or hanging over the table edge (seen in the video).
- The policy-facing object scale is the handle box only (the arc is ignored, like the L-peg's tab).
