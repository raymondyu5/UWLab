# Surgical-style task suite on Kuka+Sharpa (2026-11-16)

Nine new Play2Perfect-style tasks (one grasped rigid tool, one fixed fixture, ordered goal poses in the fixture frame), same env class,
rewards and `PreciseAssembly.yaml` as tight insertion. Built and checked in sim; **none trained yet**. Together with `NeedleArc` and
`Screwing` this is the surgical set. Commits acb37c3 (first four + tooling) and the following one (next five).

## Layout
- Geometry: `evaluation/problems/surgical/surgical_geom/` (pure numpy; `common.py` = boxes, `TaskSpec`, penetration sweep; one module per task).
- Registration: `evaluation/problems/surgical/problems.py` -> problems `<task>` (all waypoints) and `<task>_sparse` (pre-insert + final).
- Cfg classes in `play2perfect_kuka_assembly_cfg.py`; gym ids `UW-KukaSharpa-Play2Perfect-<Task>[Sparse]-Direct-v0`.
- Assets (gitignored, must be generated on every machine, incl. klone): `~/.venvs/uwlab/bin/python scripts/play2perfect_ref/make_surgical_assets.py`
  -> `assets/play2perfect/urdf/surgical/<task>/{tool.urdf, fixture_tol*.urdf}`. Exit code 1 if a clearance check fails.
- Sim check: `./uwlab.sh -p scripts/play2perfect_ref/surgical_sim_check.py --headless --task <Task>` (one task per process).
- Train: `NENV=3072 TASK=<Task> scripts/play2perfect_ref/finetune_local.sh`.

All tools share a 140 x 30 x 20 mm grip bar (origin at its centre, working end at -x), 35-48 g. Goal tolerance 5 mm for all.

## Tasks and checks
Analytic = no tool/fixture penetration on the goal path and penetration when shifted 2 x clearance (all nine pass).
Sim = teleport along the path, 2 physics steps per pose, 4 envs per group; "nominal" is the median tip displacement on the goal path,
"release" is the grip-centre motion 1 s after letting go at the final pose (retract needs roughly < 5 mm).

| Task (gym name) | Stand-in for | Clearance/side | Goals | Sim nominal | Sim shifted pushed | Release | Retract |
|---|---|---|---|---|---|---|---|
| Trocar | oblique port insertion, sleeve tilted 30 deg towards robot, 8 cm deep | 1 mm | 4 | <= 0.2 mm | yes, once in the sleeve | 4.7 mm, 1.6 deg | off (marginal lean) |
| PegTransfer | FLS peg transfer: ring over a 7 cm post, seated flat | 3 mm | 4 | 0.0 | yes | 0.5 mm | on |
| KWire | 8 mm pin through two collinear sleeves, tilted 15 deg, 9.5 cm deep | 0.5 mm | 5 | <= 0.1 mm | yes | 2.2 mm, 0.7 deg | on |
| VesselClip | fork slid sideways onto a bar between two collars | 1 mm | 4 | <= 0.1 mm | yes | 14.5 mm | off |
| ScopePivot | shaft through a port, +-20 deg pivots about the port point (x then y) | 1.5 mm | 7 | <= 0.4 mm | yes | 37 mm | off |
| LuerLock | cross-bar pin through a keyhole, quarter turn under the plate | 1 mm | 5 | 0.0 | only while crossing the plate | 40 mm (drops) | off |
| RetractorHook | L-hook down beside a bar, under it, lifted against its underside | 1 mm | 4 | 0.0 | yes, once between the collars | falls off | off |
| IncisionTrace | blade in a curved groove, 60 deg along a 10 cm-radius arc | 1 mm | 8 | 0.0 | yes | 1.0 mm | off (could be tried on) |
| RingWire | ring threaded on the free end of an arched wire, 130 deg along it | 3 mm | 7 | 0.0 | yes | falls off | off |

Sim logs: `logs/smoke/surgical_sim_check_<Task>.log`.

## Other results
- Play-ckpt rollout videos (6 envs, 300 steps) for Trocar, PegTransfer, KWire, VesselClip: `logs/play_ckpt_videos/<Task>_playckpt/rollout.mp4`.
  Fixtures and goal markers render as designed; the play policy lifts the trocar and K-wire tools (lifted 0.83-1.0), not the peg-transfer or clip tools
  in 300 steps. No goals hit, as expected before finetuning. 
- Finetuned NeedleArc video: `logs/play_ckpt_videos/needle_arc_finetuned/rollout.mp4` (600 steps): frames show the arc passing down through the pad slot.
- Throughput, clean rerun at 21:13-21:30 (idle GPU, no other compute process before or after any probe: `logs/smoke/probe2_gpu.txt`), 3072 envs,
  30 epochs each, last 8 epochs, logs `logs/smoke/probe2_<Task>.log`. All nine run without errors at tight-insertion speed (130-136k / 80-83k):

  | Task | step fps | total fps |
  |---|---|---|
  | Trocar | 130-139k | 76-82k |
  | PegTransfer | 143-152k | 81-88k |
  | KWire | 130-141k | 76-83k |
  | VesselClip | 137-143k | 78-86k |
  | ScopePivot | 135-142k | 79-85k |
  | LuerLock | 114-145k | 65-86k |
  | RetractorHook | 137-143k | 81-85k |
  | IncisionTrace | 123-147k | 67-88k |
  | RingWire | 122-127k | 74-80k |

  The earlier `logs/smoke/probe_*.log` (20:32-20:44) were contended by two ManiSkill jobs and are not usable.
- Play-ckpt videos for the other five now exist too (`logs/play_ckpt_videos/<Task>_playckpt/`, frames not inspected). Lifted fraction at step 300:
  ScopePivot 0.67, LuerLock 0.0, RetractorHook 1.0, IncisionTrace 1.0, RingWire 0.0.

## Not done
- Task 5 of the plan (bone screw at an angle) is not built: it needs a tilted copy of the FurnitureBench SDF receiver, and the existing
  `Screwing` task already covers vertical screw driving.
- No training on any of the nine. Next: finetunes one at a time (start with Trocar, PegTransfer).
- Incision trace and ring-on-wire are pose-only: nothing penalises pressing on the groove walls or the wire (would need a contact-force term).
- Reachability over the full path (ScopePivot tilts, LuerLock quarter turn, RingWire 130 deg) is untested until a policy tries it.
- A second `gym.make` in the same Kit process hangs, hence one process per task in the sim check.

## IncisionTrace finetune (launched 2026-11-16 21:52, running)
- `systemd-run --user --unit=p2p-incision-ft ... NENV=3072 TASK=IncisionTrace scripts/play2perfect_ref/finetune_local.sh > logs/incision_trace_local.log`
  at git f26df27, weights from the released play ckpt, retract off, 8 subgoals. No epoch limit.
- Run dir `logs/rl_games_sapg/0_kuka_incision_trace_sapg/0_2026-11-16_21-49-56/`. ~81k total fps after 85 epochs, no errors. Results to be added here.

### IncisionTrace result (stopped by request 2026-11-17 ~09:30, 12.0 h, 54,229 epochs)
- All-goals-hit (episode_final, smoothed over 200 epochs): 0.50 at 0.25 h, 0.86 at 0.5 h, 0.90 at 0.7 h (epoch ~2,800), 0.95 at 1.0 h (epoch ~4,500),
  0.975 at 2 h, final 0.988 (last 500 epochs), best 0.992. Flat after ~2 h. Tolerance curriculum at its 0.01 floor by epoch ~6,000.
- Plot incl. NeedleArc: `logs/task_pics/success_vs_wallclock.png`. Needle arc was slower (0.88 after 3.2 h) and stopped there.
- Checkpoints in `logs/rl_games_sapg/0_kuka_incision_trace_sapg/0_2026-11-16_21-49-56/nn/` (best `0_kuka_incision_trace_sapg.pth`, plus epochs 3k, 12k, 27k, 48k).
- Rollout video of the best ckpt (500 steps, 6 envs): `logs/play_ckpt_videos/incision_trace_finetuned/rollout.mp4`. Diagnostic says all goals hit in all envs
  by step 500, but the sampled frames of env 0 did not clearly show the blade being drawn along the groove: unverified that the policy traces the groove.
- Caveat: pose-only reward, nothing penalises pressing on the groove walls; 98% may mean the task is easy. A close-up camera or a blade-to-groove distance log would settle it.
