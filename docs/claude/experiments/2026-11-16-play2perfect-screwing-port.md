# Play2Perfect Stage 2: FurnitureBench leg screwing port (2026-11-16)

The reference repo already ships a `screwing` problem (FurnitureBench square-table leg4 screwed into the table top); it was dropped when the assembly env
was trimmed to `tight_insertion`. This restores it. No training has been run yet, only a smoke test.

## What was added
- `direct/play2perfect_kuka_assembly/evaluation/problems/furniture_bench/` (vendored `objects.py`, `problems.py`; only asset-path lines changed).
- Assets: `assets/play2perfect/urdf/furniture_bench/` (17 MB, gitignored; copied from `~/research/play2perfect_ref/repo/assets/urdf/furniture_bench`; rsync to klone before running there).
- Problems (same env, same `PreciseAssembly.yaml`, only `precise_assembly.problem` differs):
  - `screwing` = reference `furniture_bench.one_leg_matchedmass_sdf_hybrid_super_dense`: 10 subgoals (lead-in 25 mm above final, a waypoint every 0.25 turn from
    2.0 turns down to 0.25, final), thread pitch 9.37 mm/turn, insertion tolerance 0.005.
  - `screwing_sparse` (ours, not a released problem) = `..._sdf_hybrid_sparse`: lead-in + final only (2 subgoals). The final pose still requires screwing
    through the threads; this only removes the per-quarter-turn guidance.
- Tasks `UW-KukaSharpa-Play2Perfect-Screwing-Direct-v0`, `UW-KukaSharpa-Play2Perfect-ScrewingSparse-Direct-v0`.
- `scripts/play2perfect_ref/finetune_local.sh`: `TASK=TightInsertion|Screwing|ScrewingSparse` (sets the task id and run-dir name `0_kuka_<task>_sapg`).

## Smoke test (local, 24 envs, 5 epochs, weights-only from the released play ckpt)
- Both tasks build, load the checkpoint and finish 5 epochs. Logs: `logs/smoke/screwing_smoke.log`, `logs/smoke/screwing_sparse_smoke.log`.
- Env banner: `problem=screwing ... goals=10 ... insertion_success_tolerance=0.005`; `screwing_sparse ... goals=2`.
- SDF collision is active on the thread (`square_table_leg4_thread`) and the hole (`one_leg_hole_detail`), resolution 256.
- Not checked: numeric parity against the reference env for this problem (it was checked for play and tight_insertion only), throughput/memory at 3072 envs
  (SDF contacts may cost more than the L-peg), and any learning.

## Next
- `NENV=3072 TASK=Screwing scripts/play2perfect_ref/finetune_local.sh` under `systemd-run` (see implementations/play2perfect-kuka-sharpa.md section 7); probe 30 epochs first for fps and RAM.
- The released screwing checkpoint (HF `Kushal20/play2perfect-checkpoints`) is not downloaded; it would give a reference success rate for this env.
