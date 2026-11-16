# Play2Perfect Kuka+Sharpa in UWLab: how the setup was done (2026-11-15 .. 2026-11-16)

Goal: run the released Play2Perfect Stage-1 (play) checkpoint for the KUKA iiwa14 + Sharpa hand in UWLab's Isaac Lab, then run the Stage-2 precise-assembly
finetune (`tight_insertion`, L-peg, 0.5 mm tolerance) from it. Per-experiment details and numbers live in `docs/claude/experiments/2026-11-15-play2perfect-*.md`;
this note is the narrative of how it was put together and how to reproduce it.

## 1. Starting point
- Reference code: `/gscratch/weirdlab/will/explorations/play2perfect` (MIT licence; authors in its README). A read-only copy is at `~/research/play2perfect_ref/repo`.
- Checkpoint: HF `Kushal20/play2perfect-checkpoints` -> `~/research/play2perfect_ref/pretrained/play/model.pth` (414 MB, no config file shipped).
- Machines: local workstation (RTX 5090, 31 GB host RAM, venv `~/.venvs/uwlab`, Isaac Sim 5.1 / Isaac Lab 0.54) and klone (Apptainer image, L40).

## 2. Step 1: get the released checkpoint running with the untouched reference code
The reference repo ran locally in UWLab's Isaac Lab with no porting. What had to be right (each was a failure before it worked):
- The checkpoint is a **SAPG** policy, not PPO: per-block `sigma` (6,29), `extra_params` (6,32), obs 140 (+32 learned embedding = LSTM input 172), critic obs 162, 29 actions
  (7 arm + 22 hand), MLP [1024,1024,512,512] + LSTM 1024. Use the SAPG agent cfg and set `expl_coef_block_size = num_envs / 6` (6 blocks).
- Run with cwd = reference repo root (its asset URDF paths are relative).
- Extra Python deps (yourdfpy, viser, tyro, termcolor) went into `~/research/play2perfect_ref/deps` (`uv pip --target`), not into the venv.
- In the container `python` is not on PATH: use `./uwlab.sh -p`.
- A wrapper (`scripts/play2perfect_ref/diag_wrapper.py`, `run_diag.sh`) hooks the step metrics at `gym.make` time, so the reference code stays unmodified.

## 3. Step 2: port into UWLab's task layout
- `source/uwlab_tasks/uwlab_tasks/direct/play2perfect_kuka/`: vendored reference `tasks/play` (env, cfg, robots, utils; licence file included). `KukaSharpaPlayEnvCfg`
  loads the reference's `cfg/Play.yaml` overlay via `from_dict` in `__post_init__`. Registered as `UW-KukaSharpa-Play2Perfect-Play-Direct-v0` (auto-imported by `uwlab_tasks`).
- `source/uwlab_tasks/uwlab_tasks/direct/play2perfect_kuka_assembly/`: vendored `precise_assembly`, trimmed to the `tight_insertion` problem only
  (Flexiv variants and other problems dropped). Registered as `UW-KukaSharpa-Play2Perfect-TightInsertion-Direct-v0`.
- Assets: `assets/play2perfect/urdf/{kuka_sharpa_description, table_narrow.urdf, peg_in_hole}` (~16 MB, gitignored like all of `assets/`, rsynced to klone). Paths are
  derived from the repo root, not the cwd.
- UWLab's own `uwlab_rl.rl_games_sapg` runner restores the released `model.pth` unchanged (no key or shape mismatches).
- `train.py` gained `--checkpoint_load_mode {resume,weights}`. Finetuning uses `weights` (model and critic weights, fresh optimizer and rollout state).

## 4. Step 3: verification that the port equals the reference
- **Numeric**: `scripts/play2perfect_ref/obs_dump.py --which ref|port [--assembly]` + `obs_compare.py`. 8 envs, seed 42, identical scripted random actions, dumping policy (8x140),
  critic (8x162) and reward at steps 0/1/5/20/40/60. max|diff| = 0.0 for every tensor at every step, for both the play and the assembly task. (Limited to those 8 envs and
  6 time points; it is not a statement about all resets or longer rollouts.)
- **Behaviour**: released play ckpt in the port, local (24 envs) and klone container (24, 64 and 66 envs): fingertips ~6 cm from the object, objects lifted, goals hit repeatedly;
  matches the reference run.

## 5. Step 4: Stage-2 tight-insertion finetune (local, 5090)
- klone was tried first (`scripts/cluster/play2perfect_kuka_tight_insertion.sbatch`, 24576 envs x block 4096, 48 h) but job 43279099 died at startup: the weirdlab group
  file quota was full. Approved cleanup of `UWLab_Docker/tmp` freed ~79k files, which other users refilled. The sbatch is ready to resubmit when quota allows; it has not run at scale.
- Local run: `NENV=3072 scripts/play2perfect_ref/finetune_local.sh` (6 blocks x 512, minibatch NENV*16/4, weights-only from the play ckpt). 3072 envs was the practical limit
  (host RAM ~1.3 GB per extra 1536 envs). Run dir `logs/rl_games_sapg/0_kuka_tight_insertion_sapg/0_2026-11-15_19-38-47/` (~57k epochs logged, ~11 h, ~0.8 s/epoch).
- Result: flat ~1-2% full insertion for ~8k epochs, then a rise to ~83% by ~21k epochs, plateau at ~84-85%. (`all_goals_hit` = both goals, pre-insert and final, tolerance 0.01 m scaled.)
- Deterministic eval of the epoch-48,000 checkpoint (192 envs, 1500 steps): full insertion 0.82-0.86 from step 500 on, consistent with training.
  This uses the env's own success flag; there is no comparison against the released tight_insertion assembly checkpoint yet.

## 6. Rendering videos (what blocked it and the fix)
- `play_ckpt_diag.py --video` records from a `TiledCamera` added to the scene (env 0, 1280x720), writing `<video_dir>/rollout.mp4`. The task cfg uses `performance` rendering with
  AA off, which gives a speckled image; the script overrides to `--render_mode balanced --aa FXAA` (defaults). `quality` produced all-black frames.
- `DirectRLEnv.render()` / `RecordVideo` crashed in the replicator annotator with `TypeError: Unable to write from unknown dtype`. Cause: numpy 2.4 in the venv vs the omni.graph
  binaries built for numpy 1. Fix: run the video job with numpy 1.26.4 on `PYTHONPATH` from a separate directory (`uv pip install --target ~/research/play2perfect_ref/np1 numpy==1.26.4`);
  the venv is unchanged.
- Example (deterministic rollout of the finetuned checkpoint):
  `PYTHONPATH=~/research/play2perfect_ref/np1 ./uwlab.sh -p scripts/reinforcement_learning/rl_games_sapg/play_ckpt_diag.py --task UW-KukaSharpa-Play2Perfect-TightInsertion-Direct-v0 --headless --checkpoint <ckpt> --steps 400 --deterministic --video --video_length 400 --video_dir logs/play_ckpt_videos/<name> env.scene.num_envs=6 agent.params.config.expl_coef_block_size=1`
  (use the default Play task and the released `model.pth` for the play policy).

## 7. Running jobs safely
A host OOM once killed the terminal and the Claude session because jobs shared the terminal's cgroup. Launch long jobs as their own unit, with the working directory set:
`systemd-run --user --unit=<name> --collect -p WorkingDirectory=<repo> -p MemoryMax=22G -p MemorySwapMax=0 bash -c "<cmd> > <abs log> 2>&1"`. Check with `systemctl --user status <name>`, stop
with `systemctl --user stop <name>`. A plain SIGTERM does not stop Kit-based training; it needed `kill -9` (checkpoints were already on disk).

## 8. Reward-shaping ablation (first look, inconclusive)
- Finetune with `env.reward.keypoint_rew_scale=0.0 env.reward.distance_delta_rew_scale=0.0` (launcher passes extra Hydra overrides), 3072 envs, 2000 epochs, run
  `0_2026-11-16_10-53-25`. Over the first 2000 epochs it tracks the baseline (successes 0.77 vs 0.81, reward/step 826 vs 877, goal bonus 861 vs 912; one seed).
- Baseline full insertion is still <2% at epoch 2000 (it takes off at ~8k-11k), so this window cannot decide whether the shaping matters for the main phase.
- `lifting_rew` / `lift_bonus_rew` are exactly 0 for the whole task: they are masked to random-goal envs and `random_goal_fraction` defaults to 0.
- Next if needed: ~20k epochs (~4.5 h) of the ablation plus a second baseline seed.

## 9. Open items
- Resubmit the klone finetune once the weirdlab file quota is freed.
- Compare against the released `tight_insertion` assembly checkpoint.
- Diff the reference env against our Franka+LEAP port (obs/reward/goal volume/reach pose/object spawn) to find why Franka runs do not learn.
- Plots (gitignored): `logs/plots/tight_insertion_{curve,perf,opt,early_rewards}.png`, `ablation_noshaping.png`. Videos: `logs/play_ckpt_videos/`.
