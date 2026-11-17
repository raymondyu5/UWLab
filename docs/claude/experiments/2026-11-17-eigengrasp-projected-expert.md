# Eigengrasp feasibility: released play policy with its hand projected onto synergy subspaces (2026-11-17)

Question: if the Play2Perfect play policy's hand is confined to a low-dim synergy subspace, how much task success survives?
This is the starting point an eigengrasp policy would get if initialized as "expert projected onto the basis" (no training here).

## Setup
- Basis code: `source/uwlab_tasks/uwlab_tasks/direct/play2perfect_kuka/utils/eigengrasps.py`. 8 hand-designed Sharpa synergies in order
  (power_close, thumb_oppose, hook_vs_flat, thumb_curl, radial_vs_ulnar, thumb_abduct, index_only, palm_cup); PIP/DIP coupled (DIP = 0.8 PIP);
  finger MCP abduction (+-2 deg range) never moved. `anatomical_14`: every thumb joint, per-finger MCP, per-finger coupled PIP/DIP, pinky CMC free;
  only finger abduction fixed and DIP tied to PIP. Bases are orthonormalized in normalized hand-action units.
- Script: `scripts/reinforcement_learning/rl_games_sapg/eigengrasp_projection_eval.py` (commit 662989b). Released ckpt `~/research/play2perfect_ref/pretrained/play/model.pth`,
  Play task, 1536 envs (6 SAPG blocks x 256), 1500 policy steps per config, deterministic actions, goal tolerance pinned at 0.01 m.
  Hand actions (cols 7:29) projected to offset + span(B), offset = expert's mean hand action from the baseline rollout; arm untouched. LSTM state zeroed on done.
- Local 5090, ~24 s per config. Output: `logs/eigengrasp_projection/2026-11-17_10-13-32/{results.json,bases.pt}`, log `logs/eigengrasp_projection_eval.log`.

## Results (goals and falls per 600 policy steps, all envs)
| basis | dims | expert hand var in basis | goals/600 | % of expert | falls/600 |
|---|---|---|---|---|---|
| none (baseline) | 22 | 1.00 | 2.78 | 100 | 0.26 |
| none (repeat at end) | 22 | 1.00 | 2.78 | 100 | 0.26 |
| anatomical_14 | 14 | 0.75 | 2.55 | 92 | 0.29 |
| expert PCA k14 | 14 | 0.93 | 1.74 | 62 | 0.30 |
| synergy k8 | 8 | 0.47 | 0.48 | 17 | 0.42 |
| expert PCA k8 | 8 | 0.75 | 0.25 | 9 | 0.39 |
| synergy k6 | 6 | 0.35 | 0.23 | 8 | 0.55 |
| synergy k5 | 5 | 0.28 | 0.11 | 4 | 0.55 |
| expert PCA k5 | 5 | 0.59 | 0.08 | 3 | 0.47 |
| synergy k4 | 4 | 0.22 | 0.05 | 2 | 0.53 |
| synergy k3 | 3 | 0.17 | 0.02 | 1 | 0.51 |
| expert PCA k3 | 3 | 0.44 | 0.04 | 1 | 0.45 |
| synergy k2 | 2 | 0.10 | 0.03 | 1 | 0.52 |

## Takeaways
- The expert's hand motion is high-dimensional (PCA: 14 components for 93% of variance), so no small subspace contains it.
- Coupling PIP/DIP and fixing finger abduction costs only ~8% of goals although it removes 25% of hand-action variance: much of that variance is task-irrelevant.
- Hand-designed synergies match or beat the expert's own PCA at equal size (k5: 0.11 vs 0.08; k8: 0.48 vs 0.25; anatomical 14 vs PCA 14: 2.55 vs 1.74),
  so captured variance is a poor predictor of task success and the hand-designed directions are not the bottleneck.
- Zero-shot projection onto <= 8 synergies leaves 1-17% of the expert's goal rate. A k<=5 policy would start at ~0 goals, near the from-scratch regime that has not learned here;
  k=8 (17%) or a richer basis is the plausible start for an RL finetune (the tight-insertion finetune climbed from ~1% to 84%, so a low start is not fatal).
- These are zero-shot numbers: the policy has not adapted to the constraint, so they are lower bounds on what finetuning can reach.

## Next
- Find which degrees of freedom between k8 and anatomical_14 carry the success (add synergies / free single joints, re-run; ~5 min per sweep).
- Videos of anatomical_14 and synergy_k8 to check whether the projected motion looks more realistic.
- Then the soft subspace penalty finetune, or the eigengrasp+residual action layer initialized from the projected expert.

## Videos (2026-11-17)
- `scripts/reinforcement_learning/rl_games_sapg/eigengrasp_projection_video.py` (commit 8a2b6b1), 6 envs, filmed env = last (SAPG leader), 900 steps, deterministic, numpy 1.26 on PYTHONPATH.
- Close view (eye 0.25,-0.45,0.85 -> 0.0,0.35,0.6): `logs/eigengrasp_videos/{none,anatomical_14,synergy_k8,synergy_k5}.mp4`; wide view (script defaults): `logs/eigengrasp_videos_wide/`.
- Filmed env hit 1 goal (expert) and 0 (others) in 900 steps: one env is not representative; rates above come from the 1536-env eval.
- Page with all eight: https://claude.ai/artifact/1Eg7jYgTuriktFyanfCztW (private).
