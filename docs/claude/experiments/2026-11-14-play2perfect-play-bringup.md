# Play2Perfect Play bring-up (2026-11-14)

- Pose search 43250700 (target 0.66) / 43250706 (0.72): palm ~(-0.02..-0.03, 0, 0.77-0.78), fingertips z 0.58-0.61 / thumb 0.73. Committed a7502a1.
- Debug 43250728 (64 envs): no non-finite obs, objects rest at z 0.533-0.581, goal z 0.62-0.89.
- Smoke 43250729 (256 envs, 5 epochs): OK, ~5k fps total.
- Full run 43251083 (24576 envs, expl block 4096, 48h): see below.

## Full run 43251083 (24576 envs, expl block 4096, L40, ~118k fps) and rollout diagnostic
- Checkpoints/logs on klone: `logs/rl_games_sapg/0_play2perfect_sapg/0_2026-11-14_09-27-21/` (snapshot `nn/snap_ep1135.pth`). Run still going at epoch ~2700 (3 h in).
- Training curves (1109 epochs): rewards/step ~285 (flat from ~epoch 140), lifting_rew ~200, lift_bonus ~100, successes 0, all_goals_hit 0. Same plateau as SimToolReal v3 (rewards ~305, lifting ~210).
- rollout_diag on snap_ep1135 (run locally on the 5090, 24 envs; klone queues were blocked: weirdlab `AssocGrpGRES`, ckpt-all `Priority`):
  - At reset: mean fingertip-object distance 0.177 m (min 0.135), palm-object 0.254 m, palm z 0.80. The "fingertips 2-4 cm above the table" from the pose search is
    height only; the objects spawn up to 10 cm off in xy and fingertip body origins are not the pads (offsets still 0), so the real start distance is ~0.18 m.
  - Over the episode the policy withdraws: fingertip distance grows 0.18 -> 0.38 m, palm z rises 0.80 -> 0.91, hand_close ~0.48. No grasp approach.
  - Max lift per env is mostly <0.2 m (one 0.46 m, two ~0.2 m) while the closest mean fingertip distance per env is 0.07-0.27 m, so lifts are not grasps (batting).
- Conclusion: the lower start pose did not change the outcome. Not changed further, pending the user's call (no reward gating, per the earlier instruction).
- Candidate next checks (not done): calibrate palm/fingertip offsets for LEAP (so distance terms measure pads), object xy spawn noise vs hand position,
  LEAP friction/contact offsets, arm gains vs velocity-delta control.
