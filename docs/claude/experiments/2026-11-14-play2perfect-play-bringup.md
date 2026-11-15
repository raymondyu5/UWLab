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

## Pad-offset fix (option 1), job 43254111 `p2p_pad` (commit bbcaf5b)
- Measured from the robot USD collision meshes (`assets/robot/franka_leap/franka_right_leap_long_finger_sensor.usd`): fingertip mesh far-end centroid
  (-0.002, -0.047, 0.015) in the fingertip body frame (thumb (-0.002, -0.053, -0.014)), palm_lower mesh centroid (0.015, 0.007, 0.075). The tips extend ~5 cm
  from the body origins, so zero offsets put obs points and distance terms 5-8 cm off the pads.
- Changes (Play2Perfect task only): per-fingertip `fingertip_offset`, `palm_center_offset`, and `reward.fingertip_distance_from_pad=True` (distance-delta
  reward and hand_far termination measured at the pads). SimToolReal task unchanged. Old run 43251083 was cancelled at epoch ~2700 to free quota.
- Result at epoch ~500 (494 epochs): rewards/step ~280, lifting_rew ~195, lift_bonus ~100, successes 0, all_goals_hit 0 (same plateau as before).
- rollout_diag on epoch-500 checkpoint (local, 24 envs; note: the script measures fingertip body origins): ft_dist 0.19 -> 0.30 m over the episode,
  palm z ~0.78-0.82, hand_close ~0.5; max lift up to 0.48 m on a few envs with min fingertip distance >= 0.07 m. Still batting, no grasp approach.
- Conclusion: pad offsets alone do not fix learning. Remaining candidates: object xy spawn vs hand, LEAP friction/contact offsets, arm gains vs velocity-delta
  control. Job 43254111 is still running (plateaued).

## Arm gain check (option 4), local, 8 envs, `scripts/reinforcement_learning/rl_games_sapg/arm_track_test.py`
- Full-scale constant action (+1) on one arm joint for 60 policy steps (1 s): target moves 0.08-0.15 rad, the joint follows to 0.04-0.13 rad (~80% for joints 0-5,
  ~43% for joint 6), palm moves 2-11 cm. Arm gains are adequate; tracking is not the bottleneck.
- The slowness is the action recipe: target += 1.5 * (1/60) * a, then a 0.1 moving average, so a full-scale action moves the target ~0.0025 rad/step
  (~0.15 rad/s, ~8 cm/s at the palm). Inherited unchanged from SimToolReal/Play2Perfect (`dof_speed_scale` 1.5, `arm_moving_average` 0.1).
  Reaching an object ~0.2-0.25 m away takes several seconds of sustained full-scale action against the arm action penalty (0.03 * |joint vel|).
- Remaining untested candidates: object xy spawn vs hand (option 2), LEAP friction/contact offsets (option 3), and whether the slow arm speed (recipe) matters
  here (e.g. `action.dof_speed_scale` / `arm_moving_average`), which would deviate from the Play2Perfect recipe.

## Variants at epoch ~550 (jobs 43255282 low spawn noise, 43255283 faster arm; 43255448 speed-scale 3.0 never started)
- p2p_nrow (`env.reset.reset_position_noise_x/y=0.03`): rewards/step ~294, lifting_rew ~210, lift_bonus ~101, successes 0.
- p2p_fast (`env.action.arm_moving_average=0.5`, ~5x arm speed): rewards/step ~277, lifting_rew ~197, lift_bonus ~100, successes 0.
- Every variant (baseline, pad offsets, low noise, fast arm) plateaus at the same level, so none of those knobs is the limiting factor.
- rollout_diag on the fast checkpoint (local, 24 envs): fingertip distance 0.19 -> 0.58 m (worse than baseline's 0.38), steady arm_vel ~0.19: the policy
  drifts away from the object at a constant rate. Max lift up to 0.54 m on a few envs, min fingertip distance >= 0.08 m.
- Correction: `lifting_rew` (~200) is mostly a constant baseline, not evidence of batting. `lifting_reward` uses `z_lift = 0.05 + z - init_z`, so an object at rest
  earns 0.05 * 20 = 1.0 per step (~200 over ~330 steps). The informative signals are lift_bonus (fraction of episodes with a >10 cm rise: ~1/3), successes (0)
  and the rollout diagnostics. Episodes average ~330 of 600 steps: early termination by `fall` (object z < 0.1, e.g. off the 0.475 x 0.4 m table).
- Still open: why the policy moves away instead of approaching; object falling off the narrow table; whether early `fall` terminations dominate the
  training signal; possible bug/mismatch in the Franka+LEAP action or observation path (e.g. hand joint ordering vs normalization, saturated outputs).
  A scripted reach/grasp test (no policy) would separate env bugs from RL issues.

## Scripted grasp check (no policy), `scripts/reinforcement_learning/rl_games_sapg/scripted_grasp_test.py` (local, 16 envs)
- Hand action mapping is correct: +1 on all hand actions closes the hand (joint-range fraction 0.05 -> 0.95-0.99).
- Closing the empty hand puts the pad centroid at (0.025, 0.029, 0.058) in the `palm_lower` frame, i.e. the grasp pocket is only ~6 cm from the palm origin.
- Object placed at that pocket (held kinematically while the hand closes, then released): grasped and carried. After raising the arm,
  follow_ratio (object displacement along palm displacement) ~1.0 in ~12/16 envs, 9/16 within 8 cm of the pads; palm moved 0.16 m, object 0.19 m.
  Object placed at the *open* pad centroid (first try) is not grasped (it is outside the curl pocket).
- Conclusion: grasp physics, friction, hand mapping and arm lift all work. The failure is reaching/approach: to grasp, the palm must sit within ~6 cm of the object.
  The CEM start pose (fingers straight down, palm z ~0.78, fingertips just above the table) is a poor start: the pocket is ~0.2 m above the object, and lowering
  the palm with fingers pointing down would drive the open fingertips into the table (they extend ~10+ cm below the palm). A side-on / roughly horizontal hand
  start (like the grasp envs' ARM_RESET, which the CEM pose replaced untested) puts the pocket near the object without table contact.
- Next (not done): re-run the CEM start-pose search targeting the pocket point (palm + R * (0.025, 0.029, 0.058)) at object height with open fingers clear of the
  table, and without the fingers-down constraint; then compare against the plateau.

## Side-on start pose (pocket-targeted CEM), job 43255904 `p2p_side` (commit e9135dd)
- `search_arm_pose_pocket.py` (local, 256 envs, cost 0.080): pocket at (0.00, -0.00, 0.61), palm (-0.04, -0.01, 0.66), pads z 0.56-0.61, hand tilted,
  q = (0.3489, 0.3573, -0.2639, -2.1984, -0.4844, 2.1007, 1.2677). Set as `Play2PerfectRobotCfg.arm_default_pos`.
- Full run, epoch ~510: rewards/step ~288, lifting_rew ~196, lift_bonus ~94, successes 0, all_goals_hit 0 (same plateau as every other variant).
- rollout_diag (local, epoch 510): fingertip body-origin distance 0.24 -> 0.25 m (flat, no retreat; earlier starts drifted 0.19 -> 0.4-0.6),
  palm_obj ~0.18-0.22, palm z ~0.70, arm_vel ~0.06. A few envs lift 0.4-0.5 m; closest mean fingertip distance per env 0.07-0.28 m.
  The policy now holds near the object but does not close in or grasp. Job cancelled (plateaued).
- Net: five variants (baseline, pad offsets, low spawn noise, faster arm, side-on start) all plateau at ~280-295 reward/step with 0 successes. Grasp
  physics works when the object is put in the hand (scripted test), so the remaining gap is exploration/reward: the policy never discovers
  approach-and-close, and the task reward gives no gradient toward the pocket (distance-delta reward uses fingertip pads, not the pocket).
- Ideas not tried: reward distance to the grasp pocket; longer training / more exploration (SAPG expl coefficients); curriculum starting with the object in the
  hand; comparing against SimToolReal's Kuka+Sharpa learning curve at the same epoch count to see how much earlier it separates from the plateau.

## Long run (side-on start, default settings), job 43256465 `p2p_long`, epoch ~3000 (3 h)
- Curves (2946 epochs): rewards/step 286 -> 302 (slow drift up), lifting_rew ~195, lift_bonus ~100-105, successes 0, all_goals_hit 0.
- rollout_diag (local, epoch ~3000 checkpoint `logs/p2p_ckpt/long_ep3000.pth`): fingertip body-origin distance 0.24 -> 0.17 m by t=120, then holds 0.17-0.2;
  hand_close ~0.75 (was ~0.5 at epoch 510); palm_obj ~0.18-0.2; max lift up to 0.55 m on a few envs, closest per-env fingertip distance 0.06-0.24 m.
  So the policy now closes the hand and approaches a little, but still hovers ~17 cm away and never grasps.
- Left running (48 h limit) since reward is still drifting up; re-check at ~10k epochs (checkpoints under
  `logs/rl_games_sapg/0_play2perfect_sapg/0_2026-11-14_15-29-32/nn/` on klone).
