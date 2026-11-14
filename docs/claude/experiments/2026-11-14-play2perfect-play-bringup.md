# Play2Perfect Play bring-up (2026-11-14)

- Pose search 43250700 (target 0.66) / 43250706 (0.72): palm ~(-0.02..-0.03, 0, 0.77-0.78), fingertips z 0.58-0.61 / thumb 0.73. Committed a7502a1.
- Debug 43250728 (64 envs): no non-finite obs, objects rest at z 0.533-0.581, goal z 0.62-0.89.
- Smoke 43250729 (256 envs, 5 epochs): OK, ~5k fps total.
- Full run 43251083 (24576 envs, expl block 4096, 48h): see below.
