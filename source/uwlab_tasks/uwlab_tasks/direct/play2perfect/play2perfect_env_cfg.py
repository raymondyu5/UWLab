# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Play2Perfect Stage 1 (Play) on Franka + LEAP.

Play2Perfect's Play env is SimToolReal's goal-pose tracking task with a robot abstraction and a few opt-in
extras (goal-table clearance, table XY/yaw noise). The SimToolReal Franka+LEAP port already implements all of
it, so this reuses ``SimToolRealEnv`` and only overrides the Play defaults (Play.yaml): initial success
tolerance 0.02 and a lowered arm start pose so the hand starts near the table and tools.
"""

from isaaclab.utils import configclass

from ..simtoolreal.simtoolreal_env_cfg import RobotCfg, SimToolRealEnvCfg, TerminationCfg


@configclass
class Play2PerfectTerminationCfg(TerminationCfg):
    success_tolerance: float = 0.02  # Play.yaml curriculum start (SimToolReal: 0.075)


@configclass
class Play2PerfectRobotCfg(RobotCfg):
    # Low start: CEM search (palm z target 0.66, job 43250700) landed with the fingers straight down, palm at
    # ~(-0.03, -0.01, 0.77) and fingertips at z 0.58-0.61 (thumb 0.73), i.e. 2-4 cm above objects resting on the
    # table (top 0.53, tool tops ~0.57). SimToolReal's start had the palm at 0.89 and fingertips at 0.70-0.72.
    arm_default_pos: tuple[float, ...] = (0.4955, 0.3251, -0.2187, -2.1869, -1.037, 1.4135, 0.4764)


@configclass
class Play2PerfectEnvCfg(SimToolRealEnvCfg):
    robot: Play2PerfectRobotCfg = Play2PerfectRobotCfg()
    termination: Play2PerfectTerminationCfg = Play2PerfectTerminationCfg()
