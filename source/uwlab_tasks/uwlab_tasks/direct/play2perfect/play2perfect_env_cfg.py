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

from ..simtoolreal.simtoolreal_env_cfg import SimToolRealEnvCfg, TerminationCfg


@configclass
class Play2PerfectTerminationCfg(TerminationCfg):
    success_tolerance: float = 0.02  # Play.yaml curriculum start (SimToolReal: 0.075)


@configclass
class Play2PerfectEnvCfg(SimToolRealEnvCfg):
    termination: Play2PerfectTerminationCfg = Play2PerfectTerminationCfg()
