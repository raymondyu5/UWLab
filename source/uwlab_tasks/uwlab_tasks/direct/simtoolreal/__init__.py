# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""SimToolReal (goal-pose tracking of procedural tools) with Franka + LEAP, trained with SAPG."""

import gymnasium as gym

from . import agents

gym.register(
    id="UW-FrankaLeap-SimToolReal-Direct-v0",
    entry_point=f"{__name__}.simtoolreal_env:SimToolRealEnv",
    order_enforce=False,
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.simtoolreal_env_cfg:SimToolRealEnvCfg",
        "rl_games_sapg_cfg_entry_point": f"{agents.__name__}:rl_games_sapg_cfg.yaml",
    },
)
