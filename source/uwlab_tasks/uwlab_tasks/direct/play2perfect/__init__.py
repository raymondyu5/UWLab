# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Play2Perfect Stage 1 (Play) with Franka + LEAP, trained with SAPG."""

import gymnasium as gym

from . import agents

gym.register(
    id="UW-FrankaLeap-Play2Perfect-Play-Direct-v0",
    entry_point="uwlab_tasks.direct.simtoolreal.simtoolreal_env:SimToolRealEnv",
    order_enforce=False,
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.play2perfect_env_cfg:Play2PerfectEnvCfg",
        "rl_games_sapg_cfg_entry_point": f"{agents.__name__}:rl_games_sapg_cfg.yaml",
    },
)
