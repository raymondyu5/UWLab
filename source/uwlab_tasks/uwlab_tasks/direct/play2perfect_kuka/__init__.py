# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Play2Perfect Stage-1 play on Kuka iiwa14 + Sharpa hand (vendored from play2perfect, MIT; see LICENSE.play2perfect).

Runs the released ``kuka_sharpa`` play checkpoint inside UWLab's Isaac Lab.
"""

import gymnasium as gym

from . import agents

gym.register(
    id="UW-KukaSharpa-Play2Perfect-Play-Direct-v0",
    entry_point=f"{__name__}.play_env:PlayEnv",
    order_enforce=False,
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.play2perfect_kuka_cfg:KukaSharpaPlayEnvCfg",
        "rl_games_sapg_cfg_entry_point": f"{agents.__name__}:rl_games_sapg_cfg.yaml",
    },
)
