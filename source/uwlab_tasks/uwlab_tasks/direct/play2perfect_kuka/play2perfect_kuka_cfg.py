# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Play2Perfect Stage-1 play env on Kuka iiwa14 + left Sharpa: configclass defaults + the Play.yaml overlay (baked in)."""

from pathlib import Path

import yaml

from isaaclab.utils import configclass

from .play_env_cfg import PlayEnvCfg

_PLAY_YAML = Path(__file__).resolve().parent / "cfg" / "Play.yaml"


@configclass
class KukaSharpaPlayEnvCfg(PlayEnvCfg):
    """``PlayEnvCfg`` with ``cfg/Play.yaml`` (the reference's task overlay) applied, so plain Isaac Lab hydra works."""

    def __post_init__(self):
        super().__post_init__() if hasattr(super(), "__post_init__") else None
        with open(_PLAY_YAML) as f:
            self.from_dict(yaml.safe_load(f) or {})
