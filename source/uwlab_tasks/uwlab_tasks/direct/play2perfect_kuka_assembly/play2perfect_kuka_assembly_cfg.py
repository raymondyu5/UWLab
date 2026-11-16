# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Play2Perfect Stage-2 precise assembly on Kuka + Sharpa: configclass defaults + the PreciseAssembly.yaml overlay (baked in)."""

from pathlib import Path

import yaml

from isaaclab.utils import configclass

from .precise_assembly_env_cfg import PreciseAssemblyEnvCfg

_YAML = Path(__file__).resolve().parent / "cfg" / "PreciseAssembly.yaml"


@configclass
class KukaSharpaAssemblyEnvCfg(PreciseAssemblyEnvCfg):
    """``PreciseAssemblyEnvCfg`` with the reference's ``PreciseAssembly.yaml`` overlay applied (problem: tight_insertion)."""

    def __post_init__(self):
        super().__post_init__() if hasattr(super(), "__post_init__") else None
        with open(_YAML) as f:
            self.from_dict(yaml.safe_load(f) or {})
