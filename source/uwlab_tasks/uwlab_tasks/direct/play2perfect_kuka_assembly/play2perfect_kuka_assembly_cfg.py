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


@configclass
class KukaSharpaScrewingEnvCfg(KukaSharpaAssemblyEnvCfg):
    """FurnitureBench square-table leg screwed into the table top (reference problem ``screwing``, 10 subgoals)."""

    def __post_init__(self):
        super().__post_init__()
        self.precise_assembly.problem = "screwing"


@configclass
class KukaSharpaScrewingSparseEnvCfg(KukaSharpaAssemblyEnvCfg):
    """Same parts as ``screwing`` but only the lead-in and final subgoals (no per-quarter-turn waypoints)."""

    def __post_init__(self):
        super().__post_init__()
        self.precise_assembly.problem = "screwing_sparse"


@configclass
class KukaSharpaNeedleArcEnvCfg(KukaSharpaAssemblyEnvCfg):
    """Curved needle driven along its arc through a slotted pad (UWLab task; pre-insert + 6 subgoals along the arc).

    Retract is off: the task ends holding the needle with its tip out of the exit slot. Released there, the
    needle would not stay at the goal pose (the handle overhangs the pad), which the retract check requires.
    """

    def __post_init__(self):
        super().__post_init__()
        self.precise_assembly.problem = "needle_arc"
        self.precise_assembly.enable_retract = False
        # Keep the 150 x 80 mm pad on the table (table half-length 0.2375) and away from the needle's spawn
        # (needle reach ~0.13 m from its origin): otherwise the needle often starts on the pad or off the edge.
        self.precise_assembly.hole_x_range = (-0.16, 0.16)
        self.precise_assembly.hole_min_object_distance = 0.18


@configclass
class KukaSharpaNeedleArcSparseEnvCfg(KukaSharpaNeedleArcEnvCfg):
    """Same as ``needle_arc`` with only the pre-insert and final subgoals."""

    def __post_init__(self):
        super().__post_init__()
        self.precise_assembly.problem = "needle_arc_sparse"
