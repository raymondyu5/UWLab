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


# ---- surgical-style tasks (UWLab additions; geometry in evaluation/problems/surgical/surgical_geom) ----


@configclass
class KukaSharpaTrocarEnvCfg(KukaSharpaAssemblyEnvCfg):
    """Shaft pushed into a port sleeve tilted 30 deg towards the robot (4 subgoals along the sleeve axis).

    Retract is off: released, the shaft leans within the 1 mm clearance and the grip moves ~5 mm (sim check)."""

    def __post_init__(self):
        super().__post_init__()
        self.precise_assembly.problem = "trocar"
        self.precise_assembly.enable_retract = False
        self.precise_assembly.hole_min_object_distance = 0.18  # do not spawn the tool on the fixture


@configclass
class KukaSharpaTrocarSparseEnvCfg(KukaSharpaTrocarEnvCfg):
    """Same as ``trocar`` with only the pre-insert and final subgoals."""

    def __post_init__(self):
        super().__post_init__()
        self.precise_assembly.problem = "trocar_sparse"


@configclass
class KukaSharpaPegTransferEnvCfg(KukaSharpaAssemblyEnvCfg):
    """Ring on a grip bar lowered over a post, seated flat and released (FLS-style peg transfer, 4 subgoals)."""

    def __post_init__(self):
        super().__post_init__()
        self.precise_assembly.problem = "peg_transfer"
        self.precise_assembly.enable_retract = True
        self.precise_assembly.hole_min_object_distance = 0.18  # do not spawn the tool on the fixture
        # The fixture reaches 0.165 m towards the robot (the rest block for the grip): keep it on the table.
        self.precise_assembly.hole_y_range = (-0.1, 0.0)


@configclass
class KukaSharpaPegTransferSparseEnvCfg(KukaSharpaPegTransferEnvCfg):
    """Same as ``peg_transfer`` with only the pre-insert and final subgoals."""

    def __post_init__(self):
        super().__post_init__()
        self.precise_assembly.problem = "peg_transfer_sparse"


@configclass
class KukaSharpaKWireEnvCfg(KukaSharpaAssemblyEnvCfg):
    """8 mm pin through two collinear 0.5 mm-clearance sleeves tilted 15 deg (drill-guide stand-in, 5 subgoals)."""

    def __post_init__(self):
        super().__post_init__()
        self.precise_assembly.problem = "kwire"
        self.precise_assembly.enable_retract = True
        self.precise_assembly.hole_min_object_distance = 0.18  # do not spawn the tool on the fixture


@configclass
class KukaSharpaKWireSparseEnvCfg(KukaSharpaKWireEnvCfg):
    """Same as ``kwire`` with only the pre-insert and final subgoals."""

    def __post_init__(self):
        super().__post_init__()
        self.precise_assembly.problem = "kwire_sparse"


@configclass
class KukaSharpaVesselClipEnvCfg(KukaSharpaAssemblyEnvCfg):
    """Fork slid sideways onto a horizontal bar between two collars (clip application, 4 subgoals).

    Retract is off: released, the clip would swing on the bar, so the task ends holding it seated."""

    def __post_init__(self):
        super().__post_init__()
        self.precise_assembly.problem = "vessel_clip"
        self.precise_assembly.enable_retract = False
        self.precise_assembly.hole_min_object_distance = 0.18  # do not spawn the tool on the fixture


@configclass
class KukaSharpaVesselClipSparseEnvCfg(KukaSharpaVesselClipEnvCfg):
    """Same as ``vessel_clip`` with only the pre-insert and final subgoals."""

    def __post_init__(self):
        super().__post_init__()
        self.precise_assembly.problem = "vessel_clip_sparse"


@configclass
class KukaSharpaScopePivotEnvCfg(KukaSharpaAssemblyEnvCfg):
    """Shaft through a port in a raised plate, then +-20 deg pivots about the port point (remote centre of motion, 7 subgoals).

    Retract is off: a scope is held."""

    def __post_init__(self):
        super().__post_init__()
        self.precise_assembly.problem = "scope_pivot"
        self.precise_assembly.enable_retract = False
        self.precise_assembly.hole_min_object_distance = 0.18  # do not spawn the tool on the fixture


@configclass
class KukaSharpaScopePivotSparseEnvCfg(KukaSharpaScopePivotEnvCfg):
    """Same as ``scope_pivot`` with only the pre-insert and final subgoals."""

    def __post_init__(self):
        super().__post_init__()
        self.precise_assembly.problem = "scope_pivot_sparse"


@configclass
class KukaSharpaLuerLockEnvCfg(KukaSharpaAssemblyEnvCfg):
    """Cross-bar pin through a keyhole, then a quarter turn so the bar locks under the plate (insert + twist, 5 subgoals).

    Retract is off: released, the tall tool would topple about the locked bar."""

    def __post_init__(self):
        super().__post_init__()
        self.precise_assembly.problem = "luer_lock"
        self.precise_assembly.enable_retract = False
        self.precise_assembly.hole_min_object_distance = 0.18  # do not spawn the tool on the fixture


@configclass
class KukaSharpaLuerLockSparseEnvCfg(KukaSharpaLuerLockEnvCfg):
    """Same as ``luer_lock`` with only the pre-insert and final subgoals."""

    def __post_init__(self):
        super().__post_init__()
        self.precise_assembly.problem = "luer_lock_sparse"


@configclass
class KukaSharpaRetractorHookEnvCfg(KukaSharpaAssemblyEnvCfg):
    """L-hook down beside a bar, under it, then lifted against its underside between two collars (4 subgoals).

    Retract is off: the hold is the task."""

    def __post_init__(self):
        super().__post_init__()
        self.precise_assembly.problem = "retractor_hook"
        self.precise_assembly.enable_retract = False
        self.precise_assembly.hole_min_object_distance = 0.18  # do not spawn the tool on the fixture


@configclass
class KukaSharpaRetractorHookSparseEnvCfg(KukaSharpaRetractorHookEnvCfg):
    """Same as ``retractor_hook`` with only the pre-insert and final subgoals."""

    def __post_init__(self):
        super().__post_init__()
        self.precise_assembly.problem = "retractor_hook_sparse"


@configclass
class KukaSharpaIncisionTraceEnvCfg(KukaSharpaAssemblyEnvCfg):
    """Blade lowered into a curved groove and drawn 60 deg along a 10 cm-radius arc at constant depth (8 subgoals).

    Retract is off: released, the tool would lean over in the shallow groove."""

    def __post_init__(self):
        super().__post_init__()
        self.precise_assembly.problem = "incision_trace"
        self.precise_assembly.enable_retract = False
        self.precise_assembly.hole_min_object_distance = 0.18  # do not spawn the tool on the fixture


@configclass
class KukaSharpaIncisionTraceSparseEnvCfg(KukaSharpaIncisionTraceEnvCfg):
    """Same as ``incision_trace`` with only the pre-insert and final subgoals."""

    def __post_init__(self):
        super().__post_init__()
        self.precise_assembly.problem = "incision_trace_sparse"


@configclass
class KukaSharpaRingWireEnvCfg(KukaSharpaAssemblyEnvCfg):
    """Ring threaded onto the free end of an arched wire and carried 130 deg along it (steady hand, 7 subgoals).

    Retract is off: the task ends holding the ring on the wire."""

    def __post_init__(self):
        super().__post_init__()
        self.precise_assembly.problem = "ring_wire"
        self.precise_assembly.enable_retract = False
        self.precise_assembly.hole_min_object_distance = 0.18  # do not spawn the tool on the fixture


@configclass
class KukaSharpaRingWireSparseEnvCfg(KukaSharpaRingWireEnvCfg):
    """Same as ``ring_wire`` with only the pre-insert and final subgoals."""

    def __post_init__(self):
        super().__post_init__()
        self.precise_assembly.problem = "ring_wire_sparse"
