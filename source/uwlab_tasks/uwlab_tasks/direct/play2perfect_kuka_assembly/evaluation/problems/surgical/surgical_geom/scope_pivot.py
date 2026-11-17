# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Scope pivot: a long shaft is passed through a port in a raised plate, then tilted about the port point
(remote centre of motion), first about the fixture x axis, then about y."""

import math

import numpy as np

from . import common as c

SHAFT_LEN, SHAFT_W = 0.16, 0.012
PLATE = (0.10, 0.10, 0.004)     # port plate (x, y, thickness)
PLATE_TOP_Z = 0.10
WALL_THICK = 0.005              # support walls along x at the +-y edges; open underneath
DEPTH = 0.07                    # shaft length below the port centre once inserted
TILT = math.radians(20.0)
# (tip depth below the port centre, tilt about x, tilt about y): pre-insert, inserted, then the pivots.
KNOTS = [(-0.03, 0.0, 0.0), (DEPTH, 0.0, 0.0), (DEPTH, TILT, 0.0), (DEPTH, -TILT, 0.0), (DEPTH, 0.0, 0.0), (DEPTH, 0.0, TILT), (DEPTH, 0.0, -TILT)]

_SHAFT, _TIP_X = c.shaft_boxes(SHAFT_LEN, SHAFT_W)
_PIVOT = np.array([0.0, 0.0, PLATE_TOP_Z - PLATE[2] / 2])
_R_UP = c.rot_y(-math.pi / 2)   # x_O up


def _pose(depth: float, tilt_x: float, tilt_y: float) -> c.Pose:
    rot = c.rot_x(tilt_x) @ c.rot_y(tilt_y) @ _R_UP
    return _PIVOT - rot @ np.array([_TIP_X + depth, 0.0, 0.0]), rot


def _fixture(clearance: float) -> list[c.Box]:
    h = SHAFT_W / 2 + clearance
    hx, hy = PLATE[0] / 2, PLATE[1] / 2
    zc = PLATE_TOP_Z - PLATE[2] / 2
    wall_h = PLATE_TOP_Z - PLATE[2]
    boxes = [c.box((PLATE[0], hy - h, PLATE[2]), (0.0, s * (h + hy) / 2, zc)) for s in (1.0, -1.0)]
    boxes += [c.box((hx - h, 2 * h, PLATE[2]), (s * (h + hx) / 2, 0.0, zc)) for s in (1.0, -1.0)]
    boxes += [c.box((PLATE[0], WALL_THICK, wall_h), (0.0, s * (hy - WALL_THICK / 2), wall_h / 2)) for s in (1.0, -1.0)]
    return boxes


SPEC = c.TaskSpec(
    name="scope_pivot",
    summary="shaft through a port (1.5 mm clearance), then +-20 deg pivots about the port point",
    tool_boxes=[c.grip_box()] + _SHAFT,
    fixture_boxes=_fixture,
    waypoints=[_pose(*k) for k in KNOTS],
    clearance=0.0015,
    retract=False,  # a scope is held; released it would fall over
    path=lambda num: c.param_path(_pose, KNOTS, num),
)
