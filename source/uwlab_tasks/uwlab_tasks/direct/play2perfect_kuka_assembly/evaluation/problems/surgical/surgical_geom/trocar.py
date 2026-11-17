# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Trocar insertion: a shaft pushed into a port sleeve that is tilted towards the robot (oblique port placement)."""

import math

import numpy as np

from . import common as c

TILT = math.radians(30.0)       # sleeve axis from vertical, top leaning towards +y (the robot)
SHAFT_LEN, SHAFT_W = 0.14, 0.014
TIP_LEN, TIP_W = 0.010, 0.010
SLEEVE_LEN, SLEEVE_WALL = 0.09, 0.008
STOP_GAP = 0.001                # the sleeve floor is this far below the tip at the final pose
SLAB = (0.09, 0.10, 0.015)      # base slab the sleeve stands in
MOUTH_Z = 0.10                  # height of the sleeve mouth centre
DEPTH = 0.08                    # final tip depth below the mouth, along the axis (deep, so a released tool barely leans)
DEPTHS = (-0.05, -0.005, 0.04, DEPTH)   # pre-insert (tip 5 cm out), at the mouth, half way, final

_SHAFT, _TIP_X = c.shaft_boxes(SHAFT_LEN, SHAFT_W, TIP_LEN, TIP_W)
_R_AXIS = c.rot_x(-TILT)                         # tube frame (z = axis, pointing out of the mouth) in P
_R_TOOL = _R_AXIS @ c.rot_y(-math.pi / 2)        # x_O along the axis, pointing out
_MOUTH = np.array([0.0, 0.0, MOUTH_Z])
_AXIS = _R_AXIS[:, 2]


def _pose(depth: float) -> c.Pose:
    return _MOUTH - depth * _AXIS - _TIP_X * _AXIS, _R_TOOL


def _fixture(clearance: float) -> list[c.Box]:
    inner = SHAFT_W + 2 * clearance
    tube = c.square_tube(inner, SLEEVE_WALL, SLEEVE_LEN) + [c.tube_plug(inner, DEPTH + STOP_GAP)]
    sleeve = c.transform(tube, _R_AXIS, _MOUTH)
    slab_y = -0.5 * SLEEVE_LEN * math.sin(TILT)  # under the sleeve's middle
    return sleeve + [c.box(SLAB, (0.0, slab_y, SLAB[2] / 2))]


SPEC = c.TaskSpec(
    name="trocar",
    summary="shaft into a port sleeve tilted 30 deg towards the robot",
    tool_boxes=[c.grip_box()] + _SHAFT,
    fixture_boxes=_fixture,
    waypoints=[_pose(d) for d in DEPTHS],
    clearance=0.001,
    retract=False,  # released, the tool leans in the sleeve (sim: 4.7 mm at the grip centre), too close to the 7.5 mm limit
)
