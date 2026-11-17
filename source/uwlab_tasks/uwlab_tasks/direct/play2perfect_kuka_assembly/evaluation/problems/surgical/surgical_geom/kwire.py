# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""K-wire through a drill guide: a thin pin passed through two collinear tight sleeves separated by a gap."""

import math

import numpy as np

from . import common as c

TILT = math.radians(15.0)
PIN_LEN, PIN_W = 0.16, 0.008
TIP_LEN, TIP_W = 0.010, 0.006
WALL = 0.008
UPPER_LEN, GAP, LOWER_LEN = 0.025, 0.03, 0.05   # guide sleeve, free gap, "bone" tunnel (along the axis)
PLATE_THICK = 0.006                              # the two side plates that carry both sleeves
STOP_GAP = 0.001                                 # tunnel floor below the tip at the final pose
SLAB = (0.07, 0.09, 0.012)
MOUTH_Z = 0.125
DEPTH = 0.095                                    # final tip depth: 4 cm into the lower tunnel
DEPTHS = (-0.05, -0.005, UPPER_LEN + GAP - 0.005, UPPER_LEN + GAP + 0.02, DEPTH)

_PIN, _TIP_X = c.shaft_boxes(PIN_LEN, PIN_W, TIP_LEN, TIP_W)
_R_AXIS = c.rot_x(-TILT)
_R_TOOL = _R_AXIS @ c.rot_y(-math.pi / 2)
_MOUTH = np.array([0.0, 0.0, MOUTH_Z])
_AXIS = _R_AXIS[:, 2]
_TOTAL = UPPER_LEN + GAP + LOWER_LEN


def _pose(depth: float) -> c.Pose:
    return _MOUTH - depth * _AXIS - _TIP_X * _AXIS, _R_TOOL


def _fixture(clearance: float) -> list[c.Box]:
    inner = PIN_W + 2 * clearance
    outer = inner + 2 * WALL
    upper = c.transform(c.square_tube(inner, WALL, UPPER_LEN), _R_AXIS, _MOUTH)
    tunnel = c.square_tube(inner, WALL, LOWER_LEN) + [c.tube_plug(inner, DEPTH + STOP_GAP - UPPER_LEN - GAP)]
    lower = c.transform(tunnel, _R_AXIS, _MOUTH - (UPPER_LEN + GAP) * _AXIS)
    mid = _MOUTH - 0.5 * _TOTAL * _AXIS
    plates = [
        c.box((PLATE_THICK, outer, _TOTAL), mid + np.array([s * (outer + PLATE_THICK) / 2, 0.0, 0.0]), _R_AXIS)
        for s in (1.0, -1.0)
    ]
    slab = c.box(SLAB, (0.0, float((_MOUTH - _TOTAL * _AXIS)[1]), SLAB[2] / 2))
    return upper + lower + plates + [slab]


SPEC = c.TaskSpec(
    name="kwire",
    summary="8 mm pin through two collinear sleeves (0.5 mm clearance), tilted 15 deg",
    tool_boxes=[c.grip_box()] + _PIN,
    fixture_boxes=_fixture,
    waypoints=[_pose(d) for d in DEPTHS],
    clearance=0.0005,
    retract=True,
)
