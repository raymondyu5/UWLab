# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Retractor hook: an L-shaped hook goes down beside a bar, under it, and is lifted until it bears on the
underside of the bar between two collars (hook-and-hold; the path is not monotonic)."""

import math

import numpy as np

from . import common as c

SHANK_LEN, SHANK_W = 0.07, 0.012
PRONG_LEN = 0.046               # along -y_O, measured from the shank's +y face
BAR_W, BAR_Z, BAR_LEN = 0.014, 0.06, 0.14
COLLAR = (0.012, 0.03, 0.03)
POST_W = 0.014
SEAT_GAP = 0.0005               # prong top below the bar underside at the final pose
SHANK_GAP = 0.003               # shank face to bar face at the final pose
BESIDE, BELOW, ABOVE = 0.05, 0.015, 0.03

_SHANK, _TIP_X = c.shaft_boxes(SHANK_LEN, SHANK_W)
_PRONG_X = _TIP_X + SHANK_W / 2
_PRONG = c.box((SHANK_W, PRONG_LEN, SHANK_W), (_PRONG_X, SHANK_W / 2 - PRONG_LEN / 2, 0.0))
_R_UP = c.rot_y(-math.pi / 2)   # x_O up, prong towards -y (away from the robot)
_Y_SEAT = BAR_W / 2 + SHANK_GAP + SHANK_W / 2
_Z_SEAT = BAR_Z - BAR_W / 2 - SEAT_GAP - SHANK_W / 2   # prong centre height when seated


def _pose(y_shank: float, z_prong: float) -> c.Pose:
    return np.array([0.0, y_shank, z_prong - _PRONG_X]), _R_UP


def _fixture(clearance: float) -> list[c.Box]:
    collar_x = SHANK_W / 2 + clearance + COLLAR[0] / 2
    post_x = BAR_LEN / 2 - POST_W / 2
    post_h = BAR_Z - BAR_W / 2
    return [
        c.box((BAR_LEN, BAR_W, BAR_W), (0.0, 0.0, BAR_Z)),
        c.box(COLLAR, (collar_x, 0.0, BAR_Z)), c.box(COLLAR, (-collar_x, 0.0, BAR_Z)),
        c.box((POST_W, POST_W, post_h), (post_x, 0.0, post_h / 2)), c.box((POST_W, POST_W, post_h), (-post_x, 0.0, post_h / 2)),
    ]


SPEC = c.TaskSpec(
    name="retractor_hook",
    summary="L-hook down beside a bar, under it, then lifted against its underside between two collars",
    tool_boxes=[c.grip_box()] + _SHANK + [_PRONG],
    fixture_boxes=_fixture,
    waypoints=[
        _pose(_Y_SEAT + BESIDE, BAR_Z + BAR_W / 2 + ABOVE + SHANK_W / 2),   # beside and above the bar
        _pose(_Y_SEAT + BESIDE, _Z_SEAT - BELOW),                            # down, prong below the bar level
        _pose(_Y_SEAT, _Z_SEAT - BELOW),                                     # under the bar
        _pose(_Y_SEAT, _Z_SEAT),                                             # lifted against the underside
    ],
    clearance=0.001,
    retract=False,  # the hold is the task; released, the hook falls off
    shift_axes=("x",),
)
