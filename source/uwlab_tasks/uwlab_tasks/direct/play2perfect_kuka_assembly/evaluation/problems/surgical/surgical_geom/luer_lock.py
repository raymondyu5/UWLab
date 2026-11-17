# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Luer/bayonet lock: a pin with a cross-bar is pushed through a keyhole in a raised plate, then twisted a
quarter turn so the bar locks under the plate (insert-then-twist connector mating)."""

import math

import numpy as np

from . import common as c

PIN_LEN, PIN_W = 0.06, 0.008
BAR = (0.006, 0.006, 0.03)      # cross-bar at the tip: (along the pin, across, length)
PLATE = (0.09, 0.09, 0.005)
PLATE_TOP_Z = 0.07
WALL_THICK = 0.005
BAR_BELOW = 0.004               # bar top below the plate underside once inserted
# (bar centre height above the plate mid-plane, twist about the pin axis)
_IN = -(PLATE[2] / 2 + BAR_BELOW + BAR[0] / 2)
KNOTS = [(0.04, 0.0), (0.0, 0.0), (_IN, 0.0), (_IN, math.pi / 4), (_IN, math.pi / 2)]

_PIN, _TIP_X = c.shaft_boxes(PIN_LEN, PIN_W)
_BAR_X = _TIP_X + BAR[0] / 2
_R_UP = c.rot_y(-math.pi / 2)   # x_O up; the bar (z_O) lies along the fixture x axis
_PLATE_MID_Z = PLATE_TOP_Z - PLATE[2] / 2


def _pose(height: float, twist: float) -> c.Pose:
    rot = c.rot_z(twist) @ _R_UP
    return np.array([0.0, 0.0, _PLATE_MID_Z + height - _BAR_X]), rot


def _fixture(clearance: float) -> list[c.Box]:
    h = PIN_W * math.sqrt(2.0) / 2 + clearance     # centre hole: the square pin can turn in it
    slot_l, slot_w = BAR[2] / 2 + clearance, BAR[1] / 2 + clearance
    hx, hy = PLATE[0] / 2, PLATE[1] / 2
    zc, t = _PLATE_MID_Z, PLATE[2]
    wall_h = PLATE_TOP_Z - t
    boxes = [c.box((PLATE[0], hy - h, t), (0.0, s * (h + hy) / 2, zc)) for s in (1.0, -1.0)]
    boxes += [c.box((hx - slot_l, 2 * h, t), (s * (slot_l + hx) / 2, 0.0, zc)) for s in (1.0, -1.0)]
    boxes += [c.box((slot_l - h, h - slot_w, t), (sx * (h + slot_l) / 2, sy * (slot_w + h) / 2, zc)) for sx in (1.0, -1.0) for sy in (1.0, -1.0)]
    boxes += [c.box((PLATE[0], WALL_THICK, wall_h), (0.0, s * (hy - WALL_THICK / 2), wall_h / 2)) for s in (1.0, -1.0)]
    return boxes


SPEC = c.TaskSpec(
    name="luer_lock",
    summary="cross-bar pin through a keyhole (1 mm clearance), then a quarter turn under the plate",
    tool_boxes=[c.grip_box()] + _PIN + [c.box(BAR, (_BAR_X, 0.0, 0.0))],
    fixture_boxes=_fixture,
    waypoints=[_pose(*k) for k in KNOTS],
    clearance=0.001,
    retract=False,  # released, the tall tool would topple about the locked bar
    path=lambda num: c.param_path(_pose, KNOTS, num),
)
