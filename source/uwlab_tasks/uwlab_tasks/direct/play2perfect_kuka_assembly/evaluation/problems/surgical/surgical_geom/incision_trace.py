# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Incision trace: a blade is lowered into a curved groove and drawn along it at constant depth, turning with the
curve (scalpel along a planned line)."""

import math

import numpy as np

from . import common as c

BLADE = (0.04, 0.004, 0.016)    # (height along the tool, thickness, length along the cut)
ARC_R = 0.10                    # groove centreline radius; centre at (0, -ARC_R), so the cut passes through the origin
THETA0, THETA1 = math.radians(60.0), math.radians(120.0)   # the cut runs from x = +5 cm to x = -5 cm
SEG = math.radians(10.0)        # arc per wall box
WALL_THICK, WALL_H = 0.010, 0.02
SLAB = (0.15, 0.07, 0.02)
FLOOR_GAP = 0.001               # blade edge above the groove floor
STEPS = 6
KNOTS = [(0.045, THETA0), (FLOOR_GAP, THETA0)] + [(FLOOR_GAP, THETA0 + (THETA1 - THETA0) * i / STEPS) for i in range(1, STEPS + 1)]

_X0 = -c.GRIP[0] / 2 + c.GRIP_EMBED
_BLADE_X = _X0 - BLADE[0] / 2
_TIP_X = _X0 - BLADE[0]
_R_UP = c.rot_y(-math.pi / 2)
_CENTRE = np.array([0.0, -ARC_R, 0.0])


def _pose(height: float, theta: float) -> c.Pose:
    """Blade edge ``height`` above the groove floor at arc angle ``theta``; the blade's thin axis (y_O) is radial."""
    rot = c.rot_z(theta - math.pi / 2) @ _R_UP
    on_arc = _CENTRE + ARC_R * np.array([math.cos(theta), math.sin(theta), 0.0])
    return on_arc + np.array([0.0, 0.0, SLAB[2] + height - _TIP_X]), rot


def _fixture(clearance: float) -> list[c.Box]:
    half = BLADE[1] / 2 + clearance
    boxes = [c.box(SLAB, (0.0, ARC_R * (math.cos(SEG * 3) + 1) / 2 - ARC_R, SLAB[2] / 2))]
    n = round((THETA1 - THETA0) / SEG) + 2          # one extra box beyond each end of the cut
    for k in range(n):
        th = THETA0 - SEG + (k + 0.5) * SEG
        rot = c.rot_z(th)                            # box x = radial, y = tangent
        # Inner wall: its flat outer face is a chord, so pull it in to keep the full clearance at the box ends.
        r_in = (ARC_R - half) * math.cos(SEG / 2) - WALL_THICK / 2
        r_out = ARC_R + half + WALL_THICK / 2
        for r in (r_in, r_out):
            length = 2 * (r + WALL_THICK / 2) * math.tan(SEG / 2)
            centre = _CENTRE + np.array([r * math.cos(th), r * math.sin(th), SLAB[2] + WALL_H / 2])
            boxes.append(c.box((WALL_THICK, length, WALL_H), centre, rot))
    return boxes


SPEC = c.TaskSpec(
    name="incision_trace",
    summary="blade lowered into a curved groove (1 mm clearance) and drawn 60 deg along a 10 cm-radius arc",
    tool_boxes=[c.grip_box(), c.box(BLADE, (_BLADE_X, 0.0, 0.0))],
    fixture_boxes=_fixture,
    waypoints=[_pose(*k) for k in KNOTS],
    clearance=0.001,
    retract=False,  # released, the tall tool would lean over in the shallow groove
    shift_axes=("y",),
    path=lambda num: c.param_path(_pose, KNOTS, num),
)
