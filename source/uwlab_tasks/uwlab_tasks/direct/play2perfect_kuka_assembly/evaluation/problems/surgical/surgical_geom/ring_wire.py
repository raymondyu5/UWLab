# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Ring on wire: a ring on a grip is threaded onto the free end of an arched wire and carried along it without
leaving the wire (steady-hand guidance; the ring turns with the wire, a rotation about the arch axis)."""

import math

import numpy as np

from . import common as c

WIRE_W = 0.008
ARCH_R = 0.07
CENTRE_Z = 0.10                 # arch centre height; the arch is in the fixture x-z plane
A_TIP, A_POST = math.radians(30.0), math.radians(180.0)   # free end ... where the wire turns down into its post
SEG = math.radians(15.0)
RING_BAR, RING_THICK = 0.008, 0.008
OPENING_CLEARANCE = 0.003       # the tool is fixed; the wire is WIRE_W whatever the asset clearance
A_PRE, A_END = math.radians(10.0), math.radians(140.0)
STEPS = 6
KNOTS = [(A_PRE + (A_END - A_PRE) * i / STEPS,) for i in range(STEPS + 1)]

_OPENING = WIRE_W + 2 * OPENING_CLEARANCE
_OUTER = _OPENING + 2 * RING_BAR
_RING_X = -c.GRIP[0] / 2 + c.GRIP_EMBED - _OUTER / 2
_OFF = _OPENING / 2 + RING_BAR / 2
_RING = [
    c.box((RING_BAR, _OUTER, RING_THICK), (_RING_X + _OFF, 0.0, 0.0)),
    c.box((RING_BAR, _OUTER, RING_THICK), (_RING_X - _OFF, 0.0, 0.0)),
    c.box((_OPENING, RING_BAR, RING_THICK), (_RING_X, _OFF, 0.0)),
    c.box((_OPENING, RING_BAR, RING_THICK), (_RING_X, -_OFF, 0.0)),
]
_CENTRE = np.array([0.0, 0.0, CENTRE_Z])
_R_FLAT = c.rot_z(math.pi / 2)  # grip pointing at the robot (+y), ring axis (z_O) up


def _pose(a: float) -> c.Pose:
    """Ring centred on the wire at arch angle ``a`` (0 = the +x end of the horizontal diameter), axis along the wire."""
    rot_arch = c.rot_y(-a)
    rot = rot_arch @ _R_FLAT
    ring_centre = _CENTRE + rot_arch @ np.array([ARCH_R, 0.0, 0.0])
    return ring_centre - rot @ np.array([_RING_X, 0.0, 0.0]), rot


def _fixture(clearance: float) -> list[c.Box]:
    boxes = []
    n = round((A_POST - A_TIP) / SEG)
    for k in range(n):
        a = A_TIP + (k + 0.5) * SEG
        rot = c.rot_y(-a)                            # box x = radial, z = along the wire
        length = 2 * (ARCH_R + WIRE_W / 2) * math.tan(SEG / 2)
        boxes.append(c.box((WIRE_W, WIRE_W, length), _CENTRE + rot @ np.array([ARCH_R, 0.0, 0.0]), rot))
    boxes.append(c.box((WIRE_W, WIRE_W, CENTRE_Z), (-ARCH_R, 0.0, CENTRE_Z / 2)))          # post
    boxes.append(c.box((0.05, 0.05, 0.008), (-ARCH_R, 0.0, 0.004)))                         # foot
    return boxes


SPEC = c.TaskSpec(
    name="ring_wire",
    summary="ring (3 mm clearance) threaded onto the free end of an arched wire and carried 130 deg along it",
    tool_boxes=[c.grip_box()] + _RING,
    fixture_boxes=_fixture,
    waypoints=[_pose(*k) for k in KNOTS],
    clearance=OPENING_CLEARANCE,
    retract=False,  # the task ends holding the ring on the wire
    shift_axes=("y",),
    path=lambda num: c.param_path(_pose, KNOTS, num),
)
