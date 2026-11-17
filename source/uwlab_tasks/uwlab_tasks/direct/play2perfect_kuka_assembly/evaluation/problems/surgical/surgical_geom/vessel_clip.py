# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Vessel clip: a fork is slid sideways onto a horizontal bar, between two collars that mark the clip site."""

import math

import numpy as np

from . import common as c

FORK_GAP = 0.016                # between the prongs (z_O)
PRONG = (0.04, 0.02, 0.012)     # length (x_O), width (y_O), thickness (z_O)
ROOT_LEN = 0.012
VESSEL_Z = 0.07
VESSEL_LEN = 0.16
COLLAR = (0.012, 0.03, 0.03)
POST_W = 0.014
SEAT_GAP = 0.002                # vessel to fork root at the final pose
OFFSETS = (0.06, 0.04, 0.02, 0.0)   # tool distance from the seated pose along +y: pre-insert ... seated

_X0 = -c.GRIP[0] / 2 + c.GRIP_EMBED
_ROOT_H = FORK_GAP + 2 * PRONG[2]
_PRONG_Z = FORK_GAP / 2 + PRONG[2] / 2
_FORK = [
    c.box((ROOT_LEN, PRONG[1], _ROOT_H), (_X0 - ROOT_LEN / 2, 0.0, 0.0)),
    c.box(PRONG, (_X0 - ROOT_LEN - PRONG[0] / 2, 0.0, _PRONG_Z)),
    c.box(PRONG, (_X0 - ROOT_LEN - PRONG[0] / 2, 0.0, -_PRONG_Z)),
]
_R_TOOL = c.rot_z(math.pi / 2)  # grip pointing at the robot (+y), fork opening towards -y, prongs above/below


def _vessel_w(clearance: float) -> float:
    return FORK_GAP - 2 * clearance


def _pose(offset: float, clearance: float = 0.001) -> c.Pose:
    seated_x_o = _X0 - ROOT_LEN - SEAT_GAP - _vessel_w(clearance) / 2   # vessel centre in the tool frame when seated
    return np.array([0.0, -seated_x_o + offset, VESSEL_Z]), _R_TOOL


def _fixture(clearance: float) -> list[c.Box]:
    w = _vessel_w(clearance)
    collar_x = PRONG[1] / 2 + clearance + COLLAR[0] / 2
    post_x = VESSEL_LEN / 2 - POST_W / 2
    post_h = VESSEL_Z - w / 2
    return [
        c.box((VESSEL_LEN, w, w), (0.0, 0.0, VESSEL_Z)),
        c.box(COLLAR, (collar_x, 0.0, VESSEL_Z)), c.box(COLLAR, (-collar_x, 0.0, VESSEL_Z)),
        c.box((POST_W, POST_W, post_h), (post_x, 0.0, post_h / 2)), c.box((POST_W, POST_W, post_h), (-post_x, 0.0, post_h / 2)),
    ]


SPEC = c.TaskSpec(
    name="vessel_clip",
    summary="fork slid sideways onto a horizontal bar between two collars (1 mm clearance)",
    tool_boxes=[c.grip_box()] + _FORK,
    fixture_boxes=_fixture,
    waypoints=[_pose(o) for o in OFFSETS],
    clearance=0.001,
    retract=False,   # released, the clip would swing on the bar (the grip overhangs)
    shift_axes=("x", "z"),
)
