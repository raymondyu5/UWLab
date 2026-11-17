# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Peg transfer (FLS-style): a ring on a grip bar is lowered over a post, seated and released."""

import math

import numpy as np

from . import common as c

OPENING = 0.026                 # square ring opening
RING_BAR = 0.012
RING_THICK = c.GRIP[2]          # same thickness as the grip, so the seated tool lies flat
PLATFORM = (0.08, 0.08, 0.025)
POST_TOP_Z = 0.095              # 7 cm of post above the platform
POST_TIP_LEN = 0.012            # narrower lead-in at the top of the post
REST = (0.06, 0.03, PLATFORM[2])  # block that carries the far end of the grip once released
HEIGHTS = (0.04, 0.0, -0.03)    # ring underside relative to the post top: pre-insert, on the tip, threaded

_OUTER = OPENING + 2 * RING_BAR
_RING_X = -c.GRIP[0] / 2 + c.GRIP_EMBED - _OUTER / 2     # ring centre on x_O
_OFF = OPENING / 2 + RING_BAR / 2
_RING = [
    c.box((RING_BAR, _OUTER, RING_THICK), (_RING_X + _OFF, 0.0, 0.0)),
    c.box((RING_BAR, _OUTER, RING_THICK), (_RING_X - _OFF, 0.0, 0.0)),
    c.box((OPENING, RING_BAR, RING_THICK), (_RING_X, _OFF, 0.0)),
    c.box((OPENING, RING_BAR, RING_THICK), (_RING_X, -_OFF, 0.0)),
]
_R_TOOL = c.rot_z(math.pi / 2)  # flat, grip pointing at the robot (+y)
_SEATED_Z = PLATFORM[2] + RING_THICK / 2 + 0.0005


def _pose(z_centre: float) -> c.Pose:
    return np.array([0.0, -_RING_X, z_centre]), _R_TOOL


def _fixture(clearance: float) -> list[c.Box]:
    post_w = OPENING - 2 * clearance
    body_top = POST_TOP_Z - POST_TIP_LEN
    grip_far_y = -_RING_X + c.GRIP[0] / 2
    return [
        c.box(PLATFORM, (0.0, 0.0, PLATFORM[2] / 2)),
        c.box((post_w, post_w, body_top), (0.0, 0.0, body_top / 2)),
        c.box((post_w - 0.006, post_w - 0.006, POST_TIP_LEN + 0.002), (0.0, 0.0, POST_TOP_Z - POST_TIP_LEN / 2 - 0.001)),
        c.box(REST, (0.0, grip_far_y - REST[1] / 2 + 0.005, REST[2] / 2)),
    ]


SPEC = c.TaskSpec(
    name="peg_transfer",
    summary="ring on a grip lowered over a post (3 mm clearance), seated flat and released",
    tool_boxes=[c.grip_box()] + _RING,
    fixture_boxes=_fixture,
    waypoints=[_pose(POST_TOP_Z + h + RING_THICK / 2) for h in HEIGHTS] + [_pose(_SEATED_Z)],
    clearance=0.003,
    retract=True,
)
