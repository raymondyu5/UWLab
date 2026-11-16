# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Geometry of the curved-needle arc task (a rigid stand-in for driving a suture needle through tissue).

Pure numpy/scipy, no Isaac imports: it is used both by the problem registration (goal poses) and by
``scripts/play2perfect_ref/make_needle_arc_assets.py`` (URDFs + clearance check), so the two cannot drift apart.

Frames (all right-handed, metres):
  * Pad frame P: origin on the table top under the pad centre, z up. The plate's top face is at z = PLATE_TOP_Z.
    The stitch plane is y = 0; the needle enters through the slot at +x and exits through the slot at -x.
  * Stitch frame S: origin at the arc centre C = (0, 0, PLATE_TOP_Z + CENTRE_HEIGHT), fixed to the needle.
    A point of the arc at angle a is R * u(a), u(a) = (cos a, 0, -sin a); the needle body spans a in [-pi, 0]
    (tip at a = 0, tail at a = -pi, arching over +z). A stitch is S rotating about +y by the tip angle phi.
  * Object frame O (the URDF link frame): origin at the handle centre, x_O along the handle (= y_S, the
    rotation axis direction), so the handle is the graspable bar like the L-peg's main bar.

The handle is perpendicular to the needle plane and attached at the tail, as a needle driver holds a needle;
the hand therefore stays beside the pad (+y) for the whole stitch.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation as R

# ---- needle -------------------------------------------------------------------------------------------------------
ARC_RADIUS = 0.06            # centreline radius of the half-circle needle
ROD = 0.010                  # square rod cross-section
ARC_SEGMENTS = 18            # 10 deg of arc per box
TIP_TAPER = (0.008, 0.006)   # cross-section of the last two segments (second-to-last, last)
HANDLE_LEN = 0.12
HANDLE_THICK = 0.028
HANDLE_EMBED = 0.005         # the tail sits this far inside the handle end
DENSITY = 400.0              # kg/m^3, printed-part-like (the L-peg measured ~318)

# ---- pad ----------------------------------------------------------------------------------------------------------
PLATE_TOP_Z = 0.05           # plate top above the table
PLATE_THICK = 0.006
PLATE_LEN_X = 0.15
PLATE_WID_Y = 0.08
WALL_THICK = 0.005           # the two support walls run along x at the +-y edges; the underside is open
CENTRE_HEIGHT = 0.6 * ARC_RADIUS  # arc centre above the plate top -> 106 deg of the circle is below the plate

# ---- stitch -------------------------------------------------------------------------------------------------------
PHI_IN = math.asin(CENTRE_HEIGHT / ARC_RADIUS)   # tip angle when the tip centreline meets the plate top (entry)
PHI_OUT = math.pi - PHI_IN                       # ... and when it re-emerges (exit)
PRE_INSERT_BACKOFF = math.radians(10.0)          # pre-insert: tip 10 deg (~1 cm of arc) short of the entry slot
EXIT_OVERSHOOT = math.radians(15.0)              # final: 15 deg (~1.6 cm of arc) of the tip out of the exit slot
PHI_PRE = PHI_IN - PRE_INSERT_BACKOFF
PHI_FINAL = PHI_OUT + EXIT_OVERSHOOT

_SEG_ANGLE = math.pi / ARC_SEGMENTS
# O axes expressed in S (columns): x_O = y_S, y_O = x_S, z_O = -z_S.
R_SO = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
P_SO = np.array([-ARC_RADIUS, HANDLE_LEN / 2 - HANDLE_EMBED, 0.0])
ARC_CENTRE_P = np.array([0.0, 0.0, PLATE_TOP_Z + CENTRE_HEIGHT])


def _ry(angle: float) -> np.ndarray:
    return R.from_euler("y", angle).as_matrix()


def needle_boxes_S() -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Needle collision boxes in the stitch frame: (size_xyz, centre, rotation matrix)."""
    boxes = []
    for k in range(ARC_SEGMENTS):
        a = -math.pi + (k + 0.5) * _SEG_ANGLE  # k = 0 at the tail, last at the tip
        from_tip = ARC_SEGMENTS - 1 - k
        rod = TIP_TAPER[1 - from_tip] if from_tip < len(TIP_TAPER) else ROD
        # At a = 0 the radial direction is x_S and the tangent is z_S; outer edges of neighbours meet.
        length = 2.0 * (ARC_RADIUS + rod / 2) * math.tan(_SEG_ANGLE / 2)
        rot = _ry(a)
        boxes.append((np.array([rod, rod, length]), rot @ np.array([ARC_RADIUS, 0.0, 0.0]), rot))
    handle_centre = P_SO.copy()
    boxes.append((np.array([HANDLE_THICK, HANDLE_LEN, HANDLE_THICK]), handle_centre, np.eye(3)))
    return boxes


def needle_boxes_O() -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Needle collision boxes in the object (URDF link) frame."""
    return [(size, R_SO.T @ (c - P_SO), R_SO.T @ rot) for size, c, rot in needle_boxes_S()]


def slot_x_range(clearance: float) -> tuple[float, float]:
    """|x| extent of each slot: what the rod sweeps while crossing the plate thickness, plus ``clearance`` per side."""
    r_in = ARC_RADIUS - ROD / 2
    r_out = math.hypot(ARC_RADIUS + ROD / 2, (ARC_RADIUS + ROD / 2) * math.tan(_SEG_ANGLE / 2))
    x_min = math.sqrt(r_in**2 - (CENTRE_HEIGHT + PLATE_THICK) ** 2)
    x_max = math.sqrt(r_out**2 - CENTRE_HEIGHT**2)
    return x_min - clearance, x_max + clearance


def pad_boxes_P(clearance: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Pad collision boxes in the pad frame (all axis-aligned): (size_xyz, centre)."""
    x0, x1 = slot_x_range(clearance)
    half_slot_y = ROD / 2 + clearance
    hx, hy = PLATE_LEN_X / 2, PLATE_WID_Y / 2
    zc = PLATE_TOP_Z - PLATE_THICK / 2
    assert x1 < hx and half_slot_y < hy - WALL_THICK
    boxes = []
    side_w = hy - half_slot_y
    for sign in (1.0, -1.0):  # plate strips on either side of the stitch line
        boxes.append((np.array([PLATE_LEN_X, side_w, PLATE_THICK]), np.array([0.0, sign * (half_slot_y + side_w / 2), zc])))
    boxes.append((np.array([2 * x0, 2 * half_slot_y, PLATE_THICK]), np.array([0.0, 0.0, zc])))  # bridge between the slots
    for sign in (1.0, -1.0):  # plate beyond each slot
        boxes.append((np.array([hx - x1, 2 * half_slot_y, PLATE_THICK]), np.array([sign * (x1 + hx) / 2, 0.0, zc])))
    wall_h = PLATE_TOP_Z - PLATE_THICK
    for sign in (1.0, -1.0):
        boxes.append((np.array([PLATE_LEN_X, WALL_THICK, wall_h]), np.array([0.0, sign * (hy - WALL_THICK / 2), wall_h / 2])))
    return boxes


def object_pose_in_pad(phi_tip: float) -> tuple[np.ndarray, np.ndarray]:
    """Object (URDF link) pose in the pad frame when the needle tip is at stitch angle ``phi_tip``: (pos, rotation)."""
    rot_ps = _ry(phi_tip)
    return ARC_CENTRE_P + rot_ps @ P_SO, rot_ps @ R_SO


def pose7(phi_tip: float) -> tuple[float, ...]:
    """Same as :func:`object_pose_in_pad` as (x, y, z, qx, qy, qz, qw), the ``Problem`` pose convention."""
    pos, rot = object_pose_in_pad(phi_tip)
    return (*pos.tolist(), *R.from_matrix(rot).as_quat().tolist())


def stitch_waypoints(num_steps: int) -> tuple[tuple[float, ...], ...]:
    """Pre-insert pose followed by ``num_steps`` equal steps of stitch angle ending at the final pose."""
    phis = np.linspace(PHI_PRE, PHI_FINAL, num_steps + 1)
    poses = [pose7(float(p)) for p in phis]
    for i in range(1, len(poses)):  # keep consecutive quaternions in the same hemisphere
        if float(np.dot(poses[i][3:], poses[i - 1][3:])) < 0.0:
            poses[i] = (*poses[i][:3], *(-np.asarray(poses[i][3:])).tolist())
    return tuple(poses)
