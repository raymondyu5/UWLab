# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared geometry helpers for the surgical-style tasks. Pure numpy/scipy (no Isaac imports).

Conventions (metres, right-handed):
  * A box is ``(size_xyz, centre, rotation matrix)``.
  * Object frame O = the tool URDF link frame: origin at the grip centre, x_O along the grip bar, the working
    end at -x_O (the same layout as the L-peg, which the play policy already grasps).
  * Fixture frame P = the receptive URDF link frame: origin on the table top, z up, the robot on the +y side.
  * A waypoint is the tool pose in P as ``(position, rotation matrix)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

Box = tuple[np.ndarray, np.ndarray, np.ndarray]
Pose = tuple[np.ndarray, np.ndarray]

GRIP = (0.14, 0.03, 0.02)  # grip bar: length x width x thickness (the L-peg's bar is 0.25 x 0.03 x 0.02)
GRIP_EMBED = 0.005         # working parts start this far inside the grip's -x end
DENSITY = 400.0            # kg/m^3, printed-part-like


def box(size, centre, rot=None) -> Box:
    return np.asarray(size, float), np.asarray(centre, float), np.eye(3) if rot is None else np.asarray(rot, float)


def transform(boxes: list[Box], rot: np.ndarray, pos) -> list[Box]:
    """Re-express boxes given in a child frame in its parent frame (child pose in parent = rot, pos)."""
    return [(s, rot @ c + np.asarray(pos, float), rot @ r) for s, c, r in boxes]


def rot_x(a: float) -> np.ndarray:
    return R.from_euler("x", a).as_matrix()


def rot_y(a: float) -> np.ndarray:
    return R.from_euler("y", a).as_matrix()


def rot_z(a: float) -> np.ndarray:
    return R.from_euler("z", a).as_matrix()


def grip_box() -> Box:
    return box(GRIP, (0.0, 0.0, 0.0))


def shaft_boxes(length: float, width: float, tip_length: float = 0.0, tip_width: float = 0.0) -> tuple[list[Box], float]:
    """Square shaft continuing the grip along -x_O with an optional narrower tip. Returns (boxes, x_O of the tip)."""
    x0 = -GRIP[0] / 2 + GRIP_EMBED
    body = length - tip_length
    boxes = [box((body, width, width), (x0 - body / 2, 0.0, 0.0))]
    if tip_length > 0.0:
        boxes.append(box((tip_length, tip_width, tip_width), (x0 - body - tip_length / 2, 0.0, 0.0)))
    return boxes, x0 - length


def square_tube(inner: float, wall: float, length: float) -> list[Box]:
    """Four walls of a square tube in its own frame: axis along z, mouth at z = 0, body towards -z."""
    off = inner / 2 + wall / 2
    outer = inner + 2 * wall
    zc = -length / 2
    return [
        box((wall, outer, length), (off, 0.0, zc)), box((wall, outer, length), (-off, 0.0, zc)),
        box((inner, wall, length), (0.0, off, zc)), box((inner, wall, length), (0.0, -off, zc)),
    ]


def tube_plug(inner: float, depth: float, thick: float = 0.006) -> Box:
    """Floor inside a :func:`square_tube` (same frame) whose top face is ``depth`` below the mouth."""
    return box((inner, inner, thick), (0.0, 0.0, -depth - thick / 2))


def pose7(pose: Pose) -> tuple[float, ...]:
    """(position, rotation) -> (x, y, z, qx, qy, qz, qw), the ``Problem`` pose convention."""
    pos, rot = pose
    return (*np.asarray(pos, float).tolist(), *R.from_matrix(rot).as_quat().tolist())


def poses7(poses: list[Pose]) -> tuple[tuple[float, ...], ...]:
    out = [pose7(p) for p in poses]
    for i in range(1, len(out)):  # keep consecutive quaternions in the same hemisphere
        if float(np.dot(out[i][3:], out[i - 1][3:])) < 0.0:
            out[i] = (*out[i][:3], *(-np.asarray(out[i][3:])).tolist())
    return tuple(out)


def interpolate(poses: list[Pose], num: int) -> list[Pose]:
    """``num`` poses along the piecewise-linear (position) / slerp (rotation) path through ``poses``."""
    knots = np.arange(len(poses), dtype=float)
    slerp = Slerp(knots, R.from_matrix(np.stack([r for _, r in poses])))
    pos = np.stack([p for p, _ in poses])
    ts = np.linspace(0.0, knots[-1], num)
    rots = slerp(ts).as_matrix()
    return [(np.array([np.interp(t, knots, pos[:, k]) for k in range(3)]), rots[i]) for i, t in enumerate(ts)]


def param_path(fn: Callable[..., Pose], knots: list[tuple[float, ...]], num: int) -> list[Pose]:
    """``num`` poses ``fn(*params)`` with the parameters interpolated linearly through ``knots`` (exact for arcs/twists)."""
    arr = np.asarray(knots, float)
    idx = np.arange(len(arr), dtype=float)
    ts = np.linspace(0.0, idx[-1], num)
    return [fn(*[float(np.interp(t, idx, arr[:, k])) for k in range(arr.shape[1])]) for t in ts]


@dataclass(frozen=True)
class TaskSpec:
    """Everything that defines one task: tool, fixture and the ordered goal poses (tool in the fixture frame)."""

    name: str                                   # problem name and asset directory
    summary: str
    tool_boxes: list[Box]                       # object frame; the first box is the grip
    fixture_boxes: Callable[[float], list[Box]]  # clearance (m, per side) -> boxes in the fixture frame
    waypoints: list[Pose]                       # dense goal sequence, pre-insert first
    clearance: float                            # default clearance per side (m)
    retract: bool                               # True: the tool must stay at the final pose after release
    tolerance: float = 0.005                    # insertion success tolerance (m, keypoint distance)
    grasp_box: tuple[float, float, float] = GRIP
    shift_axes: tuple[str, ...] = ("x", "y")    # fixture-frame axes along which a 2 x clearance shift must collide
    # Path the tool follows between waypoints, for the clearance checks. None: straight lines / slerp.
    path: Callable[[int], list[Pose]] | None = field(default=None)

    def sparse_waypoints(self) -> list[Pose]:
        return [self.waypoints[0], self.waypoints[-1]]

    def sweep(self, num: int) -> list[Pose]:
        return self.path(num) if self.path is not None else interpolate(self.waypoints, num)

    def tag(self, clearance: float | None = None) -> str:
        c = self.clearance if clearance is None else clearance
        return f"tol{c * 1e3:g}mm".replace(".", "p")


def mass_properties(boxes: list[Box], density: float = DENSITY):
    """Mass, centre of mass and inertia about it (link axes) for a union of boxes (small overlaps counted twice)."""
    masses = np.array([density * float(np.prod(s)) for s, _, _ in boxes])
    centres = np.array([c for _, c, _ in boxes])
    com = (masses[:, None] * centres).sum(0) / masses.sum()
    inertia = np.zeros((3, 3))
    for m, (size, c, rot) in zip(masses, boxes):
        sx, sy, sz = size
        local = m / 12.0 * np.diag([sy**2 + sz**2, sx**2 + sz**2, sx**2 + sy**2])
        d = c - com
        inertia += rot @ local @ rot.T + m * (float(d @ d) * np.eye(3) - np.outer(d, d))
    return float(masses.sum()), com, inertia


def _surface_points(size, spacing=0.001):
    pts = []
    for axis in range(3):
        u, v = [a for a in range(3) if a != axis]
        gu = np.linspace(-size[u] / 2, size[u] / 2, max(2, int(size[u] / spacing) + 1))
        gv = np.linspace(-size[v] / 2, size[v] / 2, max(2, int(size[v] / spacing) + 1))
        uu, vv = np.meshgrid(gu, gv)
        for sign in (-1.0, 1.0):
            p = np.zeros((uu.size, 3))
            p[:, u], p[:, v], p[:, axis] = uu.ravel(), vv.ravel(), sign * size[axis] / 2
            pts.append(p)
    return np.concatenate(pts)


def max_penetration(spec: TaskSpec, clearance: float, offset=(0.0, 0.0, 0.0), num: int = 200) -> float:
    """Deepest penetration (m) between tool and fixture over the sweep, sampling surface points of both; 0 if none."""
    tool = spec.tool_boxes
    fixture = spec.fixture_boxes(clearance)
    tool_pts = np.concatenate([_surface_points(s) @ r.T + c for s, c, r in tool])
    fix_pts = np.concatenate([_surface_points(s) @ r.T + c for s, c, r in fixture])
    off = np.asarray(offset, float)
    worst = 0.0
    for pos, rot in spec.sweep(num):
        pos = pos + off
        pts = tool_pts @ rot.T + pos               # tool points in the fixture frame
        for size, centre, frot in fixture:
            local = (pts - centre) @ frot           # into the fixture box frame
            worst = max(worst, float((size / 2 - np.abs(local)).min(axis=1).max()))
        pts_o = (fix_pts - pos) @ rot               # fixture points in the tool frame
        for size, centre, trot in tool:
            local = (pts_o - centre) @ trot
            worst = max(worst, float((size / 2 - np.abs(local)).min(axis=1).max()))
    return max(worst, 0.0)
