"""Unified registry for precise-assembly problem instances.

A `Problem` is the triple `(insertion_object, receptive_object, insert_poses)`
that fully specifies a precise-assembly env configuration. Each sub-package
(`peg`, `fabrica`, `furniture_bench`) registers its problems into
`PROBLEM_REGISTRY` on import; importing `evaluation.problems` triggers all of
them. The registry is then filtered down to the problems released here
(see `_RELEASED_PROBLEMS` at the bottom of this file).
"""

from dataclasses import dataclass
from math import sqrt
from typing import Dict, Optional, Tuple


Pose7 = Tuple[float, float, float, float, float, float, float]


def make_pre_insert_sequence(
    final_pose: Pose7,
    insertion_direction: Tuple[float, float, float] = (0.0, 0.0, -1.0),
    pre_insert_offset: float = 0.05,
) -> Tuple[Pose7, Pose7]:
    """Return the standard insertion sequence: pre-insert pose, then final pose."""
    x, y, z, qx, qy, qz, qw = (float(v) for v in final_pose)
    dx, dy, dz = (float(v) for v in insertion_direction)
    norm = sqrt(dx * dx + dy * dy + dz * dz)
    if norm <= 0.0:
        raise ValueError("insertion_direction must be non-zero")
    scale = float(pre_insert_offset) / norm
    pre_insert = (
        x - dx * scale,
        y - dy * scale,
        z - dz * scale,
        qx,
        qy,
        qz,
        qw,
    )
    final = (x, y, z, qx, qy, qz, qw)
    return pre_insert, final


def make_transport_pre_insert_sequence(
    final_pose: Pose7,
    insertion_direction: Tuple[float, float, float] = (0.0, 0.0, -1.0),
    pre_insert_offset: float = 0.025,
    transport_offset: float = 0.10,
) -> Tuple[Pose7, Pose7, Pose7]:
    """Hole-frame trajectory tail: transport_above, pre_insert, final."""
    pre_insert, final = make_pre_insert_sequence(
        final_pose=final_pose,
        insertion_direction=insertion_direction,
        pre_insert_offset=pre_insert_offset,
    )
    px, py, pz, qx, qy, qz, qw = pre_insert
    dx, dy, dz = (float(v) for v in insertion_direction)
    norm = sqrt(dx * dx + dy * dy + dz * dz)
    if norm <= 0.0:
        raise ValueError("insertion_direction must be non-zero")
    scale = float(transport_offset) / norm
    transport_above = (
        px - dx * scale,
        py - dy * scale,
        pz - dz * scale,
        qx,
        qy,
        qz,
        qw,
    )
    return transport_above, pre_insert, final


@dataclass(frozen=True)
class Problem:
    """A single insertion problem.

    ``insert_pose_rel_receptive`` is the complete ordered insertion-subgoal
    sequence in the receptive frame. Plain insertion tasks use two poses:
    pre-insert, then assembled pose. Screw-style tasks can provide denser
    waypoints.
    """

    name: str                                          # registry key, e.g. "peg.tol0p5mm"
    insertion_object_name: str                         # key into NAME_TO_OBJECT
    receptive_urdf: str                                # path relative to assets/urdf/
    insert_pose_rel_receptive: Tuple[Pose7, ...]
    # World-frame Z offset for placing the receptive URDF root above the table
    # top. Typically half the receiver's canonical Z extent (so the receiver's
    # bottom face sits on the table top). The receptive URDF root is the
    # receiver's canonical-mesh origin (centered at its centroid by canonical-
    # mesh convention), so loading at z = table_top_z + hole_z_offset puts the
    # bottom face flush with the table.
    hole_z_offset: float = 0.0
    insertion_direction: Tuple[float, float, float] = (0.0, 0.0, -1.0)
    pre_insert_offset: float = 0.05
    # If set, env constructs a per-episode prelude of [lift_in_place, over_hole]
    # at this Z lift above the start pose (with pre-insert orientation), prepended
    # to the hole-frame insertion sequence. Only honored when goal_mode allows it.
    prelude_lift_offset: float = 0.0
    # Insertion success tolerance (m, before keypoint_scale) for the pre-insert
    # and final goals. None falls back to DEFAULT_INSERTION_SUCCESS_TOLERANCE;
    # precise_assembly.insertion_success_tolerance overrides both when set.
    insertion_success_tolerance: Optional[float] = None

    def __post_init__(self) -> None:
        poses = self._normalize_pose_sequence(self.insert_pose_rel_receptive)
        object.__setattr__(self, "insert_pose_rel_receptive", poses)

    @staticmethod
    def _normalize_pose_sequence(raw) -> Tuple[Pose7, ...]:
        if len(raw) == 0:
            raise ValueError("insert_pose_rel_receptive must contain at least one pose")

        poses = []
        for pose in raw:
            if len(pose) != 7:
                raise ValueError(
                    "each insert_pose_rel_receptive entry must be length 7; "
                    f"got {len(pose)} in problem pose {pose!r}"
                )
            poses.append(tuple(float(v) for v in pose))
        return tuple(poses)

    @property
    def final_insert_pose_rel_receptive(self) -> Pose7:
        return self.insert_pose_rel_receptive[-1]


PROBLEM_REGISTRY: Dict[str, Problem] = {}


# Trigger registration of per-domain problems by importing the subpackages —
# each one's __init__.py imports its `problems` module for the side effect of
# populating PROBLEM_REGISTRY.
from . import peg               # noqa: E402, F401  (only the tight-insertion peg is vendored here)
from . import furniture_bench   # noqa: E402, F401  (square_table one_leg: screw a table leg into the top)
from . import needle_arc        # noqa: E402, F401  (UWLab addition: curved needle through a slotted pad)
from . import surgical          # noqa: E402, F401  (UWLab additions: trocar, peg_transfer, kwire, vessel_clip, ...)


# The data-driven registration above populates PROBLEM_REGISTRY with every
# problem variant the shipped assets support. This release exposes the four
# assembly tasks from the paper plus two everyday-object insertions, under their
# public (branded) names. We keep the
# internal registration logic intact and remap the four kept entries here.
import dataclasses as _dc  # noqa: E402

# branded public name -> internal registry key produced by the registration code
_RELEASED_PROBLEMS = {
    "tight_insertion": "Lpeg_matchedmass.tol0p5mm",
    # Reference release: lead-in + a waypoint every 0.25 turn over 2 turns + final (10 subgoals).
    "screwing": "furniture_bench.one_leg_matchedmass_sdf_hybrid_super_dense",
    # UWLab addition (not a released problem): same parts, only lead-in + final (2 subgoals), i.e. no
    # screw-phase guidance. The threads still have to be screwed to reach the final pose.
    "screwing_sparse": "furniture_bench.one_leg_matchedmass_sdf_hybrid_sparse",
}

# UWLab additions whose assets are generated locally (scripts/play2perfect_ref/make_{needle_arc,surgical}_assets.py):
# exposed only when present, so a missing gitignored asset does not break the other tasks.
_GENERATED = [
    ("needle_arc", "needle_arc.tol1mm_dense"),         # pre-insert + 6 subgoals along the arc
    ("needle_arc_sparse", "needle_arc.tol1mm_sparse"),  # pre-insert + final only
]
for _task in surgical.problems.TASKS:  # public names: "<task>" (all waypoints) and "<task>_sparse" (pre-insert + final)
    _GENERATED += [(_task, f"surgical.{_task}_dense"), (f"{_task}_sparse", f"surgical.{_task}_sparse")]
for _public, _internal in _GENERATED:
    if _internal in PROBLEM_REGISTRY:
        _RELEASED_PROBLEMS[_public] = _internal

_missing = [k for k in _RELEASED_PROBLEMS.values() if k not in PROBLEM_REGISTRY]
if _missing:
    raise RuntimeError(
        "evaluation.problems: expected problems are missing from PROBLEM_REGISTRY: "
        f"{_missing}. Check that the corresponding assets under assets/urdf/ are present."
    )

# Rebuild the registry keyed by branded name (Problem.name updated to match).
_branded = {
    public: _dc.replace(PROBLEM_REGISTRY[internal], name=public)
    for public, internal in _RELEASED_PROBLEMS.items()
}
PROBLEM_REGISTRY.clear()
PROBLEM_REGISTRY.update(_branded)


DEFAULT_INSERTION_SUCCESS_TOLERANCE = 0.01

# Per-problem insertion tolerances that differ from the default.
_INSERTION_SUCCESS_TOLERANCES = {
    "screwing": 0.005,
    "screwing_sparse": 0.005,
}
for _name, _tol in _INSERTION_SUCCESS_TOLERANCES.items():
    PROBLEM_REGISTRY[_name] = _dc.replace(
        PROBLEM_REGISTRY[_name], insertion_success_tolerance=_tol
    )


def default_insertion_success_tolerance(problem_name: str) -> float:
    """The problem's own insertion tolerance, or the global default."""
    tol = PROBLEM_REGISTRY[problem_name].insertion_success_tolerance
    return DEFAULT_INSERTION_SUCCESS_TOLERANCE if tol is None else float(tol)
