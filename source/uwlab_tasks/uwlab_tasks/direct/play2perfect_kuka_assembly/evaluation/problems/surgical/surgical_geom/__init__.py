# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Geometry of the surgical-style tasks (UWLab additions). Importable without Isaac (asset generator, checks)."""

from . import incision_trace, kwire, luer_lock, peg_transfer, retractor_hook, ring_wire, scope_pivot, trocar, vessel_clip
from .common import TaskSpec

TASKS: dict[str, TaskSpec] = {m.SPEC.name: m.SPEC for m in (
    trocar, peg_transfer, kwire, vessel_clip, scope_pivot, luer_lock, retractor_hook, incision_trace, ring_wire
)}
