# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Geometry of the surgical-style tasks (UWLab additions). Importable without Isaac (asset generator, checks)."""

from . import kwire, peg_transfer, trocar, vessel_clip
from .common import TaskSpec

TASKS: dict[str, TaskSpec] = {m.SPEC.name: m.SPEC for m in (trocar, peg_transfer, kwire, vessel_clip)}
