# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Play2Perfect Stage-2 precise assembly (tight insertion L-peg 0.5 mm; FurnitureBench leg screwing) on Kuka iiwa14 + Sharpa, finetuned from the play policy.

Vendored from play2perfect (MIT, see ../play2perfect_kuka/LICENSE.play2perfect). Included problems: tight_insertion, screwing (FurnitureBench square-table leg), screwing_sparse,
the UWLab additions needle_arc / needle_arc_sparse (curved needle through a slotted pad),
and the surgical-style tasks trocar, peg_transfer, kwire, vessel_clip, scope_pivot, luer_lock, retractor_hook,
incision_trace, ring_wire (each with a _sparse variant).
"""

import gymnasium as gym

from . import agents

gym.register(
    id="UW-KukaSharpa-Play2Perfect-TightInsertion-Direct-v0",
    entry_point=f"{__name__}.precise_assembly_env:PreciseAssemblyEnv",
    order_enforce=False,
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.play2perfect_kuka_assembly_cfg:KukaSharpaAssemblyEnvCfg",
        "rl_games_sapg_cfg_entry_point": f"{agents.__name__}:rl_games_sapg_cfg.yaml",
    },
)

for _task, _cfg in (
    ("Screwing", "KukaSharpaScrewingEnvCfg"),
    ("ScrewingSparse", "KukaSharpaScrewingSparseEnvCfg"),
    ("NeedleArc", "KukaSharpaNeedleArcEnvCfg"),
    ("NeedleArcSparse", "KukaSharpaNeedleArcSparseEnvCfg"),
    ("Trocar", "KukaSharpaTrocarEnvCfg"),
    ("TrocarSparse", "KukaSharpaTrocarSparseEnvCfg"),
    ("PegTransfer", "KukaSharpaPegTransferEnvCfg"),
    ("PegTransferSparse", "KukaSharpaPegTransferSparseEnvCfg"),
    ("KWire", "KukaSharpaKWireEnvCfg"),
    ("KWireSparse", "KukaSharpaKWireSparseEnvCfg"),
    ("VesselClip", "KukaSharpaVesselClipEnvCfg"),
    ("VesselClipSparse", "KukaSharpaVesselClipSparseEnvCfg"),
    ("ScopePivot", "KukaSharpaScopePivotEnvCfg"),
    ("ScopePivotSparse", "KukaSharpaScopePivotSparseEnvCfg"),
    ("LuerLock", "KukaSharpaLuerLockEnvCfg"),
    ("LuerLockSparse", "KukaSharpaLuerLockSparseEnvCfg"),
    ("RetractorHook", "KukaSharpaRetractorHookEnvCfg"),
    ("RetractorHookSparse", "KukaSharpaRetractorHookSparseEnvCfg"),
    ("IncisionTrace", "KukaSharpaIncisionTraceEnvCfg"),
    ("IncisionTraceSparse", "KukaSharpaIncisionTraceSparseEnvCfg"),
    ("RingWire", "KukaSharpaRingWireEnvCfg"),
    ("RingWireSparse", "KukaSharpaRingWireSparseEnvCfg"),
):
    gym.register(
        id=f"UW-KukaSharpa-Play2Perfect-{_task}-Direct-v0",
        entry_point=f"{__name__}.precise_assembly_env:PreciseAssemblyEnv",
        order_enforce=False,
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.play2perfect_kuka_assembly_cfg:{_cfg}",
            "rl_games_sapg_cfg_entry_point": f"{agents.__name__}:rl_games_sapg_cfg.yaml",
        },
    )
