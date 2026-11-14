# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Scene construction, URDF->USD asset conversion, and runtime material setup."""

from __future__ import annotations

import shutil
import tempfile
import time
from pathlib import Path

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg
from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.sim.spawners.wrappers import MultiUsdFileCfg
from isaaclab.sim.utils import find_matching_prim_paths, get_current_stage

from uwlab_assets.robots.franka_leap.franka_leap import IMPLICIT_FRANKA_LEAP

from .generate_objects import generate_handle_head_urdfs
from .goal_table_clearance import collision_corners

_CONTACT_OFFSET = 0.002
_REST_OFFSET = 0.0

# group: "rb" (RigidBodyAPI) or "art" (ArticulationRootAPI).
# attr_name: USD attribute path. vtype_str: matched against pxr.Sdf.ValueTypeNames.
_PHYSICS_SPECS: dict[str, tuple[str, str, str]] = {
    "kinematic_enabled": ("rb", "physics:kinematicEnabled", "Bool"),
    "disable_gravity": ("rb", "physxRigidBody:disableGravity", "Bool"),
    "max_depenetration_velocity": ("rb", "physxRigidBody:maxDepenetrationVelocity", "Float"),
    "articulation_enabled": ("art", "physics:articulationEnabled", "Bool"),
}


def _log_scene_step(start_time: float, message: str) -> None:
    print(f"[scene_utils][+{time.perf_counter() - start_time:.2f}s] {message}", flush=True)


def build_robot_cfg(robot_cfg):
    """Franka+LEAP articulation (existing UWLab USD/actuators) placed at the task base pose."""
    spawn = IMPLICIT_FRANKA_LEAP.spawn.replace(
        activate_contact_sensors=False,  # no contact sensors: expensive at 24k envs
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, max_depenetration_velocity=1000.0),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=0,
        ),
    )
    joint_pos = {f"panda_joint{i + 1}": v for i, v in enumerate(robot_cfg.arm_default_pos)}
    joint_pos.update({f"j{i}": v for i, v in enumerate(robot_cfg.hand_default_pos)})
    return IMPLICIT_FRANKA_LEAP.replace(
        prim_path="/World/envs/env_.*/Robot",
        spawn=spawn,
        init_state=IMPLICIT_FRANKA_LEAP.init_state.replace(pos=robot_cfg.base_pos, joint_pos=joint_pos),
    )


def build_table_cfg(assets_cfg, table_z: float) -> RigidObjectCfg:
    """Kinematic box table, centered at ``table_z`` above the env origin."""
    return RigidObjectCfg(
        prim_path="/World/envs/env_.*/Table",
        spawn=sim_utils.CuboidCfg(
            size=assets_cfg.table_size,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=_CONTACT_OFFSET, rest_offset=_REST_OFFSET),
            mass_props=sim_utils.MassPropertiesCfg(mass=500.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.82, 0.56, 0.35)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, table_z)),
    )


def build_rigid_object_cfg(prim_path: str, usd_paths: list[str]) -> RigidObjectCfg:
    """Spawn a RigidObject from one or more pre-baked USDs (round-robin)."""
    return RigidObjectCfg(prim_path=prim_path, spawn=MultiUsdFileCfg(usd_path=list(usd_paths), random_choice=False))


def _set_usd_attr(prim, name: str, value, value_type) -> None:
    # The URDF converter occasionally emits attributes with malformed type names;
    # in that case remove and recreate so the typed Set lands.
    attr = prim.GetAttribute(name)
    if attr and (not attr.GetTypeName() or not str(attr.GetTypeName())):
        prim.RemoveProperty(name)
        attr = None
    (attr or prim.CreateAttribute(name, value_type, False)).Set(value)


def _convert_urdf_to_usd(asset_path: str, usd_work_dir: Path, *, replace_cylinders_with_capsules: bool = False) -> str:
    cfg = UrdfConverterCfg(
        asset_path=asset_path,
        usd_dir=str(usd_work_dir / Path(asset_path).stem),
        force_usd_conversion=True,
        fix_base=False,
        merge_fixed_joints=True,
        make_instanceable=False,
        joint_drive=None,
        replace_cylinders_with_capsules=replace_cylinders_with_capsules,
    )
    return UrdfConverter(cfg).usd_path


def _bake_usd(raw_usd_path: str, bake_root: Path, baked_subdir: str, *, props: dict | None = None,
              collision_enabled: bool | None = None) -> str:
    """Copy raw USD into bake_root/baked_subdir and pre-author physics props."""
    from pxr import PhysxSchema, Sdf, Usd, UsdPhysics

    vtypes = {"Bool": Sdf.ValueTypeNames.Bool, "Float": Sdf.ValueTypeNames.Float}
    props = props or {}

    raw = Path(raw_usd_path)
    baked_usd_path = bake_root / baked_subdir / raw.parent.name / raw.name
    baked_usd_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(raw, baked_usd_path)
    for child in raw.parent.iterdir():
        if child.name.startswith(".") or child.name in (raw.name, "config.yaml"):
            continue
        dst = baked_usd_path.parent / child.name
        if child.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(child, dst)
        elif child.is_file():
            shutil.copy2(child, dst)

    stage = Usd.Stage.Open(str(baked_usd_path))
    if stage is None:
        raise RuntimeError(f"Failed to open baked USD: {baked_usd_path}")
    root = stage.GetDefaultPrim()
    if not (root and root.IsValid()):
        root = next((p for p in stage.GetPseudoRoot().GetChildren() if p.IsValid()), None)
    if root is None:
        raise RuntimeError(f"No root prim in USD: {baked_usd_path}")

    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if prim.IsInstance():
            prim.SetInstanceable(False)

    for prim in Usd.PrimRange(root):
        is_rb = prim.HasAPI(UsdPhysics.RigidBodyAPI)
        is_art = prim.HasAPI(UsdPhysics.ArticulationRootAPI)
        if is_rb:
            PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        for key, val in props.items():
            group, attr_name, vtype_str = _PHYSICS_SPECS[key]
            if (group == "rb" and not is_rb) or (group == "art" and not is_art):
                continue
            _set_usd_attr(prim, attr_name, val, vtypes[vtype_str])
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            px = PhysxSchema.PhysxCollisionAPI(prim) or PhysxSchema.PhysxCollisionAPI.Apply(prim)
            px.CreateContactOffsetAttr().Set(_CONTACT_OFFSET)
            px.CreateRestOffsetAttr().Set(_REST_OFFSET)
            if collision_enabled is not None:
                ce = UsdPhysics.CollisionAPI(prim)
                (ce.GetCollisionEnabledAttr() or ce.CreateCollisionEnabledAttr()).Set(collision_enabled)

    stage.GetRootLayer().Save()
    return str(baked_usd_path)


# ----------------------------------------------------------------------------
# Runtime material setup (post-launch, via PhysX views)
# ----------------------------------------------------------------------------


def apply_physx_material_properties(env) -> None:
    """Set contact materials through PhysX tensor views (must run after sim start)."""
    assets_cfg = env.cfg.assets
    if not assets_cfg.modify_asset_frictions:
        return

    t0 = time.perf_counter()
    default = torch.tensor([assets_cfg.robot_friction, assets_cfg.robot_friction, 0.0], dtype=torch.float32)
    fingertip = torch.tensor([assets_cfg.finger_tip_friction, assets_cfg.finger_tip_friction, 0.0], dtype=torch.float32)
    env_ids = torch.arange(env.num_envs, dtype=torch.int64, device="cpu")

    dr = env.cfg.domain_randomization
    n_buckets = int(dr.friction_n_buckets)
    ft_lo, ft_hi = dr.fingertip_friction_scale_range
    obj_lo, obj_hi = dr.object_friction_scale_range
    ft_active = (ft_lo, ft_hi) != (1.0, 1.0)
    obj_active = (obj_lo, obj_hi) != (1.0, 1.0)

    robot_view = env.robot.root_physx_view
    robot_materials = robot_view.get_material_properties()
    robot_materials[:] = default

    fingertip_names = set(env.cfg.robot.fingertip_bodies)
    fingertip_mask = torch.zeros(robot_view.max_shapes, dtype=torch.bool, device="cpu")
    shape_start = 0
    for link_name, link_path in zip(robot_view.shared_metatype.link_names, robot_view.link_paths[0]):
        link_view = env.robot._physics_sim_view.create_rigid_body_view(link_path)
        shape_end = shape_start + link_view.max_shapes
        if link_name in fingertip_names:
            robot_materials[:, shape_start:shape_end] = fingertip
            fingertip_mask[shape_start:shape_end] = True
        shape_start = shape_end
    if shape_start != robot_view.max_shapes:
        raise RuntimeError(
            f"Robot shape count mismatch while assigning materials: computed {shape_start}, "
            f"view reports {robot_view.max_shapes}."
        )

    # Per-env bucketed fingertip friction (init-only; quantized to cap PhysX material count).
    if ft_active:
        bucket_vals = torch.linspace(ft_lo, ft_hi, n_buckets) * assets_cfg.finger_tip_friction
        per_env_ft = bucket_vals[torch.randint(0, n_buckets, (env.num_envs,))]
        ft_indices = fingertip_mask.nonzero(as_tuple=True)[0]
        if ft_indices.numel() > 0:
            robot_materials[:, ft_indices, 0] = per_env_ft.unsqueeze(-1)
            robot_materials[:, ft_indices, 1] = per_env_ft.unsqueeze(-1)

    robot_view.set_material_properties(robot_materials, env_ids)

    for name in ("table", "object", "goal_viz"):
        view = getattr(env, name).root_physx_view
        materials = view.get_material_properties()
        materials[:] = default
        if name == "object" and obj_active:
            bucket_vals = torch.linspace(obj_lo, obj_hi, n_buckets) * assets_cfg.object_friction
            per_env_obj = bucket_vals[torch.randint(0, n_buckets, (env.num_envs,))]
            materials[:, :, 0] = per_env_obj.unsqueeze(-1)
            materials[:, :, 1] = per_env_obj.unsqueeze(-1)
        view.set_material_properties(materials, env_ids)

    _log_scene_step(t0, "applied PhysX material properties")


# ----------------------------------------------------------------------------
# Scene assembly
# ----------------------------------------------------------------------------


def _materialize_env_prims(env) -> None:
    stage = get_current_stage()
    for env_path in env.scene.env_prim_paths:
        if not stage.GetPrimAtPath(env_path).IsValid():
            stage.DefinePrim(env_path, "Xform")


def _build_object_scale_tensor(env, object_scales_normalized, num_object_usds: int) -> None:
    num_envs = env.num_envs
    object_prim_paths = find_matching_prim_paths("/World/envs/env_.*/Object")
    if len(object_prim_paths) != num_envs:
        raise RuntimeError(
            f"Expected {num_envs} Object prims after MultiUsdFileCfg spawn, got {len(object_prim_paths)}."
        )

    env._object_scale_per_env = torch.zeros(num_envs, 3, device=env.device, dtype=torch.float32)
    env._object_asset_index_per_env = torch.zeros(num_envs, device=env.device, dtype=torch.long)
    for source_idx, obj_path in enumerate(object_prim_paths):
        env_id = int(obj_path.rsplit("/", 2)[-2].removeprefix("env_"))
        asset_index = source_idx % num_object_usds
        env._object_scale_per_env[env_id] = torch.tensor(
            object_scales_normalized[asset_index], device=env.device, dtype=torch.float32
        )
        env._object_asset_index_per_env[env_id] = asset_index


def setup_scene(env) -> None:
    """Build and register robot, table, object, goal, ground, and light."""
    assets_cfg = env.cfg.assets
    t0 = time.perf_counter()
    _log_scene_step(t0, f"setup start num_envs={env.num_envs} num_assets_per_type={assets_cfg.num_assets_per_type}")

    # 1. Procedural object URDFs in a per-launch temp dir.
    env._tmp_asset_dir = tempfile.mkdtemp(prefix="simtoolreal_assets_")
    urdf_paths, object_scales_normalized = generate_handle_head_urdfs(
        handle_head_types=tuple(assets_cfg.handle_head_types),
        num_per_type=assets_cfg.num_assets_per_type,
        out_dir=env._tmp_asset_dir,
        shuffle=assets_cfg.shuffle_assets,
    )
    if not urdf_paths:
        raise ValueError("No procedural object URDFs were generated (check handle_head_types/num_assets_per_type).")
    _log_scene_step(t0, f"generated {len(urdf_paths)} object URDFs")

    # 2. URDF -> raw USD -> role-specific baked USDs (object: dynamic; goal viz: kinematic, no collision).
    usd_work_dir = Path(env._tmp_asset_dir) / "usd"
    bake_root = Path(env._tmp_asset_dir) / "baked_usd"
    usd_work_dir.mkdir(parents=True, exist_ok=True)
    raw_usds = [_convert_urdf_to_usd(str(u), usd_work_dir, replace_cylinders_with_capsules=True) for u in urdf_paths]
    object_usd_paths = [
        _bake_usd(
            usd, bake_root, "object",
            props=dict(kinematic_enabled=False, disable_gravity=False,
                       max_depenetration_velocity=1000.0, articulation_enabled=False),
        )
        for usd in raw_usds
    ]
    goalviz_usd_paths = [
        _bake_usd(
            usd, bake_root, "goalviz",
            props=dict(kinematic_enabled=True, disable_gravity=True, articulation_enabled=False),
            collision_enabled=False,
        )
        for usd in raw_usds
    ]
    _log_scene_step(t0, "baked object/goal USDs")

    # 3. Pre-create env roots so regex spawns resolve to every env.
    _materialize_env_prims(env)

    # 4. Spawn assets.
    env.robot = Articulation(build_robot_cfg(env.cfg.robot))
    env.table = RigidObject(build_table_cfg(assets_cfg, env.cfg.reset.table_reset_z))
    env.object = RigidObject(build_rigid_object_cfg("/World/envs/env_.*/Object", object_usd_paths))
    env.goal_viz = RigidObject(build_rigid_object_cfg("/World/envs/env_.*/GoalViz", goalviz_usd_paths))
    _log_scene_step(t0, "spawned robot/table/object/goalviz")

    # 5. Ground plane + dome light (global, outside env_*).
    spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg())
    light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
    light_cfg.func("/World/Light", light_cfg)

    # 6. Per-env scale tensor for spawned Objects.
    _build_object_scale_tensor(env, object_scales_normalized, len(object_usd_paths))
    # ... and each env's object collision-box corners / the table half height (goal-table clearance).
    pool_corners = torch.stack([torch.as_tensor(collision_corners(u), device=env.device) for u in urdf_paths])
    env._object_collision_corners = pool_corners[env._object_asset_index_per_env]
    env._table_half_height = assets_cfg.table_size[2] / 2

    # 7. Register with scene so DirectRLEnv refreshes their tensors each step.
    env.scene.articulations["robot"] = env.robot
    env.scene.rigid_objects["table"] = env.table
    env.scene.rigid_objects["object"] = env.object
    env.scene.rigid_objects["goal_viz"] = env.goal_viz
    _log_scene_step(t0, "registered assets with scene")
