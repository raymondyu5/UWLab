# Copyright (c) 2024-2026, The UW Lab Project Developers.
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Warp ray-traced viewport for PhysX Isaac Lab envs: video frames without RTX, Vulkan or RT cores.

Isaac Sim's RTX renderer cannot run on the Tillicum H200 nodes (no Vulkan, no RT cores), so ``env.render()`` fails
there. This module replaces it with a small Warp ray tracer, following the Newton Warp camera backend of the
``optix-renderer`` branch of the h200_render UWLab checkout (BVH ray casting of the scene's render meshes, posed every
frame from the simulator), but for the Isaac Lab 2.3 / PhysX stack used here:

- At the first render, every visible render-purpose ``UsdGeom.Gprim`` of one env (plus the global prims such as the
  ground) is triangulated and baked into the frame of the rigid body that carries it (articulation link or rigid
  object), or into the world frame if no body carries it. One ``wp.Mesh`` (BVH) per prim.
- Every frame the body poses come from the Isaac Lab asset data (PhysX tensors, already on the GPU), and one kernel
  traces primary rays plus a shadow ray per sample, with Lambert + Blinn-Phong shading, a hemispheric ambient term
  and a fill light. Colors come from the bound material (UsdPreviewSurface ``diffuseColor`` / OmniPBR
  ``diffuse_color_constant``) or ``displayColor``.

Enable it with ``UWLAB_RENDER_BACKEND=warp`` (see :func:`maybe_install_warp_viewport`) or call
:func:`install_warp_viewport` on the unwrapped env. ``env.render()`` then returns an ``(H, W, 3)`` uint8 array, and
the app does not need ``--enable_cameras``.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field

import numpy as np
import torch
import warp as wp

RENDER_BACKEND_ENV = "UWLAB_RENDER_BACKEND"


def warp_render_requested() -> bool:
    """True if ``UWLAB_RENDER_BACKEND=warp`` (scripts then must not pass ``--enable_cameras``)."""
    return os.environ.get(RENDER_BACKEND_ENV, "").strip().lower() == "warp"


def _env_tuple(name: str, default: tuple[float, ...]) -> tuple[float, ...]:
    v = os.environ.get(name)
    return tuple(float(x) for x in v.split(",")) if v else default


@dataclass
class WarpViewportCfg:
    """Camera, image and lighting settings. Eye and look-at are relative to the rendered env's origin."""

    width: int = int(os.environ.get("UWLAB_WARP_RENDER_WIDTH", 640))
    height: int = int(os.environ.get("UWLAB_WARP_RENDER_HEIGHT", 480))
    env_index: int = int(os.environ.get("UWLAB_WARP_RENDER_ENV", 0))
    # Default view: front-right of the Franka-LEAP grasp workspace (robot base at the env origin), whole arm in frame.
    eye: tuple[float, float, float] = _env_tuple("UWLAB_WARP_RENDER_EYE", (1.65, 0.75, 0.95))
    lookat: tuple[float, float, float] = _env_tuple("UWLAB_WARP_RENDER_LOOKAT", (0.3, -0.05, 0.25))
    horizontal_fov_deg: float = float(os.environ.get("UWLAB_WARP_RENDER_HFOV", 60.0))
    samples_per_pixel: int = int(os.environ.get("UWLAB_WARP_RENDER_SPP", 4))  # a perfect square: 1, 4, 9, 16
    shadows: bool = os.environ.get("UWLAB_WARP_RENDER_SHADOWS", "1") != "0"
    # Direction towards the key light (world frame), and its linear RGB radiance.
    light_dir: tuple[float, float, float] = (0.45, 0.25, 1.0)
    light_color: tuple[float, float, float] = (1.9, 1.85, 1.75)
    fill_dir: tuple[float, float, float] = (-0.6, -0.5, 0.5)
    fill_color: tuple[float, float, float] = (0.35, 0.37, 0.4)
    sky_color: tuple[float, float, float] = (0.55, 0.6, 0.68)
    ground_color: tuple[float, float, float] = (0.25, 0.23, 0.21)
    ambient: float = 0.55
    exposure: float = 1.0
    # Shapes whose path matches a regex get this sRGB color (first match wins), before material lookup.
    color_overrides: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    default_color: tuple[float, float, float] = (0.62, 0.62, 0.64)
    # Prim paths matching this regex are not rendered (collision geometry that is not marked guide/invisible).
    skip_regex: str = r"/collisions?(/|$)"
    # Global prims (outside /World/envs) matching this regex get a 0.5 m checker, to make camera motion readable.
    checker_regex: str = r"(?i)ground"


# --------------------------------------------------------------------------------------------------------------------
# Kernels
# --------------------------------------------------------------------------------------------------------------------


@wp.func
def _occluded(
    o: wp.vec3,
    d: wp.vec3,
    mesh_ids: wp.array(dtype=wp.uint64),
    shape_body: wp.array(dtype=wp.int32),
    poses: wp.array(dtype=wp.transform),
) -> int:
    for i in range(mesh_ids.shape[0]):
        inv = wp.transform_inverse(poses[shape_body[i]])
        q = wp.mesh_query_ray(mesh_ids[i], wp.transform_point(inv, o), wp.transform_vector(inv, d), 1.0e6)
        if q.result:
            return 1
    return 0


@wp.kernel
def _render_kernel(
    mesh_ids: wp.array(dtype=wp.uint64),
    shape_body: wp.array(dtype=wp.int32),
    poses: wp.array(dtype=wp.transform),
    shape_color: wp.array(dtype=wp.vec3),
    shape_checker: wp.array(dtype=wp.int32),
    vnormals: wp.array(dtype=wp.vec3),
    tri_indices: wp.array(dtype=wp.int32),
    vert_offset: wp.array(dtype=wp.int32),
    index_offset: wp.array(dtype=wp.int32),
    cam_pos: wp.vec3,
    cam_fwd: wp.vec3,
    cam_right: wp.vec3,
    cam_up: wp.vec3,
    tan_half_w: float,
    tan_half_h: float,
    width: int,
    height: int,
    grid: int,
    light_dir: wp.vec3,
    light_col: wp.vec3,
    fill_dir: wp.vec3,
    fill_col: wp.vec3,
    sky_col: wp.vec3,
    ground_col: wp.vec3,
    ambient: float,
    shadows: int,
    out: wp.array2d(dtype=wp.vec3),
):
    y, x = wp.tid()
    acc = wp.vec3(0.0)
    for sy in range(grid):
        for sx in range(grid):
            px = (float(x) + (float(sx) + 0.5) / float(grid)) / float(width)
            py = (float(y) + (float(sy) + 0.5) / float(grid)) / float(height)
            d = wp.normalize(cam_fwd + (2.0 * px - 1.0) * tan_half_w * cam_right + (1.0 - 2.0 * py) * tan_half_h * cam_up)

            best_t = float(1.0e6)
            best_s = int(-1)
            best_f = int(0)
            bu = float(0.0)
            bv = float(0.0)
            bn = wp.vec3(0.0, 0.0, 1.0)
            for i in range(mesh_ids.shape[0]):
                inv = wp.transform_inverse(poses[shape_body[i]])
                q = wp.mesh_query_ray(mesh_ids[i], wp.transform_point(inv, cam_pos), wp.transform_vector(inv, d), best_t)
                if q.result:
                    best_t = q.t
                    best_s = i
                    best_f = q.face
                    bu = q.u
                    bv = q.v
                    bn = q.normal

            if best_s < 0:
                # sky gradient
                k = wp.clamp(0.5 * (d[2] + 1.0), 0.0, 1.0)
                acc = acc + (1.0 - k) * wp.vec3(0.8, 0.8, 0.82) + k * wp.vec3(0.55, 0.65, 0.8)
            else:
                X = poses[shape_body[best_s]]
                n = wp.normalize(wp.transform_vector(X, bn))
                # smooth normal unless the edge is sharp (keeps boxes flat)
                base = index_offset[best_s] + 3 * best_f
                vo = vert_offset[best_s]
                ns = (
                    bu * vnormals[vo + tri_indices[base + 0]]
                    + bv * vnormals[vo + tri_indices[base + 1]]
                    + (1.0 - bu - bv) * vnormals[vo + tri_indices[base + 2]]
                )
                if wp.length(ns) > 1.0e-6:
                    ns = wp.normalize(wp.transform_vector(X, ns))
                    if wp.dot(ns, n) < 0.0:
                        ns = -ns
                    if wp.dot(ns, n) > 0.85:
                        n = ns
                if wp.dot(n, d) > 0.0:
                    n = -n
                p = cam_pos + best_t * d
                albedo = shape_color[best_s]
                if shape_checker[best_s] != 0:
                    c = int(wp.floor(p[0] * 2.0)) + int(wp.floor(p[1] * 2.0))
                    if c % 2 == 0:
                        albedo = albedo * 0.82
                ndl = wp.dot(n, light_dir)
                vis = float(1.0)
                if ndl > 0.0 and shadows != 0:
                    if _occluded(p + 1.0e-3 * n, light_dir, mesh_ids, shape_body, poses) != 0:
                        vis = 0.0
                ndl = wp.max(ndl, 0.0)
                hemi = 0.5 * (n[2] + 1.0)
                amb = ambient * ((1.0 - hemi) * ground_col + hemi * sky_col)
                fill = wp.max(wp.dot(n, fill_dir), 0.0) * fill_col
                h = wp.normalize(light_dir - d)
                spec = 0.2 * wp.pow(wp.max(wp.dot(n, h), 0.0), 48.0) * vis
                col = wp.cw_mul(albedo, vis * ndl * light_col + amb + fill) + spec * light_col
                acc = acc + col
    out[y, x] = acc / float(grid * grid)


# --------------------------------------------------------------------------------------------------------------------
# Scene extraction (USD -> body-frame triangle meshes)
# --------------------------------------------------------------------------------------------------------------------


def _srgb_to_linear(c):
    c = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _axis_rot(axis: str) -> np.ndarray:
    """Rows map a Z-aligned primitive to the given axis (row-vector convention: v @ R)."""
    if axis == "X":
        return np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], dtype=np.float64)  # z -> x
    if axis == "Y":
        return np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float64)  # z -> y
    return np.eye(3)


def _box(hx, hy, hz):
    v = np.array([[sx * hx, sy * hy, sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=np.float64)
    # vertex index = 4*(sx>0) + 2*(sy>0) + (sz>0)
    f = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
         (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]  # fmt: skip
    return v, np.array(f, dtype=np.int64)


def _lathe(profile, segs=24):
    """Surface of revolution about Z from a list of (r, z) points (bottom to top)."""
    verts, faces = [], []
    rings = len(profile)
    for r, z in profile:
        for k in range(segs):
            a = 2 * math.pi * k / segs
            verts.append((r * math.cos(a), r * math.sin(a), z))
    for i in range(rings - 1):
        for k in range(segs):
            a, b = i * segs + k, i * segs + (k + 1) % segs
            c, d = a + segs, b + segs
            faces += [(a, b, d), (a, d, c)]
    # caps
    vb = len(verts)
    verts.append((0.0, 0.0, profile[0][1]))
    verts.append((0.0, 0.0, profile[-1][1]))
    top = (rings - 1) * segs
    for k in range(segs):
        faces.append((vb, (k + 1) % segs, k))
        faces.append((vb + 1, top + k, top + (k + 1) % segs))
    return np.array(verts, dtype=np.float64), np.array(faces, dtype=np.int64)


def _sphere_profile(r, z0=0.0, z1=0.0, n=8):
    """Profile of a sphere of radius r whose lower hemisphere is centred at z0 and upper at z1 (capsule if z1>z0)."""
    prof = []
    for i in range(n + 1):
        th = -math.pi / 2 + math.pi * i / n
        zc = z0 if th < 0 else z1
        prof.append((r * math.cos(th) + 1e-9, zc + r * math.sin(th)))
        if i == n // 2 and z1 > z0:
            prof.append((r, z1))
    return prof


def _gprim_triangles(prim):
    """Triangles of a UsdGeom gprim in its own local frame, or None."""
    from pxr import UsdGeom

    t = prim.GetTypeName()
    if prim.IsA(UsdGeom.Mesh):
        m = UsdGeom.Mesh(prim)
        pts = m.GetPointsAttr().Get()
        counts = m.GetFaceVertexCountsAttr().Get()
        idx = m.GetFaceVertexIndicesAttr().Get()
        if not pts or not counts or not idx:
            return None
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
        counts = np.asarray(counts, dtype=np.int64)
        idx = np.asarray(idx, dtype=np.int64)
        if np.all(counts == 3):
            faces = idx.reshape(-1, 3)
        else:  # fan triangulation
            faces = []
            start = 0
            for c in counts:
                for k in range(1, c - 1):
                    faces.append((idx[start], idx[start + k], idx[start + k + 1]))
                start += c
            faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
        return pts, faces
    if t == "Cube":
        s = UsdGeom.Cube(prim).GetSizeAttr().Get() or 2.0
        return _box(s / 2, s / 2, s / 2)
    if t == "Sphere":
        r = UsdGeom.Sphere(prim).GetRadiusAttr().Get() or 1.0
        return _lathe(_sphere_profile(r))
    if t in ("Cylinder", "Capsule", "Cone"):
        g = getattr(UsdGeom, t)(prim)
        r = g.GetRadiusAttr().Get() or 1.0
        h = g.GetHeightAttr().Get() or 2.0
        ax = g.GetAxisAttr().Get() or "Z"
        if t == "Cylinder":
            v, f = _lathe([(r, -h / 2), (r, h / 2)])
        elif t == "Capsule":
            v, f = _lathe(_sphere_profile(r, -h / 2, h / 2))
        else:
            v, f = _lathe([(r, -h / 2), (1e-6, h / 2)])
        return v @ _axis_rot(ax), f
    if t == "Plane":
        g = UsdGeom.Plane(prim)
        w = g.GetWidthAttr().Get() or 2.0
        ln = g.GetLengthAttr().Get() or 2.0
        ax = g.GetAxisAttr().Get() or "Z"
        v = np.array([[-w / 2, -ln / 2, 0], [w / 2, -ln / 2, 0], [w / 2, ln / 2, 0], [-w / 2, ln / 2, 0]], np.float64)
        return v @ _axis_rot(ax), np.array([(0, 1, 2), (0, 2, 3)], np.int64)
    return None


def _texture_mean(shader_input):
    """Mean sRGB color of the local image file feeding a connected texture input (UsdUVTexture), or None."""
    from pxr import UsdShade

    try:
        for src in shader_input.GetConnectedSources()[0]:
            tex = UsdShade.Shader(src.source.GetPrim())
            f = tex.GetInput("file")
            asset = f.Get() if f else None
            path = (asset.resolvedPath or asset.path) if asset is not None else ""
            if not path or "://" in path or not os.path.isfile(path):
                continue
            from PIL import Image

            img = np.asarray(Image.open(path).convert("RGB").resize((64, 64)), dtype=np.float64) / 255.0
            return tuple(img.reshape(-1, 3).mean(0))
    except Exception:
        return None
    return None


def _material_color(prim):
    """sRGB albedo from the bound material (constant or mean of a local texture) or displayColor, or None."""
    from pxr import UsdGeom, UsdShade

    try:
        mat = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
    except Exception:
        mat = None
    if mat:
        for ctx in ("", "mdl"):
            try:
                shader = mat.ComputeSurfaceSource(ctx)[0]
            except Exception:
                shader = None
            if not shader:
                continue
            for name in ("diffuseColor", "diffuse_color_constant", "base_color", "albedo"):
                inp = shader.GetInput(name)
                if inp:
                    if inp.HasConnectedSource():
                        c = _texture_mean(inp)
                        if c is not None:
                            return c
                        continue
                    v = inp.Get()
                    if v is not None and len(v) >= 3:
                        return tuple(float(c) for c in v[:3])
    dc = UsdGeom.Gprim(prim).GetDisplayColorAttr().Get()
    if dc is not None and len(dc) > 0:
        return tuple(float(c) for c in dc[0])
    return None


def _rigid_part(m: np.ndarray) -> np.ndarray:
    """Rotation + translation of a USD (row-vector) 4x4, with scale removed."""
    r = m[:3, :3].copy()
    r /= np.linalg.norm(r, axis=1, keepdims=True)
    out = np.eye(4)
    out[:3, :3] = r
    out[3, :3] = m[3, :3]
    return out


class WarpViewport:
    """Renders one env of a PhysX ``ManagerBasedEnv`` with Warp ray tracing. See the module docstring."""

    def __init__(self, env, cfg: WarpViewportCfg | None = None):
        self.env = env
        self.cfg = cfg or WarpViewportCfg()
        self.device = str(env.device)
        self._built = False

    # ---------------------------------------------------------------------------------------------------------------
    def _body_sources(self):
        """Body prim path -> (kind, asset, index) for the rendered env."""
        k = self.cfg.env_index
        scene = self.env.scene
        sources: dict[str, tuple[str, object, int]] = {}
        stage = self._stage
        from pxr import Usd, UsdPhysics

        def _find_body(root_path: str, name: str | None):
            root = stage.GetPrimAtPath(root_path)
            if not root:
                return None
            for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
                if (name is None or p.GetName() == name) and p.HasAPI(UsdPhysics.RigidBodyAPI):
                    return str(p.GetPath())
            if name is not None:  # links without RigidBodyAPI authored on them
                for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
                    if p.GetName() == name:
                        return str(p.GetPath())
            return None

        env_ns = f"/World/envs/env_{k}"
        for name, art in scene.articulations.items():
            paths = None
            try:
                paths = list(art.root_physx_view.link_paths[k])
            except Exception:
                paths = None
            root = art.cfg.prim_path.replace("{ENV_REGEX_NS}", env_ns)
            for b, bname in enumerate(art.body_names):
                path = paths[b] if paths and b < len(paths) else _find_body(root, bname)
                if path:
                    sources[path] = ("art", art, b)
        for name, obj in scene.rigid_objects.items():
            path = None
            try:
                path = obj.root_physx_view.prim_paths[k]
            except Exception:
                path = _find_body(obj.cfg.prim_path.replace("{ENV_REGEX_NS}", env_ns), None)
            if path:
                sources[path] = ("rigid", obj, 0)
        return sources

    def _build(self):
        import omni.usd
        from pxr import Usd, UsdGeom

        cfg = self.cfg
        self._stage = stage = omni.usd.get_context().get_stage()
        xcache = UsdGeom.XformCache(Usd.TimeCode.Default())
        sources = self._body_sources()
        self._body_list = list(sources.values())
        body_index = {p: i for i, p in enumerate(sources.keys())}
        static_idx = len(self._body_list)  # identity pose slot

        roots = [stage.GetPrimAtPath(f"/World/envs/env_{cfg.env_index}")]
        world = stage.GetPrimAtPath("/World")
        if world:
            roots += [c for c in world.GetChildren() if c.GetName() != "envs"]
        skip = re.compile(cfg.skip_regex) if cfg.skip_regex else None
        checker = re.compile(cfg.checker_regex) if cfg.checker_regex else None
        overrides = [(re.compile(k), v) for k, v in cfg.color_overrides.items()]

        self._meshes, points_keep = [], []
        shape_body, colors, checkers, normals, indices, voff, ioff = [], [], [], [], [], [], []
        self.shape_paths = []
        nv = ni = 0
        for root in roots:
            if not root:
                continue
            in_env = str(root.GetPath()).startswith("/World/envs/")
            for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
                if not prim.IsA(UsdGeom.Gprim):
                    continue
                path = str(prim.GetPath())
                if skip and skip.search(path):
                    continue
                im = UsdGeom.Imageable(prim)
                if im.ComputeVisibility() == UsdGeom.Tokens.invisible:
                    continue
                if im.ComputePurpose() not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render):
                    continue
                tri = _gprim_triangles(prim)
                if tri is None or len(tri[1]) == 0:
                    continue
                v, f = tri
                m_prim = np.array(xcache.GetLocalToWorldTransform(prim), dtype=np.float64)
                # carrier body: nearest ancestor that is a simulated body
                b, anc = static_idx, prim
                while anc and anc.GetPath() != root.GetParent().GetPath():
                    if str(anc.GetPath()) in body_index:
                        b = body_index[str(anc.GetPath())]
                        break
                    anc = anc.GetParent()
                if b != static_idx:
                    m_body = np.array(xcache.GetLocalToWorldTransform(anc), dtype=np.float64)
                    rel = m_prim @ np.linalg.inv(_rigid_part(m_body))
                else:
                    rel = m_prim
                vh = np.concatenate([v, np.ones((len(v), 1))], axis=1) @ rel
                v = vh[:, :3]
                if np.linalg.det(rel[:3, :3]) < 0:  # mirrored transform: keep outward winding
                    f = f[:, ::-1]
                # area-weighted vertex normals
                fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
                vn = np.zeros_like(v)
                for c in range(3):
                    np.add.at(vn, f[:, c], fn)
                vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)

                col = None
                for rx, c in overrides:
                    if rx.search(path):
                        col = c
                        break
                if col is None:
                    col = _material_color(prim) or cfg.default_color
                pts = wp.array(v.astype(np.float32), dtype=wp.vec3, device=self.device)
                idx = wp.array(f.astype(np.int32).reshape(-1), dtype=wp.int32, device=self.device)
                self._meshes.append(wp.Mesh(points=pts, indices=idx))
                points_keep.append((pts, idx))
                shape_body.append(b)
                colors.append(np.maximum(_srgb_to_linear(col), 0.03))  # pure black shows no shape
                checkers.append(int(bool(checker and not in_env and checker.search(path))))
                normals.append(vn.astype(np.float32))
                indices.append(f.astype(np.int32).reshape(-1))
                voff.append(nv)
                ioff.append(ni)
                nv += len(v)
                ni += f.size
                self.shape_paths.append(path)
        if not self._meshes:
            raise RuntimeError(f"WarpViewport: no visible geometry found under /World/envs/env_{cfg.env_index}")

        d = self.device
        self._keep = points_keep
        self._mesh_ids = wp.array([m.id for m in self._meshes], dtype=wp.uint64, device=d)
        self._shape_body = wp.array(np.asarray(shape_body, np.int32), dtype=wp.int32, device=d)
        self._shape_color = wp.array(np.asarray(colors, np.float32), dtype=wp.vec3, device=d)
        self._shape_checker = wp.array(np.asarray(checkers, np.int32), dtype=wp.int32, device=d)
        self._vnormals = wp.array(np.concatenate(normals), dtype=wp.vec3, device=d)
        self._indices = wp.array(np.concatenate(indices), dtype=wp.int32, device=d)
        self._voff = wp.array(np.asarray(voff, np.int32), dtype=wp.int32, device=d)
        self._ioff = wp.array(np.asarray(ioff, np.int32), dtype=wp.int32, device=d)
        self._poses = torch.zeros((len(self._body_list) + 1, 7), device=d, dtype=torch.float32)
        self._poses[:, 6] = 1.0  # identity (xyzw)
        self._out = wp.zeros((cfg.height, cfg.width), dtype=wp.vec3, device=d)
        self._built = True
        n_dyn = sum(1 for b in shape_body if b != static_idx)
        print(
            f"[WarpViewport] env {cfg.env_index}: {len(self._meshes)} shapes ({n_dyn} on {len(self._body_list)} bodies),"
            f" {nv} vertices, {ni // 3} triangles, {cfg.width}x{cfg.height}, spp {cfg.samples_per_pixel}",
            flush=True,
        )

    # ---------------------------------------------------------------------------------------------------------------
    def _update_poses(self):
        k = self.cfg.env_index
        for i, (kind, asset, b) in enumerate(self._body_list):
            data = asset.data
            if kind == "art":
                pose = getattr(data, "body_link_pose_w", None)
                pose = pose[k, b] if pose is not None else torch.cat([data.body_pos_w[k, b], data.body_quat_w[k, b]])
            else:
                pose = getattr(data, "root_link_pose_w", None)
                pose = pose[k] if pose is not None else data.root_state_w[k, :7]
            self._poses[i, :3] = pose[:3]
            self._poses[i, 3:6] = pose[4:7]  # wxyz -> xyzw
            self._poses[i, 6] = pose[3]

    @torch.no_grad()
    def render(self) -> np.ndarray:
        if not self._built:
            self._build()
        cfg = self.cfg
        self._update_poses()
        origin = self.env.scene.env_origins[cfg.env_index].detach().cpu().numpy().astype(np.float64)
        eye = origin + np.asarray(cfg.eye, np.float64)
        fwd = origin + np.asarray(cfg.lookat, np.float64) - eye
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        tw = math.tan(math.radians(cfg.horizontal_fov_deg) / 2)
        th = tw * cfg.height / cfg.width
        grid = max(1, int(round(math.sqrt(cfg.samples_per_pixel))))

        def v3(a):
            return wp.vec3(*[float(x) for x in a])

        def unit(a):
            a = np.asarray(a, np.float64)
            return v3(a / np.linalg.norm(a))

        poses = wp.from_torch(self._poses.contiguous(), dtype=wp.transform)
        wp.launch(
            _render_kernel,
            dim=(cfg.height, cfg.width),
            inputs=[
                self._mesh_ids, self._shape_body, poses, self._shape_color, self._shape_checker,
                self._vnormals, self._indices, self._voff, self._ioff,
                v3(eye), v3(fwd), v3(right), v3(up), tw, th, cfg.width, cfg.height, grid,
                unit(cfg.light_dir), v3(cfg.light_color), unit(cfg.fill_dir), v3(cfg.fill_color),
                v3(cfg.sky_color), v3(cfg.ground_color), float(cfg.ambient), int(cfg.shadows),
            ],  # fmt: skip
            outputs=[self._out],
            device=self.device,
        )
        img = wp.to_torch(self._out) * cfg.exposure
        img = img.clamp(0.0, 1.0)
        img = torch.where(img <= 0.0031308, img * 12.92, 1.055 * img.pow(1.0 / 2.4) - 0.055)
        return (img * 255.0 + 0.5).to(torch.uint8).cpu().numpy()


def install_warp_viewport(env, cfg: WarpViewportCfg | None = None) -> WarpViewport:
    """Make ``env.render()`` (the unwrapped Isaac Lab env) return Warp-rendered frames of one env."""
    viewport = WarpViewport(env, cfg)
    env.warp_viewport = viewport
    env.render = lambda *args, **kwargs: viewport.render()  # instance attribute shadows ManagerBasedRLEnv.render
    return viewport


def maybe_install_warp_viewport(env, cfg: WarpViewportCfg | None = None) -> WarpViewport | None:
    """Install the Warp viewport if ``UWLAB_RENDER_BACKEND=warp``."""
    if not warp_render_requested():
        return None
    return install_warp_viewport(env, cfg)
