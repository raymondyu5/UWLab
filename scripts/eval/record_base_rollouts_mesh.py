"""
Record rollouts of the cube CFM base policy (no RFS: zero residual, N(0, I) CFM noise) for a mesh overlay viewer.

All envs start with the cube at the same env-local pose (env 0's sampled pose, or --cube_pose) and the same robot start.
Env i gets point-cloud noise level levels[i // per_level]; only the cube's points are noised, x' = (1 - a) x + a eps,
with eps one N(0, I) draw per cube-mesh vertex held for the whole episode (so each env sees its own consistent noisy
cube; MetaEpisodeManager fixed_noise). The CFM's own sampling noise is independent per env and step.

Saves one .npz: body_pos (T, N, B, 3), body_quat (T, N, B, 4) (wxyz, env frame), cube_pos / cube_quat (T, N, ...),
succ (T, N), alpha (N,), pc (T, N, P, 3) float16 (the cloud the policy saw), pc_objmask (T, N, P), body_names, and the
meshes in body-local frames (mesh_body, mesh_verts_k, mesh_faces_k, mesh_color_k; cube as body "__cube__").

Usage:
  ./uwlab.sh -p scripts/eval/record_base_rollouts_mesh.py --eval_cfg configs/eval/cube_grasp_rfs_joint_abs.yaml \\
      --levels 0,0.1,0.3,0.6,1.0 --per_level 6 --out logs/eval/base_mesh/base_orig.npz --headless
View: ~/.venvs/viser/bin/python scripts/eval/viz_rollouts_mesh_viser.py --rec logs/eval/base_mesh/base_orig.npz
"""

import argparse
import os
import sys

from uwlab.utils.paths import setup_third_party_paths

setup_third_party_paths()

from isaaclab.app import AppLauncher

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../reinforcement_learning/sb3/rfs"))

parser = argparse.ArgumentParser()
parser.add_argument("--eval_cfg", type=str, required=True)
parser.add_argument("--diffusion_path", type=str, default=None, help="default: eval_cfg's diffusion_path")
parser.add_argument("--rfs_cfg", type=str, default="configs/rl/arm_rfs_joint_cfg.yaml")
parser.add_argument("--levels", type=str, default="0,0.1,0.3,0.6,1.0")
parser.add_argument("--per_level", type=int, default=6)
parser.add_argument("--cube_pose", type=str, default=None, help="x,y[,z] env-local; default env 0's sampled pose")
parser.add_argument("--block_z", type=float, default=None, help="table block z offset; default middle of range")
parser.add_argument("--iid_noise", action="store_true", default=False,
                    help="fresh eps every step (default: one eps per cube vertex held for the episode)")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", type=str, required=True)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

import uwlab_tasks  # noqa: E402,F401
from uwlab_tasks.manager_based.manipulation.grasp.config.franka_leap.grasp_franka_leap import (  # noqa: E402
    RL_MODE,
    parse_franka_leap_env_cfg,
)

from meta_episode import MetaEpisodeManager  # noqa: E402
from wrapper import RFSWrapper, parse_dims  # noqa: E402

_UWLAB_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))


# ---------------------------------------------------------------- meshes from the USD stage (body-local frames)
def _prim_mesh(prim):
    """(verts (V,3) in prim frame, faces (F,3)) for Mesh / Cube / Sphere / Cylinder / Capsule prims, else None."""
    import trimesh
    from pxr import UsdGeom
    if prim.IsA(UsdGeom.Mesh):
        m = UsdGeom.Mesh(prim)
        pts = m.GetPointsAttr().Get()
        counts = m.GetFaceVertexCountsAttr().Get()
        idx = m.GetFaceVertexIndicesAttr().Get()
        if pts is None or counts is None or idx is None:
            return None
        v = np.asarray(pts, np.float64)
        idx = np.asarray(idx)
        faces, o = [], 0
        for c in counts:  # fan triangulation
            for j in range(1, c - 1):
                faces.append((idx[o], idx[o + j], idx[o + j + 1]))
            o += c
        return v, np.asarray(faces, np.int64).reshape(-1, 3)
    if prim.IsA(UsdGeom.Cube):
        s = UsdGeom.Cube(prim).GetSizeAttr().Get() or 2.0
        t = trimesh.creation.box(extents=(s, s, s))
    elif prim.IsA(UsdGeom.Sphere):
        t = trimesh.creation.icosphere(subdivisions=2, radius=UsdGeom.Sphere(prim).GetRadiusAttr().Get() or 1.0)
    elif prim.IsA(UsdGeom.Cylinder):
        g = UsdGeom.Cylinder(prim)
        t = trimesh.creation.cylinder(radius=g.GetRadiusAttr().Get(), height=g.GetHeightAttr().Get(), sections=16)
    elif prim.IsA(UsdGeom.Capsule):
        g = UsdGeom.Capsule(prim)
        t = trimesh.creation.capsule(radius=g.GetRadiusAttr().Get(), height=g.GetHeightAttr().Get(), count=[8, 8])
    else:
        return None
    return np.asarray(t.vertices, np.float64), np.asarray(t.faces, np.int64)


def _color(prim):
    from pxr import UsdGeom
    try:
        c = UsdGeom.Gprim(prim).GetDisplayColorAttr().Get()
        if c is not None and len(c) > 0:
            return np.clip(np.asarray(c[0], np.float32), 0, 1)
    except Exception:
        pass
    return np.array([0.7, 0.7, 0.7], np.float32)


def body_meshes(stage, body_prim, include_invisible=False):
    """Meshes under body_prim (not under nested rigid bodies), in body_prim's frame. Visual meshes are preferred;
    collision-only bodies fall back to their collision shapes."""
    from pxr import Usd, UsdGeom, UsdPhysics
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    M_body_inv = np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(body_prim)))
    vis, col = [], []
    it = iter(Usd.PrimRange(body_prim, Usd.TraverseInstanceProxies()))
    for p in it:
        if p != body_prim and p.HasAPI(UsdPhysics.RigidBodyAPI):
            it.PruneChildren()
            continue
        if not p.IsA(UsdGeom.Gprim):
            continue
        im = UsdGeom.Imageable(p)
        if not include_invisible and im.ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        mv = _prim_mesh(p)
        if mv is None or len(mv[1]) == 0:
            continue
        v, f = mv
        M = np.asarray(cache.GetLocalToWorldTransform(p)) @ M_body_inv  # row-vector convention: p_body = p @ M
        vb = np.c_[v, np.ones(len(v))] @ M
        is_col = "collision" in str(p.GetPath()).lower() or p.HasAPI(UsdPhysics.CollisionAPI) and \
            UsdGeom.Imageable(p).GetPurposeAttr().Get() == UsdGeom.Tokens.guide
        (col if is_col else vis).append((vb[:, :3].astype(np.float32), f.astype(np.int32), _color(p)))
    return vis if vis else col


def main():
    eval_cfg = yaml.safe_load(open(args_cli.eval_cfg))
    cfg = yaml.safe_load(open(os.path.join(_UWLAB_DIR, args_cli.rfs_cfg)))
    ppo_cfg, rfs_cfg = cfg["ppo"], cfg["rfs"]
    levels = [float(x) for x in args_cli.levels.split(",")]
    n = len(levels) * args_cli.per_level
    device = eval_cfg.get("device", "cuda:0")
    task_id = eval_cfg["task_id"]
    torch.manual_seed(args_cli.seed)
    np.random.seed(args_cli.seed)

    env_cfg = parse_franka_leap_env_cfg(task_id, run_mode=RL_MODE, device=device, num_envs=n)
    env_cfg.seed = args_cli.seed
    # identical scene in every env: table block at the middle of its height range, cube scale 1
    zr = env_cfg.events.reset_table_block.params["z_range"]
    zmid = 0.5 * (zr[0] + zr[1]) if args_cli.block_z is None else args_cli.block_z
    env_cfg.events.reset_table_block.params["z_range"] = (zmid, zmid)
    if getattr(env_cfg.events, "randomize_object_scale", None) is not None:
        env_cfg.events.randomize_object_scale = None
    env = gym.make(task_id, cfg=env_cfg)
    rfs_env = RFSWrapper.from_cfg(
        env, diffusion_path=args_cli.diffusion_path or eval_cfg["diffusion_path"], rfs_cfg=rfs_cfg,
        gamma=ppo_cfg["gamma"], noise_dims=parse_dims(rfs_cfg["noise_dims"]),
        residual_dims=parse_dims(rfs_cfg.get("residual_dims") or ""), asymmetric_ac=False)
    isaac = rfs_env.env.unwrapped
    lv = torch.tensor(levels, device=isaac.device).repeat_interleave(args_cli.per_level)
    meta = MetaEpisodeManager(isaac, n_episodes=1, cube_only=True, fixed_noise=not args_cli.iid_noise)
    meta.alpha_fn = lambda ids: lv[ids]
    pcn = meta.noise

    # same env-local cube pose in every env: wrap the (meta-wrapped) reset event once more
    em = isaac.event_manager
    names = em._mode_term_names["reset"]
    ecfg = em._mode_term_cfgs["reset"][names.index("reset_object")]
    inner = ecfg.func
    obj = isaac.scene["grasp_object"]
    origins = isaac.scene.env_origins
    fixed = {}

    def pin_all(env_, env_ids, **kw):
        inner(env_, env_ids, **kw)
        ids = torch.arange(env_.num_envs, device=env_.device) if env_ids is None else torch.as_tensor(
            env_ids, device=env_.device, dtype=torch.long)
        if "local" not in fixed:
            loc = obj.data.root_state_w[0, :7].clone()
            loc[:3] -= origins[0]
            if args_cli.cube_pose:
                xyz = [float(x) for x in args_cli.cube_pose.split(",")]
                loc[: len(xyz)] = torch.tensor(xyz, device=loc.device)
            fixed["local"] = loc
        pose = fixed["local"].expand(len(ids), 7).clone()
        pose[:, :3] += origins[ids]
        obj.write_root_pose_to_sim(pose, env_ids=ids)
        obj.write_root_velocity_to_sim(torch.zeros(len(ids), 6, device=env_.device), env_ids=ids)

    ecfg.func = pin_all

    robot = isaac.scene["robot"]
    rfs_env.reset()
    steps = int(isaac.max_episode_length) - int(isaac.episode_length_buf[0].item())
    print(f"[mesh] table block z offset {zmid:.3f}", flush=True)
    print(f"[mesh] cube local pose {fixed['local'].cpu().numpy().round(3)}, alpha per env {lv.cpu().numpy()}, "
          f"{steps} steps", flush=True)
    rec = {k: [] for k in ("body_pos", "body_quat", "cube_pos", "cube_quat", "succ", "pc", "pc_objmask")}
    for t in range(steps):
        rec["body_pos"].append((robot.data.body_pos_w - origins[:, None]).cpu())
        rec["body_quat"].append(robot.data.body_quat_w.cpu())
        rec["cube_pos"].append((obj.data.root_pos_w - origins).cpu())
        rec["cube_quat"].append(obj.data.root_quat_w.cpu())
        rec["succ"].append(isaac.metrics.get_metrics_tensors()["is_success"].bool().cpu())
        pc = pcn.last_noisy if pcn.last_noisy is not None else rfs_env.last_obs["policy"]["seg_pc"]
        rec["pc"].append(pc.permute(0, 2, 1).half().cpu())
        rec["pc_objmask"].append(pcn.last_objmask.cpu())
        res = torch.zeros(n, rfs_env.n_residual_flat, device=rfs_env.device)
        noise = torch.randn(n, rfs_env.n_noise * rfs_env.policy_horizon, device=rfs_env.device)
        _, _, term, trunc, _ = rfs_env.step(torch.cat([res, noise], 1))
        if t < steps - 1 and bool((term | trunc).any()):  # the last step auto-resets: nothing recorded after it
            raise RuntimeError(f"reset mid-episode at step {t}")
    out = {k: torch.stack(v).numpy() for k, v in rec.items()}
    print(f"[mesh] success at end per level: " + ", ".join(
        f"a={a}: {out['succ'][-1][i * args_cli.per_level:(i + 1) * args_cli.per_level].mean():.2f}"
        for i, a in enumerate(levels)), flush=True)

    # meshes, from env 0's USD prims
    import omni.usd
    from pxr import UsdPhysics
    stage = omni.usd.get_context().get_stage()
    root = stage.GetPrimAtPath("/World/envs/env_0/Robot")
    from pxr import Usd
    body_prims = {}
    for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if p.HasAPI(UsdPhysics.RigidBodyAPI) and p.GetName() in robot.body_names:
            body_prims.setdefault(p.GetName(), p)
    meshes = []
    for b in robot.body_names:
        if b in body_prims and not b.endswith("_sensor"):
            for v, f, c in body_meshes(stage, body_prims[b]):
                meshes.append((b, v, f, c))
    cube_prim = stage.GetPrimAtPath("/World/envs/env_0/GraspObject")
    for v, f, c in body_meshes(stage, cube_prim):
        meshes.append(("__cube__", v, f, c))
    block = isaac.scene["table_block"]
    block_prim = stage.GetPrimAtPath("/World/envs/env_0/TableBlock")
    print(f"[mesh] table block prim {block_prim.GetPath()} valid={block_prim.IsValid()}", flush=True)
    for v, f, c in body_meshes(stage, block_prim, include_invisible=True):
        meshes.append(("__block__", v, f, c))
    out["block_pos"] = (block.data.root_pos_w[0] - origins[0]).cpu().numpy()
    out["block_quat"] = block.data.root_quat_w[0].cpu().numpy()
    missing = [b for b in robot.body_names if b not in body_prims]
    print(f"[mesh] {len(meshes)} meshes, {sum(len(m[2]) for m in meshes)} faces; bodies without prim: {missing}",
          flush=True)
    for b, v, f, c in meshes:
        print(f"  {b:28s} {len(v):7d} v {len(f):7d} f  extent {np.ptp(v, 0).round(3)}", flush=True)

    out.update(iid_noise=np.array(bool(args_cli.iid_noise)), alpha=lv.cpu().numpy(), levels=np.array(levels), body_names=np.array(robot.body_names),
               cube_local=fixed["local"].cpu().numpy(), mesh_body=np.array([m[0] for m in meshes]),
               diffusion_path=np.array(args_cli.diffusion_path or eval_cfg["diffusion_path"]))
    for k, (b, v, f, c) in enumerate(meshes):
        out[f"mesh_verts_{k}"], out[f"mesh_faces_{k}"], out[f"mesh_color_{k}"] = v, f, c
    out["pc"] = out["pc"].astype(np.float16)
    os.makedirs(os.path.dirname(args_cli.out) or ".", exist_ok=True)
    np.savez_compressed(args_cli.out, **out)
    print(f"[mesh] -> {args_cli.out}", flush=True)
    rfs_env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
