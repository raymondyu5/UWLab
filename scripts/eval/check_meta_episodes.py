"""
Sanity check for meta-episodes (scripts/reinforcement_learning/sb3/rfs/meta_episode.py) on the real env.

Runs the base CFM (zero residual, N(0, I) noise) through RFSWrapper + MetaEpisodeManager for a bit more than one
meta-episode and checks:
  - the cube start pose of attempts 2..N equals attempt 1's, and changes at the next meta-episode;
  - the table height and the cube's mass / friction are constant within a meta-episode and redrawn at the next one;
  - the meta-episode's base alpha is constant within it and resampled at the next one; with --curriculum c the attempt's
    alpha is base * (1 - c (n-1-k)/(n-1));
  - every attempt has the same number of policy steps (warmup after auto-resets);
  - done (terminated) fires only at meta-episode ends;
  - the noise changes only cube points, with residual std = alpha;
  - with --fixed_noise: the residual on each cube point equals alpha * its vertex's held eps, the eps table is constant
    within a meta-episode and redrawn at the next one;
  - with --teacher_obs: the obs has a finite teacher_pcd_emb (clean cloud, with either base cloud).

  ./uwlab.sh -p scripts/eval/check_meta_episodes.py --num_envs 16 --headless
"""

import argparse
import os
import sys

from uwlab.utils.paths import setup_third_party_paths

setup_third_party_paths()

from isaaclab.app import AppLauncher  # noqa: E402

_UWLAB_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_RFS_DIR = os.path.join(_UWLAB_DIR, "scripts", "reinforcement_learning", "sb3", "rfs")
sys.path.insert(0, _RFS_DIR)

parser = argparse.ArgumentParser()
parser.add_argument("--eval_cfg", default="configs/eval/cube_grasp_rfs_joint_abs.yaml")
parser.add_argument("--rfs_cfg", default="configs/rl/arm_rfs_joint_recurrent_cfg.yaml")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--meta_episodes", type=int, default=3)
parser.add_argument("--steps", type=int, default=0, help="default: 1.2 meta-episodes")
parser.add_argument("--curriculum", type=float, default=0.5)
parser.add_argument("--per_episode", action="store_true", default=False)
parser.add_argument("--base_clean_pc", action="store_true", default=False)
parser.add_argument("--fixed_noise", action="store_true", default=False)
parser.add_argument("--teacher_obs", action="store_true", default=False)
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
app = AppLauncher(args_cli).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
import uwlab_tasks  # noqa: E402,F401
from uwlab_tasks.manager_based.manipulation.grasp.config.franka_leap.grasp_franka_leap import (  # noqa: E402
    RL_MODE, parse_franka_leap_env_cfg)

from meta_episode import MetaEpisodeManager  # noqa: E402
from wrapper import RFSWrapper, parse_dims  # noqa: E402


def main():
    eval_cfg = yaml.safe_load(open(os.path.join(_UWLAB_DIR, args_cli.eval_cfg)))
    cfg = yaml.safe_load(open(os.path.join(_UWLAB_DIR, args_cli.rfs_cfg)))
    ppo_cfg, rfs_cfg = cfg["ppo"], cfg["rfs"]
    env_cfg = parse_franka_leap_env_cfg(eval_cfg["task_id"], run_mode=RL_MODE, device="cuda:0", num_envs=args_cli.num_envs)
    env_cfg.episode_length_s += rfs_cfg.get("num_warmup_steps", 0) * env_cfg.decimation * env_cfg.sim.dt  # as train.py
    env = gym.make(eval_cfg["task_id"], cfg=env_cfg)
    rfs = RFSWrapper.from_cfg(env, diffusion_path=os.path.join(_UWLAB_DIR, eval_cfg["diffusion_path"]), rfs_cfg=rfs_cfg,
                              gamma=ppo_cfg["gamma"], noise_dims=parse_dims(rfs_cfg["noise_dims"]),
                              residual_dims=parse_dims(rfs_cfg["residual_dims"]), asymmetric_ac=True)
    isaac = env.unwrapped
    meta = MetaEpisodeManager(isaac, n_episodes=args_cli.meta_episodes, alpha_range=(0.0, 1.0),
                              per_episode_alpha=args_cli.per_episode, fixed_noise=args_cli.fixed_noise)
    rfs.attach_meta(meta, base_clean_pc=args_cli.base_clean_pc, teacher_obs=args_cli.teacher_obs)
    meta.set_curriculum(args_cli.curriculum)
    obj = isaac.scene["grasp_object"]
    origins = isaac.scene.env_origins
    N, dev = isaac.num_envs, isaac.device
    ep_len = int(isaac.max_episode_length)
    steps = args_cli.steps or int(1.2 * args_cli.meta_episodes * ep_len)

    table = isaac.scene["table_block"]

    def phys():
        return dict(table_z=(table.data.root_pos_w[:, 2] - origins[:, 2]).clone(),
                    mass=obj.root_physx_view.get_masses()[:, 0].clone(),
                    fric=obj.root_physx_view.get_material_properties()[:, 0, :2].clone())

    print(f"[check] pinned table: {meta.pinned_table}; pinned physics terms: {meta.pinned_physics}", flush=True)
    obs, _ = rfs.reset()
    assert set(obs["policy"]) >= {"meta_ep_onehot", "meta_inner_reset", "meta_alpha"}
    print(f"[check] after reset: inner_idx={meta.inner_idx[:4].tolist()} alpha={meta.alpha[:4].tolist()} "
          f"inner_reset flag in obs={obs['policy']['meta_inner_reset'][:4, 0].tolist()}", flush=True)
    starts = [dict(t=0, idx=meta.inner_idx.clone(), xy=(obj.data.root_pos_w[:, :2] - origins[:, :2]).clone(), pin=(meta.pose[:, :2] - origins[:, :2]).clone(),
                   alpha=meta.alpha.clone(), base=meta.base_alpha.clone(), done=torch.zeros(N, dtype=torch.bool, device=dev), **phys())]
    noise_checks = []
    ok_base = [True]
    eps_snaps = []  # (meta-episode count, eps table) at noise checks (fixed noise)
    n_meta = 0
    for t in range(steps):
        act = torch.cat([torch.zeros(N, rfs.n_residual_flat, device=dev),
                         torch.randn(N, rfs.n_noise * rfs.policy_horizon, device=dev)], 1)
        alpha_before = meta.alpha.clone()
        obs, _, term, trunc, _ = rfs.step(act)
        reset = rfs.last_inner_reset
        if not bool(reset.any()):
            assert torch.equal(alpha_before, meta.alpha), "alpha changed without a reset"
        else:
            assert bool(reset.all()), "envs are expected to reset in lockstep"
            starts.append(dict(t=t + 1, idx=meta.inner_idx.clone(), xy=(obj.data.root_pos_w[:, :2] - origins[:, :2]).clone(), pin=(meta.pose[:, :2] - origins[:, :2]).clone(),
                               alpha=meta.alpha.clone(), base=meta.base_alpha.clone(), done=term.clone(), **phys()))
            assert float(obs["policy"]["meta_inner_reset"].min()) == 1.0, "inner_reset flag missing after reset"
            n_meta += int(bool((meta.inner_idx == 0).all()))
        if t % 50 == 7 and meta.noise.last_clean is not None:
            c, nz, m = meta.noise.last_clean, meta.noise.last_noisy, meta.noise.last_objmask
            a = meta.alpha.view(-1, 1, 1)
            non_cube_max = (nz - c).abs().masked_select(~m[:, None, :]).max().item()
            resid = (nz - (1 - a) * c)  # = a * eps on cube points
            ratios = [(resid[i][:, m[i]].std() / meta.alpha[i]).item() for i in range(N) if meta.alpha[i] > 0.05]
            noise_checks.append((t, non_cube_max, min(ratios), max(ratios), int(m.sum(1).float().mean())))
            seg = rfs.last_obs["policy"]["seg_pc"]
            base_dev = (seg - (c if args_cli.base_clean_pc else nz)).abs().max().item()
            meta_keys = {k: tuple(obs["policy"][k].shape) for k in ("meta_proprio", "meta_prev_action", "meta_prev_reward")}
            print(f"  [t={t}] base-policy cloud = {'clean' if args_cli.base_clean_pc else 'noisy'} cloud: max dev {base_dev:.1e}; "
                  f"meta memory keys {meta_keys}; prev_reward[:3]={obs['policy']['meta_prev_reward'][:3, 0].tolist()}", flush=True)
            if base_dev > 0:
                ok_base[0] = False
            if args_cli.fixed_noise:
                idx = meta.noise.sampler.last_object_index
                held = meta.noise.eps.gather(1, idx.clamp(min=0).unsqueeze(-1).expand(-1, -1, 3)).permute(0, 2, 1)
                err = max(((resid[i] - meta.alpha[i] * held[i])[:, m[i]]).abs().max().item() for i in range(N))
                eps_snaps.append((n_meta, meta.noise.eps.clone()))
                print(f"  [t={t}] fixed noise: max |residual - alpha * held vertex eps| on cube points = {err:.1e}; "
                      f"meta-episode #{n_meta}; {meta.noise.eps.shape[1]} object vertices", flush=True)
                if err > 1e-4:
                    ok_base[0] = False
                    print("   FAIL: cube residual is not alpha * held vertex eps")
            if args_cli.teacher_obs:
                te, ae = obs["policy"]["teacher_pcd_emb"], obs["policy"]["actor_pcd_emb"]
                hi, lo = meta.alpha > 0.5, meta.alpha < 0.05
                d = (te - ae).norm(dim=1) / ae.norm(dim=1)
                print(f"  [t={t}] teacher_pcd_emb {tuple(te.shape)} finite={bool(torch.isfinite(te).all())}; "
                      f"|teacher - actor| / |actor|: alpha<0.05 {d[lo].mean().item() if lo.any() else float('nan'):.3f}, "
                      f"alpha>0.5 {d[hi].mean().item() if hi.any() else float('nan'):.3f}", flush=True)
                if not bool(torch.isfinite(te).all()):
                    ok_base[0] = False

    print(f"[check] episode length {ep_len} env steps; {len(starts)} episode starts at steps {[s['t'] for s in starts]}")
    ok = True
    for k, s in enumerate(starts):
        same_as_first = None
        first = max(j for j in range(k + 1) if bool((starts[j]["idx"] == 0).all()))
        # attempt 1 is observed after the 20 warmup steps (cube may settle a little); later attempts right at reset,
        # so compare the observed reset position with the pinned pose, and the pinned pose with the meta-start one
        dxy = max((s["xy"] - s["pin"]).norm(dim=1).max().item() if k > 0 else 0.0,
                  (s["pin"] - starts[first]["pin"]).norm(dim=1).max().item())
        dalpha = (s["base"] - starts[first]["base"]).abs().max().item()
        k_att = s["idx"].float()
        n_att = args_cli.meta_episodes
        want = s["base"] * (1 - args_cli.curriculum * (n_att - 1 - k_att) / max(n_att - 1, 1))
        dcur = (s["alpha"] - want).abs().max().item()
        print(f"  start {k}: step {s['t']:4d}  attempt {int(s['idx'][0]) + 1}  done={bool(s['done'].any())}  "
              f"max |reset xy - pinned meta-start xy| = {dxy * 100:.2f} cm  max |base alpha - meta-start| = {dalpha:.3g}  |alpha - curriculum| = {dcur:.1e}  "
              f"alpha[:3]={[round(x, 3) for x in s['alpha'][:3].tolist()]}")
        dphys = {key: (s[key] - starts[first][key]).abs().max().item() for key in ("table_z", "mass", "fric")}
        print(f"           table z[:3]={[round(x, 4) for x in s['table_z'][:3].tolist()]}  mass[:3]="
              f"{[round(x, 3) for x in s['mass'][:3].tolist()]}  fric[:3]={[round(x, 3) for x in s['fric'][:3, 0].tolist()]}  "
              f"max |table z, mass, fric - meta-start| = {dphys['table_z']:.1e}, {dphys['mass']:.1e}, {dphys['fric']:.1e}")
        if max(dphys.values()) > 1e-6:
            print("   FAIL: table height / mass / friction changed within the meta-episode"); ok = False
        if dcur > 1e-6:
            print("   FAIL: attempt alpha does not follow the curriculum"); ok = False
        if k > 0:
            new_meta = bool((s["idx"] == 0).all())
            if bool(s["done"].all()) != new_meta or bool(s["done"].any()) != new_meta:
                print("   FAIL: done should fire exactly at meta-episode starts"); ok = False
            if not new_meta and (dxy > 0.01 or (dalpha > 0 and not args_cli.per_episode)):
                print("   FAIL: pose/alpha not pinned within the meta-episode"); ok = False
            if args_cli.per_episode and torch.equal(s["base"], starts[k - 1]["base"]):
                print("   FAIL: per-episode noise not resampled"); ok = False
            if new_meta:
                prev = starts[k - 1]
                moved = (s["xy"] - prev["xy"]).norm(dim=1).min().item()
                if moved < 1e-4 or torch.equal(s["base"], prev["base"]):
                    print("   FAIL: new meta-episode did not resample pose/alpha"); ok = False
                for key in ("table_z", "mass", "fric"):
                    frac = ((s[key] - prev[key]).abs().reshape(N, -1).amax(1) > 1e-6).float().mean().item()
                    print(f"           new meta-episode: {key} redrawn in {frac:.0%} of envs")
                    if frac < 0.5:
                        print(f"   FAIL: {key} not redrawn at the new meta-episode"); ok = False
    lens = [b["t"] - a["t"] for a, b in zip(starts[:-1], starts[1:])]
    print(f"  attempt lengths (policy steps): {lens}")
    if len(set(lens)) != 1:
        print("   FAIL: attempts have different lengths"); ok = False
    for t, ncm, rlo, rhi, ncube in noise_checks:
        print(f"  noise @ step {t}: max |change| on non-cube points = {ncm:.2e}; cube residual std / alpha in "
              f"[{rlo:.3f}, {rhi:.3f}]; ~{ncube} cube points")
        tol = 0.3 if args_cli.fixed_noise else 0.2  # fixed eps: one table per env, so the per-env ratio spreads more
        if ncm > 0 or rlo < 1 - tol or rhi > 1 + tol:
            ok = False
    if args_cli.fixed_noise:
        same = [torch.equal(a[1], b[1]) for a, b in zip(eps_snaps[:-1], eps_snaps[1:]) if a[0] == b[0]]
        diff = [not torch.equal(a[1], b[1]) for a, b in zip(eps_snaps[:-1], eps_snaps[1:]) if a[0] != b[0]]
        print(f"  fixed noise: eps table constant within a meta-episode {sum(same)}/{len(same)}, "
              f"redrawn across meta-episodes {sum(diff)}/{len(diff)}")
        if not all(same) or not all(diff) or not diff:
            print("   FAIL: eps not held per meta-episode"); ok = False
    if not ok_base[0]:
        print("   FAIL: the CFM input cloud is not the expected (clean/noisy) one"); ok = False
    print("[check] PASS" if ok else "[check] FAIL", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    app.close()
