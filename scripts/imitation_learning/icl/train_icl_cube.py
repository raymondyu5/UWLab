"""Episodic in-context learning on the Franka-LEAP cube grasp task, with the CFM point-cloud BC policy as the expert.

Port of ManiSkill's icl_episodic.py (docs: docs/claude/implementations/icl-cube.md). The hidden task variable is the cube's xy position (fixed
across the k+1 episodes of a task). The student only sees proprioception (arm + hand joint positions, previous action, time) - no cube, no point
cloud. After each episode it gets privileged feedback relating the cube to the gripper; its context for the next episode is the previous episodes'
(state, action) steps plus these feedback tokens. The expert (CFM policy, sees the point cloud and so the cube) labels every state the student
visits (DAgger). Episodes are "terminated" at the first success (cube lifted): later steps are masked out of the loss/context/feedback.

Each DAgger iteration: sample N cube positions; roll out the student for k episodes with growing context (iteration 0 and a fraction of later
episodes are driven by an expert that is told the cube is at the default position, so the context holds realistic failures); roll out the expert
(true cube) for one episode; label all visited states with the expert's action; the expert episode is paired with every context size h = 0..k.
Evaluation: fresh fixed cube positions, student only, k+1 episodes; controls with shuffled / no feedback / no context.

Usage (inside the container):
    ./uwlab.sh -p scripts/imitation_learning/icl/train_icl_cube.py --exp_name icl_cube --headless
    ./uwlab.sh -p scripts/imitation_learning/icl/train_icl_cube.py --refs_only --headless   # expert reference levels only
"""
import argparse
import json
from collections import deque
import os
import sys
import time

from uwlab.utils.paths import setup_third_party_paths

setup_third_party_paths()

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="ICL student on the cube grasp task.")
parser.add_argument("--task_id", type=str, default="UW-FrankaLeap-GraspCube-JointAbs-v0")
parser.add_argument("--expert", type=str,
                    default="logs/bc_cfm_pcd_cube_base70_retry40_0508_absjoint_h16_hist4_extnoise_fast", help="CFM (base diffusion) checkpoint dir")
parser.add_argument("--rfs_checkpoint", type=str, default="",
                    help="SB3 PPO .zip of an RFS (noise+residual) policy on top of --expert (the base diffusion dir). If set, the expert is the RFS policy "
                         "queried every step; if empty, the plain CFM policy.")
parser.add_argument("--rfs_cfg", type=str, default="configs/rl/arm_rfs_joint_cfg.yaml")
parser.add_argument("--exp_name", type=str, default="icl_cube")
parser.add_argument("--out_dir", type=str, default="")
parser.add_argument("--num_envs", type=int, default=128, help="tasks (cube positions) per iteration / evaluation")
parser.add_argument("--k", type=int, default=2, help="student episodes per task: context sizes h = 0..k")
parser.add_argument("--num_iterations", type=int, default=30)
parser.add_argument("--cube_range", type=float, default=0.2, help="cube xy ~ U(-r, r) around the default spawn (the env's own range)")
parser.add_argument("--feedback", type=str, default="init_cube", choices=["init_cube", "final_cube", "success"],
                    help="init_cube: [initial cube - final gripper, final gripper] (3+3); final_cube: same with the final cube position; "
                         "success: 0/1 flag")
parser.add_argument("--ctx_stride", type=int, default=8, help="context tokens: every ctx_stride-th step of a past episode")
parser.add_argument("--d_model", type=int, default=128)
parser.add_argument("--n_layers", type=int, default=2)
parser.add_argument("--grad_steps", type=int, default=2000)
parser.add_argument("--batch_size", type=int, default=256)
parser.add_argument("--lr", type=float, default=3e-4)
parser.add_argument("--prior_expert_frac", type=float, default=0.25,
                    help="fraction of student-episode slots (after iteration 0) driven by an expert told the default cube position")
parser.add_argument("--num_inference_steps", type=int, default=None, help="override the expert's CFM ODE steps (speed)")
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--eval_seed", type=int, default=12345)
parser.add_argument("--refs_only", action="store_true", help="only measure the expert reference levels, then exit")
parser.add_argument("--debug_checks", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

import uwlab_tasks  # noqa: F401  registers gym envs
import numpy as np
import yaml
from isaaclab_rl.sb3 import Sb3VecEnvWrapper
from stable_baselines3 import PPO

from uwlab.eval.bc_obs_formatter import BCObsFormatter
from uwlab.policy.cfm_loading import load_cfm_policy_dir
from uwlab.policy.icl_policy import ICLPolicy
from uwlab_tasks.manager_based.manipulation.grasp.config.franka_leap.grasp_franka_leap import EVAL_MODE, RL_MODE, parse_franka_leap_env_cfg
from uwlab_tasks.manager_based.manipulation.grasp.config.franka_leap.tasks.cube import CUBE_SPAWN_POS

_RFS_DIR = os.path.join(os.getcwd(), "scripts/reinforcement_learning/sb3/rfs")
if _RFS_DIR not in sys.path:
    sys.path.insert(0, _RFS_DIR)
from asymmetric_policy import AsymmetricActorCriticPolicy, resolve_asymmetric_ac  # noqa: E402
from wrapper import RFSWrapper  # noqa: E402

DEFAULT_XY = (CUBE_SPAWN_POS[0], CUBE_SPAWN_POS[1])
PRIOR_RADIUS = 0.06  # point-cloud points within this distance of the cube centre are treated as cube points when faking the default position
device = torch.device("cuda:0")
N, K = args.num_envs, args.k

torch.manual_seed(args.seed)

# ---------------------------------------------------------------- env + expert
USE_RFS = bool(args.rfs_checkpoint)
env_cfg = parse_franka_leap_env_cfg(args.task_id, run_mode=RL_MODE if USE_RFS else EVAL_MODE, device=str(device), num_envs=N)
env_cfg.seed = args.seed
if not USE_RFS:
    env_cfg.scene.train_camera = None
env_cfg.scene.fixed_camera = None
for ev in ("reset_camera", "reset_fixed_camera"):
    if hasattr(env_cfg.events, ev):
        setattr(env_cfg.events, ev, None)
env = gym.make(args.task_id, cfg=env_cfg)
isaac_env = env.unwrapped
A = isaac_env.action_manager.total_action_dim
obj = isaac_env.scene["grasp_object"]
warmup_act = isaac_env.cfg.warmup_action(isaac_env)

if USE_RFS:
    rfs_yaml = yaml.safe_load(open(args.rfs_cfg))
    rfs_c, ppo_c = rfs_yaml["rfs"], rfs_yaml["ppo"]
    assert rfs_c["residual_step"] == 1 and rfs_c["finger_smooth_alpha"] >= 1.0 and not rfs_c["clip_actions"]  # the stateless per-step path below
    noise_dims = tuple(int(x) for x in str(rfs_c["noise_dims"]).split(":"))
    resid_dims = tuple(int(x) for x in str(rfs_c["residual_dims"]).split(":"))
    ac = resolve_asymmetric_ac(False, rfs_c, args.rfs_checkpoint)
    assert ac, "expert path assumes an asymmetric actor/critic RFS checkpoint"
    rfs_env = RFSWrapper(env, diffusion_path=args.expert, residual_step=1, noise_dims=noise_dims, residual_dims=resid_dims,
                         residual_scale=rfs_c["residual_scale"], clip_actions=False, finger_smooth_alpha=1.0,
                         finger_start_dim=rfs_c.get("finger_start_dim", 6), num_warmup_steps=0, asymmetric_ac=True, gamma=float(ppo_c["gamma"]))
    ppo = PPO.load(args.rfs_checkpoint, env=Sb3VecEnvWrapper(rfs_env), custom_objects={"policy_class": AsymmetricActorCriticPolicy}, print_system_info=False)
    expert, formatter = rfs_env.policy, rfs_env.formatter
    WARMUP = int(rfs_c.get("num_warmup_steps", 0))
    image_key = list(rfs_env.formatter.image_keys)[0]
    print(f"[icl] RFS expert: base={args.expert} ckpt={args.rfs_checkpoint} warmup={WARMUP}", flush=True)
else:
    expert, train_cfg = load_cfm_policy_dir(args.expert, device, args.num_inference_steps)
    ds_cfg = train_cfg["dataset"]
    image_key = list(ds_cfg["image_keys"])[0]
    formatter = BCObsFormatter(list(ds_cfg["obs_keys"]), list(ds_cfg["image_keys"]), int(ds_cfg["downsample_points"]), device,
                               n_obs_steps=int(train_cfg["n_obs_steps"]), action_dim=expert.action_dim if expert.use_action_history else 0)
    WARMUP = 0
if USE_RFS:
    env.reset()
    for _ in range(WARMUP):
        env.step(warmup_act)
    T = int(isaac_env.max_episode_length - isaac_env.episode_length_buf[0].item())  # controlled steps per episode (after the warmup)
else:
    T = isaac_env.max_episode_length - isaac_env.cfg.num_warmup_steps
print(f"[icl] T={T} action_dim={A}", flush=True)

S = 2 * A + 1  # student obs: joint positions (arm + hand = A), previous action (A), time fraction
Y = 1 if args.feedback == "success" else 6
ctx_idx = torch.arange(args.ctx_stride - 1, T, args.ctx_stride, device=device)
if ctx_idx[-1] != T - 1:
    ctx_idx = torch.cat([ctx_idx, torch.tensor([T - 1], device=device)])
Tc = len(ctx_idx)


# ---------------------------------------------------------------- task: hidden cube xy
def sample_tasks(n, gen=None):
    """(n, 2) cube xy in the env frame, uniform around the default spawn."""
    d = (torch.rand(n, 2, generator=gen) * 2 - 1) * args.cube_range
    return (d + torch.tensor(DEFAULT_XY)).to(device)


def cube_pos():
    return obj.data.root_pos_w - isaac_env.scene.env_origins


def start_episode(task_xy):
    """Reset every env, move the cube to task_xy (keeping its z / orientation), return the fresh policy obs."""
    env.reset()
    for _ in range(WARMUP):
        env.step(warmup_act)
    pos = obj.data.root_pos_w.clone()
    pos[:, :2] = isaac_env.scene.env_origins[:, :2] + task_xy
    ids = torch.arange(N, device=device)
    obj.write_root_pose_to_sim(torch.cat([pos, obj.data.root_quat_w], -1), env_ids=ids)
    obj.write_root_velocity_to_sim(torch.zeros(N, 6, device=device), env_ids=ids)
    pobs = isaac_env.observation_manager.compute()["policy"]
    if USE_RFS:
        expert_begin(pobs)
    else:
        formatter.reset()
    return pobs


def fake_raw(pcd, c):
    """Raw point cloud (B,3,P) with the cube points moved to the default cube position."""
    near = ((pcd - c[:, :, None]).norm(dim=1) < PRIOR_RADIUS)[:, None]
    delta = torch.cat([torch.tensor(DEFAULT_XY, device=device)[None] - c[:, :2], torch.zeros(c.shape[0], 1, device=device)], -1)
    return pcd + near * delta[:, :, None]


# RFS expert: PPO (noise + residual) on top of the CFM policy, queried every step; replicates RFSWrapper.reset_to_spawn/step bookkeeping
# (obs history, past actions, one-step-lagged point-cloud embedding) for two streams: the true cube and the cube faked at the default position.
_emb, _emb_new = {}, {}


def expert_begin(pobs):
    formatter.reset()
    rfs_env._ppo_history_buf = None
    rfs_env._ppo_past_action_buf = None
    rfs_env._update_ppo_history(pobs)
    rfs_env._ppo_past_action_buf = deque([torch.zeros(N, A, device=device) for _ in range(rfs_env._ppo_n_obs_steps - 1)],
                                         maxlen=rfs_env._ppo_n_obs_steps - 1)
    rfs_env.last_obs = {"policy": pobs}
    _emb["true"] = rfs_env._compute_pcd_embedding()
    rfs_env.last_obs = {"policy": dict(pobs, **{image_key: fake_raw(pobs[image_key], pobs_cube_local())})}
    _emb["fake"] = rfs_env._compute_pcd_embedding()


def pobs_cube_local():
    return cube_pos()


def rfs_query(pobs, stream, od):
    rfs_env.last_pcd_embedding = _emb[stream]
    ppo_obs = {k: v.detach().cpu().float().numpy() for k, v in rfs_env._asymmetric_ppo_obs({"policy": pobs})["policy"].items()}
    ppo_a, _ = ppo.predict(ppo_obs, deterministic=False)
    out = torch.as_tensor(ppo_a, device=device).float().clamp(-3.0, 3.0)
    noise = torch.zeros(N, rfs_env.policy_horizon, A, device=device)
    noise[:, :, rfs_env.noise_slice] = out[:, rfs_env.n_residual_flat:].reshape(N, rfs_env.policy_horizon, rfs_env.n_noise)
    res = expert.predict_action(od, noise=noise)
    a = res["action_pred"][:, 0].clone()
    a[:, rfs_env.residual_slice] += out[:, :rfs_env.n_residual_flat] * rfs_env.residual_scale
    _emb_new[stream] = res["pcd_feat"].detach().clone()
    return a


def query(pobs, od, fake=False):
    if fake:
        od = fake_default_cube(od, cube_pos())
    if USE_RFS:
        return rfs_query(pobs, "fake" if fake else "true", od)
    return expert.predict_action(od)["action_pred"][:, 0]


def advance(pobs, a):
    """After env.step: push the executed action / new obs into the expert's histories."""
    formatter.update_action(a)
    if USE_RFS:
        rfs_env._update_ppo_history(pobs)
        rfs_env._update_ppo_past_actions(a)
        _emb.update(_emb_new)
        _emb_new.clear()


def student_obs(pobs, prev_a, t):
    q = torch.cat([pobs["arm_joint_pos"], pobs["hand_joint_pos"]], -1).float()
    return torch.cat([q, prev_a, torch.full((q.shape[0], 1), t / T, device=device)], -1)


def fake_default_cube(od, c):
    """Expert obs with the cube points moved to the default position (an expert 'told the default cube position')."""
    pcd = od[image_key]  # (B, 1, 3, P) env frame
    near = ((pcd - c[:, None, :, None]).norm(dim=2) < PRIOR_RADIUS)[:, :, None]  # (B,1,1,P)
    delta = torch.cat([torch.tensor(DEFAULT_XY, device=device)[None] - c[:, :2], torch.zeros(c.shape[0], 1, device=device)], -1)  # (B, 3)
    od2 = dict(od)
    od2[image_key] = pcd + near * delta[:, None, :, None]
    return od2


def make_feedback(kind, cube0, cube_f, ee_f, succ):
    if kind == "success":
        return succ.float()[:, None]
    c = cube0 if kind == "init_cube" else cube_f
    return torch.cat([c - ee_f, ee_f], -1)


@torch.no_grad()
def rollout(task_xy, mode, policy=None, ctx=None, ctx_mode="normal", prior_mask=None):
    """One episode on every task. mode: 'student' (envs with prior_mask are driven by the default-position expert instead) | 'expert' (true cube) |
    'prior_expert' (told the default position). ctx: dict(steps, y, n, valid) of previous episodes.
    Returns states (N,T,S), executed actions, expert labels, alive mask, feedback and success_once for this episode."""
    pobs = start_episode(task_xy)
    cube0 = cube_pos().clone()
    if args.debug_checks:
        near = ((pobs[image_key] - cube0[:, :, None]).norm(dim=1) < 0.04).sum(1).float().mean().item()
        print(f"[debug] cube target xy[0]={task_xy[0].tolist()} sim cube xy[0]={cube0[0, :2].tolist()} pcd points within 4 cm of cube: {near:.1f}", flush=True)
    use_student = mode == "student" and (prior_mask is None or not bool(prior_mask.all()))
    if use_student:
        n, cy = ctx["n"], ctx["y"]
        if ctx_mode == "shuf_y":
            cy = cy[torch.randperm(N, device=device)]
        elif ctx_mode == "no_y":
            cy = torch.zeros_like(cy)
        elif ctx_mode == "no_ctx":
            n = torch.zeros_like(n)
        memory, pad = policy.encode_context(ctx["steps"], cy, n, ctx["valid"])
    prev_a = warmup_act.clone()
    succ = torch.zeros(N, dtype=torch.bool, device=device)
    ee_f, cube_f = pobs["ee_pose"][:, :3].clone(), cube0.clone()
    xs, acts, labs, alive = [], [], [], []
    for t in range(T):
        od = formatter.format(pobs)
        lab = query(pobs, od)
        if mode == "expert":
            a = lab
        else:
            if mode == "prior_expert" or (prior_mask is not None and bool(prior_mask.any())):
                a_prior = query(pobs, od, fake=True)
            if mode == "prior_expert":
                a = a_prior
            else:
                s = student_obs(pobs, prev_a, t)
                a = policy.decode(s[:, None], memory, pad)[:, 0] if use_student else a_prior
                if prior_mask is not None and use_student:
                    a = torch.where(prior_mask[:, None], a_prior, a)
        xs.append(student_obs(pobs, prev_a, t))
        acts.append(a)
        labs.append(lab)
        alive.append(~succ)
        live = ~succ
        ee_f = torch.where(live[:, None], pobs["ee_pose"][:, :3], ee_f)
        cube_f = torch.where(live[:, None], cube_pos(), cube_f)
        succ = succ | torch.from_numpy(isaac_env.metrics.get_metrics()["is_success"]).to(device).bool()
        pobs = env.step(a)[0]["policy"]
        advance(pobs, a)
        prev_a = a
    alive = torch.stack(alive, 1)
    return dict(obs=torch.stack(xs, 1), act=torch.stack(acts, 1), lab=torch.stack(labs, 1), alive=alive,
                y=make_feedback(args.feedback, cube0, cube_f, ee_f, succ), success_once=succ, ep_len=alive.sum(1).float(),
                dist=(cube0[:, :2] - ee_f[:, :2]).norm(dim=1))


# ---------------------------------------------------------------- context
def new_ctx():
    return dict(steps=torch.zeros(N, K, Tc, S + A, device=device), y=torch.zeros(N, K, Y, device=device),
                valid=torch.zeros(N, K, Tc, dtype=torch.bool, device=device), n=torch.zeros(N, dtype=torch.long, device=device))


def add_to_ctx(ctx, ep):
    i = ctx["n"][0].item()
    ctx["steps"][:, i] = torch.cat([ep["obs"][:, ctx_idx], ep["act"][:, ctx_idx]], -1)
    ctx["valid"][:, i] = ep["alive"][:, ctx_idx]
    ctx["y"][:, i] = ep["y"]
    ctx["n"] += 1


def collect(policy, tasks, student_mode, ctx_mode="normal", frac_prior=0.0):
    """k student episodes with growing context (+ the final measured one in eval mode). student_mode: 'prior' | 'mixed' | 'eval'."""
    ctx = new_ctx()
    eps = []
    for e in range(K + (1 if student_mode == "eval" else 0)):
        if student_mode == "prior":
            ep = rollout(tasks, "prior_expert")
        else:
            pm = (torch.rand(N, device=device) < frac_prior) if student_mode == "mixed" and frac_prior > 0 else None
            ep = rollout(tasks, "student", policy, dict(ctx, n=torch.full_like(ctx["n"], e)), ctx_mode, pm)
        ep["ctx_n"] = e
        eps.append(ep)
        if e < K:
            add_to_ctx(ctx, ep)
    return eps, ctx


def summary(ep):
    return dict(success_once=ep["success_once"].float().mean().item(), ep_len=ep["ep_len"].mean().item(), dist=ep["dist"].mean().item())


# ---------------------------------------------------------------- run
out_dir = args.out_dir or os.path.join("logs", "icl", args.exp_name)
os.makedirs(out_dir, exist_ok=True)
with open(os.path.join(out_dir, "config.json"), "w") as f:
    json.dump(vars(args), f, indent=1, default=str)

eval_gen = torch.Generator().manual_seed(args.eval_seed + 1000)
eval_tasks = sample_tasks(N, eval_gen)

refs = {}
for name, mode in (("expert_true_cube", "expert"), ("expert_default_cube", "prior_expert")):
    t0 = time.time()
    refs[name] = summary(rollout(eval_tasks, mode))
    print(f"reference {name:20s} {refs[name]} ({time.time() - t0:.0f}s)", flush=True)
if args.refs_only:
    with open(os.path.join(out_dir, "refs.json"), "w") as f:
        json.dump(refs, f, indent=1)
    sys.stdout.flush()
    os._exit(0)

policy = ICLPolicy(S, A, Y, K, Tc, args.d_model, 4, args.n_layers, args.n_layers).to(device)
opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.num_iterations * args.grad_steps, eta_min=args.lr * 0.02)


def evaluate(ctx_mode="normal"):
    policy.eval()
    eps, _ = collect(policy, eval_tasks, "eval", ctx_mode)
    policy.train()
    return [dict(h=i, **summary(ep)) for i, ep in enumerate(eps)]


D = dict(q_obs=[], q_lab=[], q_alive=[], cs=[], cy=[], cv=[])
log = []
for it in range(args.num_iterations):
    t0 = time.time()
    tasks = sample_tasks(N)
    eps, ctx = collect(policy, tasks, "prior" if it == 0 else "mixed", frac_prior=args.prior_expert_frac)
    ex = rollout(tasks, "expert")
    D["q_obs"].append(torch.stack([e["obs"] for e in eps] + [ex["obs"]], 1))  # (N, k+1, T, S)
    D["q_lab"].append(torch.stack([e["lab"] for e in eps] + [ex["lab"]], 1))
    D["q_alive"].append(torch.stack([e["alive"] for e in eps] + [ex["alive"]], 1))
    D["cs"].append(ctx["steps"]), D["cy"].append(ctx["y"]), D["cv"].append(ctx["valid"])
    Q, L, QA = torch.cat(D["q_obs"]), torch.cat(D["q_lab"]), torch.cat(D["q_alive"])
    CS, CY, CV = torch.cat(D["cs"]), torch.cat(D["cy"]), torch.cat(D["cv"])
    if it == 0:
        policy.set_norm(Q.flatten(0, 1), L.flatten(0, 1), CY.flatten(0, 1))
    M = Q.shape[0]
    losses = []
    for _ in range(args.grad_steps):
        idx = torch.randint(0, M, (args.batch_size,), device=device)
        j = torch.randint(0, K + 1, (args.batch_size,), device=device)  # query episode: 0..k-1 student (own context), k expert (any context)
        h = torch.where(j == K, torch.randint(0, K + 1, (args.batch_size,), device=device), j)
        memory, pad = policy.encode_context(CS[idx], CY[idx], h, CV[idx])
        pred = policy.decode(Q[idx, j], memory, pad, normalized=True)
        m = QA[idx, j].float()
        loss = (((pred - policy.norm_a(L[idx, j])) ** 2).mean(-1) * m).sum() / m.sum().clamp_min(1.0)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item())
    ev = evaluate()
    row = dict(iteration=it, loss=sum(losses[-100:]) / 100, n_tasks=M, eval=ev, seconds=time.time() - t0,
               train_success=[summary(e)["success_once"] for e in eps], expert_success=summary(ex)["success_once"])
    log.append(row)
    print(f"it {it:2d} loss {row['loss']:.4f} tasks {M} | eval success_once by h: " + " ".join(f"{e['success_once']:.3f}" for e in ev)
          + " | dist cube-gripper: " + " ".join(f"{e['dist']:.3f}" for e in ev) + f" | {row['seconds']:.0f}s", flush=True)
    with open(os.path.join(out_dir, "metrics.jsonl"), "a") as f:
        f.write(json.dumps(row) + "\n")
    torch.save(policy.state_dict(), os.path.join(out_dir, "policy_latest.pt"))

controls = {"normal": log[-1]["eval"]}
for cm in ("shuf_y", "no_y", "no_ctx"):
    controls[cm] = evaluate(cm)
    print(f"control {cm:7s} success_once by h: " + " ".join(f"{e['success_once']:.3f}" for e in controls[cm]), flush=True)
torch.save(policy.state_dict(), os.path.join(out_dir, "policy_final.pt"))
with open(os.path.join(out_dir, "results.json"), "w") as f:
    json.dump(dict(refs=refs, controls=controls, final_eval=log[-1]["eval"]), f, indent=1)

fig, ax = plt.subplots(1, 1, figsize=(5, 4))
for cm, ev in controls.items():
    ax.plot([e["h"] for e in ev], [e["success_once"] for e in ev], marker="o", label=cm)
ax.axhline(refs["expert_true_cube"]["success_once"], color="k", ls="--", label="expert (true cube)")
ax.axhline(refs["expert_default_cube"]["success_once"], color="gray", ls=":", label="expert (default cube)")
ax.set_xlabel("h (previous episodes in context)")
ax.set_ylabel("success_once")
ax.set_ylim(0, 1)
ax.legend(fontsize=7)
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "icl_curve.png"), dpi=120)
sys.stdout.flush()
os._exit(0)
