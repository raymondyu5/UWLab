"""How well does the released Play2Perfect play policy do when its hand is confined to a synergy subspace?

Runs the checkpoint once unmodified (logging its hand actions), then once per basis with the policy's
hand actions (canonical action columns 7:29, normalized units) projected onto offset + span(basis)
before env.step. Arm actions are untouched. The offset is the expert's mean hand action.

Bases: hand-designed synergies (first k of utils/eigengrasps.SYNERGY_ORDER), the 14-dim anatomical
constraint (PIP/DIP coupled, finger abduction fixed), and PCA of the expert's own hand actions
(a reference: the best linear subspace of that size for this policy, not a realistic one).

Metrics are rates over the whole rollout (not biased by unfinished episodes): goals and falls per
600 policy steps (one nominal episode), plus mean goals of the episodes that ended. "leader" is the
last SAPG block (exploration coefficient 0). --eval_tol pins the goal tolerance (default 0.01).

Example (local):
  ./uwlab.sh -p scripts/reinforcement_learning/rl_games_sapg/eigengrasp_projection_eval.py --headless \
    --checkpoint ~/research/play2perfect_ref/pretrained/play/model.pth --steps 1500 \
    env.scene.num_envs=1536 agent.params.config.expl_coef_block_size=256
"""

import argparse
import json
import math
import os
import sys
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="UW-KukaSharpa-Play2Perfect-Play-Direct-v0")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--steps", type=int, default=1500, help="policy steps per configuration")
parser.add_argument("--stochastic", action="store_true", help="sample actions (default: deterministic mean)")
parser.add_argument("--synergy_ks", type=int, nargs="*", default=[2, 3, 4, 5, 6, 8])
parser.add_argument("--pca_ks", type=int, nargs="*", default=[3, 5, 8, 14])
parser.add_argument("--eval_tol", type=float, default=0.01, help="pinned goal tolerance (env eval_success_tolerance); <0 keeps the curriculum")
parser.add_argument("--out_dir", type=str, default="logs/eigengrasp_projection")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401
import uwlab_tasks  # noqa: F401
from uwlab_rl.rl_games_sapg.glue import EnvStatsAlgoObserver, MultiObserver, register_rlgames_env
from uwlab_rl.rl_games_sapg.torch_runner import Runner
from uwlab_tasks.direct.play2perfect_kuka.utils import eigengrasps as eg
from uwlab_tasks.utils.hydra import hydra_task_config

HAND = slice(7, 29)


def rollout(player, env, steps, deterministic, project=None, log_hand=False, log_every=5):
    """Run all envs for ``steps`` policy steps from a fresh reset. Returns metrics (+ logged hand actions)."""
    u = env.unwrapped
    player.reset()
    obs = player.env_reset(player.env)
    n = u.num_envs
    nblk = n // 6
    leader = torch.zeros(n, dtype=torch.bool, device=u.device)
    leader[-nblk:] = True
    goals = torch.zeros(n, device=u.device)
    falls = torch.zeros(n, device=u.device)
    ep_succ, ep_leader = [], []
    hand_log, resid_sq, hand_sq = [], 0.0, 0.0
    for t in range(steps):
        act = player.get_action(obs, is_deterministic=deterministic)
        if log_hand and t % log_every == 0:
            hand_log.append(act[:, HAND].clamp(-1, 1).float().cpu())
        if project is not None:
            a = act[:, HAND].clamp(-1, 1)
            p = project(a)
            resid_sq += (a - p).pow(2).sum().item()
            hand_sq += a.pow(2).sum().item()
            act = act.clone()
            act[:, HAND] = p
        obs, rew, done, info = player.env_step(player.env, act)
        goals += u._is_success.float()
        falls += u._termination_reasons["fall"].float()
        d = done.to(u.device).bool()
        if d.any():
            ids = d.nonzero(as_tuple=False).squeeze(-1)
            if player.is_rnn:
                for s in player.states:
                    s[:, ids, :] = 0.0
            ep_succ.append(u._prev_episode_successes[ids].float().cpu())
            ep_leader.append(leader[ids].cpu())
    per = 600.0 / steps
    ep = torch.cat(ep_succ) if ep_succ else torch.zeros(0)
    epl = torch.cat(ep_leader) if ep_leader else torch.zeros(0, dtype=torch.bool)
    m = {
        "goals_per_600": (goals.mean() * per).item(),
        "goals_per_600_leader": (goals[leader].mean() * per).item(),
        "falls_per_600": (falls.mean() * per).item(),
        "falls_per_600_leader": (falls[leader].mean() * per).item(),
        "episodes_ended": int(ep.numel()),
        "mean_goals_ended_episodes": ep.mean().item() if ep.numel() else float("nan"),
        "mean_goals_ended_episodes_leader": ep[epl].mean().item() if epl.any() else float("nan"),
        "all50_frac_ended_episodes": (ep >= 50).float().mean().item() if ep.numel() else float("nan"),
    }
    if project is not None:
        m["proj_resid_rms"] = math.sqrt(resid_sq / max(hand_sq, 1e-9))  # ||a - Pa|| / ||a|| over the rollout
    return m, (torch.cat(hand_log) if log_hand else None)


@hydra_task_config(args_cli.task, "rl_games_sapg_cfg_entry_point")
def main(env_cfg, agent_cfg):
    cfgp = agent_cfg["params"]["config"]
    cfgp["num_actors"] = env_cfg.scene.num_envs
    cfgp["full_experiment_name"] = "0_eigengrasp_eval"
    cfgp["train_dir"] = "/tmp/eigengrasp_eval"
    if args_cli.eval_tol >= 0:
        env_cfg.termination.eval_success_tolerance = args_cli.eval_tol
    out_dir = os.path.join(args_cli.out_dir, time.strftime("%Y-%m-%d_%H-%M-%S"))
    os.makedirs(out_dir, exist_ok=True)

    env = gym.make(args_cli.task, cfg=env_cfg)
    register_rlgames_env(env, rl_device=cfgp["device"], clip_obs=float(agent_cfg["params"]["env"].get("clip_observations", math.inf)),
                         clip_actions=float(agent_cfg["params"]["env"].get("clip_actions", math.inf)))
    runner = Runner(MultiObserver([EnvStatsAlgoObserver()]))
    runner.load(agent_cfg)
    player = runner.create_player()
    player.restore(args_cli.checkpoint)
    player.has_batch_dimension = True
    u = env.unwrapped
    det = not args_cli.stochastic

    lo = u._joint_lower_canon[HAND].float()
    hi = u._joint_upper_canon[HAND].float()
    print("[eg] hand limits (canonical):", [(n, round(a, 3), round(b, 3)) for n, a, b in zip(eg.HAND_JOINTS, lo.tolist(), hi.tolist())], flush=True)

    results = {"args": vars(args_cli), "hydra": hydra_args, "num_envs": u.num_envs}

    def run(name, project=None, log_hand=False):
        t0 = time.time()
        m, hand = rollout(player, env, args_cli.steps, det, project=project, log_hand=log_hand)
        m["wall_s"] = round(time.time() - t0, 1)
        results[name] = m
        print(f"[eg] {name}: " + " ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in m.items()), flush=True)
        with open(os.path.join(out_dir, "results.json"), "w") as f:
            json.dump(results, f, indent=1)
        return hand

    hand = run("baseline", log_hand=True).to(u.device)
    offset = hand.mean(0)
    centered = hand - offset
    _, svals, vh = torch.linalg.svd(centered, full_matrices=False)
    var = svals.pow(2) / svals.pow(2).sum()
    results["expert_hand_offset"] = dict(zip(eg.HAND_JOINTS, offset.tolist()))
    results["expert_pca_cum_var"] = torch.cumsum(var, 0).tolist()
    print("[eg] expert hand PCA cumulative variance:", [round(v, 3) for v in results["expert_pca_cum_var"]], flush=True)

    bases = {}
    for k in args_cli.synergy_ks:
        bases[f"synergy_k{k}"] = eg.to_action_basis(eg.synergy_directions(k), lo, hi)
    bases["anatomical_14"] = eg.to_action_basis(eg.anatomical_directions(), lo, hi)
    for k in args_cli.pca_ks:
        bases[f"expert_pca_k{k}"] = vh[:k].T.contiguous()

    # Fraction of the expert's hand-action variance (about its mean) inside each basis: offline measure.
    tot = centered.pow(2).sum()
    results["expert_var_in_basis"] = {n: ((centered @ b).pow(2).sum() / tot).item() for n, b in bases.items()}
    print("[eg] expert variance inside each basis:", {n: round(v, 3) for n, v in results["expert_var_in_basis"].items()}, flush=True)
    torch.save({"offset": offset.cpu(), "bases": {n: b.cpu() for n, b in bases.items()}, "lo": lo.cpu(), "hi": hi.cpu(),
                "joints": eg.HAND_JOINTS}, os.path.join(out_dir, "bases.pt"))

    for name, b in bases.items():
        run(name, project=lambda a, b=b: eg.project_hand_actions(a, b, offset))
    run("baseline_repeat")
    print(f"[eg] wrote {out_dir}/results.json", flush=True)
    env.close()


main()
simulation_app.close()
