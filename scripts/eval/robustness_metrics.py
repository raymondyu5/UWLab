"""
Episode metrics for eval_rfs_robustness.py, computed from per-step traces (no Isaac dependency).

Traces (arrays of shape (T, N), one column per episode, step t = before the t-th policy step):
  succ, grasped, contact, alive (bool); zrel (cube z above its rest height, m); d_palm (palm_lower -> cube, m);
  d_hand (T, N, 5): palm, fingertip, thumb_fingertip, fingertip_2, fingertip_3 -> cube (m);
  jump (cube xy displacement since the previous step, m); env_reset (bool, the env's episode counter went backwards).
  Episodes are "interrupted" (excluded) from the first env_reset or cube teleport on. A teleport is a cube that was
  at rest on the table for 3 steps (z < 2 cm, per-step xy motion < 1 cm) with the fingertips > 15 cm away and then
  moves > 5 cm in one step; a dropped cube bouncing ~10 cm on landing is not at rest, so it does not count.
  (Older traces only have the online `interrupted` flag, whose jump rule had those false positives; it is ignored.)

First-try definitions (all require success_ever):
  first_try        headline: first_try_reach and first_try_lift (one reach, no drop before the first success)
  first_try_reach  exactly one reach before the first success. A reach starts when the mean fingertip -> cube
                   distance < reach_near and ends when it is > reach_far while the cube is not lifted (the hand
                   backed off without the cube).
  first_try_lift   the cube was never dropped (lifted -> below lift_z) before the first success.
  first_try_touch  exactly one contact episode before the first success (gap >= contact_gap steps ends one).
"""

import numpy as np

# Reach signal: mean fingertip -> cube distance (d_hand[..., 1:]). Calibrated on cube RFS ckpt 150 (256 eps):
# start ~0.37 m, holding the cube ~0.06 m, first contact median 0.065 m (90th pct 0.087), failed reaches dip to
# ~0.08-0.13 m and back off to > 0.25 m. (palm_lower's origin is 0.11-0.15 m from a held cube, so it is not used.)
DEFAULTS = dict(reach_near=0.12, reach_far=0.20, lift_z=0.03, contact_gap=3)


def detect_interruptions(tr: dict, rest_steps=3) -> np.ndarray:
    T, N = tr["succ"].shape
    out = tr["env_reset"].copy() if "env_reset" in tr else np.zeros((T, N), bool)
    if "jump" not in tr or "d_hand" not in tr:
        return out
    j, z = tr["jump"], tr["zrel"]
    tip = tr["d_hand"][:, :, 1:].mean(-1)
    at_rest = (z < 0.02) & (j < 0.01)
    for t in range(rest_steps, T):
        settled = at_rest[t - rest_steps:t].all(0)
        out[t] |= settled & (j[t] > 0.05) & (tip[t - 1] > 0.15)
    return out


def episode_metrics(tr: dict, reach_near=None, reach_far=None, lift_z=None, contact_gap=None) -> dict:
    p = dict(DEFAULTS)
    for k, v in dict(reach_near=reach_near, reach_far=reach_far, lift_z=lift_z, contact_gap=contact_gap).items():
        if v is not None:
            p[k] = v
    T, N = tr["succ"].shape
    interrupted = detect_interruptions(tr)
    valid = tr["alive"] & ~np.cumsum(interrupted, 0).astype(bool)  # steps that count
    lifted = tr["zrel"] > p["lift_z"]
    d_reach = tr["d_hand"][:, :, 1:].mean(-1) if "d_hand" in tr else tr["d_palm"]

    out = {k: np.zeros(N, bool) for k in ("success", "success_ever", "grasped", "first_try", "first_try_reach", "first_try_lift",
                                          "first_try_touch", "interrupted")}
    for k in ("n_reach", "n_lift", "n_touch", "steps_to_success", "reach_at_success"):
        out[k] = np.zeros(N, np.int32)
    out["steps_to_success"][:] = -1
    for i in range(N):
        v = valid[:, i]
        n_valid = int(v.sum())
        out["interrupted"][i] = bool(interrupted[:, i].any())
        if n_valid == 0:
            continue
        s = tr["succ"][:n_valid, i]
        out["success"][i] = s[-1]
        out["success_ever"][i] = s.any()
        out["grasped"][i] = tr["grasped"][:n_valid, i].any()
        t_succ = int(np.argmax(s)) if s.any() else n_valid
        if s.any():
            out["steps_to_success"][i] = t_succ
        # reaches (hysteresis on palm distance; backing off only counts when the cube is not lifted)
        near, n_reach, reach_at = False, 0, 0
        for t in range(n_valid):
            d = d_reach[t, i]
            if not near and d < p["reach_near"]:
                near, n_reach = True, n_reach + 1
            elif near and d > p["reach_far"] and not lifted[t, i]:
                near = False
            if t == t_succ:
                reach_at = n_reach
        out["n_reach"][i] = n_reach
        out["reach_at_success"][i] = reach_at
        # lifts / drops
        l = lifted[:n_valid, i]
        rises = l[1:] & ~l[:-1]
        falls = ~l[1:] & l[:-1]
        out["n_lift"][i] = int(rises.sum() + l[0])
        dropped_before = falls[: max(0, t_succ - 1)].any() if s.any() else True
        # contact episodes
        c = tr["contact"][:n_valid, i]
        n_touch, touching, gap, touch_at = 0, False, p["contact_gap"], 0
        for t in range(n_valid):
            if c[t]:
                if not touching:
                    n_touch += 1
                touching, gap = True, 0
            else:
                gap += 1
                if gap >= p["contact_gap"]:
                    touching = False
            if t == t_succ:
                touch_at = n_touch
        out["n_touch"][i] = n_touch
        if s.any():
            out["first_try_reach"][i] = reach_at == 1
            out["first_try_lift"][i] = not dropped_before
            out["first_try_touch"][i] = touch_at == 1
    out["first_try"] = out["first_try_reach"] & out["first_try_lift"]
    return out


def summarize(ep: dict) -> dict:
    keep = ~ep["interrupted"]
    s = {"n_episodes": int(len(keep)), "n_interrupted": int((~keep).sum())}
    for k in ("success", "success_ever", "grasped", "first_try", "first_try_reach", "first_try_lift", "first_try_touch"):
        s[k] = float(ep[k][keep].mean()) if keep.any() else None
    for k in ("n_reach", "n_lift", "n_touch"):
        s[k] = float(ep[k][keep].mean()) if keep.any() else None
    ok = keep & (ep["steps_to_success"] >= 0)
    s["steps_to_success"] = float(ep["steps_to_success"][ok].mean()) if ok.any() else None
    n_succ = int((keep & ep["success_ever"]).sum())
    s["first_try_given_success"] = float(ep["first_try"][keep].sum() / n_succ) if n_succ else None
    return s
