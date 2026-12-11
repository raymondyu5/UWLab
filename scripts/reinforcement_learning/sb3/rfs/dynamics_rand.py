"""Training-time dynamics randomization for the cube task (train.py --dyn_rand), covering the controller/dynamics part
of the sim2real eval's 'realistic' conditions (scripts/eval/eval_rfs_robustness.py: armgain_<s>, mass_<s>, delay_<k>).

Per env, at every reset:
  arm gain   arm joint PD stiffness and damping x U(gain_lo, gain_hi)  (the real joint impedance gains are not well known)
  mass       object mass x U(mass_lo, mass_hi)  (widens the task's own randomize_object_mass range, default 1-2)
  delay      with probability delay_p the env's actions are delayed by one control step (100 ms) for the whole episode

Gains and the delay flag are drawn by an Isaac Lab reset event (so they follow partial resets, e.g. safety stops); the
delay itself is applied by wrapping the RFS wrapper's inner env.step, like the eval's Perturber does.
"""

from __future__ import annotations

import torch

DYN_RAND_DEFAULTS = {"gain_lo": 0.6, "gain_hi": 1.3, "mass_lo": 1.0, "mass_hi": 3.0, "delay_p": 0.5}


def add_dynamics_randomization(env_cfg, gain_lo, gain_hi, mass_lo, mass_hi, delay_p) -> None:
    """Before gym.make."""
    from isaaclab.managers import EventTermCfg as EventTerm
    env_cfg.events.randomize_object_mass.params["mass_distribution_params"] = (mass_lo, mass_hi)
    # resample mass every reset (the task default only resamples after >= 800 steps per env)
    env_cfg.events.randomize_object_mass.min_step_count_between_reset = 0
    env_cfg.events.randomize_arm_gain_delay = EventTerm(
        func=randomize_arm_gain_and_delay, mode="reset",
        params={"gain_range": (gain_lo, gain_hi), "delay_p": delay_p})


def _state(env):
    st = getattr(env, "_dyn_rand", None)
    if st is None:
        robot = env.scene["robot"]
        ids, _ = robot.find_joints("panda_joint.*")
        st = env._dyn_rand = {
            "arm_ids": ids,
            "kp0": robot.data.default_joint_stiffness[:, ids].clone(),
            "kd0": robot.data.default_joint_damping[:, ids].clone(),
            "gain": torch.ones(env.num_envs, device=env.device),
            "delay": torch.zeros(env.num_envs, dtype=torch.bool, device=env.device),
        }
    return st


def randomize_arm_gain_and_delay(env, env_ids, gain_range, delay_p):
    st = _state(env)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    n = len(env_ids)
    lo, hi = gain_range
    s = torch.rand(n, device=env.device) * (hi - lo) + lo
    st["gain"][env_ids] = s
    st["delay"][env_ids] = torch.rand(n, device=env.device) < delay_p
    robot = env.scene["robot"]
    robot.write_joint_stiffness_to_sim(st["kp0"][env_ids] * s[:, None], joint_ids=st["arm_ids"], env_ids=env_ids)
    robot.write_joint_damping_to_sim(st["kd0"][env_ids] * s[:, None], joint_ids=st["arm_ids"], env_ids=env_ids)


def install_action_delay(rfs_env) -> None:
    """Wrap rfs_env.env.step: envs flagged by the reset event get the previous control step's action. The first step
    of an episode uses its own action (nothing older exists)."""
    isaac = rfs_env.env.unwrapped
    orig = rfs_env.env.step
    prev = {"a": None}

    def step(action):
        st = getattr(isaac, "_dyn_rand", None)
        if st is None or prev["a"] is None:
            prev["a"] = action.clone()
            return orig(action)
        p = prev["a"]
        fresh = isaac.episode_length_buf == 0
        p[fresh] = action[fresh]
        applied = torch.where(st["delay"][:, None], p, action)
        prev["a"] = action.clone()
        return orig(applied)

    rfs_env.env.step = step
