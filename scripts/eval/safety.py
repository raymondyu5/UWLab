"""Real-robot safety proxies for the Franka + LEAP cube task (eval only; does not change the physics).

On hardware the failure modes are that the arm moves too fast (Franka velocity/acceleration reflexes, lab safety
limits) and that the hand presses too hard into the table. The sim measures neither, so this module samples, at every
physics substep (60 Hz), and keeps the per-env peak since the last pop():

  qd_frac       max over arm joints of |joint velocity| / Panda hardware limit
  qdd_frac      max over arm joints of |joint acceleration| / Panda hardware limit (finite difference at 60 Hz)
  ee_v          end-effector (panda_link7 + 10.7 cm tool offset) linear speed, m/s
  f_hand_table  max contact-force norm between any hand link and the table block, N
  f_arm_table   same for the arm links, N

add_safety_sensors(scene_cfg) must run before gym.make (turns on contact reporting for the table block);
SafetyMonitor(isaac_env) then builds one PhysX contact view on the table block filtered by every robot link (PhysX
only filters one-to-many from a single body, so the table is the sensor) and hooks scene.update. Forces are read
straight from that view every substep, independent of the regular sensor updates.
"""

from __future__ import annotations

import torch

ARM_QD_HW = [2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61]  # rad/s, Panda datasheet
ARM_QDD_HW = [15.0, 7.5, 10.0, 12.5, 15.0, 20.0, 20.0]     # rad/s^2, Panda datasheet
EE_BODY, EE_OFFSET = "panda_link7", (0.0, 0.0, 0.107)
SAFETY_KEYS = ("qd_frac", "qdd_frac", "ee_v", "f_hand_table", "f_arm_table")


def add_safety_sensors(scene_cfg) -> None:
    scene_cfg.table_block.spawn.activate_contact_sensors = True


class SafetyMonitor:
    def __init__(self, isaac_env):
        from isaaclab.utils.math import quat_apply
        self._quat_apply = quat_apply
        self.env = isaac_env
        self.n = isaac_env.num_envs
        dev = isaac_env.device
        self.robot = isaac_env.scene["robot"]
        self.arm_ids, _ = self.robot.find_joints("panda_joint.*")
        self.ee_id = self.robot.find_bodies(EE_BODY)[0][0]
        self.offset = torch.tensor(EE_OFFSET, device=dev).expand(self.n, 3)
        self.qd_hw = torch.tensor(ARM_QD_HW, device=dev)
        self.qdd_hw = torch.tensor(ARM_QDD_HW, device=dev)
        import re
        from isaacsim.core.simulation_manager import SimulationManager
        links = list(self.robot.root_physx_view.link_paths[0])
        glob = [re.sub(r"env_\d+", "env_*", p) for p in links]
        hand = [g for g in glob if "/right_hand/" in g]
        arm = [g for g in glob if g.rsplit("/", 1)[-1].startswith("panda_link") and not g.endswith("panda_link0")]
        self.n_hand = len(hand)
        table = re.sub(r"env_\d+", "env_*", isaac_env.scene["table_block"].root_physx_view.prim_paths[0])
        self.view = SimulationManager.get_physics_sim_view().create_rigid_contact_view(
            table, filter_patterns=hand + arm, max_contact_data_count=0)
        print(f"[safety] table contact view {table}: {len(hand)} hand + {len(arm)} arm links", flush=True)
        self.peak = torch.zeros(self.n, len(SAFETY_KEYS), device=dev)
        self.prev_qd = None
        orig = isaac_env.scene.update

        def update(dt, _orig=orig):
            _orig(dt)
            self._sample(dt)

        isaac_env.scene.update = update


    def _sample(self, dt):
        d = self.robot.data
        qd = d.joint_vel[:, self.arm_ids]
        qd_frac = (qd.abs() / self.qd_hw).amax(1)
        # own finite difference (joint_acc's lazy buffer is not refreshed every substep); first sample after a
        # pop() has no previous velocity
        qdd_frac = torch.zeros_like(qd_frac) if self.prev_qd is None else \
            ((qd - self.prev_qd).abs() / dt / self.qdd_hw).amax(1)
        self.prev_qd = qd.clone()
        q = d.body_quat_w[:, self.ee_id]
        w = d.body_ang_vel_w[:, self.ee_id]
        v = d.body_lin_vel_w[:, self.ee_id] + torch.cross(w, self._quat_apply(q, self.offset), dim=-1)
        f = self.view.get_contact_force_matrix(dt).reshape(self.n, -1, 3).norm(dim=-1)  # (N, links)
        cur = torch.stack([qd_frac, qdd_frac, v.norm(dim=-1), f[:, :self.n_hand].amax(1), f[:, self.n_hand:].amax(1)], 1)
        torch.maximum(self.peak, cur, out=self.peak)

    def pop(self, discard: torch.Tensor | None = None) -> torch.Tensor:
        """Peaks since the last pop (N, 5). Envs in `discard` (bool mask) get NaN: their window held a reset."""
        p = self.peak.clone()
        if discard is not None:
            p[discard] = float("nan")
        self.peak.zero_()
        return p

    def forget_velocity(self):
        """Call after a reset: the next acceleration sample would difference across the teleport."""
        self.prev_qd = None


# ---------------------------------------------------------------------------------------------------------------------
# Training-time safety stop: end the episode (terminal, no bootstrap) when a limit is exceeded, like the real robot's
# safety stop. Defaults = 1.5x the base-policy limits from the safety eval (docs/claude/experiments/
# 2026-12-10-sim2real-safety.md: ee_v 0.478 m/s, qd_frac 0.775) and the 58 N table-force limit itself.

SAFETY_STOP_DEFAULTS = {"ee_v": 0.717, "qd_frac": 1.163, "force": 58.0}
STOP_CAUSES = ("ee_v", "qd_frac", "force")


def add_safety_stop(env_cfg, ee_v: float, qd_frac: float, force: float) -> None:
    """Before gym.make: contact reporting on the table + a `safety_stop` termination term."""
    from isaaclab.managers import TerminationTermCfg as DoneTerm
    add_safety_sensors(env_cfg.scene)
    env_cfg.terminations.safety_stop = DoneTerm(
        func=safety_stop, params={"ee_v": ee_v, "qd_frac": qd_frac, "force": force})


def safety_stop(env, ee_v: float, qd_frac: float, force: float) -> torch.Tensor:
    """Termination term: peaks over this env step's physics substeps (sampled every substep) vs the limits.
    The monitor is built lazily on the first call (the PhysX view needs the running sim). Keeps counters for logging
    in `monitor.counts`: [stops, by ee_v, by qd_frac, by force, stops within the first 2 steps of an episode]."""
    mon = getattr(env, "_safety_stop_monitor", None)
    if mon is None:
        mon = env._safety_stop_monitor = SafetyMonitor(env)
        mon.counts = torch.zeros(5, device=env.device)
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)  # nothing sampled yet
    p = mon.pop()
    cause = torch.stack([p[:, 2] > ee_v, p[:, 0] > qd_frac, torch.maximum(p[:, 3], p[:, 4]) > force], 1)
    stop = cause.any(1)
    early = stop & (env.episode_length_buf <= 2)
    mon.counts += torch.cat([stop.sum().view(1), cause.sum(0), early.sum().view(1)]).float()
    return stop


def safety_stop_counts(isaac_env) -> torch.Tensor | None:
    mon = getattr(isaac_env, "_safety_stop_monitor", None)
    return None if mon is None else mon.counts
