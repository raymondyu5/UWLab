"""Opt-in speedups for ``ManagerBasedRLEnv.step`` that remove redundant per-substep Python work.

Profiling (scripts/profile/profile_env_step.py, cube task, 512 envs) showed that ``scene.update`` and
``scene.write_data_to_sim`` cost as much as PhysX itself, because they run on every one of the ``decimation``
substeps:

* ContactSensor.update (x7 sensors, ~2.8 ms each over the env step): every consumer in the grasp tasks reads the
  sensor buffers (``sensor._data``) only after the substep loop, so only the last substep's update matters.
* Articulation.write_data_to_sim: the action is constant over the substeps and all actuators are implicit (PD runs
  in PhysX), so rewriting identical joint targets on substeps 2..N is redundant.

``enable_fast_substeps(env)`` patches both on one env instance. Skipped silently where the assumption does not hold
(non-implicit actuators, active external wrenches). History buffers of the patched contact sensors are not used by the
grasp tasks; do not enable this if a task reads ``net_forces_w_history`` / air-time.
"""

from __future__ import annotations

import torch


def enable_fast_substeps(env, contact_sensors: bool = True, robot_write: bool = True) -> dict:
    """Patch ``env.unwrapped`` in place. Returns a dict describing what was patched."""
    from isaaclab.actuators import ImplicitActuator
    from isaaclab.sensors import ContactSensor

    u = env.unwrapped
    decimation = u.cfg.decimation
    patched = {"contact_sensors": [], "robot_write": False}

    if contact_sensors:
        for name, sensor in u.scene.sensors.items():
            if not isinstance(sensor, ContactSensor):
                continue
            orig_update = sensor.update

            def update(dt, force_recompute=False, _orig=orig_update):
                # _sim_step_counter is incremented at the start of every substep, so %decimation==0 is the last one.
                if u._sim_step_counter % decimation == 0:
                    _orig(dt, force_recompute)

            sensor.update = update
            patched["contact_sensors"].append(name)

    if robot_write:
        robot = u.scene.articulations.get("robot") if hasattr(u.scene, "articulations") else None
        if robot is not None and all(isinstance(a, ImplicitActuator) for a in robot.actuators.values()):
            in_step = [False]
            orig_step = u.step
            orig_write = robot.write_data_to_sim

            def step(*a, **k):
                in_step[0] = True
                try:
                    return orig_step(*a, **k)
                finally:
                    in_step[0] = False

            def write_data_to_sim():
                first_substep = u._sim_step_counter % decimation == 1 or decimation == 1
                wrench_active = robot._instantaneous_wrench_composer.active or robot._permanent_wrench_composer.active
                if in_step[0] and not first_substep and not wrench_active:
                    return
                orig_write()

            u.step = step
            robot.write_data_to_sim = write_data_to_sim
            patched["robot_write"] = True

    return patched
