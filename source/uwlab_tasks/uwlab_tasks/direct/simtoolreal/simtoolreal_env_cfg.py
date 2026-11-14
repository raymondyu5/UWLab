# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""SimToolReal env cfg for the Franka + LEAP robot.

Port of isaacsimenvs SimToolReal (Kuka+Sharpa). Task design, rewards, DR and
sim settings are unchanged; the robot-specific bits (joint/body names, DOF
count, reset pose, workspace placement) are for Franka (7) + LEAP (16) = 23 DOF.
"""

from __future__ import annotations

from isaaclab.envs import DirectRLEnvCfg, ViewerCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import PhysxCfg, SimulationCfg
from isaaclab.utils import configclass

# Robot-specific constants (Franka arm + LEAP hand).
NUM_ARM_JOINTS = 7
NUM_HAND_JOINTS = 16
NUM_JOINTS = NUM_ARM_JOINTS + NUM_HAND_JOINTS  # 23


@configclass
class AssetsCfg:
    # Procedural handle/head object pool (URDF -> USD at launch).
    handle_head_types: tuple[str, ...] = ("hammer", "screwdriver", "marker", "spatula", "eraser", "brush")
    num_assets_per_type: int = 100
    shuffle_assets: bool = True

    # Table (box, kinematic) size; surface height is set by ResetCfg.table_reset_z.
    table_size: tuple[float, float, float] = (0.475, 0.4, 0.3)

    # Static per-material frictions (set once at startup).
    modify_asset_frictions: bool = True
    robot_friction: float = 0.5
    finger_tip_friction: float = 1.5
    object_friction: float = 0.5
    table_friction: float = 0.5


@configclass
class RobotCfg:
    """Franka+LEAP placement and body names."""

    # Base pose in the env frame. The table top is at table_reset_z + table_size[2]/2;
    # the base is raised so that the table top sits ~6 cm above the robot base plane,
    # as in the UWLab grasp envs (robot at origin, table top ~ 0.06).
    base_pos: tuple[float, float, float] = (-0.5, 0.0, 0.47)
    palm_body: str = "palm_lower"
    fingertip_bodies: tuple[str, ...] = ("fingertip", "fingertip_2", "fingertip_3", "thumb_fingertip")
    arm_joint_regex: str = "panda_joint[1-7]"
    hand_joint_regex: str = "j[0-9]+"
    # Local offsets (body frame) for the palm center / fingertip pads.
    palm_center_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    # One offset for all fingertips, or one per entry of fingertip_bodies.
    fingertip_offset: tuple[float, float, float] | tuple[tuple[float, float, float], ...] = (0.0, 0.0, 0.0)
    # Arm initial pose: found by CEM in sim (scripts/.../search_arm_pose.py) so the palm sits ~0.25 m above the
    # object with the fingers pointing straight down (palm ~(-0.03, 0, 0.89), fingertips z ~0.70-0.72).
    # The grasp envs' ARM_RESET holds the hand roughly horizontal, which is a poor start for picking tools up.
    arm_default_pos: tuple[float, ...] = (0.5094, 0.1869, -0.1946, -2.0585, -0.963, 1.1338, 0.336)
    hand_default_pos: tuple[float, ...] = (0.0,) * NUM_HAND_JOINTS


@configclass
class ObsCfg:
    """Asymmetric actor-critic obs layout + clamping."""

    state_list: tuple[str, ...] = (
        "joint_pos", "joint_vel", "prev_action_targets", "palm_pos", "palm_rot", "palm_vel",
        "object_rot", "object_vel", "fingertip_pos_rel_palm", "keypoints_rel_palm",
        "keypoints_rel_goal", "object_scales", "closest_keypoint_max_dist",
        "closest_fingertip_dist", "lifted_object", "progress", "successes", "reward",
    )
    obs_list: tuple[str, ...] = (
        "joint_pos", "joint_vel", "prev_action_targets", "palm_pos", "palm_rot", "object_rot",
        "fingertip_pos_rel_palm", "keypoints_rel_palm", "keypoints_rel_goal", "object_scales",
    )
    clamp_abs_observations: float = 10.0


@configclass
class ActionCfg:
    """Joint-position-target control with moving-average smoothing."""

    arm_moving_average: float = 0.1
    hand_moving_average: float = 0.1
    dof_speed_scale: float = 1.5


@configclass
class RewardCfg:
    keypoint_rew_scale: float = 200.0
    keypoint_scale: float = 1.5
    object_base_size: float = 0.04
    fixed_size: tuple[float, float, float] = (0.141, 0.03025, 0.0271)
    fixed_size_keypoint_reward: bool = True

    lifting_rew_scale: float = 20.0
    lifting_bonus: float = 300.0
    lifting_bonus_threshold: float = 0.15

    distance_delta_rew_scale: float = 50.0
    reach_goal_bonus: float = 1000.0

    arm_actions_penalty_scale: float = 0.03
    hand_actions_penalty_scale: float = 0.003

    # Where the fingertip-to-object distance (distance-delta reward, hand_far termination) is measured from.
    # False: each fingertip body's origin (SimToolReal/Kuka behaviour). True: the pad point the policy observes,
    # body + RobotCfg.fingertip_offset.
    fingertip_distance_from_pad: bool = False


@configclass
class ResetCfg:
    """Initial-state distribution + goal sampling."""

    reset_position_noise_x: float = 0.1
    reset_position_noise_y: float = 0.1
    reset_position_noise_z: float = 0.02

    reset_dof_pos_random_interval_arm: float = 0.1
    reset_dof_pos_random_interval_fingers: float = 0.1
    reset_dof_vel_random_interval: float = 0.5

    # Table surface = table_reset_z + table_size[2] / 2 (table box centered at table_reset_z).
    table_reset_z: float = 0.38
    table_reset_z_range: float = 0.01
    # Object spawn height above table_reset_z. The table box is centered at table_reset_z with half-height 0.15,
    # so its top is at +0.15 and a thin tool rests at ~+0.17. The original 0.25 dropped objects ~0.08 m after
    # reset, so _object_init_z / the closest-fingertip baseline were taken above the resting state, giving the
    # lift and fingertip-delta rewards a dead zone (rollout_diag showed the policy then just sits still).
    table_object_z_offset: float = 0.18
    # Table centre in env XY (objects spawn around it), plus per-env XY / yaw noise at reset
    # (uniform half-widths, m / degrees). Zeros keep the table at the env origin (SimToolReal).
    table_reset_xy: tuple[float, float] = (0.0, 0.0)
    table_reset_xy_range_m: tuple[float, float] = (0.0, 0.0)
    table_reset_yaw_range_deg: float = 0.0

    goal_sampling_type: str = "delta"  # "delta" | "absolute"
    delta_goal_distance: float = 0.1
    delta_rotation_degrees: float = 90.0
    # Env-frame goal box. Retuned for the Franka+LEAP reach (original: Kuka, x/y/z = +-0.35/0.2/0.6-0.95).
    target_volume_mins: tuple[float, float, float] = (-0.2, -0.25, 0.62)
    target_volume_maxs: tuple[float, float, float] = (0.2, 0.25, 0.9)
    target_volume_region_scale: float = 1.0
    # Raise each sampled goal z until the object at the goal orientation is goal_table_clearance_m
    # above the table top (utils/goal_table_clearance.py). Off leaves goals where the sampler puts them.
    use_goal_table_clearance: bool = False
    goal_table_clearance_m: float = 0.01


@configclass
class TerminationCfg:
    episode_length: int = 600  # policy steps (600 * 2 / 120 = 10 s)

    success_tolerance: float = 0.075  # curriculum start
    target_success_tolerance: float = 0.01  # curriculum floor
    eval_success_tolerance: float | None = None

    success_steps: int = 10
    max_consecutive_successes: int = 50
    force_consecutive_near_goal_steps: bool = False

    tolerance_curriculum_increment: float = 0.9
    tolerance_curriculum_interval: int = 3000
    tolerance_curriculum_success_threshold: float = 3.0


@configclass
class DomainRandomizationCfg:
    use_obs_delay: bool = True
    obs_delay_max: int = 3
    use_action_delay: bool = True
    action_delay_max: int = 3

    use_object_state_delay_noise: bool = True
    object_state_delay_max: int = 10
    object_state_xyz_noise_std: float = 0.01
    object_state_rotation_noise_degrees: float = 5.0
    object_scale_noise_multiplier_range: tuple[float, float] = (1.0, 1.0)

    joint_velocity_obs_noise_std: float = 0.1

    force_scale: float = 20.0
    force_prob_range: tuple[float, float] = (0.001, 0.1)
    force_decay: float = 0.0
    force_decay_interval: float = 0.08
    force_only_when_lifted: bool = True

    torque_scale: float = 2.0
    torque_prob_range: tuple[float, float] = (0.001, 0.1)
    torque_decay: float = 0.0
    torque_decay_interval: float = 0.08
    torque_only_when_lifted: bool = True

    object_friction_scale_range: tuple[float, float] = (1.0, 1.0)
    fingertip_friction_scale_range: tuple[float, float] = (1.0, 1.0)
    friction_n_buckets: int = 16


def _default_sim_cfg() -> SimulationCfg:
    """60 Hz policy control / 120 Hz physics."""
    return SimulationCfg(
        dt=1.0 / 120.0,
        render_interval=2,
        gravity=(0.0, 0.0, -9.81),
        physx=PhysxCfg(
            solver_type=1,  # TGS
            min_position_iteration_count=8,
            max_position_iteration_count=8,
            min_velocity_iteration_count=0,
            max_velocity_iteration_count=0,
            bounce_threshold_velocity=0.2,
            friction_offset_threshold=0.04,
            friction_correlation_distance=0.025,
            # Sized for 24576-env close-contact grasping (defaults overflow).
            gpu_max_rigid_contact_count=16777216,
            gpu_max_rigid_patch_count=8388608,
        ),
    )


@configclass
class SimToolRealEnvCfg(DirectRLEnvCfg):
    decimation: int = 2
    episode_length_s: float = 10.0
    action_space: int = NUM_JOINTS  # 7 arm + 16 hand
    # Overwritten from obs lists at env init.
    observation_space: int = 1
    state_space: int = 1

    sim: SimulationCfg = _default_sim_cfg()
    viewer: ViewerCfg = ViewerCfg(eye=(0.8, -1.2, 1.2), lookat=(0.0, 0.0, 0.5), resolution=(640, 480))
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=24576,
        env_spacing=1.2,
        # Per-env distinct USDs (MultiUsdFileCfg) need replicate_physics=False and
        # clone_in_fabric=False (see isaaclab MultiUsdFileCfg docs).
        replicate_physics=False,
        clone_in_fabric=False,
    )

    assets: AssetsCfg = AssetsCfg()
    robot: RobotCfg = RobotCfg()
    obs: ObsCfg = ObsCfg()
    action: ActionCfg = ActionCfg()
    reward: RewardCfg = RewardCfg()
    reset: ResetCfg = ResetCfg()
    termination: TerminationCfg = TerminationCfg()
    domain_randomization: DomainRandomizationCfg = DomainRandomizationCfg()
