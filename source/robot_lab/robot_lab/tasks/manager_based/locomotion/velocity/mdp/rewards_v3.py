# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Common functions that can be used to define rewards for the learning environment.

The functions can be passed to the :class:`isaaclab.managers.RewardTermCfg` object to
specify the reward function and its parameters.
"""

from __future__ import annotations

import re

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import mdp
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor, RayCaster
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def feet_air_time(
    env: ManagerBasedRLEnv, command_name: str, sensor_cfg: SceneEntityCfg, threshold: float
) -> torch.Tensor:
    """Reward long steps taken by the feet using L2-kernel.

    This function rewards the agent for taking steps that are longer than a threshold. This helps ensure
    that the robot lifts its feet off the ground and takes steps. The reward is computed as the sum of
    the time for which the feet are in the air.

    If the commands are small (i.e. the agent is not supposed to take a step), then the reward is zero.
    """
    # extract the used quantities (to enable type-hinting)
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    # compute the reward
    first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    reward = torch.sum((last_air_time - threshold) * first_contact, dim=1)
    # no reward for zero command
    reward *= torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > 0.1
    return reward


def feet_air_time_positive_biped(env, command_name: str, threshold: float, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Reward long steps taken by the feet for bipeds.

    This function rewards the agent for taking steps up to a specified threshold and also keep one foot at
    a time in the air.

    If the commands are small (i.e. the agent is not supposed to take a step), then the reward is zero.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    # compute the reward
    air_time = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
    contact_time = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    in_contact = contact_time > 0.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    reward = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]
    reward = torch.clamp(reward, max=threshold)
    # no reward for zero command
    reward *= torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > 0.1
    return reward


def feet_slide(env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize feet sliding.

    This function penalizes the agent for sliding its feet on the ground. The reward is computed as the
    norm of the linear velocity of the feet multiplied by a binary contact sensor. This ensures that the
    agent is penalized only when the feet are in contact with the ground.
    """
    # Penalize feet sliding
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contacts = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
    asset = env.scene[asset_cfg.name]

    body_vel = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2]
    reward = torch.sum(body_vel.norm(dim=-1) * contacts, dim=1)
    return reward


def track_lin_vel_xy_yaw_frame_exp(
    env, std: float, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Reward tracking of linear velocity commands (xy axes) in the gravity aligned robot frame using exponential kernel."""
    # extract the used quantities (to enable type-hinting)
    asset = env.scene[asset_cfg.name]
    vel_yaw = quat_apply_inverse(yaw_quat(asset.data.root_quat_w), asset.data.root_lin_vel_w[:, :3])
    lin_vel_error = torch.sum(
        torch.square(env.command_manager.get_command(command_name)[:, :2] - vel_yaw[:, :2]), dim=1
    )
    return torch.exp(-lin_vel_error / std**2)


def track_ang_vel_z_world_exp(
    env, command_name: str, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Reward tracking of angular velocity commands (yaw) in world frame using exponential kernel."""
    # extract the used quantities (to enable type-hinting)
    asset = env.scene[asset_cfg.name]
    ang_vel_error = torch.square(env.command_manager.get_command(command_name)[:, 2] - asset.data.root_ang_vel_w[:, 2])
    return torch.exp(-ang_vel_error / std**2)


def stand_still_joint_deviation_l1(
    env, command_name: str, command_threshold: float = 0.06, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize offsets from the default joint positions when the command is very small."""
    command = env.command_manager.get_command(command_name)
    # Penalize motion when command is nearly zero.
    return mdp.joint_deviation_l1(env, asset_cfg) * (torch.norm(command[:, :2], dim=1) < command_threshold)


def wheel_vel_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str,
    velocity_threshold: float,
    command_threshold: float,
    standing_scale: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    cmd = torch.linalg.norm(env.command_manager.get_command(command_name)[:,:3], dim=1)
    body_vel = torch.linalg.norm(asset.data.root_lin_vel_b[:, :2], dim=1)
    joint_vel = torch.abs(asset.data.joint_vel[:, asset_cfg.joint_ids])
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    in_air = contact_sensor.compute_first_air(env.step_dt)[:, sensor_cfg.body_ids]
    running_reward = torch.sum(in_air * joint_vel, dim=1)
    standing_reward = torch.sum(joint_vel, dim=1) * standing_scale
    reward = torch.where(
        torch.logical_or(cmd > command_threshold, body_vel > velocity_threshold),
        running_reward,
        standing_reward,
    )
    return reward

def flat_orientation_l2_with_terrain(env,
                                     log_manager: str,
                                     asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
                                     height_threshold: float = 0.03,
                                     ) -> torch.Tensor:
    asset: RigidObject = env.scene[asset_cfg.name]
    orientation_penalty = torch.square(asset.data.projected_gravity_b[:, :2])
    base_penalty = torch.sum(orientation_penalty, dim=1)

    terrain_roughness = env.log_manager.get_episode_sums(log_manager)

    base_penalty = torch.where(terrain_roughness < height_threshold, base_penalty, 0.0)
    return base_penalty


def base_height_l2_with_terrain(
    env,
    log_manager: str,
    target_height: float,
    terrain_reward_scale: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sensor_cfg: SceneEntityCfg | None = None,
    height_threshold: float = 0.03,
) -> torch.Tensor:
    """Penalize asset height from its target using L2 squared kernel.

    Note:
        For flat terrain, target height is in the world frame. For rough terrain,
        sensor readings can adjust the target height to account for the terrain.
    """
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]
    if sensor_cfg is not None:
        sensor: RayCaster = env.scene[sensor_cfg.name]
        # Adjust the target height using the sensor data
        ray_hits = sensor.data.ray_hits_w[..., 2]
        if torch.isnan(ray_hits).any() or torch.isinf(ray_hits).any() or torch.max(torch.abs(ray_hits)) > 1e6:
            adjusted_target_height = asset.data.root_link_pos_w[:, 2]
        else:
            adjusted_target_height = target_height + torch.mean(ray_hits, dim=1)
    else:
        # Use the provided target height directly for flat terrain
        adjusted_target_height = target_height
    # Compute the L2 squared penalty
    reward = torch.square(asset.data.root_pos_w[:, 2] - adjusted_target_height)
    terrain_roughness = env.log_manager.get_episode_sums(log_manager)
    reward = torch.where(terrain_roughness < height_threshold, reward, reward*terrain_reward_scale)
    # reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7

    return reward


def heading_command_error_abs_vel(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Penalize tracking orientation error."""
    command = env.command_manager.get_command(command_name)
    heading_b = command[:, 2]
    return heading_b.abs()


def x_direction_stall_penalty(
        env: ManagerBasedRLEnv,
        command_name: str,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        penalty: float = 1.0,
) -> torch.Tensor:
    command = env.command_manager.get_command(command_name)  # [B, C]
    vx_cmd = command[:, 0]

    asset: RigidObject = env.scene[asset_cfg.name]
    vx_actual = asset.data.root_lin_vel_b[:, 0]

    stall_mask = ((vx_cmd > 0.4) & (vx_actual < 0.15)) | ((vx_cmd < -0.4) & (vx_actual > -0.15))

    reward = torch.zeros_like(vx_cmd)
    reward[stall_mask] = penalty

    return reward


def track_lin_vel_xy_exp_terrain(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str,
    log_manager: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    height_threshold=0.03
) -> torch.Tensor:
    """Reward tracking of linear velocity commands (xy axes) using exponential kernel with terrain check and x-direction sign check."""
    asset: RigidObject = env.scene[asset_cfg.name]

    v_cmd = env.command_manager.get_command(command_name)[:, :2]          # [B,2]
    v_actual = asset.data.root_lin_vel_b[:, :2]                           # [B,2]
    lin_vel_error = torch.sum((v_cmd - v_actual)**2, dim=1)

    reward = torch.exp(-lin_vel_error / std**2)

    terrain_roughness = env.log_manager.get_episode_sums(log_manager)
    reward = torch.where(terrain_roughness < height_threshold, torch.zeros_like(reward), reward)

    vx_cmd = v_cmd[:, 0]
    vx_actual = v_actual[:, 0]
    reward = torch.where(vx_cmd * vx_actual > 0, reward, torch.zeros_like(reward))

    return reward


def not_scan_up(env: ManagerBasedRLEnv, heigh_scan: SceneEntityCfg):
    sensor: RayCaster = env.scene[heigh_scan.name]
    terrain_height = sensor.data.ray_hits_w[..., 2]
    hit_mask = ~torch.isinf(terrain_height)
    detected = hit_mask.any(dim=-1).float()
    return detected


def stand_vel_rew(
        env: ManagerBasedRLEnv,
        command_name: str,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    rew = torch.sum(torch.square(asset.data.joint_vel[:, asset_cfg.joint_ids]), dim=1)
    command = env.command_manager.get_command(command_name)[:, :3]
    # Check if any velocity component exceeds 0.1
    moving = torch.any(torch.abs(command) > 0.1, dim=1)
    reward = torch.where(
        moving,
        torch.zeros_like(rew),
        rew,
    )
    return reward


def joint_pos_penalty(
        env: ManagerBasedRLEnv,
        command_name: str,
        asset_cfg: SceneEntityCfg,
        log_manager: str,
        stand_still_scale: float,
        command_threshold: float,
) -> torch.Tensor:
    """Penalize joint position error from default on the articulation."""
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    vy = command[:, 1]  # lateral velocity
    yaw_rate = command[:, 2]  # yaw angular velocity
    cmd_large = (vy.abs() > command_threshold) | (yaw_rate.abs() > command_threshold)
    running_reward = torch.linalg.norm(
        (asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]), dim=1
    )
    reward = torch.where(
        cmd_large,
        running_reward,
        stand_still_scale * running_reward,
    )
    terrain_roughness = env.log_manager.get_episode_sums(log_manager)
    reward = torch.where(terrain_roughness < 0.03, reward, torch.zeros_like(reward))

    return reward


def hip_pos_penalty(
        env: ManagerBasedRLEnv,
        command_name: str,
        asset_cfg: SceneEntityCfg,
        log_manager: str,
        stand_still_scale: float,
        command_threshold: float,
        terrain_reward_scale: float,
) -> torch.Tensor:
    """Penalize joint position error from default on the articulation."""
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)[:, [1, 2]]
    cmd_large = torch.any(torch.abs(command) > command_threshold, dim=1)
    running_reward = torch.linalg.norm(
        (asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]), dim=1
    )
    reward = torch.where(
        cmd_large,
        running_reward,
        stand_still_scale * running_reward,
    )
    terrain_roughness = env.log_manager.get_episode_sums(log_manager)
    reward = torch.where(terrain_roughness < 0.03, reward, reward * terrain_reward_scale)

    return reward
def foot_separation_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    separation_threshold: float,
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]

    name_to_id = {n: i for i, n in enumerate(asset.body_names)}

    def find_idx(pattern, names_dict):
        for name, idx in names_dict.items():
            if re.match(pattern, name):
                return idx
        return None

    front_left_foot_idx = find_idx(r"FL.*_foot", name_to_id)
    front_right_foot_idx = find_idx(r"FR.*_foot", name_to_id)
    rear_left_foot_idx = find_idx(r"RL.*_foot", name_to_id)
    rear_right_foot_idx = find_idx(r"RR.*_foot", name_to_id)

    pos_w = asset.data.body_pos_w[:, :, :]

    def _xyz(i):
        return pos_w[:, i, :]  # 取 x, y, z

    pairs = []

    if front_left_foot_idx is not None and rear_left_foot_idx is not None:
        pairs.append((_xyz(front_left_foot_idx), _xyz(rear_left_foot_idx)))
    if front_right_foot_idx is not None and rear_right_foot_idx is not None:
        pairs.append((_xyz(front_right_foot_idx), _xyz(rear_right_foot_idx)))

    if not pairs:
        assert False, "No pairs found"

    reward = torch.zeros((pos_w.shape[0],), device=pos_w.device)

    for a, b in pairs:
        d = torch.sum(torch.abs(a - b), dim=-1)
        reward += torch.nn.functional.relu(separation_threshold - d)

    return reward
def desired_foot_height_stable(phase: torch.Tensor, base_height=0.0413, swing_height=0.07):
    z = torch.zeros_like(phase)

    # 上升段 [0, π/2]
    mask_rise = (phase > 0) & (phase < 0.25)
    t_rise = phase[mask_rise]/0.25
    z[mask_rise] = base_height + swing_height * (-2 * t_rise**3 + 3 * t_rise**2)

    # 下降段 [π/2, π]
    mask_fall = (phase >= 0.25) & (phase < 0.5)
    t_fall = (phase[mask_fall] - 0.25)/0.25
    z[mask_fall] = base_height + swing_height * (2 * t_fall**3 - 3 * t_fall**2 + 1)

    # 支撑段 [π, 2π]
    mask_stance = (phase > 0.5)
    z[mask_stance] = base_height

    return z


def contact_phase_reward(
    env,
    sensor_cfg: SceneEntityCfg,
    log_manager: str,
    stand_still_scale: float,
    terrain_reward_scale: float,
    height_threshold: float = 0.03,
    contact_force_threshold: float = 1.0,
    vel_switch_threshold: float = 0.1,
) -> torch.Tensor:

    base_vel_cmd = env.command_manager.get_command("base_velocity")  # [B, C]
    vy = base_vel_cmd[:, 1]        # lateral velocity
    yaw_rate = base_vel_cmd[:, 2]  # yaw angular velocity

    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history
    # net_contact_forces: [T_hist, B, num_bodies, 3]
    is_contact = (
        torch.max(
            torch.norm(net_contact_forces[:, :, sensor_cfg.body_ids], dim=-1),  # [T_hist, B, num_legs]
            dim=1,
        )[0] > contact_force_threshold
    )  # [B, num_legs] bool

    num_legs = is_contact.shape[1]
    phase_sin = base_vel_cmd[:, -2]
    phase_cos = base_vel_cmd[:, -1]
    phase_angle = torch.atan2(phase_cos, phase_sin)              # [-pi, pi]
    phase = (phase_angle / (2 * torch.pi) + 0.5) % 1.0           # [0, 1)

    stance_fl_rr = (phase > 0.5)               # [B]
    stance_fr_rl = torch.logical_not(stance_fl_rr)  # [B]

    trot_stance_mask = torch.stack(
        [
            stance_fl_rr,   # FL
            stance_fr_rl,   # FR
            stance_fr_rl,   # RL
            stance_fl_rr,   # RR
        ],
        dim=1,  # -> [B, 4]
    )

    stand_stance_mask = torch.ones_like(is_contact, dtype=torch.bool)  # [B, 4], 全 True

    # use_trot = (vy.abs() > vel_switch_threshold) | (yaw_rate.abs() > vel_switch_threshold)
    use_trot = (vy.abs() > vel_switch_threshold)
    expected_contact = torch.where(
        use_trot.unsqueeze(1),
        trot_stance_mask,
        stand_stance_mask,
    )

    mismatch = torch.logical_xor(is_contact, expected_contact)      # [B, 4]
    mismatch_ratio = mismatch.sum(dim=1).to(torch.float32) / float(num_legs)  # [B]

    mismatch_ratio_trot = mismatch_ratio
    mismatch_ratio_stand = mismatch_ratio * stand_still_scale

    base_reward = torch.where(
        use_trot,
        mismatch_ratio_trot,
        mismatch_ratio_stand,
    )

    terrain_roughness = env.log_manager.get_episode_sums(log_manager)
    # flat_mask = terrain_roughness < height_threshold
    # rough_reward = torch.where(use_trot, torch.zeros_like(base_reward), mismatch_ratio_stand)
    #
    # reward = torch.where(flat_mask, base_reward, rough_reward)
    reward = torch.where(terrain_roughness < height_threshold, base_reward, base_reward * terrain_reward_scale)
    return reward


def stand_stance_reward(
    env,
    sensor_cfg: SceneEntityCfg,
    log_manager: str,
    terrain_reward_scale: float,
    height_threshold: float = 0.03,
    contact_force_threshold: float = 1.0,
    vel_switch_threshold: float = 0.1,
) -> torch.Tensor:

    base_vel_cmd = env.command_manager.get_command("base_velocity")  # [B, C]
    vy = base_vel_cmd[:, 1]        # lateral velocity

    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history
    # net_contact_forces: [B, T_hist, num_bodies, 3]
    is_contact = (
        torch.max(
            torch.norm(net_contact_forces[:, :, sensor_cfg.body_ids], dim=-1),  # [B, T_hist, num_legs]
            dim=1,
        )[0] > contact_force_threshold
    )  # [B, num_legs] bool

    num_legs = is_contact.shape[1]
    should_stand_stance = vy.abs() < vel_switch_threshold
    base_reward = is_contact.sum(dim=1).to(torch.float32) / float(num_legs)  # [B]
    base_reward = base_reward * should_stand_stance.float()

    terrain_roughness = env.log_manager.get_episode_sums(log_manager)
    reward = torch.where(terrain_roughness < height_threshold, base_reward, base_reward * terrain_reward_scale)
    return reward


def track_foot_height_guided_per_leg_stable(
    env,
    command_name: str,
    fl_cfg: SceneEntityCfg,
    fr_cfg: SceneEntityCfg,
    rl_cfg: SceneEntityCfg,
    rr_cfg: SceneEntityCfg,
    swing_height: float,
    stand_height: float,
    std: float,
    log_manager: str,
    height_threshold: float = 0.03,
) -> torch.Tensor:

    base_vel_cmd = env.command_manager.get_command(command_name)
    phase_sin = base_vel_cmd[:, -2]
    phase_cos = base_vel_cmd[:, -1]
    phase_angle = torch.atan2(phase_cos, phase_sin)
    phase = (phase_angle / (2 * torch.pi) + 0.5) % 1.0

    phase_fl = phase
    phase_rr = phase
    phase_fr = (phase + 0.5) % 1.0
    phase_rl = (phase + 0.5) % 1.0

    vy = base_vel_cmd[:, 1]
    yaw_rate = base_vel_cmd[:, 2]

    fl_target = desired_foot_height_stable(phase_fl, stand_height, swing_height)
    fr_target = desired_foot_height_stable(phase_fr, stand_height, swing_height)
    rl_target = desired_foot_height_stable(phase_rl, stand_height, swing_height)
    rr_target = desired_foot_height_stable(phase_rr, stand_height, swing_height)

    low_motion_mask = (vy.abs() > 0.1) | (yaw_rate.abs() > 0.1)

    base_h_fl = torch.full_like(fl_target, stand_height)
    base_h_fr = torch.full_like(fr_target, stand_height)
    base_h_rl = torch.full_like(rl_target, stand_height)
    base_h_rr = torch.full_like(rr_target, stand_height)

    fl_target = torch.where(low_motion_mask, base_h_fl, fl_target)
    fr_target = torch.where(low_motion_mask, base_h_fr, fr_target)
    rl_target = torch.where(low_motion_mask, base_h_rl, rl_target)
    rr_target = torch.where(low_motion_mask, base_h_rr, rr_target)

    def get_mean_z(sensor_cfg):
        sensor = env.scene.sensors[sensor_cfg.name]
        ray_hits = sensor.data.ray_hits_w[..., 2]
        scan = sensor.data.pos_w[:, 2].unsqueeze(1) - ray_hits
        if torch.isnan(ray_hits).any() or torch.isinf(ray_hits).any() or torch.max(torch.abs(ray_hits)) > 1e6:
            scan[:] = 0.0
        return scan.mean(dim=-1)

    fl_z = get_mean_z(fl_cfg)
    fr_z = get_mean_z(fr_cfg)
    rl_z = get_mean_z(rl_cfg)
    rr_z = get_mean_z(rr_cfg)

    err_fl = (fl_z - fl_target) ** 2
    err_fr = (fr_z - fr_target) ** 2
    err_rl = (rl_z - rl_target) ** 2
    err_rr = (rr_z - rr_target) ** 2

    mse = (err_fl + err_fr + err_rl + err_rr) / 4.0


    reward = torch.exp(-mse / (std ** 2))
    terrain_roughness = env.log_manager.get_episode_sums(log_manager)
    reward = torch.where(terrain_roughness < height_threshold, reward, 0)

    return reward

def feet_pos_body_frame(env,
                        asset_cfg_feet: SceneEntityCfg = SceneEntityCfg("robot"),
                        ) -> torch.Tensor:

    foot_asset = env.scene[asset_cfg_feet.name]
    foot_pos_w = foot_asset.data.body_pos_w[:, asset_cfg_feet.body_ids, :]

    base_pos_w = foot_asset.data.root_pos_w
    base_quat_w = foot_asset.data.root_quat_w

    base_pos_expand = base_pos_w[:, None, :].expand_as(foot_pos_w)
    base_quat_expand = base_quat_w[:, None, :].expand(-1, foot_pos_w.size(1), -1)

    rel_pos_w = foot_pos_w - base_pos_expand

    rel_pos_b = quat_apply_inverse(base_quat_expand.reshape(-1, 4), rel_pos_w.reshape(-1, 3))
    rel_pos_b = rel_pos_b.view_as(rel_pos_w)
    return rel_pos_b


def reward_feet_position_xy_l2(
        env,
        asset_cfg_feet,
        target_xy,
        stand_still_scale,
        log_manager: str,
        terrain_reward_scale: float,
        height_threshold: float = 0.03,
):
    target_xy = torch.tensor(target_xy, device=env.device, dtype=torch.float32)

    feet_pos_b = feet_pos_body_frame(env, asset_cfg_feet)
    feet_xy = feet_pos_b[:, :, :2]

    dist = torch.norm(feet_xy - target_xy[None, :, :], dim=-1)
    feet_position_error = torch.sum(torch.square(dist), dim=-1)

    command = env.command_manager.get_command("base_velocity")
    vy = command[:, 1]
    yaw_rate = command[:, 2]
    use_trot = (torch.abs(vy) > 0.1) | (torch.abs(yaw_rate) > 0.1)

    penalty = torch.where(
        use_trot,
        feet_position_error,
        feet_position_error * stand_still_scale
    )
    terrain_roughness = env.log_manager.get_episode_sums(log_manager)
    penalty = torch.where(terrain_roughness < height_threshold, penalty, penalty * terrain_reward_scale)

    return penalty

def ang_vel_xy_l2_terrain(
        env: ManagerBasedRLEnv,
        log_manager: str,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        terrain_reward_scale: float = 0.3

) -> torch.Tensor:
    """Penalize xy-axis base angular velocity using L2 squared kernel."""
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]
    ang_xy_vel = asset.data.root_ang_vel_b[:, :2]
    penalty1 =  torch.sum(torch.square(ang_xy_vel), dim=1)
    ang_xy_vel[:,1]*=terrain_reward_scale
    penalty2 =  torch.sum(torch.square(ang_xy_vel), dim=1)
    terrain_roughness = env.log_manager.get_episode_sums(log_manager)
    penalty = torch.where(terrain_roughness < 0.03, penalty1, penalty2)

    return penalty

def lin_vel_z_l2_terrain(
        env: ManagerBasedRLEnv,
        log_manager: str,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        terrain_reward_scale: float = 0.3
) -> torch.Tensor:
    """Penalize z-axis base linear velocity using L2 squared kernel."""
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]
    penalty = torch.square(asset.data.root_lin_vel_b[:, 2])
    terrain_roughness = env.log_manager.get_episode_sums(log_manager)
    penalty = torch.where(terrain_roughness < 0.03, penalty, penalty *terrain_reward_scale)

    return penalty

def feet_stumble(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces_z = torch.abs(contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2])
    forces_xy = torch.linalg.norm(contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :2], dim=2)
    reward = torch.any(forces_xy > 4 * forces_z, dim=1).float()
    return reward

def wheel_differential_kinematics_penalty(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    log_manager: str,
    wheel_radius: float,
    track_width: float,
    height_threshold: float = 0.03,
    vy_threshold: float = 0.1,
) -> torch.Tensor:
    """
    Penalize deviation from differential drive kinematics on flat terrain when not moving laterally.
    
    Penalty = (V_left_real - V_left_target)^2 + (V_right_real - V_right_target)^2
    
    Applied only when:
    1. Terrain roughness < height_threshold
    2. Command lateral velocity abs(vy) < vy_threshold
    """
    # 1. 获取指令
    commands = env.command_manager.get_command(command_name)
    vx_cmd = commands[:, 0]
    vy_cmd = commands[:, 1]
    yaw_cmd = commands[:, 2]

    # 2. 计算理想线速度 (Linear Velocity Targets)
    half_width = track_width / 2.0
    target_lin_vel_left = vx_cmd - yaw_cmd * half_width
    target_lin_vel_right = vx_cmd + yaw_cmd * half_width

    # 3. 获取实际轮子线速度 (Actual Linear Velocities)
    asset: Articulation = env.scene[asset_cfg.name]
    # 注意：这里假设 asset_cfg 仅选择了4个轮子关节，且顺序为 [FL, FR, RL, RR]
    # 如果顺序不同，需要手动调整索引
    joint_vel = asset.data.joint_vel[:, asset_cfg.joint_ids]
    
    # 转换为线速度: v = omega * R
    vel_fl = joint_vel[:, 0] * wheel_radius
    vel_fr = joint_vel[:, 1] * wheel_radius
    vel_rl = joint_vel[:, 2] * wheel_radius
    vel_rr = joint_vel[:, 3] * wheel_radius

    # 计算左右侧平均速度
    avg_lin_vel_left = (vel_fl + vel_rl) / 2.0
    avg_lin_vel_right = (vel_fr + vel_rr) / 2.0

    # 4. 计算 L2 误差 (不带负号，负号在 config 的 weight 中设置)
    error_left = torch.square(avg_lin_vel_left - target_lin_vel_left)
    error_right = torch.square(avg_lin_vel_right - target_lin_vel_right)
    raw_penalty = error_left + error_right

    # 5. 计算 Mask (条件判断)
    
    # 条件1: 地形平坦 (Terrain is flat)
    terrain_roughness = env.log_manager.get_episode_sums(log_manager)
    is_flat_terrain = terrain_roughness < height_threshold

    # 条件2: 无明显横向移动指令 (Low lateral velocity command)
    is_low_lateral = torch.abs(vy_cmd) < vy_threshold

    # 综合 Mask
    apply_penalty_mask = is_flat_terrain & is_low_lateral

    # 6. 应用 Mask
    # 不满足条件时，惩罚为 0
    penalty = torch.where(apply_penalty_mask, raw_penalty, 0.0)
    
    return penalty


def action_smoothness_l2(env: ManagerBasedRLEnv) -> torch.Tensor:
    # Penalize changes in actions
    diff = torch.square(env.action_manager.action - 2 * env.action_manager.prev_action + env.action_manager.prev_prev_action)
    diff = diff * (env.action_manager.prev_action[:, :] != 0)  # ignore first step
    diff = diff * (env.action_manager.prev_prev_action[:, :] != 0)  # ignore second step
    return torch.sum(diff, dim=1)

