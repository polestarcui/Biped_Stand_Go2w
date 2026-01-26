# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import time
import torch
import pygame
import copy
from queue import Queue
from collections.abc import Sequence
from typing import TYPE_CHECKING
from threading import Thread
from dataclasses import MISSING
from itertools import product

from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass
from isaaclab.assets import Articulation
from isaaclab.envs.mdp import UniformVelocityCommandCfg
import isaaclab.utils.math as math_utils
from isaaclab.markers import VisualizationMarkers
import robot_lab.tasks.manager_based.locomotion.velocity.mdp as mdp

# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2022-2025, The Isaac Lab Project Developers


from .utils import is_robot_on_terrain

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class UniformThresholdVelocityCommand(mdp.UniformVelocityCommand):
    """Command generator that generates a velocity command in SE(2) from uniform distribution with threshold.

    This command generator automatically detects "pits" terrain and applies restrictions:
    - For pit terrains: only allow forward movement (no lateral or rotational movement)
    """

    cfg: mdp.UniformThresholdVelocityCommandCfg  # type: ignore
    """The configuration of the command generator."""

    def __init__(self, cfg: mdp.UniformThresholdVelocityCommandCfg, env: ManagerBasedEnv):
        """Initialize the command generator.

        Args:
            cfg: The configuration of the command generator.
            env: The environment.
        """
        super().__init__(cfg, env)
        # Track which robots were on pit terrain in the previous step
        self.was_on_pit = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def _resample_command(self, env_ids: Sequence[int]):
        """Resample velocity commands with threshold."""
        super()._resample_command(env_ids)
        # set small commands to zero
        self.vel_command_b[env_ids, :2] *= (torch.norm(self.vel_command_b[env_ids, :2], dim=1) > 0.2).unsqueeze(1)

    def _update_command(self):
        """Update commands and apply terrain-aware restrictions in real-time.

        This function:
        1. Calls parent's update to handle heading and standing envs
        2. Checks which robots are currently on pit terrain
        3. For robots leaving pits: resamples their commands
        4. For robots on pits: restricts to forward-only movement and sets heading to 0
        """
        # First, call parent's update command
        super()._update_command()

        # Check which robots are currently on pit terrain (real-time check every step)
        on_pits = is_robot_on_terrain(self._env, "pits")

        # Find robots that just left pit terrain (need to resample)
        left_pit_mask = self.was_on_pit & ~on_pits
        if left_pit_mask.any():
            left_pit_env_ids = torch.where(left_pit_mask)[0]
            # Resample commands for robots that left pits
            self._resample_command(left_pit_env_ids)

        # For robots currently on pits: restrict to forward-only movement with min/max speed
        if on_pits.any():
            pit_env_ids = torch.where(on_pits)[0]
            # Force forward-only movement with min and max speed limits
            self.vel_command_b[pit_env_ids, 0] = torch.clamp(
                torch.abs(self.vel_command_b[pit_env_ids, 0]), min=0.3, max=0.6
            )
            self.vel_command_b[pit_env_ids, 1] = 0.0  # no lateral movement
            self.vel_command_b[pit_env_ids, 2] = 0.0  # no yaw rotation
            # Set heading to 0 for pit robots
            if self.cfg.heading_command:
                self.heading_target[pit_env_ids] = 0.0

        # Update tracking state
        self.was_on_pit = on_pits


@configclass
class UniformThresholdVelocityCommandCfg(mdp.UniformVelocityCommandCfg):
    """Configuration for the uniform threshold velocity command generator."""

    class_type: type = UniformThresholdVelocityCommand


class DiscreteCommandController(CommandTerm):
    """
    Command generator that assigns discrete commands to environments.

    Commands are stored as a list of predefined integers.
    The controller maps these commands by their indices (e.g., index 0 -> 10, index 1 -> 20).
    """

    cfg: DiscreteCommandControllerCfg
    """Configuration for the command controller."""

    def __init__(self, cfg: DiscreteCommandControllerCfg, env: ManagerBasedEnv):
        """
        Initialize the command controller.

        Args:
            cfg: The configuration of the command controller.
            env: The environment object.
        """
        # Initialize the base class
        super().__init__(cfg, env)

        # Validate that available_commands is non-empty
        if not self.cfg.available_commands:
            raise ValueError("The available_commands list cannot be empty.")

        # Ensure all elements are integers
        if not all(isinstance(cmd, int) for cmd in self.cfg.available_commands):
            raise ValueError("All elements in available_commands must be integers.")

        # Store the available commands
        self.available_commands = self.cfg.available_commands

        # Create buffers to store the command
        # -- command buffer: stores discrete action indices for each environment
        self.command_buffer = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)

        # -- current_commands: stores a snapshot of the current commands (as integers)
        self.current_commands = [self.available_commands[0]] * self.num_envs  # Default to the first command

    def __str__(self) -> str:
        """Return a string representation of the command controller."""
        return (
            "DiscreteCommandController:\n"
            f"\tNumber of environments: {self.num_envs}\n"
            f"\tAvailable commands: {self.available_commands}\n"
        )

    """
    Properties
    """

    @property
    def command(self) -> torch.Tensor:
        """Return the current command buffer. Shape is (num_envs, 1)."""
        return self.command_buffer

    """
    Implementation specific functions.
    """

    def _update_metrics(self):
        """Update metrics for the command controller."""
        pass

    def _resample_command(self, env_ids: Sequence[int]):
        """Resample commands for the given environments."""
        sampled_indices = torch.randint(
            len(self.available_commands), (len(env_ids),), dtype=torch.int32, device=self.device
        )
        sampled_commands = torch.tensor(
            [self.available_commands[idx.item()] for idx in sampled_indices], dtype=torch.int32, device=self.device
        )
        self.command_buffer[env_ids] = sampled_commands

    def _update_command(self):
        """Update and store the current commands."""
        self.current_commands = self.command_buffer.tolist()


@configclass
class DiscreteCommandControllerCfg(CommandTermCfg):
    """Configuration for the discrete command controller."""

    class_type: type = DiscreteCommandController

    available_commands: list[int] = []
    """
    List of available discrete commands, where each element is an integer.
    Example: [10, 20, 30, 40, 50]
    """

class AsyncJoystickCommandTerm(mdp.UniformVelocityCommand):
    cfg: AsyncJoystickCommandCfg
    def __init__(self, cfg: AsyncJoystickCommandCfg, env: ManagerBasedRLEnv):

        super().__init__(cfg, env)
        self.JoyPlay = cfg.JoyPlay
        if self.JoyPlay:
            pygame.init()
            self.joystick = pygame.joystick.Joystick(0)
            self.joystick.init()

            self.vel_command_b = torch.zeros(self.num_envs, 3, device=self.device)
            self._vel_command_b = self.vel_command_b.clone()

            self.joystick_thread = Thread(target=self._read_joystick)
            self.joystick_thread.daemon = True
            self.joystick_thread.start()
            print("----------------------------------------joystick_thread start---------------------------------------------")

    def __del__(self):
        pygame.quit()

    def _read_joystick(self):
        while True:
            pygame.event.pump()
            left_x = torch.tensor(self.joystick.get_axis(1), device=self.device)
            left_y = torch.tensor(self.joystick.get_axis(0), device=self.device)
            right_x = torch.tensor(self.joystick.get_axis(3), device=self.device)

            self._vel_command_b[:, 0] = -left_x
            self._vel_command_b[:, 1] = -left_y
            self._vel_command_b[:, 2] = -right_x

            time.sleep(0.01)
 
    def _resample_command(self,env_ids: Sequence[int]):
        if not self.JoyPlay:
            super()._resample_command(env_ids)
            return

    def _update_command(self):
        if not self.JoyPlay:
            super()._update_command()
            return
        lin_vel_x_min, lin_vel_x_max = self.cfg.ranges.lin_vel_x
        self.vel_command_b[:, 0] = ((self._vel_command_b[:, 0] + 1) / 2) * (
                    lin_vel_x_max - lin_vel_x_min) + lin_vel_x_min

        lin_vel_y_min, lin_vel_y_max = self.cfg.ranges.lin_vel_y
        self.vel_command_b[:, 1] = ((self._vel_command_b[:, 1] + 1) / 2) * (
                    lin_vel_y_max - lin_vel_y_min) + lin_vel_y_min

        ang_vel_z_min, ang_vel_z_max = self.cfg.ranges.ang_vel_z
        self.vel_command_b[:, 2] = ((self._vel_command_b[:, 2] + 1) / 2) * (
                    ang_vel_z_max - ang_vel_z_min) + ang_vel_z_min

class AsyncJoystickCommandTermTerrain(mdp.UniformVelocityCommand):
    cfg: AsyncJoystickCommandCfg
    def __init__(self, cfg: AsyncJoystickCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.JoyPlay = cfg.JoyPlay
        if self.JoyPlay:
            pygame.init()
            self.joystick = pygame.joystick.Joystick(0)
            self.joystick.init()

            self.vel_command_b = torch.zeros(self.num_envs, 3, device=self.device)
            self._vel_command_b = self.vel_command_b.clone()

            self.button_state = {i: False for i in range(self.joystick.get_numbuttons())}
            self._last_button_state = self.button_state.copy()

            self.event_queue: Queue = Queue()

            self.joystick_thread = Thread(target=self._read_joystick)
            self.joystick_thread.daemon = True
            self.joystick_thread.start()
            print("----------------------------------------joystick_thread start---------------------------------------------")

    def __del__(self):
        pygame.quit()

    def _read_joystick(self):
        while True:
            pygame.event.pump()
            left_x = torch.tensor(self.joystick.get_axis(1), device=self.device)
            left_y = torch.tensor(self.joystick.get_axis(0), device=self.device)
            right_x = torch.tensor(self.joystick.get_axis(3), device=self.device)

            for i in self.button_state.keys():
                self._last_button_state[i] = self.button_state[i]
                self.button_state[i] = bool(self.joystick.get_button(i))
                if not self._last_button_state[i] and self.button_state[i]:
                    self.event_queue.put(("pressed", i))
                if self._last_button_state[i] and not self.button_state[i]:
                    self.event_queue.put(("released", i))

            self._vel_command_b[:, 0] = -left_x
            self._vel_command_b[:, 1] = -left_y
            self._vel_command_b[:, 2] = -right_x

            time.sleep(0.01)

    def poll_events(self):
        events = []
        while not self.event_queue.empty():
            events.append(self.event_queue.get())
        return events

    def _resample_command(self,env_ids: Sequence[int]):
        if not self.JoyPlay:
            if self.cfg.command_threshold:
                # sample velocity commands
                r = torch.empty(len(env_ids), device=self.device)
                # -- linear velocity - x direction
                self.vel_command_b[env_ids, 0] = r.uniform_(*self.cfg.ranges.lin_vel_x)
                self.vel_command_b[env_ids, 0] = torch.where(
                    self.vel_command_b[env_ids, 0].abs() < 0.1,
                   torch.zeros_like(self.vel_command_b[env_ids, 0]),
                    self.vel_command_b[env_ids, 0]
                )

                self.vel_command_b[env_ids, 1] = r.uniform_(*self.cfg.ranges.lin_vel_y)
                self.vel_command_b[env_ids, 1] = torch.where(
                    self.vel_command_b[env_ids, 1].abs() < 0.1,
                    torch.zeros_like(self.vel_command_b[env_ids, 1]),
                    self.vel_command_b[env_ids, 1]
                )

                self.vel_command_b[env_ids, 2] = r.uniform_(*self.cfg.ranges.ang_vel_z)
                self.vel_command_b[env_ids, 2] = torch.where(
                    self.vel_command_b[env_ids, 2].abs() < 0.1,
                    torch.zeros_like(self.vel_command_b[env_ids, 2]),
                    self.vel_command_b[env_ids, 2]
                )
                # heading target
                if self.cfg.heading_command:
                    self.heading_target[env_ids] = r.uniform_(*self.cfg.ranges.heading)
                    # update heading envs
                    self.is_heading_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_heading_envs
                self.is_standing_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_standing_envs
            else:
                super()._resample_command(env_ids)

            if hasattr(self._env.scene.terrain,'terrain_types') and self._env.scene.terrain.terrain_types is not None:
                full_mask = torch.zeros(self._env.num_envs, dtype=torch.bool, device=self.device)
                full_mask[env_ids] = (self._env.scene.terrain.terrain_types[env_ids] < self.cfg.rough_terrain_level)

                selected_envs = full_mask.nonzero(as_tuple=False).squeeze(-1)
                self.vel_command_b[selected_envs, 0] = torch.abs(self.vel_command_b[selected_envs, 0])
                self.vel_command_b[selected_envs, 1] = 0
                r_terrain = torch.empty(selected_envs.shape[0], device=self.device)
                self.heading_target[selected_envs] = r_terrain.uniform_(0, 0)

            return

    def _update_command(self):
        if not self.JoyPlay:
            super()._update_command()
            return
        # Joystick cmd conversion
        lin_vel_x_min, lin_vel_x_max = self.cfg.ranges.lin_vel_x
        self.vel_command_b[:, 0] = ((self._vel_command_b[:, 0] + 1) / 2) * (
                    lin_vel_x_max - lin_vel_x_min) + lin_vel_x_min

        lin_vel_y_min, lin_vel_y_max = self.cfg.ranges.lin_vel_y
        self.vel_command_b[:, 1] = ((self._vel_command_b[:, 1] + 1) / 2) * (
                    lin_vel_y_max - lin_vel_y_min) + lin_vel_y_min

        ang_vel_z_min, ang_vel_z_max = self.cfg.ranges.ang_vel_z
        self.vel_command_b[:, 2] = ((self._vel_command_b[:, 2] + 1) / 2) * (
                    ang_vel_z_max - ang_vel_z_min) + ang_vel_z_min


class AsyncJoystickCommandPhaseTerm(AsyncJoystickCommandTermTerrain):
    def __init__(self, cfg: AsyncJoystickCommandPhaseCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.phase = torch.zeros(self.num_envs, 1, device=self.device)
        self.cycle_time = cfg.cycle_time

    def _resample_command(self,env_ids: Sequence[int]):
        super()._resample_command(env_ids)
        # self.phase[env_ids] += self._env.step_dt / self.cycle_time
        self.phase[env_ids] = torch.rand((len(env_ids), 1), device=self.device)

    def _update_command(self):
        super()._update_command()
        self.phase = self._env.episode_length_buf[:, None] * self._env.step_dt / self.cycle_time

    @property
    def command(self) -> torch.Tensor:
        phase = self.phase * 2 * torch.pi
        return torch.cat([
            self.vel_command_b,#3
            torch.sin(phase),
            torch.cos(phase)
        ], dim=-1)
        
class UniformVelTerrainCmd(CommandTerm):
    cfg: UniformVelTerrainCmdCfg
    
    def __init__(self, cfg: UniformVelTerrainCmdCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        # obtain the robot asset
        # -- robot
        self.robot: Articulation = env.scene[cfg.asset_name]

        # crete buffers to store the command
        # -- command: x vel, y vel, yaw vel, heading
        self.vel_command_b = torch.zeros(self.num_envs, 3, device=self.device)
        self.heading_target = torch.zeros(self.num_envs, device=self.device)
        self.is_heading_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.is_standing_env = torch.zeros_like(self.is_heading_env)

        # -- metrics
        self.metrics["error_vel_xy"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_vel_yaw"] = torch.zeros(self.num_envs, device=self.device)
        if self.cfg.use_phase_cmd:
            self.phase = torch.zeros(self.num_envs, 1, device=self.device)
        self.cycle_time = cfg.cycle_time
        self.max_angular_envs = cfg.max_angular_envs
        self.limit_vel_envs = cfg.limit_vel_envs
        self.stop_heading = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # 获取当前环境的地形类型索引  
        self.terrain_types = list(env.scene.terrain.cfg.terrain_generator.sub_terrains.keys())
        if not isinstance(self.cfg.ranges, dict):
            single_range = cfg.ranges
            expanded_ranges = {}
            for t_name in self.terrain_types:
                expanded_ranges[t_name] = copy.deepcopy(single_range)
            self.cfg.ranges = expanded_ranges
        assert set(self.terrain_types) == set(list(self.cfg.ranges.keys())), \
            "Terrain types in cfg.ranges do not match those in terrain generator config."
        self.terrain_type_to_id = {name: i for i, name in enumerate(self.terrain_types)}
        self.global_env_terrain_idx = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
        for t_type in self.terrain_types:
            ids = is_robot_on_terrain(self._env, t_type).nonzero(as_tuple=True)[0]
            if len(ids) > 0:
                self.global_env_terrain_idx[ids] = self.terrain_type_to_id[t_type]
        # 初始化累计指令和最大位移
        self.commands_xy_accumulation = torch.zeros(self.num_envs, 2, device=self.device)
        self.dt = self._env.step_dt
        self.max_episode_length = self._env.max_episode_length
        self.target_dist = env.scene.terrain.cfg.terrain_generator.size[0] * 0.625
        self.max_move_distance = torch.zeros(self.num_envs, device=self.device)
        self.env_origins = env.scene.env_origins
        
        # 极限指令组合
        limit_options_x = [-1, 1]
        limit_options_y = [-1, 1]
        limit_options_z = [-1, 0, 1] # 允许 Yaw 为 0，即直线冲刺
        self.limit_vel_combinations = torch.tensor(
            list(product(limit_options_x, limit_options_y, limit_options_z)),
            dtype=torch.long, 
            device=self.device
        )
        
        self.last_is_limit_vel = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def __str__(self) -> str:
        """Return a string representation of the command generator."""
        msg = "UniformVelocityCommand:\n"
        msg += f"\tCommand dimension: {tuple(self.command.shape[1:])}\n"
        msg += f"\tResampling time range: {self.cfg.resampling_time_range}\n"
        msg += f"\tHeading command: {self.cfg.heading_command}\n"
        if self.cfg.heading_command:
            msg += f"\tHeading probability: {self.cfg.rel_heading_envs}\n"
        msg += f"\tStanding probability: {self.cfg.rel_standing_envs}\n"
        msg += f"\tMax angular vel envs: {self.max_angular_envs}\n"
        msg += f"\tLimit linear vel envs: {self.limit_vel_envs}\n"
        for t_type in self.terrain_types:
            msg += f"\tTerrain type '{t_type}' command ranges: {self.cfg.ranges[t_type]}"
        return msg

    @property
    def command(self) -> torch.Tensor:
        if self.cfg.use_phase_cmd:
            phase = self.phase * 2 * torch.pi
            return torch.cat([self.vel_command_b, torch.sin(phase), torch.cos(phase)], dim=-1)
        return self.vel_command_b

    def _update_metrics(self):
        # time for which the command was executed
        max_command_time = self.cfg.resampling_time_range[1]
        max_command_step = max_command_time / self._env.step_dt
        # logs data
        self.metrics["error_vel_xy"] += (
            torch.norm(self.vel_command_b[:, :2] - self.robot.data.root_lin_vel_b[:, :2], dim=-1) / max_command_step
        )
        self.metrics["error_vel_yaw"] += (
            torch.abs(self.vel_command_b[:, 2] - self.robot.data.root_ang_vel_b[:, 2]) / max_command_step
        )
    
    def reset(self, env_ids: Sequence[int] | None = None):
        self.commands_xy_accumulation[env_ids] = 0.0
        self.max_move_distance[env_ids] = 0.0
        extra = super().reset(env_ids)
        return extra

    def _terrain_cmd_sample(self, dim: str, env_ids: torch.Tensor, min_abs_vel: torch.Tensor | None = None):
        """根据不同地形sample不同指令"""
        cmd = torch.zeros(len(env_ids), device=self.device)
        batch_terrain_idxs = self.global_env_terrain_idx[env_ids]
        
        for t_type in self.terrain_types:
            t_id = self.terrain_type_to_id[t_type]
            mask = (batch_terrain_idxs == t_id)
            
            if mask.any():
                count = mask.sum().item()
                if dim == "x":
                    r = self.cfg.ranges[t_type].lin_vel_x
                elif dim == "y":
                    r = self.cfg.ranges[t_type].lin_vel_y
                elif dim == "z":
                    r = self.cfg.ranges[t_type].ang_vel_z
                elif dim == "heading":
                    r = self.cfg.ranges[t_type].heading
                
                sampled_vals = torch.empty(count, device=self.device).uniform_(*r) # type: ignore

                if min_abs_vel is not None and (dim == "x" or dim == "y"):
                    lower_bound = min_abs_vel[mask]
                    
                    max_abs = max(abs(r[0]), abs(r[1]))
                    lower_bound = torch.clamp(lower_bound, max=max_abs)

                    # 重新采样 Magnitude: [lower_bound, max_abs]
                    mag = torch.empty(count, device=self.device).uniform_(0, 1) * (max_abs - lower_bound) + lower_bound
                    
                    if r[0] >= 0:
                        sampled_vals = mag
                    elif r[1] <= 0:
                        sampled_vals = -mag
                    else: 
                        sign = torch.sign(torch.empty(count, device=self.device).uniform_(-1, 1))
                        sign = torch.where(sign == 0, torch.ones_like(sign), sign) 
                        sampled_vals = mag * sign
                
                cmd[mask] = sampled_vals
        
        return cmd
        
    def _get_cmd_board(self, dim: str, env_ids: torch.Tensor):
        """根据预计算的地形类型获取速度指令边界"""
        cmd_min = torch.zeros(len(env_ids), device=self.device)
        cmd_max = torch.zeros(len(env_ids), device=self.device)
        
        batch_terrain_idxs = self.global_env_terrain_idx[env_ids]

        for t_type in self.terrain_types:
            t_id = self.terrain_type_to_id[t_type]
            mask = (batch_terrain_idxs == t_id)
            
            if mask.any():
                if dim == "x":
                    r = self.cfg.ranges[t_type].lin_vel_x
                elif dim == "y":
                    r = self.cfg.ranges[t_type].lin_vel_y
                elif dim == "z":
                    r = self.cfg.ranges[t_type].ang_vel_z
                else:
                    continue
                
                cmd_min[mask] = r[0]
                cmd_max[mask] = r[1]
                
        return cmd_min, cmd_max
    
    def _resample_command(self, env_ids: Sequence[int]):
        _env_ids = torch.tensor(env_ids, device=self.device)
        
        # 计算剩余距离: 目标距离 - 已经指令累积走过的距离 * 上一次重采样时间
        dist_covered = torch.norm(self.commands_xy_accumulation[env_ids], dim=1) * self.cfg.resampling_time_range[0]
        remaining_dist = torch.clamp(self.target_dist - dist_covered, min=0.0)
        
        # 计算剩余时间: (最大步数 - 当前步数) * dt
        time_left = (self.max_episode_length - self._env.episode_length_buf[env_ids]) * self.dt
        # 计算下限速度: 距离 / 时间
        vel_low_bound = torch.zeros(len(env_ids), device=self.device)
        # 避免除以零或负数时间
        valid_time_mask = time_left > 1e-4
        if valid_time_mask.any():
            vel_low_bound[valid_time_mask] = remaining_dist[valid_time_mask] / time_left[valid_time_mask]

        # 根据不同地形类型采样速度指令
        self.vel_command_b[env_ids, 0] = self._terrain_cmd_sample("x", _env_ids, min_abs_vel=vel_low_bound)
        self.vel_command_b[env_ids, 0] = torch.where(
                    self.vel_command_b[env_ids, 0].abs() < 0.1,
                   torch.zeros_like(self.vel_command_b[env_ids, 0]),
                    self.vel_command_b[env_ids, 0]
                )
        self.vel_command_b[env_ids, 1] = self._terrain_cmd_sample("y", _env_ids, min_abs_vel=vel_low_bound)
        self.vel_command_b[env_ids, 1] = torch.where(
                    self.vel_command_b[env_ids, 1].abs() < 0.1,
                   torch.zeros_like(self.vel_command_b[env_ids, 1]),
                    self.vel_command_b[env_ids, 1]
                )
        self.vel_command_b[env_ids, 2] = self._terrain_cmd_sample("z", _env_ids)
        self.vel_command_b[env_ids, 2] = torch.where(
                    self.vel_command_b[env_ids, 2].abs() < 0.1,
                   torch.zeros_like(self.vel_command_b[env_ids, 2]),
                    self.vel_command_b[env_ids, 2]
                )
        
        # 计算heading和stand
        r = torch.empty(len(env_ids), device=self.device)
        if self.cfg.heading_command:
            self.heading_target[env_ids] = self._terrain_cmd_sample("heading", _env_ids)
            # update heading envs
            self.is_heading_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_heading_envs
        # update standing envs
        self.is_standing_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_standing_envs
        
        # 静止环境sample最大转向
        standing_env_ids = self.is_standing_env.nonzero(as_tuple=False).flatten()
        if len(standing_env_ids) > 0:
            self.vel_command_b[standing_env_ids, :] = 0.0
            ang_vel_rand = torch.rand(len(standing_env_ids), device=self.device)
            add_ang_mask = ang_vel_rand < self.max_angular_envs
            add_ang_env_ids = standing_env_ids[add_ang_mask]
            if self.max_angular_envs > 0 and len(add_ang_env_ids) > 0:
                direction_rand = torch.rand(len(add_ang_env_ids), device=self.device)
                min_z, max_z = self._get_cmd_board("z", add_ang_env_ids)
                self.vel_command_b[add_ang_env_ids, 2] = torch.where(direction_rand < 0.5, min_z, max_z)
                self.stop_heading[add_ang_env_ids] = True
        
        limit_vel_env_ids = (self.is_standing_env == 0).nonzero(as_tuple=False).flatten()
        
        # 非静止环境sample极限速度
        current_ids = env_ids
        mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        mask[current_ids] = True
        target_limit_ids = limit_vel_env_ids[mask[limit_vel_env_ids]]

        if self.limit_vel_envs > 0 and len(target_limit_ids) > 0:
            limit_prob = torch.rand(len(target_limit_ids), device=self.device)
            execute_limit_mask = limit_prob < self.limit_vel_envs
            execute_ids = target_limit_ids[execute_limit_mask]

            if len(execute_ids) > 0:
                
                num_combs = self.limit_vel_combinations.shape[0]
                comb_indices = torch.randint(0, num_combs, (len(execute_ids),), device=self.device)
                selected_combs = self.limit_vel_combinations[comb_indices] # (N, 3)
                
                min_x, max_x = self._get_cmd_board("x", execute_ids)
                min_y, max_y = self._get_cmd_board("y", execute_ids)
                min_z, max_z = self._get_cmd_board("z", execute_ids)
                
                vals_x = torch.zeros_like(min_x)
                vals_x = torch.where(selected_combs[:, 0] == -1, min_x, vals_x)
                vals_x = torch.where(selected_combs[:, 0] == 1, max_x, vals_x)
                
                vals_y = torch.zeros_like(min_y)
                vals_y = torch.where(selected_combs[:, 1] == -1, min_y, vals_y)
                vals_y = torch.where(selected_combs[:, 1] == 1, max_y, vals_y)
                
                vals_z = torch.zeros_like(min_z)
                vals_z = torch.where(selected_combs[:, 2] == -1, min_z, vals_z)
                vals_z = torch.where(selected_combs[:, 2] == 1, max_z, vals_z)
                
                self.vel_command_b[execute_ids, 0] = vals_x
                self.vel_command_b[execute_ids, 1] = vals_y
                self.vel_command_b[execute_ids, 2] = vals_z
                
                self.stop_heading[execute_ids] = True
        
        # 特殊地形只sample前进
        if hasattr(self._env.scene.terrain,'terrain_types') and self._env.scene.terrain.terrain_types is not None:
            full_mask = torch.zeros(self._env.num_envs, dtype=torch.bool, device=self.device)
            full_mask[env_ids] = (self._env.scene.terrain.terrain_types[env_ids] < self.cfg.rough_terrain_level)

            selected_envs = full_mask.nonzero(as_tuple=False).squeeze(-1)
            # self.vel_command_b[selected_envs, 0] = torch.abs(self.vel_command_b[selected_envs, 0])
            self.vel_command_b[selected_envs, 0] = self.vel_command_b[selected_envs, 0]
            self.vel_command_b[selected_envs, 1] = 0
            r_terrain = torch.empty(selected_envs.shape[0], device=self.device)
            self.heading_target[selected_envs] = r_terrain.uniform_(0, 0)
            self.stop_heading[selected_envs] = False
        if self.cfg.use_phase_cmd:
            self.phase[env_ids] = torch.rand((len(env_ids), 1), device=self.device)
        self.commands_xy_accumulation[env_ids] += self.vel_command_b[env_ids, :2]
        
    def _update_command(self):
        # 停止heading更新
        stop_heading_env_ids = self.stop_heading.nonzero(as_tuple=False).flatten()
        if len(stop_heading_env_ids) > 0:
            self.is_heading_env[stop_heading_env_ids] = False
            
        # Compute angular velocity from heading direction
        if self.cfg.heading_command:
            # resolve indices of heading envs
            env_ids = self.is_heading_env.nonzero(as_tuple=False).flatten()
            # compute angular velocity
            if len(env_ids) > 0:
                heading_error = math_utils.wrap_to_pi(self.heading_target[env_ids] - self.robot.data.heading_w[env_ids])
                min_z, max_z = self._get_cmd_board("z", env_ids)
                
                self.vel_command_b[env_ids, 2] = torch.clip(
                    self.cfg.heading_control_stiffness * heading_error,
                    min=min_z,
                    max=max_z,
                )
        if self.cfg.use_phase_cmd:
            self.phase = self._env.episode_length_buf[:, None] * self._env.step_dt / self.cycle_time
        current_dist = torch.norm(self.robot.data.root_pos_w[:, :2] - self.env_origins[:, :2], dim=1)
        self.max_move_distance = torch.max(self.max_move_distance, current_dist)

    def _set_debug_vis_impl(self, debug_vis: bool):
        # set visibility of markers
        # note: parent only deals with callbacks. not their visibility
        if debug_vis:
            # create markers if necessary for the first time
            if not hasattr(self, "goal_vel_visualizer"):
                # -- goal
                self.goal_vel_visualizer = VisualizationMarkers(self.cfg.goal_vel_visualizer_cfg)
                # -- current
                self.current_vel_visualizer = VisualizationMarkers(self.cfg.current_vel_visualizer_cfg)
            # set their visibility to true
            self.goal_vel_visualizer.set_visibility(True)
            self.current_vel_visualizer.set_visibility(True)
        else:
            if hasattr(self, "goal_vel_visualizer"):
                self.goal_vel_visualizer.set_visibility(False)
                self.current_vel_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        # check if robot is initialized
        # note: this is needed in-case the robot is de-initialized. we can't access the data
        if not self.robot.is_initialized:
            return
        # get marker location
        # -- base state
        base_pos_w = self.robot.data.root_pos_w.clone()
        base_pos_w[:, 2] += 0.5
        # -- resolve the scales and quaternions
        vel_des_arrow_scale, vel_des_arrow_quat = self._resolve_xy_velocity_to_arrow(self.command[:, :2])
        vel_arrow_scale, vel_arrow_quat = self._resolve_xy_velocity_to_arrow(self.robot.data.root_lin_vel_b[:, :2])
        # display markers
        self.goal_vel_visualizer.visualize(base_pos_w, vel_des_arrow_quat, vel_des_arrow_scale)
        self.current_vel_visualizer.visualize(base_pos_w, vel_arrow_quat, vel_arrow_scale)

    """
    Internal helpers.
    """

    def _resolve_xy_velocity_to_arrow(self, xy_velocity: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Converts the XY base velocity command to arrow direction rotation."""
        # obtain default scale of the marker
        default_scale = self.goal_vel_visualizer.cfg.markers["arrow"].scale
        # arrow-scale
        arrow_scale = torch.tensor(default_scale, device=self.device).repeat(xy_velocity.shape[0], 1)
        arrow_scale[:, 0] *= torch.linalg.norm(xy_velocity, dim=1) * 3.0
        # arrow-direction
        heading_angle = torch.atan2(xy_velocity[:, 1], xy_velocity[:, 0])
        zeros = torch.zeros_like(heading_angle)
        arrow_quat = math_utils.quat_from_euler_xyz(zeros, zeros, heading_angle)
        # convert everything back from base to world frame
        base_quat_w = self.robot.data.root_quat_w
        arrow_quat = math_utils.quat_mul(base_quat_w, arrow_quat)

        return arrow_scale, arrow_quat

@configclass
class AsyncJoystickCommandCfg(UniformVelocityCommandCfg):

    class_type: type = AsyncJoystickCommandTerm
    joystick_index: int = 0
    polling_rate: float = 0.01
    JoyPlay:bool = False
    rough_terrain_level:float = 0.0
    command_threshold:bool = False


@configclass
class AsyncJoystickCommandPhaseCfg(AsyncJoystickCommandCfg):

    class_type: type = AsyncJoystickCommandPhaseTerm
    cycle_time:float = 0.5

@configclass
class UniformVelTerrainCmdCfg(UniformVelocityCommandCfg):

    class_type: type = UniformVelTerrainCmd
    rough_terrain_level:float = 0.0
    cycle_time:float = 0.5
    max_angular_envs: float = 0.2
    limit_vel_envs: float = 0.2
    ranges: dict[str, mdp.UniformVelocityCommandCfg.Ranges] | mdp.UniformVelocityCommandCfg.Ranges = MISSING # 当前指令范围
    terrain_max_ranges: dict[str, mdp.UniformVelocityCommandCfg.Ranges] = MISSING # type:ignore 地形最大指令范围
    curriculum_schedule: list[dict] | None = None 
    use_phase_cmd: bool = True
    