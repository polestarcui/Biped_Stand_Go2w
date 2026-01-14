# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import time
import torch
import pygame
from queue import Queue
from collections.abc import Sequence
from typing import TYPE_CHECKING
from threading import Thread

from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass
from isaaclab.envs.mdp import UniformVelocityCommandCfg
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
