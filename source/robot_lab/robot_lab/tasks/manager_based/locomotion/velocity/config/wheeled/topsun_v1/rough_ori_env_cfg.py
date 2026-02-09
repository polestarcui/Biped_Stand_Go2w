# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
from isaaclab.managers import SceneEntityCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from copy import deepcopy

from robot_lab.assets.topsun import TOPSUN_250_CFG
from robot_lab.tasks.manager_based.locomotion.velocity.velocity_ori_env_cfg import (
    LocomotionVelocityRoughEnvCfgV0,
)

##
# Pre-defined configs
##
import math
from dataclasses import MISSING

import isaaclab.sim as sim_utils
import torch
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import (
    ContactSensorCfg,
    RayCasterCfg,
    patterns,
    CameraCfg,
    RayCasterCameraCfg,
    TiledCameraCfg,
)
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise
import robot_lab.tasks.manager_based.locomotion.velocity.mdp as mdp

@configclass
class Topsun250RoughV1EnvCfg(LocomotionVelocityRoughEnvCfgV0):
    base_link_name = "base"
    foot_link_name = ".*_foot"

    # fmt: off
    leg_joint_names = [
        "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
        "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
        "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
        "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
    ]
    wheel_joint_names = [
        "FL_foot_joint", "FR_foot_joint", "RL_foot_joint", "RR_foot_joint",
    ]
    joint_names = leg_joint_names + wheel_joint_names

    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        self.scene.terrain=TerrainImporterCfg(
            prim_path="/World/ground",
            terrain_type="generator",
            terrain_generator=mdp.ROUGH_NORMAL_CFG,
            max_init_terrain_level=5,
            collision_group=-1,
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="multiply",
                restitution_combine_mode="multiply",
                static_friction=1.0,
                dynamic_friction=1.0,
            ),
            visual_material=sim_utils.MdlFileCfg(
                mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
                project_uvw=True,
                texture_scale=(0.25, 0.25),
            ),
            debug_vis=False,
        )
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15

        # update sensor update periods
        # we tick all the sensors based on the smallest update period (physics update period)
        if self.scene.height_scanner is not None:
            self.scene.height_scanner.update_period = self.decimation * self.sim.dt
        if self.scene.contact_forces is not None:
            self.scene.contact_forces.update_period = self.sim.dt

        # check if terrain levels curriculum is enabled - if so, enable curriculum for terrain generator
        # this generates terrains with increasing difficulty and is useful for training
        if getattr(self.curriculum, "terrain_levels", None) is not None:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = True
        else:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = False

        self.scene.robot = TOPSUN_250_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/base"
        self.scene.height_scanner_base.prim_path = "{ENV_REGEX_NS}/Robot/base"
        self.scene.height_scanner_base_up.prim_path = "{ENV_REGEX_NS}/Robot/base"
        self.scene.height_scanner_log.prim_path = "{ENV_REGEX_NS}/Robot/base"
        self.scene.foot_scanners_FL.prim_path = "{ENV_REGEX_NS}/Robot/FL_foot"
        self.scene.foot_scanners_FR.prim_path = "{ENV_REGEX_NS}/Robot/FR_foot"
        self.scene.foot_scanners_RL.prim_path = "{ENV_REGEX_NS}/Robot/RL_foot"
        self.scene.foot_scanners_RR.prim_path = "{ENV_REGEX_NS}/Robot/RR_foot"
        # scale down the terrains because the robot is small
        self.scene.terrain.terrain_generator.sub_terrains["boxes"].grid_height_range = (0.025, 0.1)
        self.scene.terrain.terrain_generator.sub_terrains["random_rough"].noise_range = (0.01, 0.06)
        self.scene.terrain.terrain_generator.sub_terrains["random_rough"].noise_step = 0.01

        # reduce action scale
        self.actions.joint_pos.scale = {".*_hip_joint": 0.25, "^(?!.*_hip_joint).*": 0.25}
        self.actions.joint_vel.scale = 5.0
        self.actions.joint_pos.joint_names = self.leg_joint_names
        self.actions.joint_vel.joint_names = self.wheel_joint_names

        # event
        self.events.physics_material.params["asset_cfg"].body_names = ".*"
        # self.events.physics_material_feet.params["asset_cfg"].body_names = self.foot_link_name

        self.events.randomize_rigid_body_mass_base.params["asset_cfg"].body_names=self.base_link_name
        self.events.randomize_rigid_body_mass_others.params["asset_cfg"].body_names="^(?!.*base).*"
        self.events.randomize_com_positions.params["asset_cfg"].body_names=self.base_link_name
        self.events.randomize_com_positions_other.params["asset_cfg"].body_names="^(?!.*base).*"
        self.events.randomize_apply_external_force_torque.params["asset_cfg"].body_names=self.base_link_name
        self.events.physics_material = None
        # self.events.physics_material_feet = None
        # self.events.randomize_com_positions = None
        # self.events.randomize_com_positions_other = None
        # self.events.randomize_rigid_body_mass_base = None
        # self.events.randomize_rigid_body_mass_others = None
        self.events.randomize_apply_external_force_torque = None
        self.events.push_robot = None
        self.events.reset_base.params = {
            "pose_range": {"x": (-0.0, 0.0), "y": (-0.0, 0.0), "yaw": (-0, 0)},
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        }

        self.observations.policy.enable_corruption = True

        self.observations.policy.base_ang_vel.scale = 0.25
        self.observations.policy.joint_pos.scale = 1.0
        self.observations.policy.joint_vel.scale = 0.05
        self.observations.policy.joint_pos.params["asset_cfg"].joint_names = self.leg_joint_names
        self.observations.policy.joint_vel.params["asset_cfg"].joint_names = self.joint_names

        self.observations.critic.base_ang_vel.scale = 0.25
        self.observations.critic.joint_pos.scale = 1.0
        self.observations.critic.joint_vel.scale = 0.05
        self.observations.critic.joint_pos.params["asset_cfg"].joint_names = self.leg_joint_names
        self.observations.critic.joint_vel.params["asset_cfg"].joint_names = self.joint_names

        self.observations.policy.history_length = 10
        self.observations.policy.flatten_history_dim = True
        self.observations.single_obs = deepcopy(self.observations.policy)
        self.observations.single_obs.history_length = 1
        self.observations.single_obs.flatten_history_dim = True

        # rewards
        self.rewards.track_lin_vel_xy_exp.weight = 3.0
        self.rewards.track_lin_vel_xy_coarse.weight = 0.0
        self.rewards.track_lin_vel_xy_exp_frame.weight =0.0
        self.rewards.track_ang_vel_z_exp.weight = 1.5
        self.rewards.lin_vel_z_l2.weight = -2.0
        self.rewards.ang_vel_xy_l2.weight = -0.05
        self.rewards.flat_orientation_l2.weight = -3.0
        self.rewards.base_height_l2.weight = -50
        self.rewards.base_height_l2.params["target_height"] = 0.48
        # self.rewards.dof_torques_l2.weight = -2.0e-6

        self.rewards.dof_torques_limit.weight = 0.0
        self.rewards.dof_vel_limit.weight = 0.0
        self.rewards.dof_pos_limits.weight = 0.0

        self.rewards.action_rate_l2.weight = -0.0005
        self.rewards.dof_acc_l2.weight = -2.0e-7
        self.rewards.stand_vel.weight = 0.0

        self.rewards.undesired_contacts.weight = -1.0
        self.rewards.feet_stumble.weight = 0.0
        self.rewards.wheel_vel_penalty.weight = -0.0001
        self.rewards.orientation_tracking.weight = -0.0
        self.rewards.no_scan_up.weight = 0.0

        self.rewards.hip_pos_penalty.weight = -0.85
        self.rewards.thigh_pos_penalty.weight = -1.0
        self.rewards.calf_pos_penalty.weight = -1.0

        self.rewards.phase_height.weight = 0.0
        # self.rewards.contact_phase.weight = -1.0
        self.rewards.feet_xy_target.weight = -1.0

        # self.rewards.contact_phase.params["sensor_cfg"].body_names = self.foot_link_name
        self.rewards.base_height_l2.params["asset_cfg"].body_names = self.base_link_name
        self.rewards.undesired_contacts.params["sensor_cfg"].body_names =  ".*_thigh|.*_calf"
        self.rewards.feet_stumble.params["sensor_cfg"].body_names = self.foot_link_name
        # self.rewards.undesired_contacts.params["sensor_cfg"].body_names =  [self.base_link_name,".*_hipx"]
        self.rewards.dof_vel_l2.params["asset_cfg"].joint_names = ".*"
        self.rewards.dof_torques_limit.params["asset_cfg"].joint_names = ".*"
        self.rewards.dof_vel_limit.params["asset_cfg"].joint_names = ".*"

        self.rewards.wheel_vel_penalty.params["sensor_cfg"].body_names = self.foot_link_name
        self.rewards.wheel_vel_penalty.params["asset_cfg"].joint_names = self.wheel_joint_names
        self.rewards.stand_vel.params["asset_cfg"].joint_names = self.joint_names
        self.rewards.hip_pos_penalty.params["asset_cfg"].joint_names = ".*_hip_joint"
        self.rewards.thigh_pos_penalty.params["asset_cfg"].joint_names = ".*_thigh_joint"
        self.rewards.calf_pos_penalty.params["asset_cfg"].joint_names = ".*_calf_joint"
        self.rewards.feet_xy_target.params["asset_cfg_feet"].body_names = self.foot_link_name
        self.rewards.feet_xy_target.params["target_xy"] = [
                                        [0.30,  0.19],   # FL
                                        [0.30, -0.19],   # FR
                                        [-0.30,  0.19],  # RL
                                        [-0.30, -0.19],  # RR
                                    ]
        self.rewards.dof_torques_l2.params["asset_cfg"].joint_names = self.leg_joint_names
        self.rewards.dof_acc_l2.params["asset_cfg"].joint_names = self.leg_joint_names
        self.rewards.track_lin_vel_xy_exp.params["std"] = 0.5
        self.rewards.track_ang_vel_z_exp.params["std"] = 0.5
        self.rewards.track_lin_vel_xy_exp_frame.params["std"] = 0.5
        self.rewards.track_lin_vel_xy_coarse.params["std"] = 0.7
        self.rewards.lin_vel_z_l2.params["terrain_reward_scale"] = 0.0
        self.rewards.ang_vel_xy_l2.params["terrain_reward_scale"] = 0.0
        self.rewards.feet_xy_target.params["terrain_reward_scale"] = 0.0
        self.rewards.base_height_l2.params["terrain_reward_scale"] = 0.0

        self.rewards.feet_air_time = None
        self.rewards.thigh_pos_penalty = None
        self.rewards.calf_pos_penalty = None
        self.rewards.dof_torques_l2 = None
        self.rewards.phase_height = None
        # self.rewards.feet_stumble=None

        # terminations
        self.terminations.bad_orientation.params["asset_cfg"].body_names = self.base_link_name
        # self.scene.num_envs = 10000

        # self.scene.terrain.terrain_type = "plane"
        # self.scene.terrain.terrain_generator = None
        # self.curriculum.terrain_levels = None

        self.commands.base_velocity.rough_terrain_level = 9
        self.commands.base_velocity.command_threshold = False

class OriginAlignedEnvCfg(Topsun250RoughV1EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.contact_phase = None
        self.rewards.stand_stance = RewTerm(
            func=mdp.stand_stance_reward,
            weight=1.0, 
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=self.foot_link_name),
                "contact_force_threshold": 1.0,
                "log_manager": "terrain_scan",
                "terrain_reward_scale": 0.05,
            }
        )
        self.commands.base_velocity = mdp.UniformVelTerrainCmdCfg(
            asset_name="robot",
            resampling_time_range=(5.0, 5.0),
            rel_standing_envs=0.1,
            rel_heading_envs=1.0,
            heading_command=False, # note here, no heading command!
            heading_control_stiffness=0.5,
            debug_vis=True,
            cycle_time=0.5,
            rough_terrain_level=0,
            use_phase_cmd=False,
            ranges = mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-math.pi, math.pi)
            ),
            terrain_max_ranges={
                "pyramid_stairs": mdp.UniformVelocityCommandCfg.Ranges( 
                lin_vel_x=(-1.5, 1.5), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0), heading=(-math.pi, math.pi)
            ),
                "pyramid_stairs_inv": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.5, 1.5), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0), heading=(-math.pi, math.pi)
            ),
                "box": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.5, 1.5), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-math.pi, math.pi)
            ),
                "random_rough": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-2.0, 2.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-math.pi, math.pi)
            ),
                "flat": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-3.0, 3.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-2.5, 2.5), heading=(-math.pi, math.pi)
            ),
                "hf_pyramid_slope": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-2.0, 2.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-math.pi, math.pi)
            ),
                "hf_pyramid_slope_inv": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-2.0, 2.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-math.pi, math.pi)
            ),
                },
            curriculum_schedule=[
            {'iter': 60000, 'lin_vel_x': [-3.0, 3.0], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-2.5, 2.5], 'heading': [-math.pi, math.pi]},
            {'iter': 55000, 'lin_vel_x': [-2.5, 2.5], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-2.0, 2.0], 'heading': [-math.pi, math.pi]},
            {'iter': 50000, 'lin_vel_x': [-2.0, 2.0], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-2.0, 2.0], 'heading': [-math.pi, math.pi]},
            ], # 根据iter倒序排布
        )

class OriginAlignedEnvCfgV2(OriginAlignedEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.events.randomize_rigid_body_material = EventTerm(
            func=mdp.randomize_rigid_body_material,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
                "static_friction_range": (0.2, 1.3),
                "dynamic_friction_range": (0.2, 1.3),
                "restitution_range": (0.0, 0.5),
                "num_buckets": 512,
                "make_consistent": True
            },
        )

        self.events.randomize_actuator_gains = EventTerm(
            func=mdp.randomize_actuator_gains,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
                "stiffness_distribution_params": (0.9, 1.1),
                "damping_distribution_params": (0.9, 1.1),
                "operation": "scale",
                "distribution": "uniform",
            },
        )
        
        self.events.randomize_push_robot = EventTerm(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(10.0, 15.0),
            params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}},
        )
        
        
        self.events.randomize_apply_external_force_torque = EventTerm(
            func=mdp.apply_external_force_torque,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="base"),
                "force_range": (-10.0, 10.0),
                "torque_range": (-10.0, 10.0),
            },
        )
        
        self.events.reset_base = EventTerm(
            func=mdp.reset_root_state_uniform,
            mode="reset",
            params={
                "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (0.0, 0.2), "yaw": (-3.14, 3.14)},
                "velocity_range": {
                    "x": (-0.5, 0.5),
                    "y": (-0.5, 0.5),
                    "z": (-0.5, 0.5),
                    "roll": (-0.5, 0.5),
                    "pitch": (-0.5, 0.5),
                    "yaw": (-0.5, 0.5),
                },
            },
        )


class OriginAlignedEnvCfgV3Hard(OriginAlignedEnvCfgV2):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.stand_stance = RewTerm(
            func=mdp.stand_stance_reward,
            weight=0.2, 
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=self.foot_link_name),
                "contact_force_threshold": 1.0,
                "log_manager": "terrain_scan",
                "terrain_reward_scale": 0.05,
            }
        )
        self.rewards.wheel_vel_penalty = RewTerm(
            func=mdp.wheel_vel_penalty,
            weight=-0.001, 
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=self.foot_link_name),
                "asset_cfg": SceneEntityCfg("robot", joint_names=self.wheel_joint_names),
                "command_name": "base_velocity",
                "velocity_threshold": 0.1,
                "command_threshold": 0.1,
                "standing_scale": 100.0
            }
        )
        self.scene.terrain.terrain_generator = mdp.ROUGH_HARD_CFG

class OriginAlignedEnvCfgV4(OriginAlignedEnvCfgV2):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.stand_stance = RewTerm(
            func=mdp.stand_stance_reward,
            weight=0.2, 
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=self.foot_link_name),
                "contact_force_threshold": 1.0,
                "log_manager": "terrain_scan",
                "terrain_reward_scale": 0.05,
            }
        )
        self.rewards.wheel_vel_penalty = RewTerm(
            func=mdp.wheel_vel_penalty,
            weight=-0.001, 
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=self.foot_link_name),
                "asset_cfg": SceneEntityCfg("robot", joint_names=self.wheel_joint_names),
                "command_name": "base_velocity",
                "velocity_threshold": 0.1,
                "command_threshold": 0.1,
                "standing_scale": 100.0
            }
        )
        self.rewards.feet_xy_target = RewTerm(
                func=mdp.reward_feet_position_xy_l2,
                weight=-1.0,
                params={
                    "asset_cfg_feet": SceneEntityCfg("robot", body_names=self.foot_link_name),
                    "stand_still_scale": 1.0,
                    "log_manager": "terrain_scan",
                    "terrain_reward_scale": 0.5,
                    "target_xy": [
                        [0.30,  0.19],   # FL
                        [0.30, -0.19],   # FR
                        [-0.30,  0.19],  # RL
                        [-0.30, -0.19],  # RR
                    ]
                }
        )
        self.rewards.base_height_l2 = RewTerm(
            func=mdp.base_height_l2_with_terrain, 
            weight=-50.0, 
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=self.foot_link_name),
                "sensor_cfg": SceneEntityCfg("height_scanner_log"),
                "log_manager": "terrain_scan",
                "height_threshold": 0.03,
                "terrain_reward_scale": 1.0,
                "target_height": 0.48
            }
        )