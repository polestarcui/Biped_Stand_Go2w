# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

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
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns, CameraCfg, RayCasterCameraCfg, TiledCameraCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import robot_lab.tasks.manager_based.locomotion.velocity.mdp as mdp
from robot_lab.tasks.manager_based.locomotion.velocity.manager.manager_term_cfg import LogTermCfg
##
# Pre-defined configs
##
from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG  # isort: skip

##
# Scene definition
##


@configclass
class MySceneCfg(InteractiveSceneCfg):
    """Configuration for the terrain scene with a legged robot."""

    # ground terrain
    terrain = None
    # robots
    robot: ArticulationCfg = MISSING
    # sensors
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )
    height_scanner_log = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=(1.3, 1.0)),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )
    height_scanner_base = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.05, size=(0.1, 0.1)),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )

    height_scanner_base_up = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=RayCasterCfg.OffsetCfg(
            pos=(0.0, 0.0, 0.0),
            rot=(0.0, 1.0, 0.0, 0.0),  # ← 绕 X 轴旋转 180°
        ),
        # max_distance = 20.0,
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.05, size=(0.1, 0.1)),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )

    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    # lights
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )
    foot_scanners_FL = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/Robot/fl_wheel",
            offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.1)),
            ray_alignment="yaw",
            pattern_cfg=patterns.GridPatternCfg(resolution=0.02, size=[0.06, 0.06]),
            debug_vis=False,
            mesh_prim_paths=["/World/ground"],
        )
    foot_scanners_FR = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/Robot/fr_wheel",
            offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.1)),
            ray_alignment="yaw",
            pattern_cfg=patterns.GridPatternCfg(resolution=0.02, size=[0.06, 0.06]),
            debug_vis=False,
            mesh_prim_paths=["/World/ground"],
        )
    foot_scanners_RL = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/Robot/hl_wheel",
            offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.1)),
            ray_alignment="yaw",
            pattern_cfg=patterns.GridPatternCfg(resolution=0.02, size=[0.06, 0.06]),
            debug_vis=False,
            mesh_prim_paths=["/World/ground"],
        )
    foot_scanners_RR = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/Robot/hr_wheel",
            offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.1)),
            ray_alignment="yaw",
            pattern_cfg=patterns.GridPatternCfg(resolution=0.02, size=[0.06, 0.06]),
            debug_vis=False,
            mesh_prim_paths=["/World/ground"],
        )

##
# MDP settings
##


@configclass
class CommandsCfg:
    """Command specifications for the MDP."""

    base_velocity = mdp.AsyncJoystickCommandPhaseCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.02,
        rel_heading_envs=1.0,
        heading_command=True,
        heading_control_stiffness=0.5,
        debug_vis=True,
        cycle_time = 0.5,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0), heading=(-math.pi, math.pi)
        ),
    )



@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=[""], scale=0.5, use_default_offset=True, clip=None, preserve_order=True
    )

    joint_vel = mdp.JointVelocityActionCfg(
        asset_name="robot", joint_names=[""], scale=0.5, use_default_offset=True, clip=None, preserve_order=True
    )

@configclass
class  ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""
        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel,
            noise=Unoise(n_min=-0.2, n_max=0.2),
            clip=(-100.0, 100.0),
            scale=1.0,
        )
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity,
            noise=Unoise(n_min=-0.05, n_max=0.05),
            clip=(-100.0, 100.0),
            scale=1.0,
        )
        velocity_commands = ObsTerm(
            func=mdp.generated_commands,
            params={"command_name": "base_velocity"},
            clip=(-100.0, 100.0),
            scale=1.0,
        )
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*", preserve_order=True)},
            noise=Unoise(n_min=-0.03, n_max=0.03),
            clip=(-100.0, 100.0),
            scale=1.0,
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*", preserve_order=True)},
            noise=Unoise(n_min=-2.0, n_max=2.0),
            clip=(-100.0, 100.0),
            scale=1.0,
        )
        actions = ObsTerm(
            func=mdp.last_action,
            clip=(-100.0, 100.0),
            scale=1.0,
        )
        def __post_init__(self):
            self.enable_corruption = True
    @configclass
    class CriticCfg(ObsGroup):
        base_lin_vel = ObsTerm(
            func=mdp.base_lin_vel,
            clip=(-100.0, 100.0),
            scale=1.0,
        )
        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel,
            clip=(-100.0, 100.0),
            scale=1.0,
        )
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity,
            clip=(-100.0, 100.0),
            scale=1.0,
        )
        velocity_commands = ObsTerm(
            func=mdp.generated_commands,
            params={"command_name": "base_velocity"},
            clip=(-100.0, 100.0),
            scale=1.0,
        )
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*", preserve_order=True)},
            clip=(-100.0, 100.0),
            scale=1.0,
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*", preserve_order=True)},
            clip=(-100.0, 100.0),
            scale=1.0,
        )
        actions = ObsTerm(
            func=mdp.last_action,
            clip=(-100.0, 100.0),
            scale=1.0,
        )
        height_scan = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            clip=(-1.0, 1.0),
            scale=1.0,
        )
        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
            
    @configclass
    class SingleObsCfg(PolicyCfg):
        def __post_init__(self):
            self.history_length = 1
            self.flatten_history_dim = True

    policy: PolicyCfg = PolicyCfg()
    critic = CriticCfg()
    single_obs = SingleObsCfg()


@configclass
class EventCfg:
    """Configuration for events."""

    # startup
    physics_material = EventTerm(
            func=mdp.randomize_rigid_body_material,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=""),
                "static_friction_range": (0.3, 1.0),
                "dynamic_friction_range": (0.3, 0.8),
                "restitution_range": (0.0, 0.5),
                "num_buckets": 64,
            },
    )

    randomize_rigid_body_mass_base = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "mass_distribution_params": (-5.0, 10.0),
            "operation": "add",
            "recompute_inertia": True,
        },
    )

    randomize_rigid_body_mass_others = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="^(?!.*base).*"),
            "mass_distribution_params": (0.8, 1.2),
            "operation": "scale",
            "recompute_inertia": True,
        },
    )

    randomize_com_positions = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "com_range": {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (-0.05, 0.05)},
        },
    )

    randomize_com_positions_other = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="^(?!.*base).*"),
            "com_range": {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (-0.05, 0.05)},
        },
    )



    # interval

    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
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

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (0.8, 1.2),
            "velocity_range": (0.0, 0.0),
        },
    )

    # interval
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(10.0, 15.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}},
    )
    # reset
    randomize_apply_external_force_torque = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "force_range": (-10.0, 10.0),
            "torque_range": (-10.0, 10.0),
        },
    )

@configclass
class  RewardsCfg:
    """Reward terms for the MDP."""

    # -- task
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_exp, weight=0, params={"command_name": "base_velocity", "std": 0.3}
    )
    track_lin_vel_xy_exp_frame = RewTerm(
        func=mdp.track_lin_vel_xy_yaw_frame_exp, weight=0, params={"command_name": "base_velocity", "std": 0.5}
    )
    track_lin_vel_xy_coarse = RewTerm(
        func=mdp.track_lin_vel_xy_exp_terrain,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "std": 0.7,
            "log_manager": "terrain_scan"
        }
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_exp, weight=0, params={"command_name": "base_velocity", "std": 0.3}
    )
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2_terrain, weight=0,params={"log_manager": "terrain_scan","terrain_reward_scale":1.0})
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2_terrain, weight=0,params={"log_manager": "terrain_scan","terrain_reward_scale":1.0})

    dof_torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=0,params={"asset_cfg": SceneEntityCfg("robot", joint_names="")})
    dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=0,params={"asset_cfg": SceneEntityCfg("robot", joint_names="")})
    dof_vel_l2 = RewTerm(func=mdp.joint_vel_l2,weight=0,params={"asset_cfg": SceneEntityCfg("robot", joint_names="")})

    dof_torques_limit = RewTerm(func=mdp.applied_torque_limits, weight=0,params={"asset_cfg": SceneEntityCfg("robot", joint_names="")})
    dof_vel_limit = RewTerm(func=mdp.joint_vel_limits,weight=0,params={"asset_cfg": SceneEntityCfg("robot", joint_names=""),"soft_ratio":0.9})

    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=0)
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=""), "threshold": 5.0},
    )
    feet_stumble = RewTerm(
        func=mdp.feet_stumble,
        weight=0.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=""),
        },
    )

    # -- optional penalties
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2_with_terrain, weight=0,params={"log_manager": "terrain_scan"})

    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=0.0)

    base_height_l2 = RewTerm(func=mdp.base_height_l2_with_terrain, weight=0.0,params={
        "asset_cfg": SceneEntityCfg("robot", body_names=""),
        "sensor_cfg": SceneEntityCfg("height_scanner_log"),
        "log_manager": "terrain_scan",
        "height_threshold": 0.03,
        "terrain_reward_scale": 0.7
    })

    wheel_vel_penalty = RewTerm(func=mdp.wheel_vel_penalty,weight = 0, params={
        "sensor_cfg": SceneEntityCfg("contact_forces", body_names=""),
        "asset_cfg": SceneEntityCfg("robot", joint_names=""),
        "command_name": "base_velocity",
        "velocity_threshold": 0.1,
        "command_threshold": 0.1,
    })


    orientation_tracking = RewTerm(
        func=mdp.heading_command_error_abs_vel,
        weight=0,
        params={
            "command_name": "base_velocity",
        },
    )
    no_scan_up = RewTerm(
        func=mdp.not_scan_up,
        weight=0,
        params={
            "heigh_scan": SceneEntityCfg("height_scanner_base_up")
        },
    )
    stand_vel = RewTerm(
        func = mdp.stand_vel_rew,
        weight = 0,
        params={
            "command_name": "base_velocity",
            "asset_cfg" : SceneEntityCfg("robot", joint_names=""),
        }
    )
    hip_pos_penalty = RewTerm(
        func=mdp.hip_pos_penalty,
        weight=0,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", joint_names=""),
            "stand_still_scale": 1.0,
            "command_threshold": 0.1,
            "log_manager": "terrain_scan",
            "terrain_reward_scale": 1.0
        },
    )
    thigh_pos_penalty = RewTerm(
        func=mdp.joint_pos_penalty,
        weight=0,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", joint_names=""),
            "stand_still_scale": 5.0,
            "command_threshold": 0.1,
            "log_manager": "terrain_scan"
        },
    )
    calf_pos_penalty = RewTerm(
        func=mdp.joint_pos_penalty,
        weight=0,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", joint_names=""),
            "stand_still_scale": 5.0,
            "command_threshold": 0.1,
            "log_manager": "terrain_scan"
        },
    )
    # contact_phase = RewTerm(func=mdp.contact_phase_reward,weight = 0.0 , params={
    #     "sensor_cfg": SceneEntityCfg("contact_forces", body_names=""),
    #     "contact_force_threshold": 1.0,
    #     "log_manager": "terrain_scan",
    #     "stand_still_scale": 1.0
    # })
    phase_height = RewTerm(func=mdp.track_foot_height_guided_per_leg_stable,weight=0.0,
                           params={"command_name": "base_velocity",
                                   "fl_cfg" : SceneEntityCfg("foot_scanners_FL"),
                                   "fr_cfg" : SceneEntityCfg("foot_scanners_FR"),
                                   "rl_cfg" : SceneEntityCfg("foot_scanners_RL"),
                                   "rr_cfg" : SceneEntityCfg("foot_scanners_RR"),
                                   "std": 0.09,
                                   "log_manager": "terrain_scan",
                                   }
    )
    feet_xy_target = RewTerm(func=mdp.reward_feet_position_xy_l2,params={
                                    "asset_cfg_feet": SceneEntityCfg("robot", body_names=".*_wheel"),
                                    "stand_still_scale":1.0,
                                    "log_manager": "terrain_scan",
                                    "terrain_reward_scale": 0.0
                                    }, weight=0)


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)

    bad_orientation = DoneTerm(
        func=mdp.bad_orientation,
        params={"asset_cfg": SceneEntityCfg("robot", body_names="base"),"limit_angle":2*torch.pi/3},
    )

@configclass
class CurriculumCfg:
    """Curriculum terms for the MDP."""

    terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)

@configclass
class LogCfg:
    terrain_scan = LogTermCfg(func=mdp.terrain_scan_get,
                              params={
                                  "heigh_scan": SceneEntityCfg("height_scanner_log")
                              },
                              )


##
# Environment configuration
##


@configclass
class LocomotionVelocityRoughEnvCfgV0(ManagerBasedRLEnvCfg):
    """Configuration for the locomotion velocity-tracking environment."""

    # Scene settings
    scene: MySceneCfg = MySceneCfg(num_envs=4096, env_spacing=2.5)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()
    log_cfg: LogCfg = LogCfg()


    def __post_init__(self):
        """Post initialization."""
        # general settings
        self.decimation = 4
        self.episode_length_s = 30.0
        # simulation settings
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation



