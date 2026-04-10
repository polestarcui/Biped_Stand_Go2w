# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# 2026.3.30：V17是最终被验证最好的设置

import math
from dataclasses import MISSING

import torch

import isaaclab.sim as sim_utils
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
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise
from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG

import robot_lab.tasks.manager_based.locomotion.velocity.mdp as mdp
from robot_lab.tasks.manager_based.locomotion.velocity.manager.manager_term_cfg import LogTermCfg
from robot_lab.assets.topsun import TOPSUN_250_CFG

# 定义关节名称常量，用于后续配置引用
LEG_JOINT_NAMES = [
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
]
WHEEL_JOINT_NAMES = [
    "FL_foot_joint", "FR_foot_joint", "RL_foot_joint", "RR_foot_joint",
]
ALL_JOINT_NAMES = LEG_JOINT_NAMES + WHEEL_JOINT_NAMES

BASE_LINK_NAME = "base"
FOOT_LINK_NAME = ".*_foot"
BASE_HEIGHT_TARGET = 0.5

##
# Scene definition
##

@configclass
class TopsunSceneCfg(InteractiveSceneCfg):
    """Configuration for the terrain scene with the Topsun robot."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        # terrain_generator=ROUGH_TERRAINS_CFG,
        # terrain_generator=mdp.ROUGH_RAILS_CFG,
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
        debug_vis=False
    )

    robot: ArticulationCfg = TOPSUN_250_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
        update_period=0.02, # 将在 post_init 中被覆盖为 decimation * dt
    )
    
    height_scanner_log = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=(0.4, 0.3)),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )

    height_scanner_small = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[0.7, 0.4]), # for base height estimation, make this fit to your robot size
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )
    
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*", 
        history_length=3, 
        track_air_time=True,
        update_period=0.005 # 将在 post_init 中被覆盖为 dt
    )

    # 灯光
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )

##
# MDP settings
##

@configclass
class CommandsCfg:
    """Command specifications for the MDP."""
    base_velocity = mdp.UniformVelTerrainCmdCfg(
        asset_name="robot",
        resampling_time_range=(5.0, 5.0),
        rel_standing_envs=0.1,
        rel_heading_envs=1.0,
        heading_command=True,
        heading_control_stiffness=0.5,
        debug_vis=True,
        cycle_time=0.5,
        rough_terrain_level=0,
        ranges = mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.5, 0.5), lin_vel_y=(-0.5, 0.5), ang_vel_z=(-1.0, 1.0), heading=(-math.pi, math.pi)
        ),
        terrain_max_ranges={
            "pyramid_stairs": mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0), heading=(-math.pi, math.pi)
        ),
            "pyramid_stairs_inv": mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0), heading=(-math.pi, math.pi)
        ),
            "box": mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0), heading=(-math.pi, math.pi)
        ),
            "random_rough": mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.5, 1.5), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-math.pi, math.pi)
        ),
            "flat": mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-2.0, 2.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-2.0, 2.0), heading=(-math.pi, math.pi)
        ),
            "hf_pyramid_slope": mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.5, 1.5), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-math.pi, math.pi)
        ),
            "hf_pyramid_slope_inv": mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.5, 1.5), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-math.pi, math.pi)
        ),
            },
        curriculum_schedule=[
        {'iter': 50000, 'lin_vel_x': [-2.0, 2.0], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-2.0, 2.0], 'heading': [-math.pi, math.pi]},
        {'iter': 20000, 'lin_vel_x': [-1.0, 1.0], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-1.5, 1.5], 'heading': [-math.pi, math.pi]},
        ], # 根据iter倒序排布
    )

@configclass
class ActionsCfg:
    """Action specifications for the MDP."""
    
    # 腿部关节：位置控制
    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot", 
        joint_names=LEG_JOINT_NAMES, 
        scale={".*_hip_joint": 0.25, "^(?!.*_hip_joint).*": 0.25}, 
        use_default_offset=True, 
        clip=None, 
        preserve_order=True
    )

    # 轮部关节：速度控制
    joint_vel = mdp.JointVelocityActionCfg(
        asset_name="robot", 
        joint_names=WHEEL_JOINT_NAMES,
        scale=5.0,
        use_default_offset=True, 
        clip=None, 
        preserve_order=True
    )

@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""
        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel,
            noise=Unoise(n_min=-0.2, n_max=0.2),
            clip=(-100.0, 100.0),
            scale=0.25, 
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
        # 仅包含腿部关节位置
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES, preserve_order=True)},
            noise=Unoise(n_min=-0.03, n_max=0.03),
            clip=(-100.0, 100.0),
            scale=1.0, 
        )
        # 包含所有关节速度
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=ALL_JOINT_NAMES, preserve_order=True)},
            noise=Unoise(n_min=-2.0, n_max=2.0),
            clip=(-100.0, 100.0),
            scale=0.05, 
        )
        actions = ObsTerm(
            func=mdp.last_action,
            clip=(-100.0, 100.0),
            scale=1.0,
        )
        def __post_init__(self):
            self.history_length = 5
            self.enable_corruption = True
            self.concatenate_terms = True
            self.flatten_history_dim = True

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
            scale=0.25, 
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
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES, preserve_order=True)},
            clip=(-100.0, 100.0),
            scale=1.0, 
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=ALL_JOINT_NAMES, preserve_order=True)},
            clip=(-100.0, 100.0),
            scale=0.05, 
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
            super().__post_init__()
            self.history_length = 1
    
    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()
    single_obs: SingleObsCfg = SingleObsCfg() # Used to obtain the current-timestep observation for the MoE CTS model

@configclass
class EventCfg:
    """Configuration for events."""

    # -- Startup --
    # Physics material event was removed (set to None) in subclass

    randomize_rigid_body_mass_base = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=BASE_LINK_NAME), # Override
            "mass_distribution_params": (-3.0, 3.0),
            "operation": "add",
            "recompute_inertia": True,
        },
    )

    randomize_rigid_body_mass_others = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="^(?!.*base).*"), # Override
            "mass_distribution_params": (0.8, 1.2),
            "operation": "scale",
            "recompute_inertia": True,
        },
    )

    randomize_com_positions = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=BASE_LINK_NAME), # Override
            "com_range": {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (-0.05, 0.05)},
        },
    )

    randomize_com_positions_other = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="^(?!.*base).*"), # Override
            "com_range": {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (-0.05, 0.05)},
        },
    )

    # -- Reset --
    
    # Push robot event was removed (set to None) in subclass
    # External force torque event was removed (set to None) in subclass

    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            # Override params from subclass (Effectively fixed reset)
            "pose_range": {"x": (-0.0, 0.0), "y": (-0.0, 0.0), "yaw": (-0, 0)},
            "velocity_range": {
                "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
                "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0),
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

@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    # -- Task Rewards --
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_exp, 
        weight=1.0, 
        params={"command_name": "base_velocity", "std": 0.5}
    )
    
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_exp, 
        weight=0.5, 
        params={"command_name": "base_velocity", "std": 0.5}
    )

    # -- Penalties / Regularization --
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)
    
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    
    flat_orientation_l2 = RewTerm(
        func=mdp.flat_orientation_l2_with_terrain, 
        weight=-3.0,
        params={"log_manager": "terrain_scan"}
    )
    
    base_height_l2 = RewTerm(
        func=mdp.base_height_l2,
        weight=-50.0, 
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=BASE_LINK_NAME),
            "target_height": BASE_HEIGHT_TARGET,
            "sensor_cfg": SceneEntityCfg("height_scanner"),
        }
    )

    dof_acc_l2 = RewTerm(
        func=mdp.joint_acc_l2, 
        weight=-2.0e-7,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)}
    )

    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.0005)

    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_thigh|.*_calf"), "threshold": 5.0},
    )

    wheel_vel_penalty = RewTerm(
        func=mdp.wheel_vel_penalty,
        weight=-0.0001, 
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES),
            "command_name": "base_velocity",
            "velocity_threshold": 0.1,
            "command_threshold": 0.1,
        }
    )

    hip_pos_penalty = RewTerm(
        func=mdp.hip_pos_penalty,
        weight=-0.85,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*_hip_joint"),
            "stand_still_scale": 1.0,
            "command_threshold": 0.1,
        },
    )

    feet_xy_target = RewTerm(
        func=mdp.reward_feet_position_xy_l2,
        weight=-1.0,
        params={
            "asset_cfg_feet": SceneEntityCfg("robot", body_names=".*foot"),
            "target_xy": [
                [0.33,  0.1834],   # FL
                [0.33, -0.1834],   # FR
                [-0.33,  0.1834],  # RL
                [-0.33, -0.1834],  # RR
            ]
        }
    )

@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    bad_orientation = DoneTerm(
        func=mdp.bad_orientation,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=BASE_LINK_NAME),
            "limit_angle": 2 * torch.pi / 3
        },
    )

@configclass
class CurriculumCfg:
    """Curriculum terms for the MDP."""
    terrain_levels = CurrTerm(func=mdp.terrain_levels_vel_gym)
    base_linear_velocity = CurrTerm(mdp.gradual_reward_weight_modification, params={
        "term_name": "lin_vel_z_l2", "initial_weight": -2.0, "final_weight": -0.0, "start_it": 0, "end_it": 2000
        })
    ref_stand_envs = CurrTerm(mdp.gradual_ref_stand_modification, params={
        "term_name": "base_velocity", "initial": 0.0, "final": 0.1, "start_it": 0, "end_it": 1500
        })
    command_curr = CurrTerm(mdp.command_curriculum, params={
        "command_term_name": "base_velocity", "num_steps_per_iter": 24, 
        })
 

@configclass
class LogCfg:
    terrain_scan = LogTermCfg(
        func=mdp.terrain_scan_get,
        params={"heigh_scan": SceneEntityCfg("height_scanner_log")},
    )

##
# Environment configuration
##

@configclass
class Topsun250RoughEnvCfg(ManagerBasedRLEnvCfg):
    """Merged configuration for the Topsun robot on rough terrain."""

    # Scene settings
    scene: TopsunSceneCfg = TopsunSceneCfg(num_envs=8192, env_spacing=2.5)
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
        # General settings
        self.decimation = 4
        self.episode_length_s = 25.0
        # Simulation settings
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        
        # Physics material settings from subclass
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**16
        self.sim.physx.gpu_collision_stack_size = int(128 * 1024 * 1024)  # 128 MB
        self.sim.physx.enable_external_forces_every_iteration = True

        # Update sensor periods
        if self.scene.height_scanner is not None:
            self.scene.height_scanner.update_period = self.decimation * self.sim.dt
        if self.scene.height_scanner_small is not None:
            self.scene.height_scanner_small.update_period = self.decimation * self.sim.dt
        if self.scene.contact_forces is not None:
            self.scene.contact_forces.update_period = self.sim.dt

        # Scale down terrain grid for small robot
        if self.scene.terrain.terrain_generator is not None:
            if "boxes" in self.scene.terrain.terrain_generator.sub_terrains:
                self.scene.terrain.terrain_generator.sub_terrains["boxes"].grid_height_range = (0.025, 0.1)
            if "random_rough" in self.scene.terrain.terrain_generator.sub_terrains:
                self.scene.terrain.terrain_generator.sub_terrains["random_rough"].noise_range = (0.01, 0.06)
                self.scene.terrain.terrain_generator.sub_terrains["random_rough"].noise_step = 0.01

        # Handle curriculum for terrain generator
        if getattr(self.curriculum, "terrain_levels", None) is not None:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = True
        else:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = False


@configclass
class Topsun250XJTUEnvCfg(Topsun250RoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        
        ######################## Domain Randomization Events ########################
        
        # pd参数域随机化，在使用DelayedPDActuator时，范围不能过大，例如(0.5, 2.0)会导致训练失败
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
            interval_range_s=(4.0, 4.0),
            params={
                "velocity_range": {
                    "x": (-0.5, 0.5), 
                    "y": (-0.5, 0.5),
                    "roll": (-0.7, 0.7),
                    "pitch": (-0.7, 0.7),
                    "yaw": (-0.7, 0.7)
                }
            }
        )
        self.events.randomize_rigid_body_mass_base = EventTerm(
            func=mdp.randomize_rigid_body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=BASE_LINK_NAME),
                "mass_distribution_params": (-5.0, 10.0),
                "operation": "add",
                "recompute_inertia": True,
            },
        )
        self.events.randomize_rigid_body_material = EventTerm(
            func=mdp.randomize_rigid_body_material,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
                "static_friction_range": (0.5, 1.5),
                "dynamic_friction_range": (0.5, 1.5),
                "restitution_range": (0.0, 0.5),
                "num_buckets": 512,
                "make_consistent": True
            },
        )        
        self.events.randomize_apply_external_force_torque = EventTerm(
            func=mdp.apply_external_force_torque,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=BASE_LINK_NAME),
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
        
        ######################## Observations ########################
        
        # Critic观测中加入了所有关节的加速度、关节力矩和足部接触力，调整了一些观测的scale以和go2的设置对齐，作用不显著
        self.observations.critic.base_lin_vel.scale = 2.0
        self.observations.critic.height_scan.scale = 2.5
        self.observations.critic.joint_acc = ObsTerm(
            func=mdp.joint_acc,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=ALL_JOINT_NAMES, preserve_order=True)},
            clip=(-100.0, 100.0),
            scale=1e-4,
        )
        self.observations.critic.joint_torque = ObsTerm(
            func=mdp.joint_effort,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=ALL_JOINT_NAMES, preserve_order=True)},
            clip=(-100.0, 100.0),
            scale=0.01,
        )
        self.observations.critic.contact_force = ObsTerm(
            func=mdp.foot_contact_force_norm,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_LINK_NAME)},
            clip=(-100.0, 100.0),
            scale=1e-3,
        )
                
        ######################## Commands ########################

        # 指令选择heading_command=False, 没有显著影响
        # 指令选择rough_terrain_level=0，该项在非零时的效果是：强制令复杂地形下仅采样前后方向的线速度指令。经测试没有正向效果，因此去掉
        # 为了方便对比，指令选择不使用指令课程，在一开始就用较大的指令范围训练。未全面详细测试其与指令课程的效果差距。
        self.commands.base_velocity = mdp.UniformVelTerrainCmdCfg(
            asset_name="robot",
            resampling_time_range=(5.0, 5.0),
            rel_standing_envs=0.1,
            rel_heading_envs=1.0,
            heading_command=False,
            heading_control_stiffness=0.5,
            debug_vis=True,
            cycle_time=0.5,
            rough_terrain_level=0,
            use_phase_cmd=False,
            ranges = mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-2.0, 2.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-math.pi, math.pi)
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
                lin_vel_x=(-3.0, 3.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-math.pi, math.pi), heading=(-math.pi, math.pi)
            ),
                "hf_pyramid_slope": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-2.0, 2.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-math.pi, math.pi)
            ),
                "hf_pyramid_slope_inv": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-2.0, 2.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-math.pi, math.pi)
            ),
                },
            curriculum_schedule=[
            {'iter': 1000000, 'lin_vel_x': [-3.0, 3.0], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-math.pi, math.pi], 'heading': [-math.pi, math.pi]},
            ], # 根据iter倒序排布
        )

class Topsun250XJTUEnvCfgV1(Topsun250XJTUEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.wheel_vel_penalty = RewTerm(
            func=mdp.wheel_vel_penalty,
            weight=-0.001, 
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES),
                "command_name": "base_velocity",
                "velocity_threshold": 0.1,
                "command_threshold": 0.1,
                "standing_scale": 10.0
            }
        )
        self.rewards.action_rate_l2.weight = -0.01
        self.rewards.action_smoothness_l2 = RewTerm(func=mdp.action_smoothness_l2, weight=-0.01)
        self.rewards.joint_torques_l2 = RewTerm(
            func=mdp.joint_torques_l2,
            weight=-1e-4,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)}
        )
        self.rewards.joint_power = RewTerm(
            func=mdp.joint_power,
            weight=-2e-5,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)}
        )

# V1 + 指令课程
class Topsun250XJTUEnvCfgV2(Topsun250XJTUEnvCfgV1):
    def __post_init__(self):
        super().__post_init__()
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
                lin_vel_x=(-0.5, 0.5), lin_vel_y=(-0.5, 0.5), ang_vel_z=(-0.5, 0.5), heading=(-math.pi, math.pi)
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
                lin_vel_x=(-3.0, 3.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-math.pi, math.pi), heading=(-math.pi, math.pi)
            ),
                "hf_pyramid_slope": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-2.0, 2.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-math.pi, math.pi)
            ),
                "hf_pyramid_slope_inv": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-2.0, 2.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-math.pi, math.pi)
            ),
                },
            curriculum_schedule=[
            {'iter': 30000, 'lin_vel_x': [-2.0, 2.0], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-1.5, 1.5], 'heading': [-math.pi, math.pi]},
            {'iter': 20000, 'lin_vel_x': [-1.5, 1.5], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-1.5, 1.5], 'heading': [-math.pi, math.pi]},
            {'iter': 10000, 'lin_vel_x': [-1.0, 1.0], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-1.0, 1.0], 'heading': [-math.pi, math.pi]},
            ], # 根据iter倒序排布
        )


# V2 + 调大摩擦力域随机化
class Topsun250XJTUEnvCfgV3(Topsun250XJTUEnvCfgV2):
    def __post_init__(self):
        super().__post_init__()
        # 摩擦力域随机化，最低值范围刻意地调得非常小，因为在mujocos2s中狗一直在尝试用轮子摩擦来上第一节楼梯
        # 这在sim2sim中有时可行，但在现实里往往不work，因此在这里将摩擦力的最低值范围调大一些，以鼓励抬脚上楼梯而不依赖于轮子摩擦
        # 摩擦力域随机化对于训练影响很大，调低域随机化范围至0.1会显著降低地形等级的提升速度，同时在sim2sim中还观察到模型喜欢过度打转以应对潜在的低摩擦力地形
        # 如果有其他解决轮子摩擦上楼梯的方案，可以将域随机化范围调整回[0.5, 1.5]，例如单独调整楼梯地形的形状以让轮子摩擦策略失效、较低楼梯地形的摩擦力等
        self.events.randomize_rigid_body_material = EventTerm(
            func=mdp.randomize_rigid_body_material,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
                "static_friction_range": (0.1, 1.2),
                "dynamic_friction_range": (0.1, 1.2),
                "restitution_range": (0.0, 0.5),
                "num_buckets": 512,
                "make_consistent": True
            },
        )

# V2 + 调高楼梯高度
class Topsun250XJTUEnvCfgV4(Topsun250XJTUEnvCfgV2):
    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = mdp.ROUGH_MEDIUM_CFG
        
# V4 + 去掉关节力矩惩罚
class Topsun250XJTUEnvCfgV5(Topsun250XJTUEnvCfgV4):
    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = mdp.ROUGH_MEDIUM_CFG
        self.rewards.joint_torques_l2.weight = 0.0
        
# V4 + 去掉关节力矩惩罚
class Topsun250XJTUEnvCfgV6(Topsun250XJTUEnvCfgV4):
    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = mdp.ROUGH_MEDIUM_CFG
        self.rewards.joint_torques_l2.weight = 0.0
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
                lin_vel_x=(-0.5, 0.5), lin_vel_y=(-0.5, 0.5), ang_vel_z=(-0.5, 0.5), heading=(-math.pi, math.pi)
            ),
            terrain_max_ranges={
                "pyramid_stairs": mdp.UniformVelocityCommandCfg.Ranges( 
                lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0), heading=(-math.pi, math.pi)
            ),
                "pyramid_stairs_inv": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0), heading=(-math.pi, math.pi)
            ),
                "box": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-math.pi, math.pi)
            ),
                "random_rough": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.5, 1.5), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-math.pi, math.pi)
            ),
                "flat": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-2.0, 2.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-2.0, 2.0), heading=(-math.pi, math.pi)
            ),
                "hf_pyramid_slope": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.5, 1.5), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-math.pi, math.pi)
            ),
                "hf_pyramid_slope_inv": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.5, 1.5), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-math.pi, math.pi)
            ),
                },
            curriculum_schedule=[
            {'iter': 30000, 'lin_vel_x': [-2.0, 2.0], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-1.5, 1.5], 'heading': [-math.pi, math.pi]},
            {'iter': 20000, 'lin_vel_x': [-1.5, 1.5], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-1.5, 1.5], 'heading': [-math.pi, math.pi]},
            {'iter': 10000, 'lin_vel_x': [-1.0, 1.0], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-1.0, 1.0], 'heading': [-math.pi, math.pi]},
            ], # 根据iter倒序排布
        )
    
# V1 + 更保守的指令采样
class Topsun250XJTUEnvCfgV7(Topsun250XJTUEnvCfgV1):
    def __post_init__(self):
        super().__post_init__()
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
                lin_vel_x=(-0.5, 0.5), lin_vel_y=(-0.5, 0.5), ang_vel_z=(-1.0, 1.0), heading=(-1.57, 1.57)
            ),
            terrain_max_ranges={
                "pyramid_stairs": mdp.UniformVelocityCommandCfg.Ranges( 
                lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0), heading=(-1.57, 1.57)
            ),
                "pyramid_stairs_inv": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0), heading=(-1.57, 1.57)
            ),
                "box": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-1.57, 1.57)
            ),
                "random_rough": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.5, 1.5), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-1.57, 1.57)
            ),
                "flat": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-2.0, 2.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-2.0, 2.0), heading=(-1.57, 1.57)
            ),
                "hf_pyramid_slope": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.5, 1.5), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-1.57, 1.57)
            ),
                "hf_pyramid_slope_inv": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.5, 1.5), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-1.57, 1.57)
            ),
                },
            curriculum_schedule=[
            {'iter': 50000, 'lin_vel_x': [-2.0, 2.0], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-2.0, 2.0], 'heading': [-1.57, 1.57]},
            {'iter': 20000, 'lin_vel_x': [-1.0, 1.0], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-1.5, 1.5], 'heading': [-1.57, 1.57]},
            ], # 根据iter倒序排布
        )
    
# V1 + 更保守的指令采样
class Topsun250XJTUEnvCfgV8(Topsun250XJTUEnvCfgV1):
    def __post_init__(self):
        super().__post_init__()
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
                lin_vel_x=(-0.5, 0.5), lin_vel_y=(-0.5, 0.5), ang_vel_z=(-1.0, 1.0), heading=(-1.57, 1.57)
            ),
            terrain_max_ranges={
                "pyramid_stairs": mdp.UniformVelocityCommandCfg.Ranges( 
                lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0), heading=(-1.57, 1.57)
            ),
                "pyramid_stairs_inv": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0), heading=(-1.57, 1.57)
            ),
                "box": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-1.57, 1.57)
            ),
                "random_rough": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.5, 1.5), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-1.57, 1.57)
            ),
                "flat": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-2.0, 2.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-2.0, 2.0), heading=(-1.57, 1.57)
            ),
                "hf_pyramid_slope": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.5, 1.5), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-1.57, 1.57)
            ),
                "hf_pyramid_slope_inv": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.5, 1.5), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-1.57, 1.57)
            ),
                },
            curriculum_schedule=[
            {'iter': 50000, 'lin_vel_x': [-2.0, 2.0], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-2.0, 2.0], 'heading': [-1.57, 1.57]},
            {'iter': 20000, 'lin_vel_x': [-1.0, 1.0], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-1.5, 1.5], 'heading': [-1.57, 1.57]},
            ], # 根据iter倒序排布
        )


# V1 + 更更保守的指令采样 + 修改wheel_vel_penalty机制，将只惩罚in air的脚变为惩罚所有脚
class Topsun250XJTUEnvCfgV9(Topsun250XJTUEnvCfgV1):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.wheel_vel_penalty = RewTerm(
            func=mdp.wheel_vel_penalty,
            weight=-0.001,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES),
                "command_name": "base_velocity",
                "velocity_threshold": 0.1,
                "command_threshold": 0.1,
                "standing_scale": 1.0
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
                lin_vel_x=(-0.5, 0.5), lin_vel_y=(-0.5, 0.5), ang_vel_z=(-1.0, 1.0), heading=(-1.57, 1.57)
            ),
            terrain_max_ranges={
                "pyramid_stairs": mdp.UniformVelocityCommandCfg.Ranges( 
                lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0), heading=(-1.57, 1.57)
            ),
                "pyramid_stairs_inv": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0), heading=(-1.57, 1.57)
            ),
                "box": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-1.57, 1.57)
            ),
                "random_rough": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.5, 1.5), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-1.57, 1.57)
            ),
                "flat": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-2.0, 2.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-2.0, 2.0), heading=(-1.57, 1.57)
            ),
                "hf_pyramid_slope": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.5, 1.5), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-1.57, 1.57)
            ),
                "hf_pyramid_slope_inv": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.5, 1.5), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-1.57, 1.57)
            ),
                },
            curriculum_schedule=[
            {'iter': 20000, 'lin_vel_x': [-1.0, 1.0], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-1.5, 1.5], 'heading': [-1.57, 1.57]},
            ], # 根据iter倒序排布
        )

# V9 + 加大wheel_vel_penalty权重
class Topsun250XJTUEnvCfgV10(Topsun250XJTUEnvCfgV9):
    def __post_init__(self):
        super().__post_init__()
        self.curriculum.wheel_vel_penalty_curr = CurrTerm(mdp.gradual_reward_weight_modification, params={
        "term_name": "wheel_vel_penalty", "initial_weight": -0.001, "final_weight": -0.005, "start_it": 0, "end_it": 5000
        })
        
# V9 + 打开自碰撞
class Topsun250XJTUEnvCfgV11(Topsun250XJTUEnvCfgV9):
    def __post_init__(self):
        super().__post_init__()

# V9 + 打开自碰撞 + 稍微激进一点的指令采样
class Topsun250XJTUEnvCfgV12(Topsun250XJTUEnvCfgV9):
    def __post_init__(self):
        super().__post_init__()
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
                lin_vel_x=(-0.5, 0.5), lin_vel_y=(-0.5, 0.5), ang_vel_z=(-1.0, 1.0), heading=(-1.57, 1.57)
            ),
            terrain_max_ranges={
                "pyramid_stairs": mdp.UniformVelocityCommandCfg.Ranges( 
                lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0), heading=(-1.57, 1.57)
            ),
                "pyramid_stairs_inv": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0), heading=(-1.57, 1.57)
            ),
                "box": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.5, 1.5), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-1.57, 1.57)
            ),
                "random_rough": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.5, 1.5), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-1.57, 1.57)
            ),
                "flat": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-2.0, 2.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-2.0, 2.0), heading=(-1.57, 1.57)
            ),
                "hf_pyramid_slope": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.5, 1.5), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-1.57, 1.57)
            ),
                "hf_pyramid_slope_inv": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.5, 1.5), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-1.57, 1.57)
            ),
                },
            curriculum_schedule=[
            {'iter': 50000, 'lin_vel_x': [-2.0, 2.0], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-2.0, 2.0], 'heading': [-1.57, 1.57]},
            {'iter': 20000, 'lin_vel_x': [-1.0, 1.0], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-1.5, 1.5], 'heading': [-1.57, 1.57]},
            ], # 根据iter倒序排布
        )
        
# V12 + 加入leg默认姿态惩罚
class Topsun250XJTUEnvCfgV13(Topsun250XJTUEnvCfgV12):
    def __post_init__(self):
        super().__post_init__()
        # Topsun的膝关节可以双向弯曲，因此需要约束关节位置，防止反向膝关节弯曲
        self.rewards.leg_pos_penalty = RewTerm(
            func=mdp.joint_pos_penalty_with_terrain,
            weight=-0.1,
            params={
                "command_name": "base_velocity",
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*_(thigh|calf)_joint"),
                "stand_still_scale": 1.0,
                "command_threshold": 0.1,
                "log_manager": "terrain_scan",
            },
        )

# V13 + 减小关节力矩惩罚
class Topsun250XJTUEnvCfgV14(Topsun250XJTUEnvCfgV13):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.joint_torques_l2.weight = -1e-5

# V14 + 减小leg默认姿态惩罚 + 减小action smoothness惩罚 + 更激进的指令课程
class Topsun250XJTUEnvCfgV15(Topsun250XJTUEnvCfgV14):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.leg_pos_penalty.weight = -0.05
        self.rewards.action_smoothness_l2.weight = -0.005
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
                lin_vel_x=(-0.5, 0.5), lin_vel_y=(-0.5, 0.5), ang_vel_z=(-1.0, 1.0), heading=(-1.57, 1.57)
            ),
            terrain_max_ranges={
                "pyramid_stairs": mdp.UniformVelocityCommandCfg.Ranges( 
                lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0), heading=(-1.57, 1.57)
            ),
                "pyramid_stairs_inv": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0), heading=(-1.57, 1.57)
            ),
                "box": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.5, 1.5), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-1.57, 1.57)
            ),
                "random_rough": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.5, 1.5), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-1.57, 1.57)
            ),
                "flat": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-2.0, 2.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-2.0, 2.0), heading=(-1.57, 1.57)
            ),
                "hf_pyramid_slope": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.5, 1.5), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-1.57, 1.57)
            ),
                "hf_pyramid_slope_inv": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.5, 1.5), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-1.57, 1.57)
            ),
                },
            curriculum_schedule=[
            {'iter': 50000, 'lin_vel_x': [-2.0, 2.0], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-2.0, 2.0], 'heading': [-1.57, 1.57]},
            {'iter': 10000, 'lin_vel_x': [-1.0, 1.0], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-1.5, 1.5], 'heading': [-1.57, 1.57]},
            ], # 根据iter倒序排布
        )
        
# V15 + 修复地形的弹性系数 + 将env_spacing调小以增加训练效率
class Topsun250XJTUEnvCfgV16(Topsun250XJTUEnvCfgV15):
    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="multiply",
                restitution_combine_mode="average",
                static_friction=1.0,
                dynamic_friction=1.0,
                restitution=0.0
            )
        self.scene.env_spacing = 1.0 # copilot: 将env_spacing调小以增加训练效率，原来调大是为了补偿bad_orientation条件导致的过早终止，现在去掉该条件后就不需要过大的env_spacing了
        
# V16 + 更改指令采样范围，变得保守，[-1,1]一直训练
# 2026.3.30：V17是最终被验证最好的设置
class Topsun250XJTUEnvCfgV17(Topsun250XJTUEnvCfgV16):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity = mdp.UniformVelTerrainCmdCfg(
            asset_name="robot",
            resampling_time_range=(5.0, 5.0),
            rel_standing_envs=0.1,
            rel_heading_envs=1.0,
            heading_command=False,
            heading_control_stiffness=0.5,
            debug_vis=True,
            cycle_time=0.5,
            rough_terrain_level=0,
            use_phase_cmd=False,
            ranges = mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-0.5, 0.5), lin_vel_y=(-0.5, 0.5), ang_vel_z=(-1.0, 1.0), heading=(-1.57, 1.57)
            ),
            terrain_max_ranges={
                "pyramid_stairs": mdp.UniformVelocityCommandCfg.Ranges( 
                lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0), heading=(-1.57, 1.57)
            ),
                "pyramid_stairs_inv": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0), heading=(-1.57, 1.57)
            ),
                "box": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-1.57, 1.57)
            ),
                "random_rough": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.5, 1.5), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-1.57, 1.57)
            ),
                "flat": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-2.0, 2.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-2.0, 2.0), heading=(-1.57, 1.57)
            ),
                "hf_pyramid_slope": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.5, 1.5), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-1.57, 1.57)
            ),
                "hf_pyramid_slope_inv": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.5, 1.5), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-1.57, 1.57)
            ),
                },
            curriculum_schedule=[
            {'iter': 20000, 'lin_vel_x': [-1.0, 1.0], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-1.5, 1.5], 'heading': [-1.57, 1.57]},
            ], # 根据iter倒序排布
        )

# V16 + 和Go2对齐
# 2026.3.30：V17是最终被验证最好的设置
# deprecated
class Topsun250XJTUEnvCfgV18(Topsun250XJTUEnvCfgV16):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.hip_pos_penalty.weight = -0.05
        self.rewards.base_height_l2.weight = -1.0
        self.curriculum.base_height_l2 = CurrTerm(mdp.gradual_reward_weight_modification, params={
            "term_name": "base_height_l2", "initial_weight": -1.0, "final_weight": -10.0, "start_it": 0, "end_it": 5000
        })
        self.rewards.dof_pos_limits = RewTerm(
            func=mdp.dof_pos_limits,
            weight=-2.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.feet_regulation = RewTerm(
            func=mdp.feet_regulation,
            weight=-0.05,
            params={
                "base_height_target": BASE_HEIGHT_TARGET,
                "asset_cfg": SceneEntityCfg("robot", body_names=FOOT_LINK_NAME),
                "sensor_cfg": SceneEntityCfg("height_scanner"),
            },
        )
        self.commands.base_velocity = mdp.UniformVelTerrainCmdCfg(
            asset_name="robot",
            resampling_time_range=(5.0, 5.0),
            rel_standing_envs=0.1,
            rel_heading_envs=1.0,
            heading_command=False,
            heading_control_stiffness=0.5,
            debug_vis=True,
            cycle_time=0.5,
            rough_terrain_level=0,
            use_phase_cmd=False,
            ranges = mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-0.5, 0.5), lin_vel_y=(-0.5, 0.5), ang_vel_z=(-1.0, 1.0), heading=(-1.57, 1.57)
            ),
            terrain_max_ranges={
                "pyramid_stairs": mdp.UniformVelocityCommandCfg.Ranges( 
                lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-1.57, 1.57)
            ),
                "pyramid_stairs_inv": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-1.57, 1.57)
            ),
                "box": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-1.57, 1.57)
            ),
                "random_rough": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.5, 1.5), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-1.57, 1.57)
            ),
                "flat": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-2.0, 2.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-2.0, 2.0), heading=(-1.57, 1.57)
            ),
                "hf_pyramid_slope": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.5, 1.5), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-1.57, 1.57)
            ),
                "hf_pyramid_slope_inv": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.5, 1.5), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-1.57, 1.57)
            ),
                },
            curriculum_schedule=[
            {'iter': 70000, 'lin_vel_x': [-2.0, 2.0], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-2.0, 2.0], 'heading': [-1.57, 1.57]},
            {'iter': 20000, 'lin_vel_x': [-1.0, 1.0], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-1.5, 1.5], 'heading': [-1.57, 1.57]},
            ], # 根据iter倒序排布
        )


# V17 + 使用go2的指令课程和采样逻辑
class Topsun250XJTUEnvCfgV19(Topsun250XJTUEnvCfgV17):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity = mdp.Go2RLGymCommandCfg()
        self.curriculum.command_curr = None
        self.curriculum.ref_stand_envs = None
        
# V19 + 使用go2的奖励 
class Topsun250XJTUEnvCfgV20(Topsun250XJTUEnvCfgV19):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.dof_acc_l2.weight = -2.5e-7
        self.rewards.flat_orientation_l2 = None
        self.rewards.base_height_l2 = RewTerm(
            func=mdp.base_height_l2,
            weight=-1.0, 
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=BASE_LINK_NAME),
                "target_height": BASE_HEIGHT_TARGET,
                "sensor_cfg": SceneEntityCfg("height_scanner_small"),
            }
        )
        self.curriculum.base_height_l2 = CurrTerm(mdp.gradual_reward_weight_modification, params={
            "term_name": "base_height_l2", "initial_weight": -1.0, "final_weight": -10.0, "start_it": 0, "end_it": 5000
        })
        self.rewards.dof_pos_limits = RewTerm(
            func=mdp.dof_pos_limits,
            weight=-2.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.feet_regulation = RewTerm(
            func=mdp.feet_regulation,
            weight=-0.05,
            params={
                "base_height_target": BASE_HEIGHT_TARGET,
                "asset_cfg": SceneEntityCfg("robot", body_names=FOOT_LINK_NAME),
                "sensor_cfg": SceneEntityCfg("height_scanner_small"),
            },
        )
        # just switch to joint_pos_penalty to get rid of log_manager, no influence
        self.rewards.leg_pos_penalty = RewTerm(
            func=mdp.joint_pos_penalty,
            weight=-0.05,
            params={
                "command_name": "base_velocity",
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*_(thigh|calf)_joint"),
                "stand_still_scale": 1.0,
                "velocity_threshold": 0.1,
                "command_threshold": 0.1,
            },
        )
        
# V20 + 进一步降低torque penalty和leg_pos_penalty权重 + 加上randomize_motor_zero_offset
# **重要**
# 之前的实验发现了joint_torques_l2.weight = -1e-4 时会让topsun250在Mujoco上楼梯时撞到楼梯就立刻后退，而且lab训练时地形等级明显降低
# 原因应该是topsun250的反曲关节+较重的轮足设计会让撞到楼梯时的关节力矩非常大
# 所以撞到楼梯的惩罚会非常大，模型学到了非常保守的策略
# 想了一下，之前topsun在第三段指令课程开始之后也会出现撞到楼梯就往后退的情况，这是同理。因为增大指令课程之后就会以更高的速度装上障碍物比如说楼梯。
# 本质上，如果是盲狗，似乎就不应该给太大的力矩惩罚，不然无法保证其会在某些训练的情况下无法避免地造成大力矩，从而只能强行提前避免类似的情况（例如远离楼梯）。
# 同样，也就可以排除指令课程的任何嫌疑了，锅都在力矩惩罚上。
class Topsun250XJTUEnvCfgV21(Topsun250XJTUEnvCfgV20):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.leg_pos_penalty.weight = -0.02 # 再降低，目标仅仅为构造非对称性，让topsun的膝关节不反曲
        self.rewards.joint_torques_l2.weight = -2e-6 # 增加
        self.events.randomize_motor_zero_offset = EventTerm(
            func=mdp.randomize_action_joint_pos_offset,
            mode="reset",
            params={
                "action_term_name": "joint_pos",
                "offset_range": (-0.035, 0.035),
            },
        )

# V21 + 加大feet regulation权重
class Topsun250XJTUEnvCfgV22(Topsun250XJTUEnvCfgV21):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.feet_regulation.weight = -0.5
        
# V22 + 调整base_height target， 怀疑是base height太高了导致的切RL跳高
class Topsun250XJTUEnvCfgV23(Topsun250XJTUEnvCfgV22):
    def __post_init__(self):
        super().__post_init__()

        self.rewards.base_height_l2.params["target_height"] = 0.47
        
        # 根据topsun实际reward值调整feet_regulation权重，和go2不同
        self.rewards.feet_regulation.params["base_height_target"] = 0.47
