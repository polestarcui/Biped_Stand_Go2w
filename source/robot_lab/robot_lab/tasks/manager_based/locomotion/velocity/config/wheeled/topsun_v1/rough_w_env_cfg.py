# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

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
            rot=(0.0, 1.0, 0.0, 0.0),  # 绕 X 轴旋转 180°
        ),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.05, size=(0.1, 0.1)),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )

    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*", 
        history_length=3, 
        track_air_time=True,
        update_period=0.005 # 将在 post_init 中被覆盖为 dt
    )

    # 足部扫描仪
    foot_scanners_FL = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/FL_foot",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.1)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.02, size=[0.06, 0.06]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )
    foot_scanners_FR = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/FR_foot",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.1)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.02, size=[0.06, 0.06]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )
    foot_scanners_RL = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/RL_foot",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.1)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.02, size=[0.06, 0.06]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )
    foot_scanners_RR = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/RR_foot",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.1)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.02, size=[0.06, 0.06]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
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
            self.history_length = 10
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
        func=mdp.base_height_l2_with_terrain, 
        weight=-50.0, 
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=BASE_LINK_NAME),
            "sensor_cfg": SceneEntityCfg("height_scanner_log"),
            "log_manager": "terrain_scan",
            "height_threshold": 0.03,
            "terrain_reward_scale": 1.0,
            "target_height": 0.50 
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
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_LINK_NAME),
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
            "log_manager": "terrain_scan",
            "terrain_reward_scale": 1.0
        },
    )

    contact_phase = RewTerm(
        func=mdp.contact_phase_reward,
        weight=-1.0, 
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_LINK_NAME),
            "contact_force_threshold": 1.0,
            "log_manager": "terrain_scan",
            "terrain_reward_scale": 0.0,
            "stand_still_scale": 1.0
        }
    )

    feet_xy_target = RewTerm(
        func=mdp.reward_feet_position_xy_l2,
        weight=-1.0,
        params={
            "asset_cfg_feet": SceneEntityCfg("robot", body_names=".*foot"),
            "stand_still_scale": 1.0,
            "log_manager": "terrain_scan",
            "terrain_reward_scale": 0.5,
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
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
        self.sim.physx.gpu_collision_stack_size = int(128 * 1024 * 1024)  # 128 MB

        # Update sensor periods
        if self.scene.height_scanner is not None:
            self.scene.height_scanner.update_period = self.decimation * self.sim.dt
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
class TopsunRoughEnvCfgV0(Topsun250RoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        # self.commands.base_velocity.rough_terrain_level = 20
        # self.commands.base_velocity.ranges = mdp.UniformVelocityCommandCfg.Ranges(
        #     lin_vel_x=(-1.0, 1.0), lin_vel_y=(0.0, 0.0), ang_vel_z=(0.0, 0.0), heading=(-math.pi, math.pi)
        # )
        
@configclass
class TopsunRoughEnvCfgV0DR(TopsunRoughEnvCfgV0):
    def __post_init__(self):
        super().__post_init__()
        
        self.events.randomize_actuator_gains = EventTerm(
            func=mdp.randomize_actuator_gains,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
                "stiffness_distribution_params": (0.5, 2.0),
                "damping_distribution_params": (0.5, 2.0),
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
        
        self.events.randomize_rigid_body_material = EventTerm(
            func=mdp.randomize_rigid_body_material,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
                "static_friction_range": (0.3, 1.0),
                "dynamic_friction_range": (0.3, 0.8),
                "restitution_range": (0.0, 0.5),
                "num_buckets": 64,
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
        
class TopsunRoughEnvCfgV1DR(TopsunRoughEnvCfgV0DR):
    def __post_init__(self):
        super().__post_init__()
        
        # events modifications
        self.events.randomize_actuator_gains.params["stiffness_distribution_params"] = (0.9, 1.1)
        self.events.randomize_actuator_gains.params["damping_distribution_params"] = (0.9, 1.1)
        self.events.randomize_rigid_body_material = EventTerm(
            func=mdp.randomize_rigid_body_material,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
                "static_friction_range": (0.2, 1.25),
                "dynamic_friction_range": (0.2, 1.25),
                "restitution_range": (0.0, 0.5),
                "num_buckets": 128,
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

class TopsunRoughEnvCfgV1DRHard(TopsunRoughEnvCfgV1DR):
    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = mdp.ROUGH_HARD_CFG

class TopsunRoughEnvCfgV2DR(TopsunRoughEnvCfgV1DR):
    def __post_init__(self):
        super().__post_init__()
        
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
        
        self.rewards.contact_phase = None
        self.rewards.stand_stance = RewTerm(
            func=mdp.stand_stance_reward,
            weight=1.0, 
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_LINK_NAME),
                "contact_force_threshold": 1.0,
                "log_manager": "terrain_scan",
                "terrain_reward_scale": 0.2,
            }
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
                
        self.commands.base_velocity = mdp.UniformVelTerrainCmdCfg(
            asset_name="robot",
            resampling_time_range=(5.0, 5.0),
            rel_standing_envs=0.1,
            rel_heading_envs=1.0,
            heading_command=True,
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
            {'iter': 10000, 'lin_vel_x': [-2.0, 2.0], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-2.0, 2.0], 'heading': [-math.pi, math.pi]},
            ], # 根据iter倒序排布
        )
        
class TopsunRoughEnvCfgV3DR(TopsunRoughEnvCfgV2DR):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.stand_stance.params["vel_switch_threshold"] = 0.5
        self.rewards.stand_stance.params["terrain_reward_scale"] = 1.0

class TopsunRoughEnvCfgV4DR(TopsunRoughEnvCfgV2DR):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.stand_stance.weight = 0.2
        self.commands.base_velocity = mdp.UniformVelTerrainCmdCfg(
            asset_name="robot",
            resampling_time_range=(5.0, 5.0),
            rel_standing_envs=0.1,
            rel_heading_envs=1.0,
            heading_command=True,
            heading_control_stiffness=0.5,
            debug_vis=True,
            cycle_time=0.5,
            rough_terrain_level=0,
            use_phase_cmd=False,
            ranges = mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-0.5, 0.5), lin_vel_y=(-0.5, 0.5), ang_vel_z=(-1.0, 1.0), heading=(-math.pi, math.pi)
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
            {'iter': 30000, 'lin_vel_x': [-3.0, 3.0], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-math.pi, math.pi], 'heading': [-math.pi, math.pi]},
            {'iter': 20000, 'lin_vel_x': [-2.0, 2.0], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-2.5, 2.5], 'heading': [-math.pi, math.pi]},
            {'iter': 10000, 'lin_vel_x': [-1.5, 1.5], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-2.0, 2.0], 'heading': [-math.pi, math.pi]},
            {'iter': 5000, 'lin_vel_x': [-1.0, 1.0], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-1.5, 1.5], 'heading': [-math.pi, math.pi]},
            ], # 根据iter倒序排布
        )
        
class TopsunRoughEnvCfgV4DRNoHeading(TopsunRoughEnvCfgV4DR):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.heading_command = False


class TopsunRoughEnvCfgV4DRStandCurr(TopsunRoughEnvCfgV4DR):
    def __post_init__(self):
        super().__post_init__()
        self.curriculum.stand_stance_curr = CurrTerm(mdp.gradual_reward_weight_modification, params={
            "term_name": "stand_stance", "initial_weight": 0.5, "final_weight": 0.2, "start_it": 0, "end_it": 5000
            })

class TopsunRoughEnvCfgV4DRDebug(TopsunRoughEnvCfgV4DR):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.ranges = mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(0.0, 0.0), lin_vel_y=(0.0, 0.0), ang_vel_z=(2.0, 2.0), heading=(-math.pi, math.pi)
            )
        # self.commands.base_velocity.heading_command = False
        # self.commands.base_velocity.curriculum_schedule = [
        #     {'iter': 10000, 'lin_vel_x': [0.0, 0.0], 'lin_vel_y': [0.0, 0.0], 'ang_vel_yaw': [1.5, 1.5]},
        #     ] # 根据iter倒序排布
        # self.commands.base_velocity.rel_standing_envs = 1.0
        # self.commands.base_velocity.max_angular_envs = 1.0

class TopsunRoughEnvCfgV4DRHL5(TopsunRoughEnvCfgV4DR):
    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.history_length = 5

class TopsunRoughEnvCfgV4DRHL5StandCurr(TopsunRoughEnvCfgV4DR):
    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.history_length = 5
        self.curriculum.stand_stance_curr = CurrTerm(mdp.gradual_reward_weight_modification, params={
            "term_name": "stand_stance", "initial_weight": 0.5, "final_weight": 0.01, "start_it": 0, "end_it": 5000
            })

class TopsunRoughEnvCfgV5DR(TopsunRoughEnvCfgV4DR):
    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.history_length = 5
        
        # undo all the added domain randomization
        self.events.randomize_actuator_gains = None
        self.events.randomize_push_robot = None
        self.events.randomize_rigid_body_material = None
        self.events.randomize_apply_external_force_torque = None
        self.events.reset_base = EventTerm(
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
        
class TopsunRoughEnvCfgV5DR2(TopsunRoughEnvCfgV4DR):
    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.history_length = 5
        
        # undo all the added domain randomization
        self.events.randomize_apply_external_force_torque = None
        self.events.reset_base = EventTerm(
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

class TopsunRoughEnvCfgV5DRDebug(TopsunRoughEnvCfgV5DR):
    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.history_length = 5
        self.commands.base_velocity.rel_standing_envs = 1.0
        # self.commands.base_velocity.heading_command = False
        self.commands.base_velocity.limit_vel_envs = 0.0
        self.commands.base_velocity.max_angular_envs = 1.0
        self.episode_length_s = 5.0
        self.curriculum.ref_stand_envs = None
        
class TopsunRoughEnvCfgV6DR(TopsunRoughEnvCfgV4DR):
    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.history_length = 5
        self.rewards.stand_stance.params["terrain_reward_scale"] = 0.05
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
            {'iter': 20000, 'lin_vel_x': [-3.0, 3.0], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-math.pi, math.pi], 'heading': [-math.pi, math.pi]},
            {'iter': 15000, 'lin_vel_x': [-2.5, 2.5], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-2.5, 2.5], 'heading': [-math.pi, math.pi]},
            {'iter': 10000, 'lin_vel_x': [-2.0, 2.0], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-2.0, 2.0], 'heading': [-math.pi, math.pi]},
            ], # 根据iter倒序排布
        )


class TopsunRoughEnvCfgV6DRAligned(TopsunRoughEnvCfgV6DR):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.rough_terrain_level = 9
        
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
                "static_friction_range": (0.2, 1.25),
                "dynamic_friction_range": (0.2, 1.25),
                "restitution_range": (0.0, 0.5),
                "num_buckets": 64,
            },
        )

        self.commands.base_velocity.heading_command = True
        
        self.rewards.feet_xy_target = RewTerm(
                func=mdp.reward_feet_position_xy_l2,
                weight=-1.0,
                params={
                    "asset_cfg_feet": SceneEntityCfg("robot", body_names=FOOT_LINK_NAME),
                    "stand_still_scale": 1.0,
                    "log_manager": "terrain_scan",
                    "terrain_reward_scale": 0.0,
                    "target_xy": [
                        [0.30,  0.19],   # FL
                        [0.30, -0.19],   # FR
                        [-0.30,  0.19],  # RL
                        [-0.30, -0.19],  # RR
                    ]
                }
            )


class TopsunRoughEnvCfgV6DRAligned2(TopsunRoughEnvCfgV6DR):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.rough_terrain_level = 0
        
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
        
        self.rewards.feet_xy_target = RewTerm(
                func=mdp.reward_feet_position_xy_l2,
                weight=-1.0,
                params={
                    "asset_cfg_feet": SceneEntityCfg("robot", body_names=FOOT_LINK_NAME),
                    "stand_still_scale": 1.0,
                    "log_manager": "terrain_scan",
                    "terrain_reward_scale": 0.0,
                    "target_xy": [
                        [0.30,  0.19],   # FL
                        [0.30, -0.19],   # FR
                        [-0.30,  0.19],  # RL
                        [-0.30, -0.19],  # RR
                    ]
                }
            )

class TopsunRoughEnvCfgV7DRAligned(TopsunRoughEnvCfgV6DRAligned):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity = mdp.UniformVelTerrainCmdCfg(
            asset_name="robot",
            resampling_time_range=(5.0, 5.0),
            rel_standing_envs=0.1,
            rel_heading_envs=1.0,
            heading_command=True,
            heading_control_stiffness=0.5,
            debug_vis=True,
            cycle_time=0.5,
            rough_terrain_level=9,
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
            {'iter': 70000, 'lin_vel_x': [-3.0, 3.0], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-math.pi, math.pi], 'heading': [-math.pi, math.pi]},
            {'iter': 60000, 'lin_vel_x': [-2.5, 2.5], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-2.5, 2.5], 'heading': [-math.pi, math.pi]},
            {'iter': 50000, 'lin_vel_x': [-2.0, 2.0], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-2.0, 2.0], 'heading': [-math.pi, math.pi]},
            ], # 根据iter倒序排布
        )

class TopsunRoughEnvCfgV7DRAligned2(TopsunRoughEnvCfgV7DRAligned):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.heading_command = False
        self.commands.base_velocity.rough_terrain_level = 0
        self.events.randomize_rigid_body_material = EventTerm(
            func=mdp.randomize_rigid_body_material,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
                "static_friction_range": (0.2, 1.25),
                "dynamic_friction_range": (0.2, 1.25),
                "restitution_range": (0.0, 0.5),
                "num_buckets": 512,
                "make_consistent": True
            },
        )

# 尝试V6DR的指令课程，因为DRv6_CatELU_22000挺厉害的
# 虽然课程学到了range=[-3,3]，但指令范围限制在[-1,1]的效果很好
class TopsunRoughEnvCfgV7DRAligned4(TopsunRoughEnvCfgV7DRAligned):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.heading_command = False
        self.commands.base_velocity.rough_terrain_level = 0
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
            {'iter': 20000, 'lin_vel_x': [-3.0, 3.0], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-math.pi, math.pi], 'heading': [-math.pi, math.pi]},
            {'iter': 15000, 'lin_vel_x': [-2.5, 2.5], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-2.5, 2.5], 'heading': [-math.pi, math.pi]},
            {'iter': 10000, 'lin_vel_x': [-2.0, 2.0], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-2.0, 2.0], 'heading': [-math.pi, math.pi]},
            ], # 根据iter倒序排布
        )


class TopsunRoughEnvCfgV7DRAligned4Hard(TopsunRoughEnvCfgV7DRAligned4):
    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = mdp.ROUGH_HARD_CFG
        

# 尝试base_height_l2的terrain reward scale=0, target_height=0.48
class TopsunRoughEnvCfgV7DRAligned5(TopsunRoughEnvCfgV7DRAligned4):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.base_height_l2 = RewTerm(
            func=mdp.base_height_l2_with_terrain, 
            weight=-50.0, 
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=BASE_LINK_NAME),
                "sensor_cfg": SceneEntityCfg("height_scanner_log"),
                "log_manager": "terrain_scan",
                "height_threshold": 0.03,
                "terrain_reward_scale": 0.0,
                "target_height": 0.48
            }
        )

# DRv6_CatELU的角速度在后期有点下降，感觉指令给太大的角速度没用只有反效果？
# 哦不对，其实大部分地形都限制了角速度，所以没关系，但还是不要太大吧？
# 另外在rough terrain上降低base_height_l2
class TopsunRoughEnvCfgV7DRAligned6(TopsunRoughEnvCfgV7DRAligned4):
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
            {'iter': 20000, 'lin_vel_x': [-3.0, 3.0], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-2.5, 2.5], 'heading': [-math.pi, math.pi]},
            {'iter': 15000, 'lin_vel_x': [-2.5, 2.5], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-2.0, 2.0], 'heading': [-math.pi, math.pi]},
            {'iter': 10000, 'lin_vel_x': [-2.0, 2.0], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-2.0, 2.0], 'heading': [-math.pi, math.pi]},
            ], # 根据iter倒序排布
        )
        self.rewards.base_height_l2 = RewTerm(
            func=mdp.base_height_l2_with_terrain, 
            weight=-50.0, 
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=BASE_LINK_NAME),
                "sensor_cfg": SceneEntityCfg("height_scanner_log"),
                "log_manager": "terrain_scan",
                "height_threshold": 0.03,
                "terrain_reward_scale": 0.1,
                "target_height": 0.48
            }
        )

# 重新开始一个baseline，综合目前经验上最好的setting，开始做actiondelay和其他reward对齐的消融
class TopsunRoughEnvCfgV8DR(TopsunRoughEnvCfgV7DRAligned6):
    def __post_init__(self):
        super().__post_init__()

        self.rewards.ang_vel_xy_l2 = RewTerm(
            func=mdp.ang_vel_xy_l2_terrain, 
            weight=-0.05,
            params={
                "log_manager": "terrain_scan",
                "terrain_reward_scale": 0.1
            }
        )
        self.rewards.base_height_l2 = RewTerm(
            func=mdp.base_height_l2_with_terrain, 
            weight=-50.0, 
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=BASE_LINK_NAME),
                "sensor_cfg": SceneEntityCfg("height_scanner_log"),
                "log_manager": "terrain_scan",
                "height_threshold": 0.03,
                "terrain_reward_scale": 0.1,
                "target_height": 0.48
            }
        )
        self.rewards.feet_xy_target = RewTerm(
                func=mdp.reward_feet_position_xy_l2,
                weight=-1.0,
                params={
                    "asset_cfg_feet": SceneEntityCfg("robot", body_names=FOOT_LINK_NAME),
                    "stand_still_scale": 1.0,
                    "log_manager": "terrain_scan",
                    "terrain_reward_scale": 0.0,
                    "target_xy": [
                        [0.30,  0.19],   # FL
                        [0.30, -0.19],   # FR
                        [-0.30,  0.19],  # RL
                        [-0.30, -0.19],  # RR
                    ]
                }
            )

class TopsunRoughEnvCfgV8DRH10(TopsunRoughEnvCfgV8DR):
    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.history_length = 10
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
            {'iter': 30000, 'lin_vel_x': [-3.0, 3.0], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-2.5, 2.5], 'heading': [-math.pi, math.pi]},
            {'iter': 25000, 'lin_vel_x': [-2.5, 2.5], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-2.0, 2.0], 'heading': [-math.pi, math.pi]},
            {'iter': 20000, 'lin_vel_x': [-2.0, 2.0], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-2.0, 2.0], 'heading': [-math.pi, math.pi]},
            ], # 根据iter倒序排布
        )

class TopsunRoughEnvCfgV9DRH10(TopsunRoughEnvCfgV8DRH10):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.track_lin_vel_xy_exp.weight = 3.0
        self.rewards.track_ang_vel_z_exp.weight = 1.0


class TopsunRoughEnvCfgV10DRH10(TopsunRoughEnvCfgV8DRH10):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.wheel_vel_penalty = RewTerm(
            func=mdp.wheel_vel_penalty,
            weight=-0.001, 
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_LINK_NAME),
                "asset_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES),
                "command_name": "base_velocity",
                "velocity_threshold": 0.1,
                "command_threshold": 0.1,
                "standing_scale": 10.0
            }
        )

class TopsunRoughEnvCfgV11DRH10(TopsunRoughEnvCfgV8DRH10):
    def __post_init__(self):
        super().__post_init__()
        # IMPORTANT: 从这个版本开始，修了SingleObs里没有enable_corruption的bug

class TopsunRoughEnvCfgV12DRH10(TopsunRoughEnvCfgV11DRH10):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.track_lin_vel_xy_exp.weight = 2.0
        self.rewards.track_ang_vel_z_exp.weight = 1.0
        self.rewards.wheel_vel_penalty = RewTerm(
            func=mdp.wheel_vel_penalty,
            weight=-0.001, 
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_LINK_NAME),
                "asset_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES),
                "command_name": "base_velocity",
                "velocity_threshold": 0.1,
                "command_threshold": 0.1,
                "standing_scale": 100.0
            }
        )

class TopsunRoughEnvCfgV13DRH10(TopsunRoughEnvCfgV12DRH10):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.lin_vel_z_l2 = RewTerm(
            func=mdp.lin_vel_z_l2_terrain, 
            weight=-2.0,
            params={
                "log_manager": "terrain_scan",
                "terrain_reward_scale": 0.0
            }
        )
        self.events.base_linear_velocity = None



class TopsunRoughEnvCfgV14DR(TopsunRoughEnvCfgV8DR):
    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.history_length = 5
        self.rewards.stand_stance.params["terrain_reward_scale"] = 0.0
        # self.rewards.stand_stance.weight = 0.2
        self.rewards.ang_vel_xy_l2 = RewTerm(
            func=mdp.ang_vel_xy_l2_terrain, 
            weight=-0.05,
            params={
                "log_manager": "terrain_scan",
                "terrain_reward_scale": 0.1
            }
        )
        self.rewards.base_height_l2 = RewTerm(
            func=mdp.base_height_l2_with_terrain, 
            weight=-50.0, 
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=BASE_LINK_NAME),
                "sensor_cfg": SceneEntityCfg("height_scanner_log"),
                "log_manager": "terrain_scan",
                "height_threshold": 0.03,
                "terrain_reward_scale": 1.0,
                "target_height": 0.48
            }
        )
        self.rewards.feet_xy_target = RewTerm(
                func=mdp.reward_feet_position_xy_l2,
                weight=-1.0,
                params={
                    "asset_cfg_feet": SceneEntityCfg("robot", body_names=FOOT_LINK_NAME),
                    "stand_still_scale": 1.0,
                    "log_manager": "terrain_scan",
                    "terrain_reward_scale": 0.0,
                    "target_xy": [
                        [0.30,  0.19],   # FL
                        [0.30, -0.19],   # FR
                        [-0.30,  0.19],  # RL
                        [-0.30, -0.19],  # RR
                    ]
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
                lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0), heading=(-math.pi, math.pi)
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
            {'iter': 35000, 'lin_vel_x': [-3.0, 3.0], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-2.5, 2.5], 'heading': [-math.pi, math.pi]},
            {'iter': 30000, 'lin_vel_x': [-2.5, 2.5], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-2.0, 2.0], 'heading': [-math.pi, math.pi]},
            {'iter': 25000, 'lin_vel_x': [-2.0, 2.0], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-1.5, 1.5], 'heading': [-math.pi, math.pi]},
            ], # 根据iter倒序排布
        )
        self.rewards.track_lin_vel_xy_exp.weight = 2.0
        self.rewards.track_ang_vel_z_exp.weight = 1.0
        self.rewards.wheel_vel_penalty = RewTerm(
            func=mdp.wheel_vel_penalty,
            weight=-0.001, 
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_LINK_NAME),
                "asset_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES),
                "command_name": "base_velocity",
                "velocity_threshold": 0.1,
                "command_threshold": 0.1,
                "standing_scale": 100.0
            }
        )


class TopsunRoughEnvCfgV15DR(TopsunRoughEnvCfgV14DR):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.track_lin_vel_xy_exp.weight = 1.0
        self.rewards.track_ang_vel_z_exp.weight = 0.5
        
class TopsunRoughEnvCfgV16DRH10(TopsunRoughEnvCfgV15DR):
    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.history_length = 10
        self.rewards.wheel_vel_penalty = RewTerm(
            func=mdp.wheel_vel_penalty,
            weight=-0.001, 
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_LINK_NAME),
                "asset_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES),
                "command_name": "base_velocity",
                "velocity_threshold": 0.1,
                "command_threshold": 0.1,
                "standing_scale": 10.0
            }
        )
        self.rewards.feet_xy_target = RewTerm(
                func=mdp.reward_feet_position_xy_l2,
                weight=-1.0,
                params={
                    "asset_cfg_feet": SceneEntityCfg("robot", body_names=FOOT_LINK_NAME),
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
        self.rewards.stand_stance.params["terrain_reward_scale"] = 0.05
        self.rewards.stand_stance.weight = 1.0
        
class TopsunRoughEnvCfgV17DRH10(TopsunRoughEnvCfgV16DRH10):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.track_lin_vel_xy_exp.weight = 2.0
        self.rewards.track_ang_vel_z_exp.weight = 1.0

class TopsunRoughEnvCfgV6DRFixed(TopsunRoughEnvCfgV6DR):
    def __post_init__(self):
        super().__post_init__()

class TopsunRoughEnvCfgV6DRFixed2(TopsunRoughEnvCfgV6DR):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.stand_stance.params["terrain_reward_scale"] = 0.05
        self.rewards.stand_stance.weight = 1.0

class TopsunRoughEnvCfgV6DRFixed3(TopsunRoughEnvCfgV6DR):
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
            {'iter': 40000, 'lin_vel_x': [-3.0, 3.0], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-math.pi, math.pi], 'heading': [-math.pi, math.pi]},
            {'iter': 35000, 'lin_vel_x': [-2.5, 2.5], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-2.5, 2.5], 'heading': [-math.pi, math.pi]},
            ], # 根据iter倒序排布
        )
        
class TopsunRoughEnvCfgV6DRFixed4(TopsunRoughEnvCfgV6DR):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.rough_terrain_level = 9
        

# 又看了一下mujoco的楼梯设置和lab里训练是一模一样的，但是楼梯就是上不好，说明问题还是在尝试用前轮蹭楼梯这个问题上
# 尝试解决这个问题：直接完全让狗对着楼梯直着上试试
# 另外觉得粗糙地形没必要给四脚着地奖励了，直接把这个奖励的terrain_reward_scale调成0，专注于让狗学会直着上楼梯
class TopsunRoughEnvCfgV6DRFixed5(TopsunRoughEnvCfgV6DRFixed3):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.stand_stance.params["terrain_reward_scale"] = 0.0
        self.commands.base_velocity.rough_terrain_level = 9
        self.events.reset_base = EventTerm(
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
        self.events.randomize_push_robot = EventTerm(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(10.0, 15.0),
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
        self.events.randomize_apply_external_force_torque = None
        
# 又看了一下mujoco的楼梯设置和lab里训练是一模一样的，但是楼梯就是上不好，说明问题还是在尝试用前轮蹭楼梯这个问题上
# 尝试解决这个问题：进一步增大摩擦力域随机化来打消狗尝试蹭轮子的行为
# 另外觉得粗糙地形没必要给四脚着地奖励了，直接把这个奖励的terrain_reward_scale调成0，专注于让狗学会直着上楼梯
class TopsunRoughEnvCfgV6DRFixed6(TopsunRoughEnvCfgV6DRFixed3):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.stand_stance.params["terrain_reward_scale"] = 0.0
        self.events.randomize_rigid_body_material = EventTerm(
            func=mdp.randomize_rigid_body_material,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
                "static_friction_range": (0.05, 1.1),
                "dynamic_friction_range": (0.05, 1.1),
                "restitution_range": (0.0, 0.5),
                "num_buckets": 512,
                "make_consistent": True
            },
        )

# 结合上面两个版本的修改，既增大摩擦力随机化又让狗直着上楼梯
# 因为fixed3比fixed好，也就是说指令从一开始就很大，很好
# 那么可以尝试进一步放宽楼梯地形的指令范围试试
# 根据情况选择继承fixed3\6\7，还要注意这个类会覆盖指令的rough_terrain_level
class TopsunRoughEnvCfgV6DRFixed7(TopsunRoughEnvCfgV6DRFixed3):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.stand_stance.params["terrain_reward_scale"] = 0.0
        self.events.randomize_rigid_body_material = EventTerm(
            func=mdp.randomize_rigid_body_material,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
                "static_friction_range": (0.05, 1.1),
                "dynamic_friction_range": (0.05, 1.1),
                "restitution_range": (0.0, 0.5),
                "num_buckets": 512,
                "make_consistent": True
            },
        )
        self.events.reset_base = EventTerm(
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
        self.events.randomize_push_robot = EventTerm(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(10.0, 15.0),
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
        self.events.randomize_apply_external_force_torque = None
        
        self.commands.base_velocity = mdp.UniformVelTerrainCmdCfg(
            asset_name="robot",
            resampling_time_range=(5.0, 5.0),
            rel_standing_envs=0.1,
            rel_heading_envs=1.0,
            heading_command=False, # note here, no heading command!
            heading_control_stiffness=0.5,
            debug_vis=True,
            cycle_time=0.5,
            rough_terrain_level=9, # 根据情况选择0或9
            use_phase_cmd=False,
            ranges = mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-2.5, 2.5), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-math.pi, math.pi)
            ),
            terrain_max_ranges={
                "pyramid_stairs": mdp.UniformVelocityCommandCfg.Ranges( 
                lin_vel_x=(-2.5, 2.5), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0), heading=(-math.pi, math.pi)
            ),
                "pyramid_stairs_inv": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-2.5, 2.5), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0), heading=(-math.pi, math.pi)
            ),
                "box": mdp.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-2.0, 2.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.5, 1.5), heading=(-math.pi, math.pi)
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
            {'iter': 40000, 'lin_vel_x': [-3.0, 3.0], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-math.pi, math.pi], 'heading': [-math.pi, math.pi]},
            ], # 根据iter倒序排布
        )

# 单独看看在楼梯地形调大stand_stance有没有影响
class TopsunRoughEnvCfgV6DRFixed8(TopsunRoughEnvCfgV6DRFixed3):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.stand_stance.params["terrain_reward_scale"] = 0.5

# 在楼梯地形调大stand_stance，同时调整摩擦力随机化的范围，看看对性能的影响
class TopsunRoughEnvCfgV6DRFixed9(TopsunRoughEnvCfgV6DRFixed3):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.stand_stance.params["terrain_reward_scale"] = 0.5
        self.events.randomize_rigid_body_material = EventTerm(
            func=mdp.randomize_rigid_body_material,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
                "static_friction_range": (0.05, 1.2),
                "dynamic_friction_range": (0.05, 1.2),
                "restitution_range": (0.0, 0.5),
                "num_buckets": 512,
                "make_consistent": True
            },
        )
