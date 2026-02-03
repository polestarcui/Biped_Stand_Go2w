# source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/config/wheeled/topsun/flat_env_cfg.py
import math
from isaaclab.utils import configclass
import robot_lab.tasks.manager_based.locomotion.velocity.mdp as mdp
# 1. 引入你刚才写好的 Rough 环境配置作为父类
from .rough_g_env_cfg import Topsun250RoughEnvCfg

@configclass
class Topsun250FlatEnvCfg(Topsun250RoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.scene.terrain.terrain_generator=mdp.FLAT_CFG
        self.commands.base_velocity.terrain_max_ranges={
            "flat": mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-2.0, 2.0), lin_vel_y=(-0.0, 0.0), ang_vel_z=(-2.0, 2.0), heading=(-math.pi, math.pi)
        )}
        self.commands.base_velocity.ranges = mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.5, 0.5), lin_vel_y=(-0.0, 0.0), ang_vel_z=(-1.0, 1.0), heading=(-math.pi, math.pi)
            # lin_vel_x=(0.0, 0.0), lin_vel_y=(-0.0, 0.0), ang_vel_z=(0.5, 0.5), heading=(-math.pi, math.pi)
        )
        self.commands.base_velocity.curriculum_schedule=[
        {'iter': 10000, 'lin_vel_x': [-1.5, 1.5], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-0.5, 0.5], 'heading': [-math.pi, math.pi]},
        {'iter': 5000, 'lin_vel_x': [-1.0, 1.0], 'lin_vel_y': [-1.0, 1.0], 'ang_vel_yaw': [-0.5, 0.5], 'heading': [-math.pi, math.pi]},
        ]
        self.commands.base_velocity.max_angular_envs = 0.5
        self.commands.base_velocity.rough_terrain_level = 0
        self.rewards.hip_pos_penalty.weights = -1.0
        self.rewards.wheel_differential_penalty.weights = -5.0
        self.rewards.contact_phase.params["contact_force_threshold"] = 10.0
        self.rewards.track_ang_vel_z_exp.weights = 1.0
        self.rewards.track_ang_vel_z_exp.params["std"] = 0.3
        self.curriculum.wheel_differential_penalty = None
        self.curriculum.lin_vel_z_l2 = None
        