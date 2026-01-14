# source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/config/wheeled/topsun/flat_env_cfg.py

from isaaclab.utils import configclass

# 1. 引入你刚才写好的 Rough 环境配置作为父类
from .rough_g_env_cfg import Topsun250RoughEnvCfg

@configclass
class Topsun250FlatEnvCfg(Topsun250RoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.curriculum.terrain_levels = None
