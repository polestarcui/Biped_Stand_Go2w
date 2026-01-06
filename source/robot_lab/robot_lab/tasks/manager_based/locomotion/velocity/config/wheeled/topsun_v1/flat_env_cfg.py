# source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/config/wheeled/topsun/flat_env_cfg.py

from isaaclab.utils import configclass

# 1. 引入你刚才写好的 Rough 环境配置作为父类
from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.topsun_v1.rough_env_cfg import TopsunRoughEnvCfg

@configclass
class TopsunFlatEnvCfg(TopsunRoughEnvCfg):
    def __post_init__(self):
        # 先继承 TopsunRoughEnvCfg 的所有配置 (包括机器人资产、动作、奖励等)
        super().__post_init__()

        # =======================================================
        # 下面是把环境“变平”的操作，和 Unitree 的逻辑一样
        # =======================================================

        # 1. 移除和地形高度相关的奖励参数 (平地上不需要)
        if self.rewards.base_height_l2:
            self.rewards.base_height_l2.params["sensor_cfg"] = None
        
        # 2. 强制把地形类型改为 "plane" (无限大的平地)
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        
        # 3. 移除高度扫描仪 (平地上没什么好扫描的)
        self.scene.height_scanner = None
        # 同时移除观测空间里的高度扫描数据
        self.observations.policy.height_scan = None
        self.observations.critic.height_scan = None
        
        # 4. 移除地形难度课程 (不需要随着训练增加地形难度)
        self.curriculum.terrain_levels = None

        # 5. 清理零权重的奖励
        if self.__class__.__name__ == "TopsunFlatEnvCfg":
            self.disable_zero_weight_rewards()