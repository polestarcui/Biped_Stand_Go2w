# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

import gymnasium as gym

from . import agents
##
# Register Gym environments.
##

# 1. 注册平地环境 (Flat) - 调试首选
gym.register(
    id="RobotLab-Isaac-Velocity-Flat-Topsun-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        # 你的平地环境配置类
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:TopsunFlatEnvCfg",
        # 你的平地 PPO 配置类
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:TopsunFlatPPORunnerCfg",
     
    },
)

# 2. 注册崎岖地形环境 (Rough) - 进阶训练
gym.register(
    id="Topsun-wyh-v0",
    # entry_point="isaaclab.envs:ManagerBasedRLEnv",
    entry_point="robot_lab.tasks.manager_based.locomotion.velocity.envs.cj_robot_manager:CjRobotManager",
    disable_env_checker=True,
    kwargs={
        # 你的崎岖环境配置类 (注意文件名是 env_cfg)
        "env_cfg_entry_point": f"{__name__}.rough_g_env_cfg:Topsun250RoughEnvCfg",
        # "env_cfg_entry_point": f"{__name__}.rough_env_cfg:TopsunRoughEnvCfg",
        # 你的崎岖 PPO 配置类
        # "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:TopsunRoughPPORunnerCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:TopsunRoughMoECTSRunnerCfg",
    },
)

gym.register(
    id="Topsun-ghw-v0",
    entry_point="robot_lab.tasks.manager_based.locomotion.velocity.envs.cj_robot_manager:CjRobotManager",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_g_env_cfg:Topsun250RoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:TopsunGPPORunnerCfg",
    },
)

gym.register(
    id="Topsun-ghw-flat-v0",
    entry_point="robot_lab.tasks.manager_based.locomotion.velocity.envs.cj_robot_manager:CjRobotManager",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_g_env_cfg:Topsun250FlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:TopsunGPPORunnerCfg",
    },
)