# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

import gymnasium as gym

from . import agents
##
# Register Gym environments.
##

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

gym.register(
    id="Topsun-xjtu-v0",
    entry_point="robot_lab.tasks.manager_based.locomotion.velocity.envs.cj_robot_manager:ActionDelayCjRobotManager",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg:Topsun250XJTUEnvCfgV20",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:TopsunRoughMoECTSCatELU2RunnerCfg",
    },
)
