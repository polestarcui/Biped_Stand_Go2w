# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

gym.register(
    id="Go2w-ghw-moects-v0",
    entry_point="robot_lab.tasks.manager_based.locomotion.velocity.envs.cj_robot_manager:CjRobotManager",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_g_env_cfg:Go2wRoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2WRoughPPORunnerCfg",
    },
)

gym.register(
    id="Go2w-wyh-moects-v0",
    entry_point="robot_lab.tasks.manager_based.locomotion.velocity.envs.cj_robot_manager:CjRobotManager",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_w_env_cfg:Go2wRoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:TopsunRoughMoECTSRunnerCfg",
    },
)

gym.register(
    id="Go2w-wyh-ppo-v0",
    entry_point="robot_lab.tasks.manager_based.locomotion.velocity.envs.cj_robot_manager:CjRobotManager",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_w_env_cfg:Go2wRoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2WRoughPPORunnerCfg",
    },
)
