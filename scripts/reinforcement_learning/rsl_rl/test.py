
import argparse
import sys

# 1. 仅导入 AppLauncher 和标准库
from isaaclab.app import AppLauncher

# ========================
# 2. 解析参数 & 启动仿真器
# ========================
parser = argparse.ArgumentParser(description="Print DOF order for Topsun task.")
parser.add_argument("--task", type=str,
                    default="RobotLab-Isaac-Velocity-Rough-Topsun-v0",
                    help="Task name.")
parser.add_argument("--agent", type=str,
                    default="rsl_rl_cfg_entry_point",
                    help="RL agent cfg entry point (same as training).")

# 添加 AppLauncher 参数
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

# 处理 Hydra 参数
sys.argv = [sys.argv[0]] + hydra_args

# ---------------------------------------------------------
# 3. 启动 Isaac Sim (最关键的一步)
# ---------------------------------------------------------
# 注意：在这一行执行之前，绝不能导入 isaaclab.envs 或 robot_lab.tasks
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ========================
# 4. 仿真器启动后，再导入其他 Isaac Lab 依赖模块
# ========================
import gymnasium as gym
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab_tasks.utils.hydra import hydra_task_config

# 注册任务的代码必须放在 app 启动之后，因为它会触发 omni 的加载
import robot_lab.tasks

# ========================
# 2. 用 hydra_task_config 拿到 env_cfg
# ========================
@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg):
    # 为了快一点，只开 1 个环境
    env_cfg.scene.num_envs = 1

    # 设备沿用训练的逻辑（如果你训练时指定了 --device，可以在这里同样传）
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device

    # 创建环境（和训练时一样用 gym.make）
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)

    # 解包到底层的 ManagerBasedRLEnv
    base_env = env.unwrapped

    # 拿到 robot articulation
    robot = base_env.scene["robot"]

    print("===========================================")
    print(f"Task: {args_cli.task}")
    print("Training-time robot DOF order (joint_names):")
    print("===========================================")

    for i, name in enumerate(robot.data.joint_names):
        print(f"{i:2d}: {name}")

    print("===========================================")
    print(f"Total DOF count: {robot.num_dof}")
    print("===========================================")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()