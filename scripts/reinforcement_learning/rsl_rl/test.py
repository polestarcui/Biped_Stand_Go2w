import argparse
import sys
from isaaclab.app import AppLauncher

# ========================
# 1. 启动仿真器
# ========================
parser = argparse.ArgumentParser(description="Print Action order for Topsun task.")
parser.add_argument("--task", type=str, default="RobotLab-Isaac-Velocity-Rough-Topsun-v0", help="Task name.")
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point", help="RL agent cfg entry point.")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ========================
# 2. 导入依赖
# ========================
import gymnasium as gym
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab_tasks.utils.hydra import hydra_task_config
import robot_lab.tasks
import torch

@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg):
    env_cfg.scene.num_envs = 1
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device

    # 创建环境
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)
    base_env = env.unwrapped
    robot = base_env.scene["robot"]

    # =========================================================
    # 核心验证逻辑
    # =========================================================
    
    print("\n" + "="*60)
    print("1. [物理层] 仿真器加载的关节顺序 (USD Order)")
    print("   (注意：这个顺序是固定的，乱序是正常的，RL会自动重映射)")
    print("="*60)
    sim_joint_names = robot.data.joint_names
    for i, name in enumerate(sim_joint_names):
        print(f"  Physical ID {i:2d}: {name}")

    print("\n" + "="*60)
    print("2. [RL 逻辑层] Action 输出的实际控制顺序 (Training Order)")
    print("   (这是 Policy 网络输出向量对应的实际关节)")
    print("="*60)

    # 获取 Action Manager
    action_man = base_env.action_manager
    
    # ---------------------------------------------------
    # 检查 joint_pos (腿部位置控制)
    # ---------------------------------------------------
    print("\n[Action 0: joint_pos] (Expect 12 legs)")
    # 获取 joint_pos 这个 term
    pos_term = action_man._terms.get("joint_pos")
    if pos_term:
        # 获取该 term 控制的物理关节索引
        pos_joint_ids = pos_term._joint_ids
        # 映射回名字
        for idx, joint_id in enumerate(pos_joint_ids):
            joint_name = sim_joint_names[joint_id]
            print(f"  Output Dim {idx:2d} -> Maps to Physical ID {joint_id:2d} -> Name: {joint_name}")
    else:
        print("  Not found!")

    # ---------------------------------------------------
    # 检查 joint_vel (轮子速度控制)
    # ---------------------------------------------------
    print("\n[Action 1: joint_vel] (Expect 4 wheels)")
    vel_term = action_man._terms.get("joint_vel")
    if vel_term:
        # 获取该 term 控制的物理关节索引
        vel_joint_ids = vel_term._joint_ids
        # 映射回名字
        # 注意：Action向量是拼接的，所以这里的 Dim 要接着上面的算，但这里为了清晰从 0 开始显示局部索引
        for idx, joint_id in enumerate(vel_joint_ids):
            joint_name = sim_joint_names[joint_id]
            print(f"  Output Dim {idx:2d} -> Maps to Physical ID {joint_id:2d} -> Name: {joint_name}")
    else:
        print("  Not found!")

    print("\n" + "="*60)
    print("3. [RL 观测层] joint_pos 观测到的关节")
    print("   (验证是否剔除了轮子)")
    print("="*60)
    
    obs_man = base_env.observation_manager
    # 获取 policy group 里的 joint_pos term
    # 注意：Observation Term 比较复杂，通常被封装成函数
    # 我们这里直接看配置里的 joint_names 列表
    try:
        policy_group = obs_man._groups["policy"]
        # 注意：这里需要根据你的 term 名字来取，你的配置里叫 "joint_pos"
        # 但在 manager 里它可能是 list 的一部分。
        # 我们尝试直接打印配置
        obs_term_cfg = env_cfg.observations.policy.joint_pos
        print(f"Configured Joint Names List:\n{obs_term_cfg.params['asset_cfg'].joint_names}")
    except Exception as e:
        print(f"Could not inspect observation details directly: {e}")

    print("\n" + "="*60)
    # 修复之前的报错
    print(f"Total Robot Joints: {robot.num_joints}") 
    print("="*60)

    env.close()

if __name__ == "__main__":
    main()
    simulation_app.close()