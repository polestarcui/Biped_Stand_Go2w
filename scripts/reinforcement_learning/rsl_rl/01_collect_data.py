"""
脚本名称: 01_collect_data.py
功能: 运动咿呀学语 (Motor Babbling) - 数据采集
目标: 控制 Topsun 机器人进行随机但平滑的运动，收集物理交互数据 (Obs, Action -> Next_Obs, Vel)
"""

import argparse
from isaaclab.app import AppLauncher

# --- 1. 必须最先启动 Isaac Sim 应用 ---
# headless=False 表示显示画面，设为 True 则后台运行(更快)
parser = argparse.ArgumentParser(description="Topsun Data Collection")
parser.add_argument("--headless", action="store_true", default=False, help="Force display off")
args = parser.parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

# --- 2. 导入依赖 ---
import gymnasium as gym
import torch
import math
import os
import isaaclab.envs
from isaaclab.managers import SceneEntityCfg

# 导入您的环境配置
# 确保 robot_lab 文件夹在您的 PYTHONPATH 中
from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.topsun_v1.rough_env_cfg import TopsunRoughEnvCfg

def get_smooth_actions(step_idx, num_envs, action_dim, device, leg_indices, wheel_indices):
    """
    生成符合物理特性的平滑随机动作。
    - 腿部 (Legs): 低频正弦波 (模拟呼吸/起伏) + 小噪声
    - 轮子 (Wheels): 随机游走 (模拟加速/减速)
    """
    actions = torch.zeros((num_envs, action_dim), device=device)
    
    # --- A. 腿部控制 (正弦波混合) ---
    # 频率: 0.2 ~ 0.5 Hz，模拟慢速伸缩
    t = step_idx * 0.02  # dt = 0.02s
    
    # 为不同的腿部关节设置不同的相位，避免所有腿完全同步
    # 假设 leg_indices 是前12个维度 (4条腿 x 3关节)
    for i, idx in enumerate(leg_indices):
        freq = 0.3 if i % 3 == 0 else 0.5 # 髋部慢一点，膝盖快一点
        phase = i * 0.5 # 错开相位
        base_signal = torch.sin(torch.tensor(2 * math.pi * freq * t + phase))
        
        # 扩展到所有环境并加入随机性
        # amplitude 0.8 表示动作幅度较大，探索范围广
        noise = torch.randn(num_envs, device=device) * 0.1
        actions[:, idx] = (base_signal + noise) * 0.8

    # --- B. 轮子控制 (随机游走 / Brown Noise) ---
    # 轮子需要持续的力矩，而不是震荡
    # 我们用一个简单的随机游走策略: action_t = 0.9 * action_{t-1} + noise
    # 这里为了简化，直接用低频正弦波模拟前进/后退的趋势
    wheel_freq = 0.1 # 10秒一个周期
    wheel_signal = torch.sin(torch.tensor(2 * math.pi * wheel_freq * t))
    
    # 加上较大的随机突变，模拟突然加速
    wheel_noise = torch.randn(num_envs, len(wheel_indices), device=device) * 0.5
    actions[:, wheel_indices] = wheel_signal + wheel_noise
    
    # 裁剪到合法范围 [-1, 1]
    return torch.clamp(actions, -1.0, 1.0)

def main():
    print("[INFO] 初始化 Topsun 环境...")
    
    # --- 3. 配置环境 ---
    env_cfg = TopsunRoughEnvCfg()
    env_cfg.scene.num_envs = 64     # 采集环境数 (建议 64-128)
    env_cfg.sim.device = "cuda:0"   # 使用 GPU
    env_cfg.scene.terrain.terrain_type = "plane" # 建议先用平地 (plane)，学基础物理。
    env_cfg.curriculum = None
    # 创建环境
    env = gym.make("RobotLab-Isaac-Velocity-Rough-Topsun-v0", cfg=env_cfg)
    env = env.unwrapped
    # 这里的 obs 是一个字典，包含 'policy' (策略输入) 等
    obs, _ = env.reset()
    
    # --- 4. 识别动作维度 ---
    # 根据您的 Config: 
    # actions.joint_pos (legs) 在前, actions.joint_vel (wheels) 在后 (或者反之，取决于定义顺序)
    # 通常 Isaac Lab 会按定义顺序拼接。
    # 假设: 前12维是腿，后4维是轮子 (4 legs * 3 joints + 4 wheels = 16)
    num_actions = env.action_space.shape[1] # 应该是 16
    print(f"[INFO] 动作空间维度: {num_actions}")
    
    leg_indices = list(range(12))      # 假设前12个是腿
    wheel_indices = list(range(12, 16)) # 后4个是轮子
    
    # --- 5. 数据采集循环 ---
    # 我们收集: Obs(t), Action(t), Obs(t+1), Real_Vel(t+1)
    dataset = {
        "obs": [],
        "actions": [],
        "next_obs": [],
        "gt_vel": [] # Ground Truth Velocity (从物理引擎直接获取)
    }
    
    total_steps = 2000 # 采集步数 (2000 * 64 = 128,000 条数据)
    print(f"[INFO] 开始采集 {total_steps} 步数据 (Motor Babbling)...")
    
    with torch.inference_mode(): # 关闭梯度计算，加速
        for i in range(total_steps):
            
            # A. 生成动作
            actions = get_smooth_actions(i, env.num_envs, num_actions, env.device, leg_indices, wheel_indices)
            
            # B. 执行环境步
            next_obs, reward, terminated, truncated, info = env.step(actions)
            
            # C. 提取数据 (关键步骤)
            # 1. 输入特征 (Input Features)
            current_obs_vec = obs["policy"]
            
            # 2. 预测目标 (Target Labels)
            next_obs_vec = next_obs["policy"]
            
            # 3. 物理真值 (Ground Truth)
            # 即使 policy 里没有 velocity，我们也从后台取出来训练世界模型
            # root_lin_vel_b 是基座在机身坐标系下的线速度 (vx, vy, vz)
            robot_base = env.unwrapped.scene["robot"]
            gt_velocity = robot_base.data.root_lin_vel_b
            
            # D. 存入 Buffer (转到 CPU 节省显存)
            dataset["obs"].append(current_obs_vec.cpu().clone())
            dataset["actions"].append(actions.cpu().clone())
            dataset["next_obs"].append(next_obs_vec.cpu().clone())
            dataset["gt_vel"].append(gt_velocity.cpu().clone())
            
            # 更新状态
            obs = next_obs
            
            # 处理自动 Reset (虽然 Gym 会自动 reset，但我们需要保证数据流的连贯性)
            # 在训练世界模型时，遇到 terminated 的帧通常需要 mask 掉，
            # 但为了简化，我们先直接存，因为 Isaac Lab 的 auto-reset 会在下一帧立刻重置 obs
            
            if i % 100 == 0:
                print(f"Step {i}/{total_steps} - 已收集 {len(dataset['obs']) * env.num_envs} 条样本")

    # --- 6. 保存数据 ---
    print("[INFO] 拼接数据中...")
    for key in dataset:
        dataset[key] = torch.cat(dataset[key], dim=0)
        
    save_path = "dataset_topsun_physics.pt"
    torch.save(dataset, save_path)
    
    print(f"[SUCCESS] 数据采集完成!")
    print(f"    - 文件名: {save_path}")
    print(f"    - 样本总数: {dataset['obs'].shape[0]}")
    print(f"    - 输入维度 (Obs): {dataset['obs'].shape[1]}")
    print(f"    - 动作维度 (Act): {dataset['actions'].shape[1]}")
    print(f"    - 物理真值 (Vel): {dataset['gt_vel'].shape[1]}")
    
    env.close()
    simulation_app.close()

if __name__ == "__main__":
    main()