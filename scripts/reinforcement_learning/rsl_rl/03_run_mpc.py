"""
脚本名称: 03_run_mpc.py
功能: 基于世界模型的预测控制 (Model Predictive Control) - 验证范式
逻辑: Random Shooting MPC (随机打靶法)
目标: 零样本 (Zero-Shot) 实现走路，证明物理理解的有效性
"""

import argparse
from isaaclab.app import AppLauncher

# --- 1. 启动 Isaac Sim (必须在最前) ---
parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true", default=False, help="Force display off")
args = parser.parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
import torch.nn as nn
import time
import isaaclab.envs
from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.topsun_v1.rough_env_cfg import TopsunRoughEnvCfg

# ==========================================
# 2. 定义网络架构 (必须与训练时完全一致)
# ==========================================
class WorldModel(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_dim=512):
        super().__init__()
        self.input_dim = obs_dim + act_dim
        self.net = nn.Sequential(
            nn.Linear(self.input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU()
        )
        self.head_delta = nn.Linear(hidden_dim, obs_dim)
        self.head_vel = nn.Linear(hidden_dim, 3) 
        
    def forward(self, obs, act):
        x = torch.cat([obs, act], dim=-1)
        feat = self.net(x)
        return self.head_delta(feat), self.head_vel(feat)

# ==========================================
# 3. MPC 控制器主程序
# ==========================================
def main():
    # --- A. 控制参数 (这里是"思维"的配置) ---
    model_path = "world_model.pth"
    device = "cuda"
    
    # MPC 关键参数
    NUM_SAMPLES = 4096   # 每次思考 4096 种可能性 (大力出奇迹)
    HORIZON = 10         # 向前预测 10 步 (0.2秒)，太短容易短视，太长误差会累积
    TARGET_VEL = 0.3     # 目标速度: 0.3 m/s (先学走，再学跑)
    
    # 权重配置 (你可以微调这里来改变机器人的性格)
    W_VEL = 1.0          # 想要速度
    W_SURVIVAL = 10.0    # 活着最重要 (防摔权重)
    W_ENERGY = 0.01      # 省点电 (平滑权重)

    # --- B. 加载环境 ---
    print("[INFO] 启动环境...")
    env_cfg = TopsunRoughEnvCfg()
    env_cfg.scene.num_envs = 1  # 只需要 1 个机器人做演示
    env_cfg.sim.device = device
    env_cfg.scene.terrain.terrain_type = "plane" # 平地测试
    env_cfg.curriculum = None
    env = gym.make("RobotLab-Isaac-Velocity-Rough-Topsun-v0", cfg=env_cfg)
    env = env.unwrapped # 解包拿到底层接口
    
    obs, _ = env.reset()
    
    # --- C. 加载大脑 (World Model) ---
    print(f"[INFO] 加载世界模型: {model_path} ...")
    if torch.cuda.is_available():
        checkpoint = torch.load(model_path, map_location=device)
    else:
        checkpoint = torch.load(model_path, map_location="cpu")
        
    obs_dim = checkpoint["obs_dim"]
    act_dim = checkpoint["act_dim"]
    # 必须加载归一化参数！否则模型无法理解输入
    obs_mean = checkpoint["obs_mean"].to(device)
    obs_std = checkpoint["obs_std"].to(device)
    
    world_model = WorldModel(obs_dim, act_dim).to(device)
    world_model.load_state_dict(checkpoint["model_state_dict"])
    world_model.eval() # 开启推理模式
    
    print(f"[INFO] MPC 就绪. 目标速度: {TARGET_VEL} m/s")
    print("---------------------------------------------------------")
    print("机器人正在通过【理解物理】来尝试走路，而不是通过【背诵策略】...")
    print("---------------------------------------------------------")

    # --- D. 控制循环 ---
    # 这里我们手动写控制循环，不依赖任何 Policy Network
    
    for step in range(2000): # 跑 2000 步
        start_time = time.time()
        
        # 1. 获取当前真实状态
        current_obs = obs["policy"] # Shape (1, 57)
        
        # 2. 采样动作序列 (Random Shooting)
        # 生成 (NUM_SAMPLES, HORIZON, act_dim)
        # 使用平滑噪声 (类似于 Step 1 采集时的策略，比纯随机更好)
        action_candidates = torch.randn((NUM_SAMPLES, HORIZON, act_dim), device=device)
        # 对时间维做一点平滑 (简单的移动平均)，让动作不要太鬼畜
        # (这步是可选的，但加上会让看起来更像生物)
        action_candidates[:, 1:, :] = 0.5 * action_candidates[:, 1:, :] + 0.5 * action_candidates[:, :-1, :]
        action_candidates = torch.clamp(action_candidates, -1.0, 1.0)
        
        # 3. 脑内推演 (The Imagination Loop)
        cumulative_score = torch.zeros(NUM_SAMPLES, device=device)
        sim_obs = current_obs.repeat(NUM_SAMPLES, 1) # 把当前状态复制 4096 份
        
        # 记录是否摔倒 (mask)
        not_fallen = torch.ones(NUM_SAMPLES, device=device, dtype=torch.bool)
        
        with torch.inference_mode():
            for t in range(HORIZON):
                act_t = action_candidates[:, t, :]
                
                # a. 归一化输入
                norm_obs = (sim_obs - obs_mean) / obs_std
                
                # b. 预测下一步
                pred_delta, pred_vel = world_model(norm_obs, act_t)
                sim_obs = sim_obs + pred_delta
                
                # c. 计算分数 (Reward Engineering on the fly)
                # 目标：Vx 接近 TARGET_VEL
                vel_x = pred_vel[:, 0]
                reward_vel = -torch.abs(vel_x - TARGET_VEL) # L1 距离
                
                # 惩罚：能耗 (动作幅度)
                reward_energy = -torch.sum(act_t ** 2, dim=1)
                
                # 关键惩罚：生存 (Projected Gravity Z)
                # 假设 projected_gravity 是第 3,4,5 位 (index 3:6)
                # z 分量 (index 5) 应该接近 -1.0 (重力向下)
                # 如果 z > -0.7 (大概倾斜 45度)，视为摔倒
                gravity_z = sim_obs[:, 5] 
                
                # 标记摔倒的样本
                is_fallen = gravity_z > -0.7 # 注意坐标系，通常重力向量是反的或者正的，要看你的数据
                # 如果我们假设正常站立时 gravity_z 是 -1.0
                
                # 累计分数
                step_reward = (W_VEL * reward_vel) + (W_ENERGY * reward_energy)
                
                # 如果倒了，给巨额惩罚，并且后续得分无效
                # 这里用 soft masking
                step_reward = torch.where(is_fallen, -100.0, step_reward)
                
                cumulative_score += step_reward
        
        # 4. 决策 (Selection)
        best_idx = torch.argmax(cumulative_score)
        best_action_seq = action_candidates[best_idx]
        
        # 取第一步执行
        action_to_execute = best_action_seq[0].unsqueeze(0)
        
        # 5. 现实执行
        next_obs, reward, terminated, truncated, info = env.step(action_to_execute)
        obs = next_obs
        
        # --- 打印监控 ---
        if step % 10 == 0:
            # 获取真实速度对比
            real_vel = env.scene["robot"].data.root_lin_vel_b[0, 0].item()
            real_height = env.scene["robot"].data.root_pos_w[0, 2].item()
            
            # 计算推理耗时
            fps = 1.0 / (time.time() - start_time)
            
            print(f"Step {step:04d} | MPC FPS: {fps:.0f} | "
                  f"目标: {TARGET_VEL:.1f} | 真实速度: {real_vel:.2f} | 高度: {real_height:.2f}")
            
            # 简单的摔倒重置逻辑 (为了演示方便)
            # 这里的 0.3 是假设 Topsun 趴下高度低于 0.3
            if real_height < 0.25: 
                print(">>> 检测到摔倒，重置环境 <<<")
                obs, _ = env.reset()

    env.close()
    simulation_app.close()

if __name__ == "__main__":
    main()