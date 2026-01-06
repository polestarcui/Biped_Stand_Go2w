"""
脚本名称: 02_train_world_model.py
功能: 训练世界模型 (Physics-Aware World Model)
修正: 移除了在新版 PyTorch 中弃用的 verbose 参数
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
import numpy as np
import os
import time

# ==========================================
# 1. 定义网络架构 (The Brain)
# ==========================================
class WorldModel(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_dim=512):
        super().__init__()
        
        self.input_dim = obs_dim + act_dim
        
        # 编码器 (Encoder): 提取物理特征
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
        
        # 头1: 动力学预测 (Dynamics Head) -> 预测下一帧的变化量 (Delta)
        self.head_delta = nn.Linear(hidden_dim, obs_dim)
        
        # 头2: 速度估计 (Velocity Head) -> 预测基座线速度 (Auxiliary Task)
        self.head_vel = nn.Linear(hidden_dim, 3) 
        
    def forward(self, obs, act):
        # 拼接状态和动作
        x = torch.cat([obs, act], dim=-1)
        
        # 提取特征
        features = self.net(x)
        
        # 输出预测
        pred_delta = self.head_delta(features)
        pred_vel = self.head_vel(features)
        
        return pred_delta, pred_vel

# ==========================================
# 2. 训练主程序
# ==========================================
def main():
    # --- 配置参数 ---
    dataset_path = "dataset_topsun_physics.pt"
    model_save_path = "world_model.pth"
    plot_save_path = "loss_curve.png"
    
    BATCH_SIZE = 256
    LR = 1e-3
    EPOCHS = 50
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"[INFO] 使用设备: {DEVICE}")

    # --- A. 加载数据 ---
    if not os.path.exists(dataset_path):
        print(f"[ERROR] 找不到数据集: {dataset_path}")
        return

    print(f"[INFO] 正在加载 {dataset_path} ...")
    start_time = time.time()
    data = torch.load(dataset_path)
    print(f"[INFO] 加载耗时: {time.time() - start_time:.2f}s")
    
    # 提取 Tensor 并转到 GPU
    obs = data["obs"].to(DEVICE)
    actions = data["actions"].to(DEVICE)
    next_obs = data["next_obs"].to(DEVICE)
    gt_vel = data["gt_vel"].to(DEVICE)
    
    num_samples = obs.shape[0]
    obs_dim = obs.shape[1]
    act_dim = actions.shape[1]
    print(f"[INFO] 样本数: {num_samples}, Obs维: {obs_dim}, Act维: {act_dim}")

    # --- B. 数据预处理 (归一化) ---
    print("[INFO] 计算归一化统计量...")
    obs_mean = obs.mean(dim=0)
    obs_std = obs.std(dim=0) + 1e-6
    
    target_delta = next_obs - obs
    
    # 划分训练/验证集 (90% / 10%)
    split_idx = int(0.9 * num_samples)
    
    train_ds = TensorDataset(obs[:split_idx], actions[:split_idx], target_delta[:split_idx], gt_vel[:split_idx])
    val_ds = TensorDataset(obs[split_idx:], actions[split_idx:], target_delta[split_idx:], gt_vel[split_idx:])
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    
    # --- C. 初始化模型 ---
    model = WorldModel(obs_dim, act_dim).to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    
    # 修正点：去掉了 verbose=True
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=3, factor=0.5)
    
    criterion = nn.MSELoss()
    
    # --- D. 训练循环 ---
    print("[INFO] 开始训练物理大脑...")
    history = {"train_loss": [], "val_loss": []}
    
    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0
        
        for b_obs, b_act, b_delta, b_vel in train_loader:
            # 1. 归一化输入
            norm_obs = (b_obs - obs_mean) / obs_std
            
            # 2. 前向传播
            pred_delta, pred_vel = model(norm_obs, b_act)
            
            # 3. 计算 Loss
            loss_dynamics = criterion(pred_delta, b_delta)
            loss_velocity = criterion(pred_vel, b_vel)
            
            total_loss = loss_dynamics + 1.0 * loss_velocity
            
            # 4. 反向传播
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            
            epoch_loss += total_loss.item()
        
        avg_train_loss = epoch_loss / len(train_loader)
        
        # --- 验证 ---
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for b_obs, b_act, b_delta, b_vel in val_loader:
                norm_obs = (b_obs - obs_mean) / obs_std
                p_delta, p_vel = model(norm_obs, b_act)
                l = criterion(p_delta, b_delta) + 1.0 * criterion(p_vel, b_vel)
                val_loss += l.item()
        
        avg_val_loss = val_loss / len(val_loader)
        
        # 记录
        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        
        # 调整学习率
        prev_lr = optimizer.param_groups[0]['lr']
        scheduler.step(avg_val_loss)
        curr_lr = optimizer.param_groups[0]['lr']
        
        # 手动打印学习率变化
        lr_str = ""
        if curr_lr < prev_lr:
            lr_str = f" -> LR下降: {curr_lr:.1e}"
        
        print(f"Epoch {epoch+1:02d}/{EPOCHS} | Train: {avg_train_loss:.6f} | Val: {avg_val_loss:.6f}{lr_str}")
        
        if avg_val_loss < 1e-5: 
            print("[INFO] Loss 极低，提前结束训练！")
            break

    # --- E. 保存模型 ---
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "obs_mean": obs_mean,
        "obs_std": obs_std,
        "obs_dim": obs_dim,
        "act_dim": act_dim
    }
    torch.save(checkpoint, model_save_path)
    print(f"[SUCCESS] 模型已保存至: {model_save_path}")

    # --- F. 绘制训练曲线 ---
    try:
        plt.figure(figsize=(10, 6))
        plt.plot(history["train_loss"], label="Train Loss")
        plt.plot(history["val_loss"], label="Val Loss")
        plt.yscale("log")
        plt.title("World Model Training - Physics Understanding")
        plt.xlabel("Epoch")
        plt.ylabel("MSE Loss (Log Scale)")
        plt.legend()
        plt.grid(True, which="both", ls="-", alpha=0.2)
        plt.savefig(plot_save_path)
        print(f"[INFO] Loss 曲线已保存: {plot_save_path}")
    except:
        pass

if __name__ == "__main__":
    main()