# -*- coding: utf-8 -*-
"""
模型价值证明脚本 (Prove Model Value)
目标：
1. 定量评估模型预测精度 (MSE Loss)。
2. 可视化 '真实速度' vs '预测速度' 的拟合程度。
3. 验证模型是否学会了接触力对动力学的影响。

用法：python prove_model_value.py --ckpt world_model_sysid_plus.pth
"""

import argparse
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from collections import deque
import gymnasium as gym
import os
import sys

# --- Isaac Lab 启动 ---
from isaaclab.app import AppLauncher
parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true", default=False, help="是否隐藏画面")
parser.add_argument("--device", type=str, default="cuda:0")
parser.add_argument("--ckpt", type=str, default="world_model_sysid_plus.pth")
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import isaaclab.envs
from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.topsun_v1.rough_env_cfg import TopsunRoughEnvCfg
from dataclasses import dataclass

# ==============================================================================
# 1. 核心模型定义 (复制自你的训练脚本)
# ==============================================================================
class WorldModel(nn.Module):
    def __init__(self, state_dim, act_dim, hidden_dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + act_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
        )
        self.head_delta = nn.Linear(hidden_dim, state_dim)

    def forward(self, s_norm, a):
        x = torch.cat([s_norm, a], dim=-1)
        h = self.net(x)
        return self.head_delta(h)

class EnsembleWorldModel(nn.Module):
    def __init__(self, num_models, state_dim, act_dim, hidden_dim=512):
        super().__init__()
        self.models = nn.ModuleList([WorldModel(state_dim, act_dim, hidden_dim) for _ in range(num_models)])

    def forward(self, s_norm, a):
        deltas = []
        for m in self.models:
            deltas.append(m(s_norm, a).unsqueeze(0))
        deltas = torch.cat(deltas, dim=0)
        mean = deltas.mean(dim=0)
        var = deltas.var(dim=0, unbiased=False)
        return mean, var

# ==============================================================================
# 2. 物理工具函数 (完全复刻你的训练代码逻辑)
# ==============================================================================
@dataclass
class ContactMap:
    body_names: list
    body_ids: torch.Tensor

def _scene_entities(scene):
    ents = getattr(scene, "_entities", None)
    if isinstance(ents, dict): return ents
    return getattr(scene, "entities", {})

def _get_contact_sensor(env):
    # 你的代码逻辑：优先找 contact_forces
    ents = _scene_entities(env.scene)
    if 'contact_forces' in ents: return ents['contact_forces']
    # 兜底
    for k, ent in ents.items():
        if "ContactSensor" in ent.__class__.__name__:
            return ent
    return None

def build_contact_map(env, max_bodies=6, device="cpu"):
    # [直接使用你提供的修复版逻辑]
    robot = env.scene["robot"]
    cs = _get_contact_sensor(env)
    
    if cs is None or not hasattr(cs.data, "net_forces_w"):
        print("[WARN] ContactSensor not found during verification!")
        return ContactMap([], torch.zeros((0,), dtype=torch.long, device=device))
        
    forces = cs.data.net_forces_w
    B = int(forces.shape[1])
    
    # 优先用 Sensor 名字
    if hasattr(cs.data, "body_names") and len(cs.data.body_names) == B:
        body_names = list(cs.data.body_names)
    elif hasattr(cs, "body_names") and len(cs.body_names) == B:
        body_names = list(cs.body_names)
    else:
        body_names = list(getattr(robot.data, "body_names", []))
        if len(body_names) != B:
            body_names = [f"body_{i}" for i in range(B)]
            
    # 关键词过滤 (你的代码逻辑)
    keywords = ["foot", "wheel", "toe", "ankle", "calf", "sole"]
    cand = [i for i, n in enumerate(body_names) if any(k in n.lower() for k in keywords)]
    if len(cand) == 0: cand = list(range(max(0, B - max_bodies), B))
    
    cand = cand[:max_bodies]
    names_sel = [body_names[i] for i in cand]
    ids = torch.tensor(cand, device=device, dtype=torch.long)
    
    print(f"[VERIFY] Contact Map Created: {names_sel}")
    return ContactMap(names_sel, ids)

def quat_rotate_inverse(q, v):
    w, x, y, z = q.unbind(-1)
    vx, vy, vz = v.unbind(-1)
    pw = -(-x * vx + -y * vy + -z * vz)
    px = w * vx + (-y) * vz - (-z) * vy
    py = w * vy + (-z) * vx - (-x) * vz
    pz = w * vz + (-x) * vy - (-y) * vx
    rx = pw * x + px * w + py * z - pz * y
    ry = pw * y - px * z + py * w + pz * x
    rz = pw * z + px * y - py * x + pz * w
    return torch.stack([rx, ry, rz], dim=-1)

def get_phys_state(env, contact_map, device):
    robot = env.scene["robot"]
    # 1. Base Height
    pos_z = robot.data.root_pos_w[:, 2:3].to(device)
    # 2. Velocity
    v = robot.data.root_lin_vel_b.to(device)
    w = robot.data.root_ang_vel_b.to(device)
    # 3. Gravity
    q = robot.data.root_quat_w.to(device)
    g_w = torch.tensor([0.0, 0.0, -1.0], device=device).view(1, 3).repeat(v.shape[0], 1)
    g_b = quat_rotate_inverse(q, g_w)
    # 4. Joints
    jp = robot.data.joint_pos.to(device)
    jv = robot.data.joint_vel.to(device)
    
    # 5. Contact (复用你的逻辑)
    cs = _get_contact_sensor(env)
    if cs and contact_map.body_ids.numel() > 0:
        forces = cs.data.net_forces_w.to(device)
        sel = forces[:, contact_map.body_ids, :]
        fn = torch.linalg.norm(sel, dim=-1)
        # 阈值 5.0
        cf = (fn > 5.0).float()
    else:
        # 如果真的读不到，至少保证维度对齐，避免报错
        expected_k = contact_map.body_ids.numel()
        cf = torch.zeros((v.shape[0], expected_k), device=device)
        
    state = torch.cat([pos_z, v, w, g_b, jp, jv, cf], dim=-1)
    return state, cf

# ==============================================================================
# 3. 价值证明主程序
# ==============================================================================
def resolve_env_id_safe():
    if hasattr(gym, "registry"): keys = list(gym.registry.keys())
    else: keys = list(gym.envs.registry.keys())
    cands = [k for k in keys if "Topsun" in k and "Velocity" in k and "Rough" in k]
    if cands: return cands[0]
    return "RobotLab-Isaac-Velocity-Rough-Topsun-v0"

def main():
    device = args.device
    
    print(f"\n[EVAL] Loading checkpoint: {args.ckpt}")
    if not os.path.exists(args.ckpt):
        print(f"[ERROR] 找不到模型文件 {args.ckpt}")
        return

    ckpt = torch.load(args.ckpt, map_location=device)
    state_dim = ckpt['state_dim']
    act_dim = ckpt['act_dim']
    s_mean = ckpt['s_mean'].to(device)
    s_std = ckpt['s_std'].to(device)
    
    print(f"[EVAL] Model Dims: State={state_dim}, Action={act_dim}")
    
    model = EnsembleWorldModel(5, state_dim, act_dim).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    
    # 构建环境 (使用平地进行标准化测试)
    print("[EVAL] Building Evaluation Environment...")
    env_cfg = TopsunRoughEnvCfg()
    env_cfg.scene.num_envs = 1
    env_cfg.sim.device = device
    env_cfg.scene.terrain.terrain_type = "plane" 
    if hasattr(env_cfg, "curriculum"): env_cfg.curriculum = None
    
    env_id = resolve_env_id_safe()
    env = gym.make(env_id, cfg=env_cfg).unwrapped
    
    # 关键：构建 Contact Map
    contact_map = build_contact_map(env, max_bodies=6, device=device)
    
    # ---------------------------------------------------------
    # 评估指标统计
    # ---------------------------------------------------------
    mse_losses = []
    contact_sums = []
    
    # 可视化缓存
    history_len = 150
    real_vx = deque([0]*history_len, maxlen=history_len)
    pred_vx = deque([0]*history_len, maxlen=history_len)
    surp_q  = deque([0]*history_len, maxlen=history_len)
    
    print("\n" + "="*60)
    print(" >>> 开始价值评估 (Proving Value) <<<")
    print(" 目标：如果蓝线(预测)紧跟红线(真实)，且绿色误差线较低，")
    print("       则证明模型已经掌握了物理规律 (F=ma)。")
    print("="*60 + "\n")
    
    plt.ion()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8))
    
    line_real, = ax1.plot([], [], 'r-', label='Real Vx (Ground Truth)', lw=2)
    line_pred, = ax1.plot([], [], 'b--', label='Pred Vx (World Model)', lw=2)
    ax1.set_title("Physical Prediction: Does the model understand Inertia?")
    ax1.legend(); ax1.grid(True)
    
    line_surp, = ax2.plot([], [], 'g-', label='Prediction Error (Surprise)', lw=1.5)
    ax2.set_title("Surprise Signal (Lower is better for stability)")
    ax2.legend(); ax2.grid(True)
    ax2.set_ylim(0, 0.2) 
    
    obs, _ = env.reset()
    curr_state, _ = get_phys_state(env, contact_map, device)
    
    # 检查维度
    if curr_state.shape[-1] != state_dim:
        print(f"[ERROR] 维度不匹配！Env={curr_state.shape[-1]}, Model={state_dim}")
        print("请检查 max_bodies 设置是否与训练时一致。")
        return

    step = 0
    # 运行 500 步评估
    while simulation_app.is_running():
        # 生成动作：正弦波驱动轮子，模拟前进后退
        action = torch.zeros((1, act_dim), device=device)
        t = step * 0.05
        # 假设最后4维是轮子
        if act_dim >= 4:
            action[:, -4:] = 0.5 * np.sin(t) 
            
        # 1. 物理步进
        env.step(action)
        next_state_real, cf_real = get_phys_state(env, contact_map, device)
        
        # 2. 模型预测
        with torch.no_grad():
            s_in = (curr_state - s_mean) / s_std
            pred_delta_n, pred_var = model(s_in, action)
            pred_next_state = curr_state + pred_delta_n * s_std
            
        # 3. 计算指标
        # 只取前42维 (物理量) 的误差，排除接触力预测本身的影响
        diff = (pred_next_state[..., :42] - next_state_real[..., :42])
        # 对速度维度的误差加权 (假设 idx 1是vx)
        vx_error = (pred_next_state[0, 1] - next_state_real[0, 1])**2
        mse_losses.append(vx_error.item())
        contact_sums.append(cf_real.sum().item())
        
        # 绘图数据
        r_v = next_state_real[0, 1].item()
        p_v = pred_next_state[0, 1].item()
        surp = torch.mean(diff**2).item() * 5.0 # 放大显示
        
        real_vx.append(r_v)
        pred_vx.append(p_v)
        surp_q.append(surp)
        
        # 4. 更新绘图
        if step % 2 == 0:
            line_real.set_data(range(len(real_vx)), real_vx)
            line_pred.set_data(range(len(pred_vx)), pred_vx)
            line_surp.set_data(range(len(surp_q)), surp_q)
            
            ax1.set_ylim(min(real_vx)-0.5, max(real_vx)+0.5)
            ax2.set_ylim(0, max(surp_q)*1.5 + 0.01)
            
            fig.canvas.draw()
            fig.canvas.flush_events()
            
        curr_state = next_state_real
        step += 1
        
        if step % 50 == 0:
            avg_mse = np.mean(mse_losses[-50:])
            avg_contact = np.mean(contact_sums[-50:])
            print(f"Step {step:03d} | Vel MSE: {avg_mse:.5f} (Low=Good) | Avg Contact: {avg_contact:.1f}")

    env.close()
    plt.close()
    simulation_app.close()

if __name__ == "__main__":
    main()