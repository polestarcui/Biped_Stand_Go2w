# -*- coding: utf-8 -*-
"""
World Model SysID+ Trainer for Topsun (Wheel-Legged)

修复点（你现在遇到的 KeyError + contact_sum=0/取不到张量）：
1) InteractiveScene 不能用：  "xxx" in env.scene  —— 这会触发内部 __getitem__/迭代，导致 KeyError '0'
   => 全部改成安全获取：从 env.scene._entities 拿，或 try/except env.scene[key]
2) 接触力不再从 robot.data.* 取，而是从 ContactSensor: env.scene['contact_forces'].data.net_forces_w 取
3) 修复你贴的脚本里 get_phys_state 结尾漏了 state 拼接与 return 的致命 bug
4) build_contact_map 会校验 body_names 与 ContactSensor bodies 维度不一致时自动降级，避免越界

运行示例：
python world_model_sysid_plus_fixed.py --headless --device cuda:0 --iterations 20 --rollout_steps 8000
"""

import argparse
import os
import random
from dataclasses import dataclass
import math
from isaaclab.app import AppLauncher

# -------------------------
# 1) Args + Launch Isaac Sim
# -------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true", default=False)
parser.add_argument("--device", type=str, default="cuda:0")
parser.add_argument("--env_id", type=str, default="", help="留空自动匹配 Topsun Velocity Rough")
parser.add_argument("--seed", type=int, default=42)

# Data / Model
parser.add_argument("--ckpt", type=str, default="world_model_sysid_plus.pth")
parser.add_argument("--buffer_max", type=int, default=1_000_000)
parser.add_argument("--iterations", type=int, default=20)
parser.add_argument("--rollout_steps", type=int, default=8000)
parser.add_argument("--warmup_steps", type=int, default=15000)

# Train
parser.add_argument("--epochs", type=int, default=5)
parser.add_argument("--batch_size", type=int, default=512)
parser.add_argument("--lr", type=float, default=2e-4)
parser.add_argument("--grad_clip", type=float, default=1.0)

# Robust training (mask + denoise)
parser.add_argument("--mask_prob", type=float, default=0.0,
                    help="输入状态随机mask比例（0~0.3），提高鲁棒性；0表示关闭")
parser.add_argument("--denoise_sigma", type=float, default=0.0,
                    help="输入状态加高斯噪声sigma（0~0.2），denoising训练；0表示关闭")

# Done / Safety
parser.add_argument("--fell_z", type=float, default=0.25)
parser.add_argument("--lazy_v", type=float, default=0.06)
parser.add_argument("--lazy_steps", type=int, default=90)

# Contact extraction
parser.add_argument("--contact_force_th", type=float, default=5.0,
                    help="接触力范数阈值，判定接触flag (N)")
parser.add_argument("--contact_max_bodies", type=int, default=6,
                    help="最多选多少个body作为contact特征（太多会增维）")

# Excitation (wheels)
parser.add_argument("--segment_len", type=int, default=18)
parser.add_argument("--burst_prob", type=float, default=0.08)
parser.add_argument("--burst_len", type=int, default=10)
parser.add_argument("--yaw_prob", type=float, default=0.35)
parser.add_argument("--wheel_noise", type=float, default=0.06)

# Legs excitation
parser.add_argument("--leg_mode", type=str, default="step",
                    choices=["neutral", "dither", "step"],
                    help="neutral:腿固定; dither:小扰动; step:踏步/抬腿原语(推荐)")
parser.add_argument("--leg_amp", type=float, default=0.25,
                    help="腿动作幅度（step/dither），过大可能摔")
parser.add_argument("--leg_step_period", type=int, default=50,
                    help="step原语周期（步数）")

args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

# -------------------------
# 2) Imports
# -------------------------
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import isaaclab.envs  # noqa: F401

from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.topsun_v1.rough_env_cfg import TopsunRoughEnvCfg


# =========================================================
# Utils: registry robust
# =========================================================
def _registry_keys():
    if hasattr(gym, "registry"):
        return list(gym.registry.keys())
    if hasattr(gym, "envs") and hasattr(gym.envs, "registry"):
        return list(gym.envs.registry.keys())
    raise RuntimeError("Cannot access gym registry keys.")


def resolve_env_id(user_env_id: str = "") -> str:
    if user_env_id:
        return user_env_id
    keys = _registry_keys()
    cand = [k for k in keys if ("Topsun" in k or "topsun" in k) and ("Velocity" in k)]
    cand_rl = [k for k in cand if k.startswith("RobotLab-")]
    if cand_rl:
        cand_rough = [k for k in cand_rl if "Rough" in k]
        return cand_rough[0] if cand_rough else cand_rl[0]
    if cand:
        cand_rough = [k for k in cand if "Rough" in k]
        return cand_rough[0] if cand_rough else cand[0]
    raise RuntimeError(f"Cannot find a Topsun Velocity env. Examples: {keys[:20]}")


def disable_curriculum(env_cfg):
    if hasattr(env_cfg, "curriculum"):
        env_cfg.curriculum = None
    cur = getattr(env_cfg, "curriculum", None)
    if cur is not None and hasattr(cur, "terrain_levels"):
        cur.terrain_levels = None


# =========================================================
# Safe access for InteractiveScene (DO NOT use `in env.scene`)
# =========================================================
def _scene_entities(scene):
    ents = getattr(scene, "_entities", None)
    if isinstance(ents, dict):
        return ents
    ents = getattr(scene, "entities", None)
    if isinstance(ents, dict):
        return ents
    return {}


def _get_scene_entity(env, key: str):
    ents = _scene_entities(env.scene)
    if key in ents:
        return ents[key]
    try:
        return env.scene[key]
    except Exception:
        return None


def _get_contact_sensor(env, preferred_key="contact_forces"):
    # 1) 优先按 key 拿
    cs = _get_scene_entity(env, preferred_key)
    if cs is not None:
        return cs

    # 2) 自动兜底：找第一个 ContactSensor
    ents = _scene_entities(env.scene)
    for k, ent in ents.items():
        if ent.__class__.__name__.lower().endswith("contactsensor"):
            print(f"[WARN] contact sensor key '{preferred_key}' not found; using '{k}' instead.")
            return ent
    return None


# =========================================================
# Joint map
# =========================================================
@dataclass
class JointMap:
    joint_names: list
    leg_joint_ids: torch.Tensor
    wheel_joint_ids: torch.Tensor


def build_joint_map(robot, device="cpu") -> JointMap:
    names = list(robot.data.joint_names)
    leg_ids, wheel_ids = [], []
    for i, n in enumerate(names):
        if ("_hip_joint" in n) or ("_thigh_joint" in n) or ("_calf_joint" in n):
            leg_ids.append(i)
        if ("_foot_joint" in n) or (n.endswith("foot_joint")) or ("wheel" in n.lower()):
            wheel_ids.append(i)
    return JointMap(
        joint_names=names,
        leg_joint_ids=torch.tensor(leg_ids, dtype=torch.long, device=device),
        wheel_joint_ids=torch.tensor(wheel_ids, dtype=torch.long, device=device),
    )


# =========================================================
# Contact feature selection (bodies)
# =========================================================
@dataclass
class ContactMap:
    body_names: list
    body_ids: torch.Tensor  # selected body indices


def build_contact_map(env, max_bodies=6, device="cpu", sensor_key="contact_forces") -> ContactMap:
    robot = env.scene["robot"]
    cs = _get_contact_sensor(env, preferred_key=sensor_key)

    # 基础检查
    if cs is None or (not hasattr(cs, "data")) or (not hasattr(cs.data, "net_forces_w")):
        print("[WARN] ContactSensor net_forces_w not found; contact flags disabled.")
        return ContactMap(body_names=[], body_ids=torch.zeros((0,), dtype=torch.long, device=device))

    forces = cs.data.net_forces_w  # (N,B,3)
    B = int(forces.shape[1])

    # ---------------------------------------------------------
    # [修复点 1] 优先使用 Sensor 自己的名字列表，防止索引错位
    # ---------------------------------------------------------
    body_names = []
    # 尝试从 sensor data 获取
    if hasattr(cs.data, "body_names") and len(cs.data.body_names) == B:
        body_names = list(cs.data.body_names)
    # 尝试从 sensor config 获取
    elif hasattr(cs, "body_names") and len(cs.body_names) == B:
        body_names = list(cs.body_names)
    else:
        # 兜底：如果 sensor 没名字，才用 robot 的名字（风险：顺序可能不一致）
        # print("[WARN] Sensor body names missing, falling back to robot names.")
        body_names = list(getattr(robot.data, "body_names", []))
        if len(body_names) == 0:
            body_names = list(getattr(robot.data, "link_names", []))

    # 如果长度还是对不上，降级为通用名
    if len(body_names) != B:
        print(f"[WARN] body_names len={len(body_names)} != ContactSensor bodies B={B}. "
              f"Fallback to generic names body_0..body_{B-1}.")
        body_names = [f"body_{i}" for i in range(B)]

    # ---------------------------------------------------------
    # [修复点 2] 精简关键字，剔除 'calf'，确保只选中脚/轮
    # ---------------------------------------------------------
    keywords = ["foot", "wheel", "toe"] 
    cand = [i for i, n in enumerate(body_names) if any(k in n.lower() for k in keywords)]

    # 如果找不到，兜底选最后几个（通常是末端）
    if len(cand) == 0:
        cand = list(range(max(0, B - max_bodies), B))

    # 截断到最大数量
    cand = cand[:max_bodies]
    ids = torch.tensor(cand, device=device, dtype=torch.long)
    names_sel = [body_names[i] for i in cand]

    # ---------------------------------------------------------
    # [调试打印] 确认修复结果
    # ---------------------------------------------------------
    print("\n" + "="*40)
    print(f"[DEBUG] 正在排查 ContactSensor (Fixed Version)...")
    
    if cs is not None:
        print(f"[DEBUG] Sensor found: Type={type(cs)}")
        print(f"[DEBUG] Using Body Names Source: {body_names[:3]} ... (Total {len(body_names)})")
             
    print(f"[DEBUG] Total forces columns (B): {B}")
    print(f"[DEBUG] Mapping Strategy:")
    print(f"  - Target Keywords: {keywords}")
    print(f"  - Selected Indices: {cand}")
    print(f"  - Selected Names: {names_sel}")
    
    if len(cand) == 0:
        print("[ERROR] ⚠️ 警告：没有匹配到任何名字带 foot/wheel 的物体！")
    else:
        print(f"[SUCCESS] ✅ 成功匹配到 {len(cand)} 个接触点。")
        # 简单校验：如果名字里还有 calf，说明还要改
        if any("calf" in n.lower() for n in names_sel):
            print("[WARN] ⚠️ 注意：选中列表中依然包含 'calf'，请确认这是预期的吗？")
        else:
            print("[INFO] 列表纯净，未发现 calf/thigh 等非足端部件。")
            
    print("="*40 + "\n")
    # ---------------------------------------------------------

    return ContactMap(body_names=names_sel, body_ids=ids)


# =========================================================
# Quaternion rotate inverse (world->body)
# =========================================================
def quat_rotate_inverse(q, v):
    # q: (...,4) wxyz
    w, x, y, z = q.unbind(-1)
    vx, vy, vz = v.unbind(-1)

    # q_conj = (w, -x, -y, -z)
    pw = -(-x * vx + -y * vy + -z * vz)
    px = w * vx + (-y) * vz - (-z) * vy
    py = w * vy + (-z) * vx - (-x) * vz
    pz = w * vz + (-x) * vy - (-y) * vx

    # then * q
    w2, x2, y2, z2 = w, x, y, z
    rx = pw * x2 + px * w2 + py * z2 - pz * y2
    ry = pw * y2 - px * z2 + py * w2 + pz * x2
    rz = pw * z2 + px * y2 - py * x2 + pz * w2
    return torch.stack([rx, ry, rz], dim=-1)


# =========================================================
# Physical state (core)
# =========================================================
@torch.no_grad()
def get_phys_state(env, contact_map: ContactMap, device, contact_force_th=5.0, sensor_key="contact_forces"):
    """
    state = [
        base_height(1),
        root_lin_vel_b(3), root_ang_vel_b(3),
        projected_gravity_b(3),
        joint_pos(J), joint_vel(J),
        contact_flags(K)
    ]
    """
    robot = env.scene["robot"]

    pos_z = robot.data.root_pos_w[:, 2:3].to(device)               # (N,1)
    v = robot.data.root_lin_vel_b.to(device)                       # (N,3)
    w = robot.data.root_ang_vel_b.to(device)                       # (N,3)

    q = robot.data.root_quat_w.to(device)                          # (N,4)
    g_w = torch.tensor([0.0, 0.0, -1.0], device=device).view(1, 3).repeat(v.shape[0], 1)
    g_b = quat_rotate_inverse(q, g_w)                              # (N,3)

    jp = robot.data.joint_pos.to(device)
    jv = robot.data.joint_vel.to(device)

    # contact flags from ContactSensor
    if contact_map.body_ids.numel() == 0:
        cf = torch.zeros((v.shape[0], 0), device=device, dtype=torch.float32)
    else:
        cs = _get_contact_sensor(env, preferred_key=sensor_key)
        if cs is None or (not hasattr(cs.data, "net_forces_w")):
            cf = torch.zeros((v.shape[0], 0), device=device, dtype=torch.float32)
        else:
            forces = cs.data.net_forces_w.to(device)              # (N,B,3)
            B = int(forces.shape[1])
            ids = contact_map.body_ids
            ids = ids[ids < B]  # 防越界
            if ids.numel() == 0:
                cf = torch.zeros((v.shape[0], 0), device=device, dtype=torch.float32)
            else:
                sel = forces[:, ids, :]                           # (N,K,3)
                fn = torch.linalg.norm(sel, dim=-1)               # (N,K)
                cf = (fn > contact_force_th).float()

    state = torch.cat([pos_z, v, w, g_b, jp, jv, cf], dim=-1)
    return state, cf


# =========================================================
# Replay Buffer (speed bucket × contact bucket)
# =========================================================
class ReplayBuffer:
    def __init__(self, max_size: int, state_dim: int, act_dim: int, device_cpu="cpu"):
        self.max_size = max_size
        self.ptr = 0
        self.size = 0

        self.state = torch.empty((max_size, state_dim), dtype=torch.float32, device=device_cpu)
        self.action = torch.empty((max_size, act_dim), dtype=torch.float32, device=device_cpu)
        self.next_state = torch.empty((max_size, state_dim), dtype=torch.float32, device=device_cpu)
        self.vx = torch.empty((max_size,), dtype=torch.float32, device=device_cpu)
        self.done = torch.empty((max_size, 1), dtype=torch.float32, device=device_cpu)

        self.speed_bucket = torch.empty((max_size,), dtype=torch.int64, device=device_cpu)
        self.contact_bucket = torch.empty((max_size,), dtype=torch.int64, device=device_cpu)
        self.combo_bucket = torch.empty((max_size,), dtype=torch.int64, device=device_cpu)

    def __len__(self):
        return self.size

    @staticmethod
    def vx_to_bucket(vx_abs):
        if vx_abs < 0.05:
            return 0
        if vx_abs < 0.20:
            return 1
        if vx_abs < 0.55:
            return 2
        return 3

    @staticmethod
    def contact_to_bucket(contact_flags_row):
        if contact_flags_row.numel() == 0:
            return 1
        cnt = int(contact_flags_row.sum().item())
        K = int(contact_flags_row.numel())
        if cnt == 0:
            return 0
        if cnt < max(1, K // 2):
            return 1
        return 2

    def add_batch(self, state, action, next_state, vx, done, contact_flags=None):
        state = state.detach().to("cpu", dtype=torch.float32)
        action = action.detach().to("cpu", dtype=torch.float32)
        next_state = next_state.detach().to("cpu", dtype=torch.float32)
        vx = vx.detach().to("cpu", dtype=torch.float32).view(-1)
        done = done.detach().to("cpu", dtype=torch.float32)

        if contact_flags is None:
            contact_flags = torch.zeros((state.shape[0], 0), dtype=torch.float32)
        else:
            contact_flags = contact_flags.detach().to("cpu", dtype=torch.float32)

        n = state.shape[0]
        for i in range(n):
            self.state[self.ptr] = state[i]
            self.action[self.ptr] = action[i]
            self.next_state[self.ptr] = next_state[i]
            self.vx[self.ptr] = vx[i]
            self.done[self.ptr] = done[i]

            sb = self.vx_to_bucket(abs(float(vx[i].item())))
            cb = self.contact_to_bucket(contact_flags[i])
            combo = sb * 3 + cb

            self.speed_bucket[self.ptr] = sb
            self.contact_bucket[self.ptr] = cb
            self.combo_bucket[self.ptr] = combo

            self.ptr = (self.ptr + 1) % self.max_size
            self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size: int, combo_ratios=None):
        assert self.size > 0
        if combo_ratios is None:
            combo_ratios = {
                0: 0.03, 1: 0.05, 2: 0.06,
                3: 0.05, 4: 0.08, 5: 0.09,
                6: 0.08, 7: 0.13, 8: 0.14,
                9: 0.09, 10: 0.15, 11: 0.15
            }
            s = sum(combo_ratios.values())
            for k in list(combo_ratios.keys()):
                combo_ratios[k] /= s

        counts = {k: max(1, int(batch_size * r)) for k, r in combo_ratios.items()}
        while sum(counts.values()) > batch_size:
            kmin = min(counts, key=lambda k: counts[k])
            counts[kmin] = max(1, counts[kmin] - 1)
        while sum(counts.values()) < batch_size:
            kmax = max(counts, key=lambda k: combo_ratios.get(k, 0.0))
            counts[kmax] += 1

        idx_all = []
        for combo_id, c in counts.items():
            mask = (self.combo_bucket[: self.size] == combo_id)
            pool = torch.nonzero(mask, as_tuple=False).view(-1)
            if pool.numel() == 0:
                idx = torch.randint(0, self.size, (c,))
            else:
                ridx = torch.randint(0, pool.numel(), (c,))
                idx = pool[ridx]
            idx_all.append(idx)

        idx = torch.cat(idx_all, dim=0)
        idx = idx[torch.randperm(idx.numel())]

        return {
            "state": self.state[idx],
            "action": self.action[idx],
            "next_state": self.next_state[idx],
            "vx": self.vx[idx],
            "done": self.done[idx],
        }


# =========================================================
# World model ensemble (predict normalized delta)
# =========================================================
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
        deltas = torch.cat(deltas, dim=0)  # (M,B,D)
        mean = deltas.mean(dim=0)
        var = deltas.var(dim=0, unbiased=False)
        return mean, var


@torch.no_grad()
def compute_norm_stats(buffer: ReplayBuffer, device, max_samples=80000):
    n = len(buffer)
    k = min(n, max_samples)
    idx = torch.randint(0, n, (k,))
    s = buffer.state[idx].to(device)
    mean = s.mean(dim=0)
    std = s.std(dim=0) + 1e-6
    return mean, std


def apply_mask_and_noise(s_n, mask_prob=0.0, denoise_sigma=0.0):
    if mask_prob > 0.0:
        m = (torch.rand_like(s_n) > mask_prob).float()
        s_n = s_n * m
    if denoise_sigma > 0.0:
        s_n = s_n + denoise_sigma * torch.randn_like(s_n)
    return s_n


def train_ensemble(ensemble, buffer, device, epochs=5, batch_size=512, lr=2e-4,
                   grad_clip=1.0, mask_prob=0.0, denoise_sigma=0.0):
    ensemble.train()
    opt = optim.AdamW(ensemble.parameters(), lr=lr)
    huber = nn.SmoothL1Loss()

    s_mean, s_std = compute_norm_stats(buffer, device)
    updates = max(1, len(buffer) // batch_size)

    last_loss = None
    for ep in range(epochs):
        ep_loss = 0.0
        for _ in range(updates):
            batch = buffer.sample(batch_size=batch_size)
            s = batch["state"].to(device)
            a = batch["action"].to(device)
            ns = batch["next_state"].to(device)
            done = batch["done"].to(device)

            s_n = (s - s_mean) / s_std
            ns_n = (ns - s_mean) / s_std
            target_delta_n = (ns_n - s_n)

            s_in = apply_mask_and_noise(s_n, mask_prob=mask_prob, denoise_sigma=denoise_sigma)

            pred_delta_n, _ = ensemble(s_in, a)

            mask = (1.0 - done)
            loss = huber(pred_delta_n * mask, target_delta_n * mask) / (mask.mean() + 1e-3)

            opt.zero_grad()
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(ensemble.parameters(), grad_clip)
            opt.step()

            ep_loss += float(loss.item())
            last_loss = float(loss.item())

        if ep == epochs - 1:
            print(f"   [Train] epochs={epochs} avg_loss={ep_loss/updates:.6f} last_loss={last_loss:.6f}")

    return s_mean.detach(), s_std.detach()


# =========================================================
# Excitation policy (wheels + optional leg stepping)
# =========================================================
class ExcitationPolicy:
    def __init__(self, act_dim, n_leg, n_wheel, device,
                 segment_len=18, burst_prob=0.08, burst_len=10, yaw_prob=0.35, wheel_noise=0.06,
                 leg_mode="step", leg_amp=0.25, leg_step_period=50):
        self.act_dim = act_dim
        self.n_leg = n_leg
        self.n_wheel = n_wheel
        self.device = device

        self.segment_len = segment_len
        self.burst_prob = burst_prob
        self.burst_len = burst_len
        self.yaw_prob = yaw_prob
        self.wheel_noise = wheel_noise

        self.leg_mode = leg_mode
        self.leg_amp = leg_amp
        self.leg_step_period = max(10, int(leg_step_period))

        self.seg_cnt = 0
        self.burst_cnt = 0
        self.u_fwd = 0.0
        self.u_yaw = 0.0
        self.phase = 0

    def _sample_segment(self):
        self.u_fwd = float(np.clip(self.u_fwd + np.random.randn() * 0.35, -1.0, 1.0))
        if np.random.rand() < 0.10:
            self.u_fwd = float(np.random.uniform(-1.0, 1.0))

        if np.random.rand() < self.yaw_prob:
            self.u_yaw = float(np.clip(np.random.randn() * 0.6, -1.0, 1.0))
        else:
            self.u_yaw = 0.0

    def _leg_actions(self):
        if self.n_leg <= 0 or self.leg_mode == "neutral":
            return torch.zeros((1, 0), device=self.device)

        if self.leg_mode == "dither":
            return torch.clamp(self.leg_amp * torch.randn((1, self.n_leg), device=self.device), -0.35, 0.35)

        t = (self.phase % self.leg_step_period) / float(self.leg_step_period)
        base = torch.zeros((1, self.n_leg), device=self.device)
        s1 = math.sin(2 * math.pi * t)
        s2 = math.sin(4 * math.pi * t + 0.7)

        idx = torch.arange(0, self.n_leg, device=self.device)
        sel = (idx % 3 == 0) | (idx % 5 == 0)

        base[:, sel] = self.leg_amp * (0.7 * s1 + 0.3 * s2)
        base = torch.clamp(base, -0.45, 0.45)

        self.phase += 1
        return base

    def step(self):
        if self.burst_cnt > 0:
            self.burst_cnt -= 1
        else:
            if self.seg_cnt % self.segment_len == 0:
                self._sample_segment()
                if np.random.rand() < self.burst_prob:
                    self.burst_cnt = self.burst_len
                    self.u_fwd = float(np.random.choice([-1.0, 1.0]))
                    self.u_yaw = float(np.random.choice([0.0, -0.8, 0.8]))
            self.seg_cnt += 1

        a = torch.zeros((1, self.act_dim), device=self.device, dtype=torch.float32)

        leg_a = self._leg_actions()
        if self.n_leg > 0:
            a[:, : self.n_leg] = leg_a if leg_a.numel() > 0 else 0.0

        if self.n_wheel > 0:
            left_cmd = np.clip(self.u_fwd - self.u_yaw, -1.0, 1.0)
            right_cmd = np.clip(self.u_fwd + self.u_yaw, -1.0, 1.0)
            left_cmd = float(np.clip(left_cmd + np.random.randn() * self.wheel_noise, -1.0, 1.0))
            right_cmd = float(np.clip(right_cmd + np.random.randn() * self.wheel_noise, -1.0, 1.0))

            wheel_start = self.act_dim - self.n_wheel
            widx = torch.arange(wheel_start, wheel_start + self.n_wheel, device=self.device)
            half = max(1, self.n_wheel // 2)
            a[:, widx[:half]] = left_cmd
            a[:, widx[half:]] = right_cmd

        return torch.clamp(a, -1.0, 1.0)


# =========================================================
# Collect transitions
# =========================================================
@torch.no_grad()
def collect_transitions(env, contact_map: ContactMap, policy: ExcitationPolicy, device,
                        steps, fell_z=0.25, lazy_v=0.06, lazy_steps=90,
                        contact_force_th=5.0):
    robot = env.scene["robot"]
    state_list, action_list, next_state_list = [], [], []
    vx_list, done_list, cf_list = [], [], []

    _obs, _ = env.reset()
    lazy_cnt = 0

    for t in range(steps):
        s, cf = get_phys_state(env, contact_map, device=device,
                               contact_force_th=contact_force_th, sensor_key="contact_forces")
        a = policy.step()
        _next_obs, _, terminated, truncated, _ = env.step(a)
        ns, _ = get_phys_state(env, contact_map, device=device,
                               contact_force_th=contact_force_th, sensor_key="contact_forces")

        vx = robot.data.root_lin_vel_b[:, 0].to(device)

        fell = (robot.data.root_pos_w[:, 2] < fell_z).to(device)
        if float(vx[0].item()) < lazy_v:
            lazy_cnt += 1
        else:
            lazy_cnt = 0
        lazy_kill = torch.tensor([lazy_cnt > lazy_steps], device=device, dtype=torch.bool)

        done = (terminated | truncated).to(device) | fell | lazy_kill
        done_f = done.float().view(-1, 1)

        state_list.append(s.cpu())
        action_list.append(a.cpu())
        next_state_list.append(ns.cpu())
        vx_list.append(vx.cpu())
        done_list.append(done_f.cpu())
        cf_list.append(cf.cpu())

        if bool(done[0].item()):
            _obs, _ = env.reset()
            lazy_cnt = 0

        if (t + 1) % 2000 == 0:
            print(f"   [Collect] {t+1}/{steps}  vx={float(vx[0].item()):.3f}  "
                  f"contact_sum={float(cf.sum().item()):.1f}  done={bool(done[0].item())}")

    state = torch.cat(state_list, dim=0)
    action = torch.cat(action_list, dim=0)
    next_state = torch.cat(next_state_list, dim=0)
    vx = torch.cat(vx_list, dim=0).view(-1)
    done = torch.cat(done_list, dim=0)
    cf = torch.cat(cf_list, dim=0)

    vx_np = vx.numpy()
    total = vx_np.shape[0]
    fast = int(np.sum(np.abs(vx_np) > 0.30))
    stop = int(np.sum(np.abs(vx_np) < 0.05))
    print("   " + "-" * 52)
    print(f"   [Data] total={total} fast(|vx|>0.30)={fast}({fast/total*100:.1f}%) stop(|vx|<0.05)={stop}({stop/total*100:.1f}%)")
    print("   " + "-" * 52)

    return state, action, next_state, vx, done, cf


# =========================================================
# Main
# =========================================================
def main():
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = args.device

    print("[INIT] Build env...")
    env_cfg = TopsunRoughEnvCfg()
    env_cfg.scene.num_envs = 1
    env_cfg.sim.device = device
    env_cfg.scene.terrain.terrain_type = "plane"
    disable_curriculum(env_cfg)

    env_id = resolve_env_id(args.env_id)
    print(f"[INIT] env_id = {env_id}")
    env = gym.make(env_id, cfg=env_cfg).unwrapped

    robot = env.scene["robot"]
    jm = build_joint_map(robot, device=device)
    contact_map = build_contact_map(env, max_bodies=args.contact_max_bodies, device=device, sensor_key="contact_forces")

    act_dim = int(env.action_space.shape[-1])
    n_leg = int(jm.leg_joint_ids.numel())
    n_wheel_guess = int(jm.wheel_joint_ids.numel())

    n_wheel = min(max(0, act_dim), max(0, n_wheel_guess))
    n_leg = max(0, act_dim - n_wheel)
    if n_wheel == 0 and act_dim >= 4:
        n_wheel = 4
        n_leg = act_dim - n_wheel

    _ = env.reset()
    s0, _cf0 = get_phys_state(env, contact_map, device=device, contact_force_th=args.contact_force_th)
    state_dim = int(s0.shape[-1])
    print(f"[INIT] state_dim={state_dim} act_dim={act_dim} n_leg={n_leg} n_wheel={n_wheel}")

    buffer = ReplayBuffer(max_size=args.buffer_max, state_dim=state_dim, act_dim=act_dim)
    ensemble = EnsembleWorldModel(num_models=5, state_dim=state_dim, act_dim=act_dim).to(device)

    if os.path.exists(args.ckpt):
        print(f"[RESUME] Loading {args.ckpt}")
        ckpt = torch.load(args.ckpt, map_location="cpu")
        ensemble.load_state_dict(ckpt["model_state_dict"])
    else:
        print("[INIT] Fresh model.")

    policy = ExcitationPolicy(
        act_dim=act_dim,
        n_leg=n_leg,
        n_wheel=n_wheel,
        device=device,
        segment_len=args.segment_len,
        burst_prob=args.burst_prob,
        burst_len=args.burst_len,
        yaw_prob=args.yaw_prob,
        wheel_noise=args.wheel_noise,
        leg_mode=args.leg_mode,
        leg_amp=args.leg_amp,
        leg_step_period=args.leg_step_period,
    )

    # Warmup
    if len(buffer) == 0 and args.warmup_steps > 0:
        print(f"[WARMUP] collecting {args.warmup_steps} steps (no training)...")
        st, ac, nst, vx, dn, cf = collect_transitions(
            env, contact_map, policy, device, steps=args.warmup_steps,
            fell_z=args.fell_z, lazy_v=args.lazy_v, lazy_steps=args.lazy_steps,
            contact_force_th=args.contact_force_th
        )
        buffer.add_batch(st, ac, nst, vx, dn, contact_flags=cf)
        print(f"[WARMUP] buffer size = {len(buffer)}")

    # Main loop
    for it in range(args.iterations):
        print(f"\n=== ITER {it+1}/{args.iterations} ===")

        st, ac, nst, vx, dn, cf = collect_transitions(
            env, contact_map, policy, device, steps=args.rollout_steps,
            fell_z=args.fell_z, lazy_v=args.lazy_v, lazy_steps=args.lazy_steps,
            contact_force_th=args.contact_force_th
        )
        buffer.add_batch(st, ac, nst, vx, dn, contact_flags=cf)
        print(f"[INFO] buffer size = {len(buffer)}")

        if len(buffer) < args.batch_size * 10:
            print("[INFO] buffer too small, skip training this iter.")
            continue

        s_mean, s_std = train_ensemble(
            ensemble, buffer, device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            grad_clip=args.grad_clip,
            mask_prob=args.mask_prob,
            denoise_sigma=args.denoise_sigma,
        )

        torch.save(
            {
                "model_state_dict": ensemble.state_dict(),
                "state_dim": state_dim,
                "act_dim": act_dim,
                "s_mean": s_mean.detach().cpu(),
                "s_std": s_std.detach().cpu(),
                "contact_bodies": contact_map.body_names,
                "note": "SysID+ world model. State includes base_height + contact_flags. Trained with normalized delta (+optional mask/denoise).",
                "recommended_use": [
                    "Use ensemble variance as exploration bonus / risk estimator for PPO",
                    "Use one-step prediction loss / variance as intrinsic signal for sparse-reward training",
                    "Optionally use model rollout for planning or value augmentation",
                ],
            },
            args.ckpt,
        )
        print(f"[SAVE] {args.ckpt}")

        if (it + 1) % 5 == 0:
            snap = f"dataset_sysid_plus_snapshot_iter{it+1}.pt"
            torch.save(
                {
                    "state": buffer.state[: buffer.size],
                    "action": buffer.action[: buffer.size],
                    "next_state": buffer.next_state[: buffer.size],
                    "vx": buffer.vx[: buffer.size],
                    "done": buffer.done[: buffer.size],
                    "speed_bucket": buffer.speed_bucket[: buffer.size],
                    "contact_bucket": buffer.contact_bucket[: buffer.size],
                    "combo_bucket": buffer.combo_bucket[: buffer.size],
                    "contact_bodies": contact_map.body_names,
                },
                snap,
            )
            print(f"[SAVE] snapshot: {snap}")

    print("[DONE] SysID+ world model training finished.")
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
