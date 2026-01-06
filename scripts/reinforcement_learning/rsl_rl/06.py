# -*- coding: utf-8 -*-
"""
Find where contact data lives in IsaacLab env:
- Do NOT assume robot.data has net_contact_forces_w
- Enumerate env.scene entities and list tensor fields under .data
- Step env and check whether those tensors update

Usage:
  python scripts/debug_contacts_where_are_you.py --headless --device cuda:0
  python scripts/debug_contacts_where_are_you.py --env_id RobotLab-Isaac-Velocity-Rough-Topsun-v0 --headless
"""

import argparse
import traceback
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true", default=False)
parser.add_argument("--device", type=str, default="cuda:0")
parser.add_argument("--env_id", type=str, default="", help="leave empty to auto resolve topsun velocity rough")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--steps", type=int, default=80, help="debug steps")
parser.add_argument("--print_every", type=int, default=10)
parser.add_argument("--action_mode", choices=["zero", "random"], default="random")
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
import torch
import isaaclab.envs  # noqa: F401
from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.topsun_v1.rough_env_cfg import TopsunRoughEnvCfg


def resolve_env_id(user_env_id: str = "") -> str:
    if user_env_id:
        return user_env_id
    keys = list(gym.registry.keys())
    cand = [k for k in keys if ("Topsun" in k or "topsun" in k) and ("Velocity" in k)]
    cand_rl = [k for k in cand if k.startswith("RobotLab-")]
    if cand_rl:
        cand_rough = [k for k in cand_rl if "Rough" in k]
        return cand_rough[0] if cand_rough else cand_rl[0]
    if cand:
        cand_rough = [k for k in cand if "Rough" in k]
        return cand_rough[0] if cand_rough else cand[0]
    raise RuntimeError("Cannot resolve env_id; please pass --env_id explicitly.")


def disable_curriculum(env_cfg):
    if hasattr(env_cfg, "curriculum"):
        env_cfg.curriculum = None
    cur = getattr(env_cfg, "curriculum", None)
    if cur is not None and hasattr(cur, "terrain_levels"):
        cur.terrain_levels = None


def list_tensor_fields(obj):
    """Return list of (name, shape, dtype, device) for tensor fields under obj.data (if exists)."""
    if not hasattr(obj, "data"):
        return []
    out = []
    for name in dir(obj.data):
        if name.startswith("_"):
            continue
        try:
            v = getattr(obj.data, name)
        except Exception:
            continue
        if torch.is_tensor(v):
            out.append((name, tuple(v.shape), str(v.dtype), str(v.device)))
    return out


def main():
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = args.device

    cfg = TopsunRoughEnvCfg()
    cfg.scene.num_envs = 1
    cfg.sim.device = device
    cfg.scene.terrain.terrain_type = "plane"
    disable_curriculum(cfg)

    env_id = resolve_env_id(args.env_id)
    print(f"[INIT] env_id = {env_id}")

    env = gym.make(env_id, cfg=cfg)
    env = env.unwrapped

    robot = env.scene["robot"]
    act_dim = int(env.action_space.shape[-1])
    print(f"[INIT] action_dim={act_dim} joint_count={robot.data.joint_pos.shape[-1]}")

    # 1) enumerate env.scene keys and types
    keys = list(env.scene.keys())
    print("\n[SCENE] entities:")
    for k in keys:
        try:
            obj = env.scene[k]
            print(f"  - key='{k}': type={type(obj)}")
        except Exception as e:
            print(f"  - key='{k}': <error reading> {e}")

    # 2) list tensor fields for each entity that has .data
    print("\n[DATA] tensor fields under each entity.data (this is where contact often lives):")
    contact_like_hits = []
    for k in keys:
        obj = env.scene[k]
        fields = list_tensor_fields(obj)
        if not fields:
            continue

        print(f"\n  >>> entity='{k}' type={type(obj).__name__}")
        for name, shape, dtype, dev in fields:
            # print all, but mark contact-like
            tag = ""
            low = name.lower()
            if ("contact" in low) or ("force" in low) or ("impulse" in low):
                tag = "  <== POSSIBLE CONTACT"
                contact_like_hits.append((k, name, shape))
            print(f"    - {name:40s} shape={shape} dtype={dtype} device={dev}{tag}")

    if not contact_like_hits:
        print("\n[WARN] No 'contact/force/impulse' tensor fields found in ANY scene entity.data.")
        print("       This strongly suggests: your env_cfg does NOT create a ContactSensor (ContactSensorCfg),")
        print("       so any observation term like contact_sum will be zero or dummy.")
    else:
        print("\n[HITS] contact-like fields found:")
        for k, name, shape in contact_like_hits:
            print(f"  - env.scene['{k}'].data.{name}  shape={shape}")

    # 3) step env and see if those fields update
    print("\n[STEP] stepping and checking updates ...")
    env.reset()
    prev = {}
    for t in range(args.steps):
        if args.action_mode == "zero":
            a = torch.zeros((1, act_dim), device=device, dtype=torch.float32)
        else:
            a = (2.0 * torch.rand((1, act_dim), device=device) - 1.0).to(torch.float32)

        env.step(a)

        # monitor robot base z
        z = float(robot.data.root_pos_w[0, 2].detach().cpu().item())

        if (t + 1) % args.print_every == 0 or t == 0:
            print(f"[t={t+1:03d}] base_z={z:.3f}")

        # check contact-like fields only
        for (k, name, _shape) in contact_like_hits:
            obj = env.scene[k]
            v = getattr(obj.data, name)
            # we compare max abs delta
            v_cpu = v.detach().to("cpu")
            key = (k, name)
            if key in prev:
                delta = (v_cpu - prev[key]).abs().max().item()
            else:
                delta = float("nan")
            prev[key] = v_cpu.clone()

            if (t + 1) % args.print_every == 0 or t == 0:
                vmax = v_cpu.abs().max().item()
                print(f"    - {k}.data.{name}: max_abs={vmax:.6f}  delta_max={delta:.6f}")

    env.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("\n[FATAL]", repr(e))
        traceback.print_exc()
    finally:
        try:
            simulation_app.close()
        except Exception:
            pass
