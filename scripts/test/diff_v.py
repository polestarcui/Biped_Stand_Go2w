import argparse
import torch
from isaaclab.app import AppLauncher

# 1. 配置命令行参数并启动 Isaac Sim
parser = argparse.ArgumentParser(description="Debug script for Topsun differential drive.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
import robot_lab.tasks.manager_based.locomotion.velocity.mdp as mdp

# 导入你的配置
from robot_lab.assets.topsun import TOPSUN_250_CFG

@configclass
class DebugSceneCfg(InteractiveSceneCfg):
    """场景配置：包含地面和机器人"""
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",   
        terrain_generator=None,
        max_init_terrain_level=5,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
            project_uvw=True,
            texture_scale=(0.25, 0.25),
        ),
        debug_vis=False
    )
    robot: ArticulationCfg = TOPSUN_250_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )

def main():
    sim_dt = 0.005
    sim_cfg = sim_utils.SimulationCfg(dt=sim_dt)
    sim = sim_utils.SimulationContext(sim_cfg)
    
    scene_cfg = DebugSceneCfg(num_envs=1, env_spacing=2.0)
    scene = InteractiveScene(scene_cfg)
    robot: Articulation = scene["robot"]
    
    sim.reset()

    # 获取关节索引
    # 腿部：12个关节
    leg_joint_ids, _ = robot.find_joints([".*hip_joint", ".*thigh_joint", ".*calf_joint"])
    # 轮子：4个关节
    wheel_joint_ids, _ = robot.find_joints(".*_foot_joint")
    for actuator_name in ["hip", "thigh", "calf"]:
        if actuator_name in robot.actuators:
            robot.actuators[actuator_name].stiffness = 100.0  # 原来是 35.0
            robot.actuators[actuator_name].damping = 1.0     # 原来是 0.8
            # 也可以提高力矩限制，防止因为太重带不动
            robot.actuators[actuator_name].effort_limit = 200.0 
    
    # 运动学参数 (必须与 reward 中的一致)
    WHEEL_RADIUS = 0.04375 
    TRACK_WIDTH = 0.40
    
    # 线性加速参数
    TARGET_VX = 0.0     # 目标线速度 1.0m/s
    TARGET_WZ = 4.0     # 目标角速度 0.8rad/s (开始转弯)
    STILL_TIME = 1.0    # 静止时间
    RAMP_TIME = 3.0     # 增速时间

    count = 0
    while simulation_app.is_running():
        current_time = count * sim_dt
        
        # --- 1. 计算当前时刻的期望速度 (线性 Ramp) ---
        if current_time < STILL_TIME:
            vx, wz = 0.0, 0.0
        elif current_time < (STILL_TIME + RAMP_TIME):
            alpha = (current_time - STILL_TIME) / RAMP_TIME
            vx = TARGET_VX * alpha
            wz = TARGET_WZ * alpha
        else:
            vx, wz = TARGET_VX, TARGET_WZ

        # --- 2. 差速运动学转换 ---
        half_width = TRACK_WIDTH / 2.0
        omega_l = (vx - wz * half_width) / WHEEL_RADIUS
        omega_r = (vx + wz * half_width) / WHEEL_RADIUS

        # --- 3. 设置控制目标 (驱动物理引擎) ---
        
        # A. 腿部：发送【位置目标】，强制锁定在默认角度
        # 使用 robot 预设的 default_joint_pos
        leg_targets = robot.data.default_joint_pos[:, leg_joint_ids]
        robot.set_joint_position_target(leg_targets, joint_ids=leg_joint_ids)
        
        # B. 轮子：发送【速度目标】
        # 构造 [1, 4] 的向量，顺序通常为 FL, FR, RL, RR
        wheel_vel_targets = torch.zeros((1, 4), device=scene.device)
        wheel_vel_targets[:, [0, 2]] = omega_l  # 左轮
        wheel_vel_targets[:, [1, 3]] = omega_r  # 右轮
        robot.set_joint_velocity_target(wheel_vel_targets, joint_ids=wheel_joint_ids)

        # --- 4. 物理步进 ---
        # 这一步会根据上面的 targets 计算力矩并应用到物理系统
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim_dt)
        
        # --- 5. 打印躯干状态 ---
        if count % 100 == 0:
            # 获取躯干（Base）的世界坐标和姿态
            base_pos = robot.data.root_pos_w[0]
            # 将四元数转为欧拉角 (Roll, Pitch, Yaw)
            base_quat = robot.data.root_quat_w[0]
            
            print(f"Time: {current_time:.1f}s | "
                  f"Pos: [{base_pos[0]:.2f}, {base_pos[1]:.2f}] | "
                  f"VX_cmd: {vx:.2f}")

        count += 1

if __name__ == "__main__":
    main()
    simulation_app.close()