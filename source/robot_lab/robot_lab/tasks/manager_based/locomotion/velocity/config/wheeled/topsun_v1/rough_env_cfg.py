# source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/config/wheeled/topsun_v1/rough_env_cfg.py

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.sensors import CameraCfg
from isaaclab.sim import PinholeCameraCfg
import robot_lab.tasks.manager_based.locomotion.velocity.mdp as mdp
from robot_lab.tasks.manager_based.locomotion.velocity.velocity_env_cfg import (
    ActionsCfg,
    LocomotionVelocityRoughEnvCfg,
    RewardsCfg,
)
from isaaclab.managers import SceneEntityCfg
from isaaclab.envs.mdp import ObservationTermCfg # [新增] 引入观测配置类
import isaaclab.envs.mdp as mdp_utils  # [新增] 引入官方 MDP 工具库
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise
# 引入你的机器人资产
from source.robot_lab.robot_lab.assets.topsun import TOPSUN_V1_CFG
LEG_JOINTS = [
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint"
]
WHEEL_JOINTS = ["FL_foot_joint", "FR_foot_joint", "RL_foot_joint", "RR_foot_joint"]
ALL_JOINTS = LEG_JOINTS + WHEEL_JOINTS


# ===================================================================
# 1. Action Config (完全仿照 Unitree 结构)
# ===================================================================
@configclass
class TopsunActionsCfg(ActionsCfg):
    """Action specifications for the MDP."""
    # 腿部位置控制
    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=[""], scale=0.25, use_default_offset=True, clip=None, preserve_order=True
    )
    # 轮子速度控制
    joint_vel = mdp.JointVelocityActionCfg(
        asset_name="robot", joint_names=[""], scale=10.0, use_default_offset=True, clip=None, preserve_order=True
    )

# ===================================================================
# 2. Reward Config (完全仿照 Unitree 结构)
# ===================================================================
@configclass
class TopsunRewardsCfg(RewardsCfg):
    """Reward terms for the MDP."""
    
    # 轮子专用的惩罚项
    joint_vel_wheel_l2 = RewTerm(
        func=mdp.joint_vel_l2, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot", joint_names="")}
    )
    joint_acc_wheel_l2 = RewTerm(
        func=mdp.joint_acc_l2, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot", joint_names="")}
    )
    joint_torques_wheel_l2 = RewTerm(
        func=mdp.joint_torques_l2, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot", joint_names="")}
    )

# ===================================================================
# 3. Environment Config (完全仿照 Unitree 结构)
# ===================================================================
@configclass
class TopsunRoughEnvCfg(LocomotionVelocityRoughEnvCfg):
    actions: TopsunActionsCfg = TopsunActionsCfg()
    rewards: TopsunRewardsCfg = TopsunRewardsCfg()

    # --- 硬件相关名称 (针对 Topsun 修改) ---
    base_link_name = "base_link"
    foot_link_name = ".*_foot"

    # --- 关节分组 (针对 Topsun 修改) ---
    # 使用正则列表，这样更简洁且不易出错
    # leg_joint_names = [
    #     ".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"
    # ]
    # wheel_joint_names = [
    #     ".*_foot_joint"
    # ]
    # joint_names = leg_joint_names + wheel_joint_names
    leg_joint_names = [
        "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
        "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
        "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
        "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint"
    ]

    # 2. 轮子关节（4个）：严格按照 FL -> FR -> RL -> RR 排序
    wheel_joint_names = [
        "FL_foot_joint", "FR_foot_joint", "RL_foot_joint", "RR_foot_joint"
    ]
    
    # 3. 合并
    joint_names = leg_joint_names + wheel_joint_names
    def __post_init__(self):
        # 1. 调用父类初始化
        super().__post_init__()

        # ------------------------------Scene------------------------------
        self.scene.robot = TOPSUN_V1_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/" + self.base_link_name
        self.scene.height_scanner_base.prim_path = "{ENV_REGEX_NS}/Robot/" + self.base_link_name

        # ===================================================================
        # [关键修复] Observation 配置：完全重写 joint_pos
        # 目的：强制将其固定为 12 维 (只看腿)，防止被父类配置覆盖
        # ===================================================================
        from isaaclab.managers import ObservationTermCfg as ObsTerm
        from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

        # 1. 重新定义 Policy 的 joint_pos (强制 12 维)
        self.observations.policy.joint_pos = ObsTerm(
            func=mdp.joint_pos_rel,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", 
                    joint_names=self.leg_joint_names, # 关键：只传入 12 个腿部关节
                    preserve_order=True
                )
            },
            noise=Unoise(n_min=-0.01, n_max=0.01),
            clip=(-100.0, 100.0),
            scale=1.0,
        )

        # 2. 重新定义 Critic 的 joint_pos (同理强制 12 维)
        self.observations.critic.joint_pos = ObsTerm(
            func=mdp.joint_pos_rel,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", 
                    joint_names=self.leg_joint_names, # 关键：只传入 12 个腿部关节
                    preserve_order=True
                )
            },
            noise=Unoise(n_min=-0.01, n_max=0.01),
            clip=(-100.0, 100.0),
            scale=1.0,
        )

        # 3. 确保 joint_vel (速度) 依然包含所有 16 个关节 (腿+轮)
        # 这是为了让机器人感知轮子转速
        self.observations.policy.joint_vel.params["asset_cfg"].joint_names = self.joint_names
        self.observations.policy.joint_vel.params["asset_cfg"].preserve_order = True

        # 4. 配置其他观测的缩放
        self.observations.policy.base_lin_vel.scale = 2.0
        self.observations.policy.base_ang_vel.scale = 0.25
        self.observations.policy.joint_vel.scale = 0.05

        # 5. 移除不需要的观测 (Policy 不看线速度和高度扫描)
        self.observations.policy.base_lin_vel = None
        self.observations.policy.height_scan = None

        # ------------------------------Actions------------------------------
        # 配置动作缩放和关节分配
        self.actions.joint_pos.scale = {".*_hip_joint": 0.25, "^(?!.*_hip_joint).*": 0.25}
        self.actions.joint_vel.scale = 10.0 
        
        self.actions.joint_pos.clip = {".*": (-100.0, 100.0)}
        self.actions.joint_vel.clip = {".*": (-100.0, 100.0)}
        
        # [关键] 锁死动作输出顺序
        self.actions.joint_pos.joint_names = self.leg_joint_names   # 前 12 维
        self.actions.joint_vel.joint_names = self.wheel_joint_names # 后 4 维

        # ------------------------------Events------------------------------
        # 随机化配置
        self.events.randomize_reset_base.params = {
            "pose_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (0.0, 0.2), 
                "roll": (-0.2, 0.2), 
                "pitch": (-0.2, 0.2),
                "yaw": (-3.14, 3.14),
            },
            "velocity_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (-0.5, 0.5),
                "roll": (-0.5, 0.5),
                "pitch": (-0.5, 0.5),
                "yaw": (-0.5, 0.5),
            },
        }
        
        self.events.randomize_rigid_body_mass_base.params["asset_cfg"].body_names = [self.base_link_name]
        self.events.randomize_rigid_body_mass_others.params["asset_cfg"].body_names = [
            f"^(?!.*{self.base_link_name}).*"
        ]
        self.events.randomize_com_positions.params["asset_cfg"].body_names = [self.base_link_name]
        self.events.randomize_apply_external_force_torque.params["asset_cfg"].body_names = [self.base_link_name]

        # ------------------------------Rewards------------------------------
        self.rewards.is_terminated.weight = 0
        self.rewards.lin_vel_z_l2.weight = -2.0
        self.rewards.ang_vel_xy_l2.weight = -0.05
        self.rewards.flat_orientation_l2.weight = 0
        self.rewards.base_height_l2.weight = 0
        self.rewards.base_height_l2.params["target_height"] = 0.50
        self.rewards.base_height_l2.params["asset_cfg"].body_names = [self.base_link_name]
        
        self.rewards.body_lin_acc_l2.weight = 0
        self.rewards.body_lin_acc_l2.params["asset_cfg"].body_names = [self.base_link_name]

        # Joint penalties
        self.rewards.joint_torques_l2.weight = -2.5e-5
        self.rewards.joint_torques_l2.params["asset_cfg"].joint_names = self.leg_joint_names
        
        self.rewards.joint_torques_wheel_l2.weight = 0
        self.rewards.joint_torques_wheel_l2.params["asset_cfg"].joint_names = self.wheel_joint_names
        
        self.rewards.joint_vel_l2.weight = 0
        self.rewards.joint_vel_l2.params["asset_cfg"].joint_names = self.leg_joint_names
        
        self.rewards.joint_vel_wheel_l2.weight = 0
        self.rewards.joint_vel_wheel_l2.params["asset_cfg"].joint_names = self.wheel_joint_names
        
        self.rewards.joint_acc_l2.weight = -2.5e-7
        self.rewards.joint_acc_l2.params["asset_cfg"].joint_names = self.leg_joint_names
        
        self.rewards.joint_acc_wheel_l2.weight = -2.5e-9
        self.rewards.joint_acc_wheel_l2.params["asset_cfg"].joint_names = self.wheel_joint_names

        self.rewards.joint_pos_limits.weight = -5.0
        self.rewards.joint_pos_limits.params["asset_cfg"].joint_names = self.leg_joint_names
        
        self.rewards.joint_vel_limits.weight = 0
        self.rewards.joint_vel_limits.params["asset_cfg"].joint_names = self.wheel_joint_names
        
        self.rewards.joint_power.weight = -2e-5
        self.rewards.joint_power.params["asset_cfg"].joint_names = self.leg_joint_names
        
        self.rewards.stand_still.weight = -2.0
        self.rewards.stand_still.params["asset_cfg"].joint_names = self.leg_joint_names
        
        self.rewards.joint_pos_penalty.weight = -1.0
        self.rewards.joint_pos_penalty.params["asset_cfg"].joint_names = self.leg_joint_names
        
        if hasattr(self.rewards, "wheel_vel_penalty") and self.rewards.wheel_vel_penalty is not None:
            self.rewards.wheel_vel_penalty.weight = 0
            self.rewards.wheel_vel_penalty.params["sensor_cfg"].body_names = [self.foot_link_name]
            self.rewards.wheel_vel_penalty.params["asset_cfg"].joint_names = self.wheel_joint_names

        self.rewards.joint_mirror.weight = -0.05
        self.rewards.joint_mirror.params["mirror_joints"] = [
            ["FR_(hip|thigh|calf).*", "RL_(hip|thigh|calf).*"],
            ["FL_(hip|thigh|calf).*", "RR_(hip|thigh|calf).*"],
        ]

        self.rewards.action_rate_l2.weight = -0.01

        self.rewards.undesired_contacts.weight = -1.0
        self.rewards.undesired_contacts.params["sensor_cfg"].body_names = [f"^(?!.*{self.foot_link_name}).*"]
        
        self.rewards.contact_forces.weight = -1.5e-4
        self.rewards.contact_forces.params["sensor_cfg"].body_names = [self.foot_link_name]

        self.rewards.track_lin_vel_xy_exp.weight = 3.0
        self.rewards.track_ang_vel_z_exp.weight = 1.5

        self.rewards.feet_air_time.weight = 0
        self.rewards.feet_air_time.params["threshold"] = 0.5
        self.rewards.feet_air_time.params["sensor_cfg"].body_names = [self.foot_link_name]
        
        self.rewards.feet_contact.weight = 0
        self.rewards.feet_contact.params["sensor_cfg"].body_names = [self.foot_link_name]
        
        self.rewards.feet_contact_without_cmd.weight = 0.1
        self.rewards.feet_contact_without_cmd.params["sensor_cfg"].body_names = [self.foot_link_name]
        
        self.rewards.feet_stumble.weight = 0
        self.rewards.feet_stumble.params["sensor_cfg"].body_names = [self.foot_link_name]
        
        self.rewards.feet_slide.weight = 0
        self.rewards.feet_slide.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_slide.params["asset_cfg"].body_names = [self.foot_link_name]
        
        self.rewards.feet_height.weight = 0
        self.rewards.feet_height.params["target_height"] = 0.1
        self.rewards.feet_height.params["asset_cfg"].body_names = [self.foot_link_name]
        
        self.rewards.feet_height_body.weight = 0
        self.rewards.feet_height_body.params["target_height"] = -0.2
        self.rewards.feet_height_body.params["asset_cfg"].body_names = [self.foot_link_name]
        
        self.rewards.feet_gait.weight = 0
        self.rewards.feet_gait.params["synced_feet_pair_names"] = (("FL_foot", "RR_foot"), ("FR_foot", "RL_foot"))
        
        self.rewards.upward.weight = 1.0

        self.terminations.illegal_contact = None

        # self.curriculum.command_levels_lin_vel = None
        # self.curriculum.command_levels_ang_vel = None

        self.commands.base_velocity.ranges.lin_vel_x = (-1.5, 1.5)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.5, 0.5)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.5, 1.5)

        if self.__class__.__name__ == "TopsunRoughEnvCfg":
            self.disable_zero_weight_rewards()