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
from isaaclab.envs.mdp import ObservationTermCfg  # [新增] 引入观测配置类
import isaaclab.envs.mdp as mdp_utils  # [新增] 引入官方 MDP 工具库


# 引入你的机器人资产
from robot_lab.assets.topsun import TOPSUN_V1_CFG


# ===================================================================
# 1. Action Config (完全仿照 Unitree 结构)
# ===================================================================
@configclass
class TopsunActionsCfg(ActionsCfg):
    """Action specifications for the MDP."""

    # 腿部位置控制
    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=[""],
        scale=0.25,
        use_default_offset=True,
        clip=None,
        preserve_order=True,
    )
    # 轮子速度控制
    joint_vel = mdp.JointVelocityActionCfg(
        asset_name="robot",
        joint_names=[""],
        scale=10.0,
        use_default_offset=True,
        clip=None,
        preserve_order=True,
    )


# ===================================================================
# 2. Reward Config (完全仿照 Unitree 结构)
# ===================================================================
@configclass
class TopsunRewardsCfg(RewardsCfg):
    """Reward terms for the MDP."""

    # 轮子专用的惩罚项
    joint_vel_wheel_l2 = RewTerm(
        func=mdp.joint_vel_l2,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names="")},
    )
    joint_acc_wheel_l2 = RewTerm(
        func=mdp.joint_acc_l2,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names="")},
    )
    joint_torques_wheel_l2 = RewTerm(
        func=mdp.joint_torques_l2,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names="")},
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
    leg_joint_names = [".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"]
    wheel_joint_names = [".*_foot_joint"]
    joint_names = leg_joint_names + wheel_joint_names

    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # ------------------------------Scene------------------------------
        # 替换机器人
        self.scene.robot = TOPSUN_V1_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        # 修改高度扫描仪 (Topsun 的基座叫 base_link)
        self.scene.height_scanner.prim_path = (
            "{ENV_REGEX_NS}/Robot/" + self.base_link_name
        )
        self.scene.height_scanner_base.prim_path = (
            "{ENV_REGEX_NS}/Robot/" + self.base_link_name
        )
        # if self.scene.height_scanner_critic is not None:
        #      self.scene.height_scanner_critic.prim_path = "{ENV_REGEX_NS}/Robot/" + self.base_link_name
        self.scene.depth_camera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/Robot/" + self.base_link_name + "/front_cam",
            update_period=0.2,  # 10Hz
            height=90,
            width=90,
            data_types=["distance_to_image_plane"],
            spawn=PinholeCameraCfg(
                focal_length=24.0,
                focus_distance=400.0,
                horizontal_aperture=20.955,
                clipping_range=(0.1, 20.0),  # 0.1米到20米可见
            ),
            offset=CameraCfg.OffsetCfg(
                pos=(0.25, 0.0, 0.1),
                # 欧拉角 (0, 30度, 0) 转四元数大约是 (0.9659, 0, 0.2588, 0)
                # rot=(0.2974, 0.6533, 0.5873, 0.3703),
                # rot=(0.2974, 0.8533, 0.5873, 0.3703)
                # rot=(0.2974, 0.9533, 0.7873, 0.3703)
                rot=(0.35355, -0.61235, 0.61235, -0.35355),
            ),
        )
        # ------------------------------Observations------------------------------
        # 屏蔽轮子角度 (防止数值爆炸)

        self.observations.policy.joint_pos.func = mdp.joint_pos_rel_without_wheel
        self.observations.policy.joint_pos.params["wheel_asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=self.wheel_joint_names
        )
        self.observations.critic.joint_pos.func = mdp.joint_pos_rel_without_wheel
        self.observations.critic.joint_pos.params["wheel_asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=self.wheel_joint_names
        )
        # 配置观测缩放和范围
        self.observations.policy.base_lin_vel.scale = 2.0
        self.observations.policy.base_ang_vel.scale = 0.25
        self.observations.policy.joint_pos.scale = 1.0
        self.observations.policy.joint_vel.scale = 0.05

        # 移除不需要的观测
        self.observations.policy.base_lin_vel = None
        self.observations.policy.height_scan = None

        self.observations.history.depth_image = ObservationTermCfg(
            func=mdp_utils.image,  # 调用官方函数获取图像
            params={
                "sensor_cfg": SceneEntityCfg(
                    "depth_camera"
                ),  # 对应 self.scene.depth_camera
                "data_type": "distance_to_image_plane",  # 对应 data_types 里的名字
            },
            scale=1.0,
            clip=(0.0, 10.0),  # 裁剪掉太远的数据
            history_length=3,
        )

        # 重新绑定关节名称
        self.observations.policy.joint_pos.params["asset_cfg"].joint_names = (
            self.joint_names
        )
        self.observations.policy.joint_vel.params["asset_cfg"].joint_names = (
            self.joint_names
        )

        # ------------------------------Actions------------------------------
        # 配置动作缩放和关节分配
        self.actions.joint_pos.scale = {
            ".*_hip_joint": 0.25,
            "^(?!.*_hip_joint).*": 0.25,
        }
        self.actions.joint_vel.scale = 10.0  # 轮子速度增益

        self.actions.joint_pos.clip = {".*": (-100.0, 100.0)}
        self.actions.joint_vel.clip = {".*": (-100.0, 100.0)}

        self.actions.joint_pos.joint_names = self.leg_joint_names
        self.actions.joint_vel.joint_names = self.wheel_joint_names

        # ------------------------------Events------------------------------
        # 随机化配置
        self.events.randomize_reset_base.params = {
            "pose_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (0.0, 0.2),  # 稍微允许一点出生高度浮动
                "roll": (-0.2, 0.2),  # 稍微减小一点初始倾斜，太大了容易直接翻车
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

        # 质量随机化 (绑定到 base_link)
        self.events.randomize_rigid_body_mass_base.params["asset_cfg"].body_names = [
            self.base_link_name
        ]
        self.events.randomize_rigid_body_mass_others.params["asset_cfg"].body_names = [
            f"^(?!.*{self.base_link_name}).*"
        ]
        self.events.randomize_com_positions.params["asset_cfg"].body_names = [
            self.base_link_name
        ]
        self.events.randomize_apply_external_force_torque.params[
            "asset_cfg"
        ].body_names = [self.base_link_name]

        # ------------------------------Rewards------------------------------
        # General
        self.rewards.is_terminated.weight = 0

        # Root penalties
        self.rewards.lin_vel_z_l2.weight = -2.0
        self.rewards.ang_vel_xy_l2.weight = -0.05
        self.rewards.flat_orientation_l2.weight = 0
        self.rewards.base_height_l2.weight = 0
        self.rewards.base_height_l2.params["target_height"] = 0.50  # Topsun 高度
        self.rewards.base_height_l2.params["asset_cfg"].body_names = [
            self.base_link_name
        ]

        # 显式处理 body_lin_acc_l2 (防止报错)
        self.rewards.body_lin_acc_l2.weight = 0
        self.rewards.body_lin_acc_l2.params["asset_cfg"].body_names = [
            self.base_link_name
        ]

        # Joint penalties
        self.rewards.joint_torques_l2.weight = -2.5e-5
        self.rewards.joint_torques_l2.params["asset_cfg"].joint_names = (
            self.leg_joint_names
        )

        self.rewards.joint_torques_wheel_l2.weight = 0
        self.rewards.joint_torques_wheel_l2.params["asset_cfg"].joint_names = (
            self.wheel_joint_names
        )

        self.rewards.joint_vel_l2.weight = 0
        self.rewards.joint_vel_l2.params["asset_cfg"].joint_names = self.leg_joint_names

        self.rewards.joint_vel_wheel_l2.weight = 0
        self.rewards.joint_vel_wheel_l2.params["asset_cfg"].joint_names = (
            self.wheel_joint_names
        )

        self.rewards.joint_acc_l2.weight = -2.5e-7
        self.rewards.joint_acc_l2.params["asset_cfg"].joint_names = self.leg_joint_names

        self.rewards.joint_acc_wheel_l2.weight = -2.5e-9
        self.rewards.joint_acc_wheel_l2.params["asset_cfg"].joint_names = (
            self.wheel_joint_names
        )

        self.rewards.joint_pos_limits.weight = -5.0
        self.rewards.joint_pos_limits.params["asset_cfg"].joint_names = (
            self.leg_joint_names
        )

        self.rewards.joint_vel_limits.weight = 0
        self.rewards.joint_vel_limits.params["asset_cfg"].joint_names = (
            self.wheel_joint_names
        )

        self.rewards.joint_power.weight = -2e-5
        self.rewards.joint_power.params["asset_cfg"].joint_names = self.leg_joint_names

        self.rewards.stand_still.weight = -2.0
        self.rewards.stand_still.params["asset_cfg"].joint_names = self.leg_joint_names

        self.rewards.joint_pos_penalty.weight = -1.0
        self.rewards.joint_pos_penalty.params["asset_cfg"].joint_names = (
            self.leg_joint_names
        )

        # 处理 wheel_vel_penalty (防止报错)
        if (
            hasattr(self.rewards, "wheel_vel_penalty")
            and self.rewards.wheel_vel_penalty is not None
        ):
            self.rewards.wheel_vel_penalty.weight = 0
            self.rewards.wheel_vel_penalty.params["sensor_cfg"].body_names = [
                self.foot_link_name
            ]
            self.rewards.wheel_vel_penalty.params["asset_cfg"].joint_names = (
                self.wheel_joint_names
            )

        self.rewards.joint_mirror.weight = -0.05
        self.rewards.joint_mirror.params["mirror_joints"] = [
            ["FR_(hip|thigh|calf).*", "RL_(hip|thigh|calf).*"],
            ["FL_(hip|thigh|calf).*", "RR_(hip|thigh|calf).*"],
        ]

        # Action penalties
        self.rewards.action_rate_l2.weight = -0.01

        # Contact sensor
        self.rewards.undesired_contacts.weight = -1.0
        self.rewards.undesired_contacts.params["sensor_cfg"].body_names = [
            f"^(?!.*{self.foot_link_name}).*"
        ]

        self.rewards.contact_forces.weight = -1.5e-4
        self.rewards.contact_forces.params["sensor_cfg"].body_names = [
            self.foot_link_name
        ]

        # Velocity-tracking rewards
        self.rewards.track_lin_vel_xy_exp.weight = 3.0
        self.rewards.track_ang_vel_z_exp.weight = 1.5

        # Others
        self.rewards.feet_air_time.weight = 0
        self.rewards.feet_air_time.params["threshold"] = 0.5
        self.rewards.feet_air_time.params["sensor_cfg"].body_names = [
            self.foot_link_name
        ]

        self.rewards.feet_contact.weight = 0
        self.rewards.feet_contact.params["sensor_cfg"].body_names = [
            self.foot_link_name
        ]

        self.rewards.feet_contact_without_cmd.weight = 0.1
        self.rewards.feet_contact_without_cmd.params["sensor_cfg"].body_names = [
            self.foot_link_name
        ]

        self.rewards.feet_stumble.weight = 0
        self.rewards.feet_stumble.params["sensor_cfg"].body_names = [
            self.foot_link_name
        ]

        self.rewards.feet_slide.weight = 0
        self.rewards.feet_slide.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_slide.params["asset_cfg"].body_names = [self.foot_link_name]

        self.rewards.feet_height.weight = 0
        self.rewards.feet_height.params["target_height"] = 0.1
        self.rewards.feet_height.params["asset_cfg"].body_names = [self.foot_link_name]

        self.rewards.feet_height_body.weight = 0
        self.rewards.feet_height_body.params["target_height"] = -0.2
        self.rewards.feet_height_body.params["asset_cfg"].body_names = [
            self.foot_link_name
        ]

        self.rewards.feet_gait.weight = 0
        self.rewards.feet_gait.params["synced_feet_pair_names"] = (
            ("FL_foot", "RR_foot"),
            ("FR_foot", "RL_foot"),
        )

        self.rewards.upward.weight = 1.0

        # ------------------------------Terminations------------------------------
        # 禁用非法接触 (先跑起来再说)
        self.terminations.illegal_contact = None

        # ------------------------------Curriculums------------------------------
        # 轮足不需要速度课程
        self.curriculum.command_levels_lin_vel = None
        self.curriculum.command_levels_ang_vel = None

        # ------------------------------Commands------------------------------
        # 设定轮足的速度范围 (Topsun 参数)
        self.commands.base_velocity.ranges.lin_vel_x = (-1.5, 1.5)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.5, 0.5)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.5, 1.5)

        # ------------------------------Validation Fix------------------------------
        # [关键修正]：这里必须改成你的类名 "TopsunRoughEnvCfg"
        # 这样 disable_zero_weight_rewards() 才能正确执行，把上面那些 weight=0 的项清理掉
        if self.__class__.__name__ == "TopsunRoughEnvCfg":
            self.disable_zero_weight_rewards()
