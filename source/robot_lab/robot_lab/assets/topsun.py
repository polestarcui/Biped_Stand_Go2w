# source/robot_lab/robot_lab/assets/topsun.py

import isaaclab.sim as sim_utils
from isaaclab.actuators import DCMotorCfg, ImplicitActuatorCfg, DelayedPDActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

TOPSUN_V1_URDF_PATH = "source/robot_lab/data/Robots/topsun/topsun_v1_description/urdf/topsun_v1.urdf"
TOPSUN_250_URDF_PATH = "source/robot_lab/data/Robots/topsun/URDF_250/urdf/URDF_250.urdf"

TOPSUN_V1_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        fix_base=False,
        merge_fixed_joints=True,
        replace_cylinders_with_capsules=False,
        asset_path=TOPSUN_V1_URDF_PATH,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, # 轮足机器人通常不需要自碰撞，开启会拖慢速度
            solver_position_iteration_count=4, 
            solver_velocity_iteration_count=0
        ),
        # 禁用 URDF 默认驱动，由 actuators 接管
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.55), 
        # 初始关节角度：>< 姿态 
        joint_pos={

            "F.*_hip_joint": 0.0,
            "F.*_thigh_joint": 0.8,  
            "F.*_calf_joint": -1.5,  

            "R.*_hip_joint": 0.0,
            "R.*_thigh_joint": -0.8,  
            "R.*_calf_joint": 1.5,    
            
            ".*_foot_joint": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        # 1. 腿部关节：必须显式定义 saturation_effort
        "hips": DCMotorCfg(
            joint_names_expr=[".*_hip_joint"],
            effort_limit=48.0,
            saturation_effort=48.0,  # [必填] 物理最大力矩
            velocity_limit=23.0,
            stiffness=40.0,
            damping=1.0,
            friction=0.0,
        ),
        "thighs": DCMotorCfg(
            joint_names_expr=[".*_thigh_joint"],
            effort_limit=60.0,
            saturation_effort=60.0,  # [必填] Thigh 力矩较大
            velocity_limit=14.0,
            stiffness=40.0,
            damping=1.0,
            friction=0.0,
        ),
        "calves": DCMotorCfg(
            joint_names_expr=[".*_calf_joint"],
            effort_limit=48.0,
            saturation_effort=48.0,  # [必填]
            velocity_limit=23.0,
            stiffness=40.0,
            damping=1.0,
            friction=0.0,
        ),
        # 2. 轮子关节：ImplicitActuator 不需要 saturation_effort
        "wheels": ImplicitActuatorCfg(
            joint_names_expr=[".*_foot_joint"],
            effort_limit_sim=35.0,   # 这里的 effort_limit_sim 等同于 saturation_effort
            velocity_limit_sim=27.0,
            stiffness=0.0,           # [关键] 轮子必须 0 刚度才能转动
            damping=1.0,             # 给一点阻尼防止空转抖动
            friction=0.0,
        ),
    },
)

TOPSUN_250_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        fix_base=False,
        merge_fixed_joints=True,
        replace_cylinders_with_capsules=False,
        asset_path=TOPSUN_250_URDF_PATH,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, 
            solver_position_iteration_count=4, 
            solver_velocity_iteration_count=0
        ),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.57),
        joint_pos={
            ".*L_hip_joint": 0.0,  # 0.55246
            ".*R_hip_joint": 0.0,
            "F.*_thigh_joint": 0.81,
            "R.*_thigh_joint": -0.81,
            "F.*_calf_joint": -1.535,
            "R.*_calf_joint": 1.535,
            ".*_foot_joint": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "hip": DelayedPDActuatorCfg(
            joint_names_expr=[".*_hip_joint"],
            effort_limit=60.0,
            velocity_limit=13.2,
            stiffness=35.0,
            damping=0.8,
            friction=0.0,
            min_delay=0,
            max_delay=4,
        ),
        "thigh": DelayedPDActuatorCfg(
            joint_names_expr=[".*_thigh_joint"],
            effort_limit=75.0,
            velocity_limit=15.7,
            stiffness=35.0,
            damping=0.8,
            friction=0.0,
            min_delay=0,
            max_delay=4,
        ),
        "calf": DelayedPDActuatorCfg(
            joint_names_expr=[".*_calf_joint"],
            effort_limit=75.0,
            velocity_limit=15.7,
            stiffness=35.0,
            damping=0.8,
            friction=0.0,
            min_delay=0,
            max_delay=4,
        ),
        "wheels": DelayedPDActuatorCfg(
            joint_names_expr=[".*_foot_joint"],
            effort_limit=35.0,
            velocity_limit=27.21,
            stiffness=0.0,
            damping=0.6,
            friction=0.0,
            min_delay=0,
            max_delay=4,
        ),
    },
)


TP_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        fix_base=False,
        merge_fixed_joints=True,
        replace_cylinders_with_capsules=False,
        asset_path=TOPSUN_250_URDF_PATH,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, 
            solver_position_iteration_count=4, 
            solver_velocity_iteration_count=0
        ),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.57),
        joint_pos={
            ".*L_hip_joint": 0.0,
            ".*R_hip_joint": 0.0,
            "F.*_thigh_joint": 0.0,
            "R.*_thigh_joint": 0.0,
            ".*__joint": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "hip": DelayedPDActuatorCfg(
            joint_names_expr=[".*_hip_joint"],
            effort_limit=60.0,
            velocity_limit=14.13,
            stiffness=35.0,
            damping=0.8,
            friction=0.0,
            min_delay=0,
            max_delay=4,
        ),
        "leg": DelayedPDActuatorCfg(
            joint_names_expr=[".*_leg_joint"],
            effort_limit=75.0,
            velocity_limit=18.22,
            stiffness=35.0,
            damping=0.8,
            friction=0.0,
            min_delay=0,
            max_delay=4,
        ),
        "wheels": DelayedPDActuatorCfg(
            joint_names_expr=[".*_foot_joint"],
            effort_limit=35.0,
            velocity_limit=18.0,
            stiffness=0.0,
            damping=0.6,
            friction=0.0,
            min_delay=0,
            max_delay=4,
        ),
    },
)