# source/robot_lab/robot_lab/assets/topsun.py

import isaaclab.sim as sim_utils
from isaaclab.actuators import DCMotorCfg, ImplicitActuatorCfg, DelayedPDActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

#TOPSUN_250_URDF_PATH = "source/robot_lab/data/Robots/topsun/URDF_250/urdf/URDF_250.urdf"
TOPSUN_250_URDF_PATH = "source/robot_lab/data/Robots/topsun/topsun_v260_description/URDF_260.urdf"

TOPSUN_250_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        fix_base=False,
        merge_fixed_joints=True,
        replace_cylinders_with_capsules=True,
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
            enabled_self_collisions=True, 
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
