import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

# Use the physics layer that already subLayers the base robot and adds the spoon/adapter under joint6_flange.
USD_PATH = (
    "/home/ps/PycharmProjects/mycobot_ros2/IsaacLab/"
    "source/isaaclab_assets/data/robots/mycobot_280_pi/configuration/"
    "mycobot_280_pi_physics_with_spoon_fixed.usd"
)

MYCOBOT_280_PI_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=USD_PATH,
        activate_contact_sensors=False,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, max_depenetration_velocity=5.0),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=0,
            fix_root_link=True,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos={
            "joint2_to_joint1": 0.0,
            "joint3_to_joint2": 0.0,
            "joint4_to_joint3": 0.0,
            "joint5_to_joint4": 0.0,
            "joint6_to_joint5": 0.0,
            "joint6output_to_joint6": 0.0,
        },
        pos=(0.0, 0.0, 0.0),
    ),
    actuators={
        "arm": ImplicitActuatorCfg(
            joint_names_expr=[
                "joint2_to_joint1",
                "joint3_to_joint2",
                "joint4_to_joint3",
                "joint5_to_joint4",
                "joint6_to_joint5",
                "joint6output_to_joint6",
            ],
            effort_limit_sim=50.0,
            stiffness=60.0,
            damping=2.5,
        ),
    },
    soft_joint_pos_limit_factor=0.95,
)
