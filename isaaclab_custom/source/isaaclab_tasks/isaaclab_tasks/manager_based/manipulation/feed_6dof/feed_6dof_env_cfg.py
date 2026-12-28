# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

from isaaclab_assets.robots.mycobot import MYCOBOT_280_PI_CFG


@configclass
class Feed6DoFEnvCfg(DirectRLEnvCfg):
    """舀取+送嘴任务的环境配置（直接式任务编写）。"""

    # 基本时序
    decimation = 4  # 每个策略步长包含 4 个物理子步
    episode_length_s = 8.0
    is_finite_horizon = False

    # 动作 / 观测空间
    action_space = 6  # 六个关节速度
    observation_space = 32  # 见 feed_6dof_env.py 中注释
    state_space = 0
    action_scale = 0.5  # rad/s 上限（动作在 [-1,1] 后再缩放）

    # 物理仿真
    sim: SimulationCfg = SimulationCfg(dt=1 / 120.0, render_interval=decimation)

    # 场景参数
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=64,
        env_spacing=2.5,
        replicate_physics=True,
        clone_in_fabric=True,
    )

    # 机器人（myCobot 280 + 法兰，已启用接触传感）
    robot_cfg: ArticulationCfg = MYCOBOT_280_PI_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    robot_cfg.spawn.activate_contact_sensors = True
    robot_cfg.spawn.rigid_props.disable_gravity = False
    robot_cfg.spawn.rigid_props.max_depenetration_velocity = 3.0
    robot_cfg.spawn.enable_self_collisions = True

    # 桌面
    table_cfg: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Table",
        spawn=sim_utils.CuboidCfg(
            size=(0.6, 0.9, 0.05),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.6, 0.6, 0.6)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.6, 0.0, 0.675)),
    )

    # 碗
    bowl_cfg: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Bowl",
        spawn=sim_utils.UsdFileCfg(
            usd_path="source/isaaclab_assets/data/props/bowl/bowl.usd",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
        ),
        # 靠近机械臂、与嘴部同轴，确保可达且不碰撞
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.25, 0.0, 0.72)),
    )

    # 食物块（用小盒子近似，重力开启）
    food_cfg: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Food",
        spawn=sim_utils.CuboidCfg(
            size=(0.04, 0.04, 0.02),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.6, dynamic_friction=0.5, restitution=0.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.6, 0.4)),
        ),
        # 放在碗内上方一点点，重力开启，仅用于接触/奖励
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.6, 0.0, 0.735)),
    )

    # 嘴部目标（仅可视，不碰撞）
    mouth_cfg: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Mouth",
        spawn=sim_utils.SphereCfg(
            radius=0.02,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
        ),
        # 对准人脸嘴部附近，位于前方可及范围
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.32, 0.0, 0.90)),
    )

    # 勺子：挂在末端法兰，使用手动调整的局部姿态
    spoon_cfg: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Robot/joint6_flange/spoon",
        spawn=sim_utils.UsdFileCfg(
            usd_path="source/isaaclab_assets/data/props/spoon/spoon.usd",
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(-0.09241, -0.01721, -0.01189),
            rot=(0.5, -0.5, 0.5, -0.5),  # rotateXYZ(-90°, 0°, -90°)
        ),
    )

    # 勺子接触传感（挂在末端法兰 / 勺柄）
    contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/joint6_flange",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Food"],
        max_contact_data_count_per_prim=4,
        track_contact_points=False,
        update_period=0.0,
    )

    # 域随机化范围
    bowl_xy_range = (-0.02, 0.02)
    bowl_yaw_range = (-0.20, 0.20)
    food_size_range = (0.025, 0.055)  # 盒子边长（m）
    food_friction_range = (0.2, 1.0)
    food_mass_range = (0.02, 0.08)  # kg
