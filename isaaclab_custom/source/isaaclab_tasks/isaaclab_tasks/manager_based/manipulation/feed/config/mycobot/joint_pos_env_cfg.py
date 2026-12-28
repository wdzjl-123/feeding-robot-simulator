# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.utils import configclass

import isaaclab_tasks.manager_based.manipulation.reach.mdp as mdp
from isaaclab_tasks.manager_based.manipulation.reach.reach_env_cfg import ReachEnvCfg

##
# Pre-defined configs
##
from isaaclab_assets.robots.mycobot import MYCOBOT_280_PI_CFG  # isort: skip


##
# Environment configuration
##


@configclass
class MyCobotReachEnvCfg(ReachEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # High-throughput defaults for massive parallelism (GPU pipeline + Fabric)
        self.sim.use_fabric = True
        self.sim.physx.use_gpu = True
        self.sim.device = "cuda:0"

        # switch robot to mycobot
        self.scene.robot = MYCOBOT_280_PI_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        # spoon mesh is embedded in the flange USD visuals/colliders; no extra scene assets needed here.
        # place bowl on the table
        self.scene.bowl = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Bowl",
            spawn=sim_utils.UsdFileCfg(
                usd_path="source/isaaclab_assets/data/props/bowl/bowl.usd",
                # STL was authored in millimeters; downscale to meters and give it a simple ceramic look.
                scale=(0.001, 0.001, 0.001),
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(0.93, 0.93, 0.90),
                    roughness=0.2,
                    metallic=0.0,
                ),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
            ),
            # Pull the bowl closer to the arm and keep it level with a shallow lift above the ground plane.
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.20, 0.0, 0.08)),
        )
        # head/face model
        self.scene.face = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Face",
            spawn=sim_utils.UsdFileCfg(
                usd_path="source/isaaclab_assets/data/props/face/face.usd",
                # Original mesh is also in millimeters; upscale to human-head size and tint lightly.
                scale=(0.003, 0.003, 0.003),
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(0.94, 0.80, 0.72),
                    roughness=0.45,
                    metallic=0.0,
                ),
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.25, 0.0, 0.18)),
        )
        # mouth target helper (visual sphere, no collision)
        self.scene.mouth = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Mouth",
            spawn=sim_utils.SphereCfg(
                radius=0.005,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.25, 0.0, 0.18)),
        )
        # override rewards
        self.rewards.end_effector_position_tracking.params["asset_cfg"].body_names = ["joint6_flange"]
        self.rewards.end_effector_position_tracking_fine_grained.params["asset_cfg"].body_names = ["joint6_flange"]
        self.rewards.end_effector_orientation_tracking.params["asset_cfg"].body_names = ["joint6_flange"]

        # override actions
        self.actions.arm_action = mdp.JointPositionActionCfg(
            asset_name="robot",
            joint_names=[
                "joint2_to_joint1",
                "joint3_to_joint2",
                "joint4_to_joint3",
                "joint5_to_joint4",
                "joint6_to_joint5",
                "joint6output_to_joint6",
            ],
            scale=0.2,
            use_default_offset=True,
        )
        # override command generator body
        # end-effector is along z-direction
        self.commands.ee_pose.body_name = "joint6_flange"
        # Disable debug visualizers (axes) for cleaner viewport during training/playback.
        self.commands.ee_pose.debug_vis = False
        self.commands.ee_pose.visualizer_cfg = None
        # target around mouth (aligned with the mouth helper above)
        self.commands.ee_pose.ranges.pos_x = (0.23, 0.27)
        self.commands.ee_pose.ranges.pos_y = (-0.02, 0.02)
        self.commands.ee_pose.ranges.pos_z = (0.15, 0.21)
        self.commands.ee_pose.ranges.pitch = (-math.pi / 6, math.pi / 6)
        self.commands.ee_pose.ranges.yaw = (-math.pi, math.pi)


@configclass
class MyCobotReachEnvCfg_PLAY(MyCobotReachEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()
        # make a smaller scene for play
        self.scene.num_envs = 1
        self.scene.env_spacing = 2.5
        # disable randomization for play
        self.observations.policy.enable_corruption = False
        # keep bowl fixed/kinematic in play mode to avoid drift
        self.scene.bowl.spawn.rigid_props.kinematic_enabled = True
        # lock target sampling around the mouth center to remove positional randomization
        mouth_x, mouth_y, mouth_z = 0.25, 0.0, 0.18
        self.commands.ee_pose.ranges.pos_x = (mouth_x, mouth_x)
        self.commands.ee_pose.ranges.pos_y = (mouth_y, mouth_y)
        self.commands.ee_pose.ranges.pos_z = (mouth_z, mouth_z)
