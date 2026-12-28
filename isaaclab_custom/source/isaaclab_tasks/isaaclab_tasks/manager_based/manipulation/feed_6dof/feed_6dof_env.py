# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
from collections.abc import Sequence

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors import ContactSensor
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils.math import (
    quat_inv,
    quat_mul,
    quat_to_euler_xyz,
    quat_from_euler_xyz,
)

from .feed_6dof_env_cfg import Feed6DoFEnvCfg

# 奖励相关常量
R_TOUCH_FOOD = 3.0            # 勺子与食物接触
R_LIFT_FOOD = 5.0             # 勺中有食物并离开碗口
R_SUCCESS = 20.0              # 喂食成功
K_DIST_BOWL = 2.0             # 舀取阶段位置惩罚系数
K_ORIENT_BOWL = 1.0           # 舀取阶段姿态惩罚系数
K_DIST_MOUTH = 3.0            # 送嘴阶段位置惩罚系数
K_ORIENT_MOUTH = 1.5          # 送嘴阶段姿态惩罚系数
R_DEPTH_IN_WINDOW = 1.0       # 舀取深度在窗口内
R_DEPTH_OUT_WINDOW = -1.5     # 舀取深度超出窗口
SMOOTH_ACTION_W = 0.001       # 动作平滑惩罚
SMOOTH_VEL_W = 0.0005         # 关节速度惩罚
R_DROP = -10.0
R_COLLISION = -5.0
R_TIMEOUT = -5.0
SUCCESS_DIST_THRESH = 0.03
SUCCESS_ORIENT_THRESH_RAD = 0.25
BOWL_DEPTH_MIN = -0.005       # 相对碗口最小深度（向下为负）
BOWL_DEPTH_MAX = 0.020        # 相对碗口最大深度


class Feed6DoFEnv(DirectRLEnv):
    """六自由度机械臂舀取+送嘴任务（直接式环境）。"""

    cfg: Feed6DoFEnvCfg

    def __init__(self, cfg: Feed6DoFEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        # 关节、末端索引
        self._arm_dof_ids, _ = self.robot.find_joints(
            [
                "joint2_to_joint1",
                "joint3_to_joint2",
                "joint4_to_joint3",
                "joint5_to_joint4",
                "joint6_to_joint5",
                "joint6output_to_joint6",
            ]
        )
        self._ee_body_id = self.robot.find_bodies("joint6_flange")[0][0]

        # 状态缓存
        self.joint_pos = self.robot.data.joint_pos
        self.joint_vel = self.robot.data.joint_vel
        self.stage = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)  # 0舀取/1抬起/2送嘴
        self.food_on_spoon = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

        # 期望舀取姿态（微微俯仰）
        self.desired_quat = quat_from_euler_xyz(
            torch.tensor(0.0, device=self.device),
            torch.tensor(-0.20, device=self.device),
            torch.tensor(0.0, device=self.device),
        )

    # --------------------------------------------------------------------- #
    # 场景搭建
    # --------------------------------------------------------------------- #
    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot_cfg)
        self.bowl = RigidObject(self.cfg.bowl_cfg)
        self.food = RigidObject(self.cfg.food_cfg)
        self.mouth = RigidObject(self.cfg.mouth_cfg)
        self.table = RigidObject(self.cfg.table_cfg)
        self.contact_sensor = ContactSensor(self.cfg.contact_sensor)

        # 添加到场景管理器（确保在 clone 前注册）
        self.scene.articulations["robot"] = self.robot
        self.scene.rigid_objects["bowl"] = self.bowl
        self.scene.rigid_objects["food"] = self.food
        self.scene.rigid_objects["mouth"] = self.mouth
        self.scene.rigid_objects["table"] = self.table
        self.scene.sensors["spoon_contact"] = self.contact_sensor

        # 地面与灯光
        spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg())
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.8, 0.8, 0.8))
        light_cfg.func("/World/Light", light_cfg)

        # 多环境克隆
        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[])

    # --------------------------------------------------------------------- #
    # 控制与动作
    # --------------------------------------------------------------------- #
    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        actions = torch.clamp(actions, -1.0, 1.0)
        self.actions = actions * self.cfg.action_scale

    def _apply_action(self) -> None:
        # 速度控制，带关节索引
        self.robot.set_joint_velocity_target(self.actions, joint_ids=self._arm_dof_ids)

    # --------------------------------------------------------------------- #
    # 观测
    # --------------------------------------------------------------------- #
    def _get_observations(self) -> dict:
        q = self.robot.data.joint_pos[:, self._arm_dof_ids]
        dq = self.robot.data.joint_vel[:, self._arm_dof_ids]
        q_norm = q / torch.pi
        dq_norm = dq / 2.0

        origins = self.scene.env_origins
        ee_pos = self.robot.data.body_pos_w[:, self._ee_body_id] - origins
        ee_quat = self.robot.data.body_quat_w[:, self._ee_body_id]

        bowl_pos = self.bowl.data.root_pos_w - origins
        bowl_quat = self.bowl.data.root_quat_w
        food_pos = self.food.data.root_pos_w - origins
        mouth_pos = self.mouth.data.root_pos_w - origins

        pos_err_food = ee_pos - food_pos
        pos_err_bowl = ee_pos - bowl_pos
        pos_err_mouth = ee_pos - mouth_pos

        rot_err = quat_mul(self.desired_quat, quat_inv(ee_quat))
        rot_err_euler = quat_to_euler_xyz(rot_err)

        # 接触/力
        force_w = self.contact_sensor.data.net_forces_w  # (num_envs, 1, 3)
        force_norm = torch.norm(force_w, dim=-1)
        contact_flag = (force_norm > 0.5).float()

        dist_to_mouth = torch.norm(pos_err_mouth, dim=1, keepdim=True)
        stage_onehot = torch.nn.functional.one_hot(self.stage, num_classes=3).float()

        obs = torch.cat(
            [
                q_norm,
                dq_norm,
                pos_err_food,
                pos_err_bowl,
                pos_err_mouth,
                rot_err_euler,
                force_w.view(self.num_envs, -1),
                contact_flag,
                dist_to_mouth,
                stage_onehot,
            ],
            dim=1,
        )
        # 维度：关节 12 + 相对位姿 9 + 姿态 3 + 力 3 + 接触 1 + 距离 1 + 阶段 3 = 32
        return {"policy": obs}

    # --------------------------------------------------------------------- #
    # 奖励
    # --------------------------------------------------------------------- #
    def _get_rewards(self) -> torch.Tensor:
        origins = self.scene.env_origins
        ee_pos = self.robot.data.body_pos_w[:, self._ee_body_id] - origins
        ee_quat = self.robot.data.body_quat_w[:, self._ee_body_id]
        bowl_pos = self.bowl.data.root_pos_w - origins
        food_pos = self.food.data.root_pos_w - origins
        mouth_pos = self.mouth.data.root_pos_w - origins

        dist_food = torch.norm(ee_pos - food_pos, dim=1)
        dist_mouth = torch.norm(ee_pos - mouth_pos, dim=1)

        rot_err = quat_mul(self.desired_quat, quat_inv(ee_quat))
        rot_err_euler = quat_to_euler_xyz(rot_err)
        orient_err = torch.norm(rot_err_euler[:, [0, 2]], dim=1)

        force_w = self.contact_sensor.data.net_forces_w
        force_norm = torch.norm(force_w, dim=-1)[:, 0]
        touch_food = (force_norm > 0.5) & (dist_food < 0.12)
        self.food_on_spoon |= touch_food

        lifted = ee_pos[:, 2] > (bowl_pos[:, 2] + 0.08)
        food_near = torch.norm(food_pos - ee_pos, dim=1) < 0.06
        stable = lifted & food_near & self.food_on_spoon

        good_orient = orient_err < SUCCESS_ORIENT_THRESH_RAD
        near_mouth = dist_mouth < SUCCESS_DIST_THRESH
        success = near_mouth & good_orient & self.food_on_spoon

        # 深度奖励（相对碗口高度）
        depth_rel = ee_pos[:, 2] - bowl_pos[:, 2]
        in_depth_window = (depth_rel > BOWL_DEPTH_MIN) & (depth_rel < BOWL_DEPTH_MAX)

        reward = torch.zeros(self.num_envs, device=self.device)
        # 触碰/拾起
        reward += touch_food.float() * R_TOUCH_FOOD
        reward += stable.float() * R_LIFT_FOOD
        reward += success.float() * R_SUCCESS

        # 分阶段跟踪位置/姿态
        use_mouth = self.stage == 2
        dist_term = torch.where(use_mouth, dist_mouth, dist_food)
        orient_term = orient_err
        reward -= torch.where(use_mouth, K_DIST_MOUTH, K_DIST_BOWL) * dist_term
        reward -= torch.where(use_mouth, K_ORIENT_MOUTH, K_ORIENT_BOWL) * orient_term

        # 深度窗（仅舀取阶段有效）
        reward += (~use_mouth & in_depth_window).float() * R_DEPTH_IN_WINDOW
        reward += (~use_mouth & (~in_depth_window)).float() * R_DEPTH_OUT_WINDOW

        # 平滑/能耗惩罚
        if hasattr(self, "actions"):
            reward -= SMOOTH_ACTION_W * (self.actions**2).sum(dim=1)
        reward -= SMOOTH_VEL_W * (self.joint_vel[:, self._arm_dof_ids] ** 2).sum(dim=1)

        # 掉落：食物块掉到桌面以下
        dropped = (food_pos[:, 2] < 0.70) & self.food_on_spoon
        reward += dropped.float() * R_DROP

        # 硬碰撞：关节接触力过大
        arm_contacts = self.robot.data.net_contact_forces.norm(dim=2).max(dim=1).values > 25.0
        reward += arm_contacts.float() * R_COLLISION

        return reward

    # --------------------------------------------------------------------- #
    # 终止条件
    # --------------------------------------------------------------------- #
    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        origins = self.scene.env_origins
        ee_pos = self.robot.data.body_pos_w[:, self._ee_body_id] - origins
        ee_quat = self.robot.data.body_quat_w[:, self._ee_body_id]
        food_pos = self.food.data.root_pos_w - origins
        mouth_pos = self.mouth.data.root_pos_w - origins

        dist_mouth = torch.norm(ee_pos - mouth_pos, dim=1)
        rot_err = quat_mul(self.desired_quat, quat_inv(ee_quat))
        rot_err_euler = quat_to_euler_xyz(rot_err)
        orient_err = torch.norm(rot_err_euler[:, [0, 2]], dim=1)

        success = (dist_mouth < SUCCESS_DIST_THRESH) & (orient_err < SUCCESS_ORIENT_THRESH_RAD) & self.food_on_spoon
        dropped = (food_pos[:, 2] < 0.70) & self.food_on_spoon
        arm_contacts = self.robot.data.net_contact_forces.norm(dim=2).max(dim=1).values > 35.0
        time_out = self.episode_length_buf >= self.max_episode_length - 1

        terminated = success | dropped | arm_contacts
        truncated = time_out

        # 阶段切换
        bowl_pos = self.bowl.data.root_pos_w - origins
        lifted = ee_pos[:, 2] > (bowl_pos[:, 2] + 0.08)
        self.stage = torch.where(lifted & (self.stage == 0), torch.tensor(1, device=self.device), self.stage)
        to_feed = lifted & (torch.norm(ee_pos - bowl_pos, dim=1) > 0.2)
        self.stage = torch.where(to_feed & (self.stage == 1), torch.tensor(2, device=self.device), self.stage)

        # 超时惩罚累加
        self.reward_buf += time_out.float() * R_TIMEOUT
        return terminated, truncated

    # --------------------------------------------------------------------- #
    # 重置
    # --------------------------------------------------------------------- #
    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)
        env_ids_tensor = (
            torch.arange(self.num_envs, device=self.device, dtype=torch.long)
            if isinstance(env_ids, slice)
            else torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        )
        num_ids = env_ids_tensor.shape[0]

        # 机器人关节
        joint_pos = self.robot.data.default_joint_pos[env_ids_tensor]
        joint_vel = torch.zeros_like(joint_pos)
        root_state = self.robot.data.default_root_state[env_ids_tensor]
        root_state[:, :3] = self.scene.env_origins[env_ids_tensor]

        self.robot.write_root_pose_to_sim(root_state[:, :7], env_ids=env_ids_tensor)
        self.robot.write_root_velocity_to_sim(root_state[:, 7:], env_ids=env_ids_tensor)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids_tensor)

        # 桌面固定
        table_state = self.table.data.default_root_state[env_ids_tensor]
        table_state[:, :3] = self.scene.env_origins[env_ids_tensor] + torch.tensor(
            self.cfg.table_cfg.init_state.pos, device=self.device
        )
        self.table.write_root_pose_to_sim(table_state[:, :7], env_ids_tensor)
        self.table.write_root_velocity_to_sim(torch.zeros_like(table_state[:, 7:]), env_ids_tensor)

        # 随机化碗位姿
        dx = torch.zeros(num_ids, device=self.device).uniform_(*self.cfg.bowl_xy_range)
        dy = torch.zeros(num_ids, device=self.device).uniform_(*self.cfg.bowl_xy_range)
        yaw = torch.zeros(num_ids, device=self.device).uniform_(*self.cfg.bowl_yaw_range)
        bowl_pos = torch.stack(
            [
                self.cfg.bowl_cfg.init_state.pos[0] + dx,
                self.cfg.bowl_cfg.init_state.pos[1] + dy,
                torch.full_like(dx, self.cfg.bowl_cfg.init_state.pos[2]),
            ],
            dim=-1,
        )
        bowl_quat = quat_from_euler_xyz(
            torch.zeros_like(yaw, device=self.device), torch.zeros_like(yaw, device=self.device), yaw
        )
        bowl_pose = torch.cat([bowl_pos + self.scene.env_origins[env_ids_tensor], bowl_quat], dim=-1)
        self.bowl.write_root_pose_to_sim(bowl_pose, env_ids_tensor)
        self.bowl.write_root_velocity_to_sim(torch.zeros((num_ids, 6), device=self.device), env_ids_tensor)

        # 食物块随机尺寸/摩擦/质量（API 可用时）
        size = torch.zeros(num_ids, device=self.device).uniform_(*self.cfg.food_size_range)
        food_pose = torch.zeros((num_ids, 7), device=self.device)
        # 将食物块放在碗内稍上方，重力开启用于接触/奖励
        food_pose[:, :3] = self.scene.env_origins[env_ids_tensor] + bowl_pos + torch.tensor(
            (0.0, 0.0, 0.01), device=self.device
        )
        food_pose[:, 3] = 1.0
        self.food.write_root_pose_to_sim(food_pose, env_ids_tensor)
        self.food.write_root_velocity_to_sim(torch.zeros((num_ids, 6), device=self.device), env_ids_tensor)

        # 尝试在运行时更新质量/摩擦（若 PhysX view 支持）
        if hasattr(self.food.root_physx_view, "set_masses"):
            mass = torch.zeros(num_ids, device=self.device).uniform_(*self.cfg.food_mass_range).unsqueeze(-1)
            self.food.root_physx_view.set_masses(mass)
        if hasattr(self.food.root_physx_view, "set_friction_coefficients"):
            friction = torch.zeros(num_ids, device=self.device).uniform_(*self.cfg.food_friction_range)
            # set_friction_coefficients 接口期望 (count,) 或 (count,2)
            self.food.root_physx_view.set_friction_coefficients(friction)
        # 记录阶段/接触标志
        self.stage[env_ids_tensor] = 0
        self.food_on_spoon[env_ids_tensor] = False
