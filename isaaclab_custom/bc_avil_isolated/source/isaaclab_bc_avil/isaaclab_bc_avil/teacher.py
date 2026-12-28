from __future__ import annotations

import torch

import isaaclab.utils.math as math_utils
from isaaclab.controllers.differential_ik import DifferentialIKController
from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg


class IkJointDeltaTeacher:
    """Tracks the env's ee_pose command term using differential IK, outputting RelativeJointPositionAction raw actions."""

    def __init__(
        self,
        *,
        uenv,
        cmd_term,
        joint_names: list[str],
        action_scale: float,
        action_clip: float,
        ik_method: str = "dls",
        ik_lambda: float = 0.01,
    ) -> None:
        self.uenv = uenv
        self.cmd_term = cmd_term
        self.device = uenv.device
        self.num_envs = int(uenv.num_envs)

        robot = uenv.scene["robot"]
        self.robot = robot
        self.joint_ids, _ = robot.find_joints(joint_names)
        self.joint_ids = list(self.joint_ids)
        self.num_joints = len(self.joint_ids)

        # Match DifferentialInverseKinematicsAction jacobian indexing.
        body_idx = int(cmd_term.body_idx)
        if robot.is_fixed_base:
            self._jacobi_body_idx = body_idx - 1
            self._jacobi_joint_ids = self.joint_ids
        else:
            self._jacobi_body_idx = body_idx
            self._jacobi_joint_ids = [i + 6 for i in self.joint_ids]

        cfg = DifferentialIKControllerCfg(
            command_type="pose",
            use_relative_mode=False,
            ik_method=str(ik_method),
            ik_params={"lambda_val": float(ik_lambda)} if str(ik_method) == "dls" else None,
        )
        self._ik = DifferentialIKController(cfg=cfg, num_envs=self.num_envs, device=str(self.device))

        self.action_scale = float(action_scale)
        self.action_clip = float(action_clip)

    def _ee_pose_b(self) -> tuple[torch.Tensor, torch.Tensor]:
        ee_pos_w = self.robot.data.body_pos_w[:, int(self.cmd_term.body_idx)]
        ee_quat_w = self.robot.data.body_quat_w[:, int(self.cmd_term.body_idx)]
        root_pos_w = self.robot.data.root_pos_w
        root_quat_w = self.robot.data.root_quat_w
        ee_pos_b, ee_quat_b = math_utils.subtract_frame_transforms(root_pos_w, root_quat_w, ee_pos_w, ee_quat_w)
        return ee_pos_b, ee_quat_b

    def _jacobian_b(self) -> torch.Tensor:
        jac_w = self.robot.root_physx_view.get_jacobians()[:, self._jacobi_body_idx, :, self._jacobi_joint_ids]
        base_rot = self.robot.data.root_quat_w
        base_rot_matrix = math_utils.matrix_from_quat(math_utils.quat_inv(base_rot))
        jac_w[:, :3, :] = torch.bmm(base_rot_matrix, jac_w[:, :3, :])
        jac_w[:, 3:, :] = torch.bmm(base_rot_matrix, jac_w[:, 3:, :])
        return jac_w

    def compute_actions(self) -> torch.Tensor:
        ee_pos_b, ee_quat_b = self._ee_pose_b()
        jac_b = self._jacobian_b()
        joint_pos = self.robot.data.joint_pos[:, self.joint_ids]

        des = self.cmd_term.command  # (N,7) in root frame
        self._ik.set_command(des)
        joint_pos_des = self._ik.compute(ee_pos_b, ee_quat_b, jac_b, joint_pos)
        delta = joint_pos_des - joint_pos
        raw = delta / max(self.action_scale, 1.0e-9)
        if self.action_clip > 0:
            raw = torch.clamp(raw, -self.action_clip, self.action_clip)
        return raw.to(dtype=torch.float32)

