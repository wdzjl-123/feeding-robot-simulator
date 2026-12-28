"""Waypoint-based feed environment with spoon-level reward shaping (PPO 2.0)."""

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils.math import quat_apply


class MyCobotReachWaypointEnv(ManagerBasedRLEnv):
    """
    Revised waypoint environment for PPO2.0.
    Removes env-side 'hack' logic for waypoints. 
    Rely solely on WaypointPoseCommand for phase management and command generation.
    """

    def __init__(self, cfg, **kwargs):
        super().__init__(cfg, **kwargs)
        self.ee_body_name = cfg.commands.ee_pose.body_name
        self._ee_body_idx = None
        self._phase = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

    def step(self, actions):
        # We rely on the command term to update the command buffer.
        # No manual overwrite here.
        return super().step(actions)

    def _reset_idx(self, env_ids: torch.Tensor | None):
        # Reset internal phase tracking on episode reset
        if env_ids is None:
            self._phase.zero_()
        else:
            self._phase[env_ids] = 0
        return super()._reset_idx(env_ids)

    def _update_rewards(self):
        # Update rewards is called inside step().
        # We need the current phase for the 'spoon_level_penalty'.
        
        # Sync phase from command term
        cmd_term = self.command_manager.get_term("ee_pose")
        if hasattr(cmd_term, "waypoint_idx"):
            self._phase = cmd_term.waypoint_idx.to(self._phase.device)
        
        super()._update_rewards()

        # spoon-level constraint: align EE z-axis with world z
        # This helps keep the spoon level to avoid spilling.
        ee_q = self.scene["robot"].data.body_state_w[self.ee_body_name, "q"]
        ee_z = quat_apply(ee_q, torch.tensor([0.0, 0.0, 1.0], device=self.device))
        cos_err = 1.0 - torch.sum(ee_z * torch.tensor([0.0, 0.0, 1.0], device=self.device), dim=-1).clamp(-1, 1)
        
        # Weaker penalty during scoop (phase 1) to allow some tilt, 
        # stronger during feed/mouth (phase 2).
        # Phase 0 (approach) also gets strong penalty (default case else).
        level_weight = torch.where(self._phase == 1, 0.05, 0.2)
        spoon_level_penalty = -level_weight * cos_err.pow(2)
        self._reward_buf += spoon_level_penalty


class RM65ReachWaypointEnv(MyCobotReachWaypointEnv):
    """RM65 waypoint feed env (PPO 2.0)."""
    pass
