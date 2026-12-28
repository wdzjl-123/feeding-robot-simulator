"""Isolated baselines for RM65 active feeding (rule/FSM, safety, and system-style controllers).

This package is intentionally kept outside the main IsaacLab task tree so that existing task/environment
files remain untouched. Scripts under ``park_fsm_isolated/scripts`` add this package to ``sys.path`` at runtime.
"""

from .commands.park_fsm_waypoint_pose_command import ParkFsmWaypointPoseCommandCfg  # noqa: F401

