# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""RM65-6F feed task configurations."""

import gymnasium as gym

from . import agents  # noqa: F401
from . import ppo  # noqa: F401


# -----------------------------------------------------------------------------
# Gym task registration
# -----------------------------------------------------------------------------

gym.register(
    id="Isaac-Feed-RM65-Waypoint-v0",
    entry_point="isaaclab_tasks.manager_based.manipulation.feed.feed_env_waypoint:RM65ReachWaypointEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaaclab_tasks.manager_based.manipulation.feed.config.rm65.joint_pos_env_cfg:RM65WaypointEnvCfg",
    },
)
