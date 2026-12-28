# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""PPO-specific RM65 feed task configurations."""

import gymnasium as gym

from . import agents  # noqa: F401


gym.register(
    id="Isaac-Feed-RM65-Waypoint-PPO-v0",
    entry_point="isaaclab_tasks.manager_based.manipulation.feed.feed_env_waypoint:RM65ReachWaypointEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo.joint_pos_env_cfg:RM65WaypointEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RM65ReachPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Feed-RM65-Waypoint-RigidFood-PPO-v0",
    entry_point="isaaclab_tasks.manager_based.manipulation.feed.feed_env_waypoint:RM65ReachWaypointEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            "isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo.rigid_food_env_cfg:"
            "RM65WaypointRigidFoodEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RM65RigidFoodPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Feed-RM65-Waypoint-RigidFood-PPO-IK-Residual-v0",
    entry_point="isaaclab_tasks.manager_based.manipulation.feed.feed_env_waypoint:RM65ReachWaypointEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            "isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo.rigid_food_env_cfg:"
            "RM65WaypointRigidFoodIKResidualEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RM65RigidFoodPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Feed-RM65-SideMount-RigidFood-PPO-IK-Residual-v0",
    entry_point="isaaclab_tasks.manager_based.manipulation.feed.feed_env_waypoint:RM65ReachWaypointEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            "isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo.sidemount_rigid_food_env_cfg:"
            "RM65SideMountRigidFoodIKResidualEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RM65RigidFoodPPORunnerCfg",
    },
)


# -----------------------------------------------------------------------------
# Evaluation-only task variants
# -----------------------------------------------------------------------------

gym.register(
    id="Isaac-Feed-RM65-Waypoint-PPO-ContactEval-v0",
    entry_point="isaaclab_tasks.manager_based.manipulation.feed.feed_env_waypoint:RM65ReachWaypointEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            "isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo.contact_eval_env_cfg:"
            "RM65WaypointContactEvalEnvCfg"
        ),
    },
)

gym.register(
    id="Isaac-Feed-RM65-Waypoint-PPO-IK-v0",
    entry_point="isaaclab_tasks.manager_based.manipulation.feed.feed_env_waypoint:RM65ReachWaypointEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo.joint_pos_env_cfg:RM65WaypointIKEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RM65ReachPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Feed-RM65-Waypoint-PPO-IK-Residual-v0",
    entry_point="isaaclab_tasks.manager_based.manipulation.feed.feed_env_waypoint:RM65ReachWaypointEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo.joint_pos_env_cfg:RM65WaypointIKResidualEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RM65ReachPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Feed-RM65-Waypoint-PPO-IK-Residual-ContactEval-v0",
    entry_point="isaaclab_tasks.manager_based.manipulation.feed.feed_env_waypoint:RM65ReachWaypointEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            "isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo.contact_eval_env_cfg:"
            "RM65WaypointIKResidualContactEvalEnvCfg"
        ),
    },
)

gym.register(
    id="Isaac-Feed-RM65-Waypoint-PPO-IK-Residual-ScoopContactEval-v0",
    entry_point="isaaclab_tasks.manager_based.manipulation.feed.feed_env_waypoint:RM65ReachWaypointEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            "isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo.scoop_contact_eval_env_cfg:"
            "RM65WaypointIKResidualScoopContactEvalEnvCfg"
        ),
    },
)
