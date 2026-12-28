import gymnasium as gym

# Register waypoint-based variant
gym.register(
    id="Isaac-Feed-MyCobot-Waypoint-v0",
    entry_point="isaaclab_tasks.manager_based.manipulation.feed.feed_env_waypoint:MyCobotReachWaypointEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaaclab_tasks.manager_based.manipulation.feed.config.mycobot.joint_pos_env_cfg:MyCobotReachEnvCfg",
    },
)
