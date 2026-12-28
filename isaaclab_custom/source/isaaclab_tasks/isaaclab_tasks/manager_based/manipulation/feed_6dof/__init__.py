# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
自适应舀取与送嘴任务（六自由度机械臂，带勺子）。
"""

import gymnasium as gym

from . import agents

gym.register(
    id="Isaac-Feed-6DoFArm-v0",
    entry_point=f"{__name__}.feed_6dof_env:Feed6DoFEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.feed_6dof_env_cfg:Feed6DoFEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Feed6DoFPPOCfg",
    },
)

