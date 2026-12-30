# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

import os

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except Exception:
        return float(default)


def _env_int(name: str, default: int) -> int:
    try:
        return int(float(os.getenv(name, str(default))))
    except Exception:
        return int(default)


@configclass
class RM65ReachPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 64
    max_iterations = 1500
    save_interval = 50
    experiment_name = "rm65_feed"
    run_name = ""
    policy = RslRlPpoActorCriticCfg(
        # Tunable via env var for faster exploration (e.g. RM65_PPO_INIT_NOISE_STD=0.6).
        init_noise_std=_env_float("RM65_PPO_INIT_NOISE_STD", 0.1),
        noise_std_type="log",
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[128, 128],
        critic_hidden_dims=[128, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=0.3,
        clip_param=0.2,
        # Tunable exploration pressure (e.g. RM65_PPO_ENTROPY_COEF=0.01).
        entropy_coef=_env_float("RM65_PPO_ENTROPY_COEF", 0.005),
        num_learning_epochs=_env_int("RM65_PPO_EPOCHS", 4),
        # increase minibatches to keep per-batch size reasonable at high num_envs (16k+)
        num_mini_batches=_env_int("RM65_PPO_MINIBATCHES", 32),
        learning_rate=_env_float("RM65_PPO_LR", 2.5e-4),
        # lock LR to fixed to prevent adaptive overshoot
        schedule="fixed",
        gamma=0.99,
        lam=0.95,
        desired_kl=None,
        max_grad_norm=0.5,
        # be conservative with critic explosions
        use_clipped_value_loss=True,
    )


@configclass
class RM65RigidFoodPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """PPO runner tuned for multi-grain rigid-food feeding with 16-128 parallel envs."""

    num_steps_per_env = 64
    max_iterations = 500
    save_interval = 25
    experiment_name = "rm65_feed_rigid"
    run_name = ""
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=_env_float("RM65_PPO_INIT_NOISE_STD", 0.35),
        noise_std_type=os.getenv("RM65_PPO_NOISE_STD_TYPE", "log").strip() or "log",
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[256, 256],
        critic_hidden_dims=[256, 256],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=0.5,
        clip_param=0.2,
        entropy_coef=_env_float("RM65_PPO_ENTROPY_COEF", 0.005),
        num_learning_epochs=_env_int("RM65_PPO_EPOCHS", 5),
        num_mini_batches=_env_int("RM65_PPO_MINIBATCHES", 4),
        learning_rate=_env_float("RM65_PPO_LR", 3.0e-4),
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        use_clipped_value_loss=True,
    )
