# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class RM65ReachPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 64
    max_iterations = 1500
    save_interval = 50
    experiment_name = "rm65_feed"
    run_name = ""
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.1,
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
        entropy_coef=0.005,
        num_learning_epochs=4,
        # increase minibatches to keep per-batch size reasonable at high num_envs (16k+)
        num_mini_batches=32,
        learning_rate=2.5e-4,
        # lock LR to fixed to prevent adaptive overshoot
        schedule="fixed",
        gamma=0.99,
        lam=0.95,
        desired_kl=None,
        max_grad_norm=0.5,
        # be conservative with critic explosions
        use_clipped_value_loss=True,
    )
