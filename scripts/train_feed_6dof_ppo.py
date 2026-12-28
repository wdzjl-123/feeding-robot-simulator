"""最小 PPO 训练脚本（RSL-RL）用于 Isaac-Feed-6DoFArm-v0。

用法示例：
    python scripts/train_feed_6dof_ppo.py --headless 1 --num_envs 128 --log_dir logs/feed_6dof
"""

import argparse
import os

from isaaclab.app import AppLauncher
from isaaclab_tasks.manager_based.manipulation.feed_6dof.feed_6dof_env_cfg import Feed6DoFEnvCfg
from isaaclab_tasks.manager_based.manipulation.feed_6dof.feed_6dof_env import Feed6DoFEnv
from isaaclab_tasks.manager_based.manipulation.feed_6dof.agents.rsl_rl_ppo_cfg import Feed6DoFPPOCfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", type=int, default=1, help="1 表示无界面训练，0 表示开启 GUI")
    parser.add_argument("--num_envs", type=int, default=64, help="并行环境数量")
    parser.add_argument("--max_iterations", type=int, default=None, help="覆盖默认训练轮数")
    parser.add_argument("--log_dir", type=str, default="logs/feed_6dof", help="日志与模型保存目录")
    return parser.parse_args()


def main():
    args = parse_args()

    app_launcher = AppLauncher(headless=bool(args.headless))
    simulation_app = app_launcher.app

    # 环境配置
    env_cfg = Feed6DoFEnvCfg()
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.viewer.eye = (2.0, 0.0, 1.5)
    env_cfg.viewer.lookat = (0.6, 0.0, 0.7)

    env = Feed6DoFEnv(env_cfg, render_mode=None if args.headless else "human")
    vec_env = RslRlVecEnvWrapper(env, clip_actions=1.0)

    # PPO 配置
    agent_cfg = Feed6DoFPPOCfg()
    if args.max_iterations is not None:
        agent_cfg.max_iterations = args.max_iterations

    log_dir = os.path.abspath(args.log_dir)
    runner = OnPolicyRunner(vec_env, agent_cfg.to_dict(), log_dir=log_dir, device=env.device)

    print(f"[INFO] 开始训练，envs={env_cfg.scene.num_envs}, log_dir={log_dir}")
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)

    simulation_app.close()


if __name__ == "__main__":
    main()

