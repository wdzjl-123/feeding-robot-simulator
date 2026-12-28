#!/usr/bin/env python
"""
Train RM65 feed task with a DreamerV3/TWISTER-style world-model RL loop.

Example:
  ./isaaclab.sh -p scripts/train_feed_rm65_world_model.py \
    --task Isaac-Feed-RM65-Waypoint-v0 \
    --agent-cfg isaaclab_tasks.manager_based.manipulation.feed.config.rm65.agents.world_model_cfg:RM65WorldModelRunnerCfg \
    --headless --num-envs 4096 --max-iters 1500 --seed 42 --run-name rm65_wm_seed42
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from datetime import datetime
from pathlib import Path

# Ensure local source packages are importable when running via kit python.
ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
pkg_roots = ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl")
isolated_paths: list[Path] = []
repo_paths: list[Path] = []
for pkg in pkg_roots:
    path = ROOT / "source" / pkg
    if path.exists():
        isolated_paths.append(path)
    path = REPO_ROOT / "source" / pkg
    if path.exists():
        repo_paths.append(path)
paths = isolated_paths + repo_paths
for path in reversed(paths):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

def _ensure_isaaclab_importable() -> None:
    if importlib.util.find_spec("isaaclab.app") is not None:
        return
    for key in list(sys.modules):
        if key == "isaaclab" or key.startswith("isaaclab."):
            del sys.modules[key]
    for pkg in pkg_roots:
        for base in (ROOT, REPO_ROOT):
            path = base / "source" / pkg
            if path.exists() and str(path) not in sys.path:
                sys.path.insert(0, str(path))
    if importlib.util.find_spec("isaaclab.app") is None:
        raise ModuleNotFoundError(
            "isaaclab.app not found. Ensure repo 'source/isaaclab' is on PYTHONPATH or run via isaaclab.sh."
        )


_ensure_isaaclab_importable()

from isaaclab.app import AppLauncher


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train RM65 feed task with world-model RL")
    parser.add_argument("--num-envs", type=int, default=4096, help="Number of parallel environments")
    parser.add_argument("--device", type=str, default="cuda:0", help="Simulation / RL device")
    parser.add_argument("--max-iters", type=int, default=1500, help="Training iterations")
    parser.add_argument("--task", type=str, default="Isaac-Feed-RM65-Waypoint-v0", help="Gym task name to train")
    parser.add_argument(
        "--agent-cfg",
        type=str,
        default="isaaclab_tasks.manager_based.manipulation.feed.config.rm65.agents.world_model_cfg:RM65WorldModelRunnerCfg",
        help="World-model runner cfg entrypoint (e.g. ...:RM65WorldModelRunnerCfg)",
    )
    parser.add_argument("--algo", type=str, default=None, help="Override cfg algo (dreamerv3 or twister)")
    parser.add_argument("--headless", action="store_true", help="Run without viewer (faster)")
    parser.add_argument("--seed", type=int, default=None, help="Environment / RL seed")
    parser.add_argument("--run-name", type=str, default=None, help="Optional run name suffix for log dir")
    parser.add_argument(
        "--render-interval",
        type=int,
        default=1,
        help="Render every N sim steps (only used when not headless)",
    )
    return parser.parse_args()


def _extract_obs(obs_dict: object, obs_key: str) -> object:
    if isinstance(obs_dict, dict):
        if obs_key in obs_dict:
            return obs_dict[obs_key]
        return next(iter(obs_dict.values()))
    if hasattr(obs_dict, "get"):
        if obs_key in obs_dict:
            return obs_dict.get(obs_key)
        keys = list(obs_dict.keys())
        return obs_dict.get(keys[0])
    return obs_dict


def main() -> None:
    args = parse_args()

    app = AppLauncher(headless=args.headless, enable_cameras=False).app

    import gymnasium as gym
    import isaaclab_tasks  # ensure task registration
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
    import importlib
    import torch
    from isaaclab_rl.world_model import WorldModelTrainer

    task = args.task
    module_path, class_name = args.agent_cfg.split(":")
    runner_cfg_cls = getattr(importlib.import_module(module_path), class_name)
    cfg = runner_cfg_cls()
    if args.algo is not None:
        cfg.algo = args.algo
        cfg.model_type = "transformer" if args.algo.lower() == "twister" else cfg.model_type

    env_cfg = parse_env_cfg(task, device=args.device, num_envs=args.num_envs)
    if args.seed is not None:
        env_cfg.seed = args.seed
    desired_render = args.render_interval if not args.headless else env_cfg.decimation
    env_cfg.sim.render_interval = max(desired_render, env_cfg.decimation)

    env = gym.make(task, cfg=env_cfg)

    obs_dict, _ = env.reset()
    obs = _extract_obs(obs_dict, getattr(cfg, "obs_key", "policy"))
    obs = obs.to(args.device)

    if hasattr(env.unwrapped, "action_manager"):
        action_dim = env.unwrapped.action_manager.total_action_dim
    else:
        action_dim = gym.spaces.flatdim(env.unwrapped.single_action_space)

    trainer = WorldModelTrainer(cfg, obs_dim=obs.shape[-1], action_dim=action_dim, num_envs=args.num_envs, device=args.device)
    trainer.reset(obs)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_suffix = args.run_name or (f"seed{args.seed}" if args.seed is not None else "")
    run_dir_name = f"{timestamp}_{run_suffix}" if run_suffix else timestamp
    log_dir = ROOT / "logs" / "world_model" / "rm65_feed" / run_dir_name
    log_dir.mkdir(parents=True, exist_ok=True)

    run_meta = {
        "task": task,
        "num_envs": args.num_envs,
        "max_iters": args.max_iters,
        "seed": args.seed,
        "device": args.device,
        "render_interval": env_cfg.sim.render_interval,
        "timestamp": timestamp,
        "run_name": run_suffix or "",
        "command": " ".join(sys.argv),
        "usd_path": env_cfg.scene.robot.spawn.usd_path,
        "agent_cfg": args.agent_cfg,
        "algo": cfg.algo,
    }
    (log_dir / "run_meta.json").write_text(json.dumps(run_meta, indent=2))

    class _Tee:
        def __init__(self, *streams):
            self.streams = streams

        def write(self, data):
            for s in self.streams:
                s.write(data)
            return len(data)

        def flush(self):
            for s in self.streams:
                s.flush()

    log_file = open(log_dir / "train_log.txt", "a", buffering=1)
    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    sys.stdout = _Tee(sys.stdout, log_file)
    sys.stderr = _Tee(sys.stderr, log_file)

    debug = os.getenv("RM65_WM_DEBUG", "0") == "1"

    print(
        f"[WM] start max_iters={args.max_iters} steps_per_iter={cfg.steps_per_iter} "
        f"updates_per_iter={cfg.updates_per_iter} log_every={cfg.log_every}",
        flush=True,
    )
    if debug:
        print("[WM][DBG] setup complete; entering main loop soon", flush=True)

    episode_start = torch.ones(args.num_envs, device=args.device, dtype=torch.bool)
    checkpoint_dir = log_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    env_log_accum: dict[str, float] = {}
    env_log_count: dict[str, int] = {}

    try:
        if debug:
            print("[WM][DBG] entering training loop", flush=True)
        for it in range(args.max_iters):
            if debug and it == 0:
                print("[WM][DBG] iter=0 begin", flush=True)
            for _ in range(cfg.steps_per_iter):
                with torch.no_grad():
                    action = trainer.act()
                    obs_dict_next, reward, terminated, truncated, info = env.step(action)
                done = (terminated | truncated)
                obs_next = _extract_obs(obs_dict_next, getattr(cfg, "obs_key", "policy")).to(args.device)
                trainer.observe_transition(obs, action, reward, done, obs_next, episode_start)
                obs = obs_next
                episode_start = done
                if bool(done.any().item()) and isinstance(info, dict):
                    log_info = info.get("log", {})
                    if isinstance(log_info, dict) and log_info:
                        for key, value in log_info.items():
                            try:
                                val = float(value)
                            except (TypeError, ValueError):
                                continue
                            env_log_accum[key] = env_log_accum.get(key, 0.0) + val
                            env_log_count[key] = env_log_count.get(key, 0) + 1

            metrics = None
            if trainer.ready():
                for _ in range(cfg.updates_per_iter):
                    metrics = trainer.train_step()

            if it % cfg.log_every == 0:
                if metrics is None:
                    print(f"[WM] iter={it} env_steps={trainer.total_env_steps} warmup=True", flush=True)
                else:
                    print(
                        "[WM] iter={it} env_steps={steps} model={model:.4f} obs={obs:.4f} "
                        "rew={rew:.4f} kl={kl:.4f} cpc={cpc:.4f} actor={actor:.4f} value={value:.4f} ent={ent:.4f}".format(
                            it=it,
                            steps=trainer.total_env_steps,
                            model=metrics.model_loss,
                            obs=metrics.obs_loss,
                            rew=metrics.reward_loss,
                            kl=metrics.kl_loss,
                            cpc=metrics.cpc_loss,
                            actor=metrics.actor_loss,
                            value=metrics.value_loss,
                            ent=metrics.entropy,
                        ),
                        flush=True,
                    )
                if env_log_count:
                    for key in sorted(env_log_accum):
                        avg = env_log_accum[key] / max(env_log_count.get(key, 1), 1)
                        print(f"{key}: {avg:.4f}", flush=True)
                    env_log_accum.clear()
                    env_log_count.clear()

            if it % cfg.save_interval == 0:
                checkpoint = {
                    "iter": it,
                    "cfg": cfg.to_dict() if hasattr(cfg, "to_dict") else cfg,
                    "world_model": trainer.world_model.state_dict(),
                    "actor": trainer.actor.state_dict(),
                    "value": trainer.value.state_dict(),
                }
                torch.save(checkpoint, checkpoint_dir / f"wm_iter_{it:05d}.pt")

        if not args.headless:
            print("Training finished. Viewer will remain open; press Ctrl+C to exit.")
            while app.is_running():
                app.update()
    except BaseException as exc:
        import traceback

        print(f"[WM] exception: {type(exc).__name__}: {exc}", flush=True)
        traceback.print_exc()
        raise
    finally:
        sys.stdout = orig_stdout
        sys.stderr = orig_stderr
        log_file.close()
        env.close()
        app.close()


if __name__ == "__main__":
    main()
