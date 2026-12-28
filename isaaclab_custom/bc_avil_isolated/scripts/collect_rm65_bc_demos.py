#!/usr/bin/env python
"""
Collect demonstrations for Baseline 3 (BC imitation learning).

Teacher:
  - Differential-IK tracks the env's ee_pose command term.
  - Converts desired joint positions to RelativeJointPositionAction raw actions (same as PPO action type).

Supports multiple scenarios via JSON env-var overrides:
  bc_avil_isolated/scenarios/*.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

# Ensure isolated + repo source packages are importable when running via kit python.
ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent

# isolated additions
ISOLATED_PKGS = ("isaaclab_bc_avil",)
for pkg_root in ISOLATED_PKGS:
    path = ROOT / "source" / pkg_root
    if path.exists():
        sys.path.insert(0, str(path))

# repo packages
SOURCE_DIR = REPO_ROOT / "source"
for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
    path = SOURCE_DIR / pkg_root
    if path.exists():
        sys.path.insert(0, str(path))

from isaaclab.app import AppLauncher

from isaaclab_bc_avil.scenario import apply_env_overrides, apply_spoon_offset_noise, load_scenario
from isaaclab_bc_avil.teacher import IkJointDeltaTeacher


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect BC demonstrations for RM65 feeding/scooping.")
    parser.add_argument("--task", type=str, default="Isaac-Feed-RM65-Waypoint-PPO-v0")
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--render-interval", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument(
        "--scenario",
        type=str,
        action="append",
        default=[],
        help="Scenario JSON path (repeatable). If omitted, runs with current env vars.",
    )
    parser.add_argument("--episodes-per-scenario", type=int, default=50)
    parser.add_argument(
        "--log-every-episodes",
        type=int,
        default=10,
        help="Progress log frequency in completed episodes (across all envs).",
    )

    parser.add_argument(
        "--cmd-term",
        type=str,
        default="builtin",
        choices=("builtin", "park_fsm", "traj_improve"),
        help="Which waypoint command term to use for the teacher rollouts.",
    )
    parser.add_argument("--action-clip", type=float, default=1.0, help="Clamp teacher raw actions to [-clip, +clip].")
    parser.add_argument("--output", type=str, required=True, help="Output dataset .npz")
    parser.add_argument(
        "--save-intermediate",
        action="store_true",
        help="Write the output dataset after each scenario (and on Ctrl+C) to avoid losing progress.",
    )
    return parser.parse_args()


def _stack_and_save(path: Path, *, records: list[dict], meta: dict) -> None:
    obs = np.concatenate([r["obs"] for r in records], axis=0)
    actions = np.concatenate([r["actions"] for r in records], axis=0)
    dones = np.concatenate([r["dones"] for r in records], axis=0)
    scenario_id = np.concatenate([r["scenario_id"] for r in records], axis=0)
    payload = {
        "obs": obs.astype(np.float32, copy=False),
        "actions": actions.astype(np.float32, copy=False),
        "dones": dones.astype(np.uint8, copy=False),
        "scenario_id": scenario_id.astype(np.int32, copy=False),
        "meta_json": np.asarray([json.dumps(meta)], dtype=object),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(path), **payload)


def _build_env(task: str, *, device: str, num_envs: int, headless: bool, render_interval: int, cmd_term: str):
    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    env_cfg = parse_env_cfg(task, device=device, num_envs=num_envs)

    # Optional: swap the command term class (keep PPO action space).
    if cmd_term != "builtin":
        base_cmd_cfg = env_cfg.commands.ee_pose
        cfg_kwargs = dict(getattr(base_cmd_cfg, "__dict__", {}))
        cfg_kwargs.pop("class_type", None)
        if cmd_term == "park_fsm":
            # Import from Baseline 1 isolated package.
            sys.path.insert(0, str((REPO_ROOT / "park_fsm_isolated" / "source" / "isaaclab_park_fsm").resolve()))
            from isaaclab_park_fsm.commands.park_fsm_waypoint_pose_command import ParkFsmWaypointPoseCommandCfg

            new_cfg = ParkFsmWaypointPoseCommandCfg(**cfg_kwargs)
            new_cfg.lock_waypoint_idx = cfg_kwargs.get("lock_waypoint_idx", 1)
            new_cfg.fsm_particle_gate_enable = False  # scoop-only by default
            env_cfg.commands.ee_pose = new_cfg
        elif cmd_term == "traj_improve":
            sys.path.insert(0, str((REPO_ROOT / "traj_improve_isolated" / "source" / "isaaclab_traj_improve").resolve()))
            from isaaclab_traj_improve.commands.traj_improve_waypoint_pose_command import TrajImprovWaypointPoseCommandCfg

            new_cfg = TrajImprovWaypointPoseCommandCfg(**cfg_kwargs)
            new_cfg.lock_waypoint_idx = cfg_kwargs.get("lock_waypoint_idx", 1)
            env_cfg.commands.ee_pose = new_cfg

    desired_render = render_interval if not headless else env_cfg.decimation
    env_cfg.sim.render_interval = max(int(desired_render), int(env_cfg.decimation))

    env = gym.make(task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env)
    return env


def main() -> None:
    args = parse_args()

    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))

    # Launch app early so omni.* extensions are available for downstream imports.
    app = AppLauncher(headless=args.headless, enable_cameras=False).app

    scenario_paths = list(args.scenario)
    scenarios = [load_scenario(p) for p in scenario_paths] if scenario_paths else []
    if not scenarios:
        scenarios = []

    records: list[dict] = []
    scenario_meta: list[dict] = []
    out_path = Path(args.output)

    try:
        if not scenarios:
            scenarios_to_run = [(None, "default")]
        else:
            scenarios_to_run = [(s, s.name) for s in scenarios]

        prev_keys: set[str] = set()
        for scenario_idx, (scenario, scenario_name) in enumerate(scenarios_to_run):
            # Apply env-var overrides (clear previous scenario keys to avoid leakage).
            if scenario is not None:
                for k in prev_keys - set(scenario.env.keys()):
                    os.environ.pop(k, None)
                apply_env_overrides(scenario.env)
                prev_keys = set(scenario.env.keys())
                scenario_meta.append({"name": scenario.name, "env": dict(scenario.env)})
            else:
                scenario_meta.append({"name": scenario_name, "env": {}})

            env = _build_env(
                args.task,
                device=args.device,
                num_envs=int(args.num_envs),
                headless=bool(args.headless),
                render_interval=int(args.render_interval),
                cmd_term=str(args.cmd_term),
            )
            uenv = env.unwrapped
            cmd_term = uenv.command_manager.get_term("ee_pose")
            if scenario is not None:
                apply_spoon_offset_noise(
                    cmd_term, pos=scenario.spoon_offset_pos, yaw_deg=scenario.spoon_offset_yaw_deg
                )

            # Resolve action scale (RelativeJointPositionAction)
            act_scale = getattr(getattr(uenv.cfg, "actions", None), "arm_action", None)
            scale_val = float(getattr(act_scale, "scale", 0.03)) if act_scale is not None else 0.03

            teacher = IkJointDeltaTeacher(
                uenv=uenv,
                cmd_term=cmd_term,
                joint_names=["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
                action_scale=scale_val,
                action_clip=float(args.action_clip),
            )

            obs_td, _ = env.reset()
            obs = obs_td["policy"]

            ep_done = 0
            log_every = int(max(1, args.log_every_episodes))
            next_log = log_every
            obs_buf: list[np.ndarray] = []
            act_buf: list[np.ndarray] = []
            done_buf: list[np.ndarray] = []
            scen_buf: list[np.ndarray] = []

            t0 = time.time()
            while ep_done < int(args.episodes_per_scenario):
                act = teacher.compute_actions()
                obs_buf.append(obs.detach().cpu().numpy())
                act_buf.append(act.detach().cpu().numpy())

                obs_td, _, dones, _ = env.step(act)
                obs = obs_td["policy"]

                done_np = dones.detach().cpu().numpy().astype(np.uint8, copy=False)
                done_buf.append(done_np.reshape(-1, 1))
                scen_buf.append(np.full((done_np.shape[0], 1), int(scenario_idx), dtype=np.int32))

                ep_done += int(dones.sum().item())
                if ep_done >= next_log:
                    dt = time.time() - t0
                    print(
                        f"[COLLECT] scenario={scenario_name} ({scenario_idx}) "
                        f"episodes={ep_done}/{int(args.episodes_per_scenario)} "
                        f"samples={len(obs_buf) * int(args.num_envs)} time={dt:.1f}s",
                        flush=True,
                    )
                    # Advance the next logging threshold (handles vectorized jumps, e.g. +num_envs per time-out).
                    while next_log <= ep_done:
                        next_log += log_every

            env.close()

            records.append(
                {
                    "obs": np.concatenate(obs_buf, axis=0),
                    "actions": np.concatenate(act_buf, axis=0),
                    "dones": np.concatenate(done_buf, axis=0),
                    "scenario_id": np.concatenate(scen_buf, axis=0),
                }
            )

            if args.save_intermediate:
                meta = {
                    "baseline_name": "Imitation learning baseline (AVIL-inspired, observation-aligned)",
                    "task": str(args.task),
                    "num_envs": int(args.num_envs),
                    "episodes_per_scenario": int(args.episodes_per_scenario),
                    "cmd_term": str(args.cmd_term),
                    "action_clip": float(args.action_clip),
                    "scenarios": scenario_meta,
                    "seed": int(args.seed),
                    "partial": True,
                }
                _stack_and_save(out_path, records=records, meta=meta)
                print(f"[INFO] Wrote intermediate dataset: {out_path}", flush=True)

        # Save dataset
        meta = {
            "baseline_name": "Imitation learning baseline (AVIL-inspired, observation-aligned)",
            "task": str(args.task),
            "num_envs": int(args.num_envs),
            "episodes_per_scenario": int(args.episodes_per_scenario),
            "cmd_term": str(args.cmd_term),
            "action_clip": float(args.action_clip),
            "scenarios": scenario_meta,
            "seed": int(args.seed),
        }
        _stack_and_save(out_path, records=records, meta=meta)
        print(f"[INFO] Wrote dataset: {out_path}", flush=True)

    except KeyboardInterrupt:
        if records:
            meta = {
                "baseline_name": "Imitation learning baseline (AVIL-inspired, observation-aligned)",
                "task": str(args.task),
                "num_envs": int(args.num_envs),
                "episodes_per_scenario": int(args.episodes_per_scenario),
                "cmd_term": str(args.cmd_term),
                "action_clip": float(args.action_clip),
                "scenarios": scenario_meta,
                "seed": int(args.seed),
                "partial": True,
            }
            _stack_and_save(out_path, records=records, meta=meta)
            print(f"[WARN] Interrupted; wrote partial dataset: {out_path}", flush=True)
        raise

    finally:
        app.close()


if __name__ == "__main__":
    main()
