"""TDD unit tests for RM65 rigid-food RL environment and reward fixes."""

from __future__ import annotations

import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

ISAACLAB_ROOT = Path(__file__).resolve().parents[2]
SOURCE_DIR = ISAACLAB_ROOT / "source"
for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
    path = SOURCE_DIR / pkg_root
    if path.exists() and str(path) not in sys.path:
        sys.path.insert(0, str(path))

_APP_LAUNCHER = None


def setUpModule():
    global _APP_LAUNCHER
    from isaaclab.app import AppLauncher

    _APP_LAUNCHER = AppLauncher(headless=True, enable_cameras=False)


def tearDownModule():
    global _APP_LAUNCHER
    if _APP_LAUNCHER is not None:
        _APP_LAUNCHER.app.close()
        _APP_LAUNCHER = None


class _DummyBodyData:
    def __init__(self, pos_w: torch.Tensor, quat_w: torch.Tensor):
        self.body_pos_w = pos_w
        self.body_quat_w = quat_w


class _DummyRobot:
    def __init__(self, pos_w: torch.Tensor, quat_w: torch.Tensor):
        self.data = _DummyBodyData(pos_w, quat_w)

    def find_bodies(self, name: str):
        return ([0], [name])


class _DummyFoodData:
    def __init__(self, object_pos_w: torch.Tensor):
        self.object_pos_w = object_pos_w
        num_envs, num_objs, _ = object_pos_w.shape
        self.default_object_state = torch.zeros((num_envs, num_objs, 13), dtype=object_pos_w.dtype)
        self.default_object_state[..., 3] = 1.0


class _DummyFood:
    def __init__(self, object_pos_w: torch.Tensor):
        self.data = _DummyFoodData(object_pos_w)
        self.num_objects = int(object_pos_w.shape[1])

    def write_object_state_to_sim(self, state: torch.Tensor, env_ids=None):
        if env_ids is None:
            self.data.object_pos_w = state[..., :3].clone()
        else:
            self.data.object_pos_w[env_ids] = state[..., :3].clone()

    def reset(self, env_ids=None):
        pass


class _DummyBowl:
    def __init__(self, pos_w: torch.Tensor, quat_w: torch.Tensor):
        self.data = types.SimpleNamespace(root_pos_w=pos_w, root_quat_w=quat_w)


class _DummyCmdTerm:
    def __init__(self, num_envs: int, device: str = "cpu"):
        self.metrics = {
            "waypoint_idx": torch.ones(num_envs, device=device, dtype=torch.float32),
            "scoop_sweep_prog_raw_max": torch.ones(num_envs, device=device, dtype=torch.float32),
            "final_reached": torch.zeros(num_envs, device=device, dtype=torch.float32),
        }


class _DummyCmdManager:
    def __init__(self, term: _DummyCmdTerm):
        self._term = term

    def get_term(self, name: str):
        return self._term


class _DummyEnv:
    def __init__(
        self,
        *,
        num_envs: int,
        food_pos_w: torch.Tensor,
        tool_pos_w: torch.Tensor | None = None,
        tool_quat_w: torch.Tensor | None = None,
        bowl_pos_w: torch.Tensor | None = None,
    ):
        self.num_envs = int(num_envs)
        self.device = "cpu"
        self.common_step_counter = 1
        if tool_pos_w is None:
            tool_pos_w = torch.zeros((num_envs, 1, 3), dtype=torch.float32)
        if tool_quat_w is None:
            tool_quat_w = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]], dtype=torch.float32).repeat(num_envs, 1, 1)
        if bowl_pos_w is None:
            bowl_pos_w = torch.zeros((num_envs, 3), dtype=torch.float32)
        bowl_quat_w = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32).repeat(num_envs, 1)
        self.scene = {
            "robot": _DummyRobot(tool_pos_w, tool_quat_w),
            "food_rigid": _DummyFood(food_pos_w),
            "bowl": _DummyBowl(bowl_pos_w, bowl_quat_w),
        }
        self._cmd_term = _DummyCmdTerm(num_envs, device=self.device)
        self.command_manager = _DummyCmdManager(self._cmd_term)


def _find_sdf_interior_point(sdf_path: Path) -> tuple[float, float, float]:
    data = np.load(sdf_path)
    grid = data["sdf"] if "sdf" in data else data[list(data.keys())[0]]
    origin = data["origin"].astype(np.float64).reshape(3)
    voxel = data["voxel_size"].astype(np.float64).reshape(3)
    idx = np.unravel_index(int(np.argmin(grid)), grid.shape)
    pt = origin + np.asarray(idx, dtype=np.float64) * voxel
    return (float(pt[0]), float(pt[1]), float(pt[2]))


class TestRM65RigidFoodLogic(unittest.TestCase):
    """Pure PyTorch unit tests for rigid_food rewards, observations, and cavity SDF."""

    def test_cavity_sdf_counting_uses_calibrated_offset(self):
        from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo.rigid_food import (
            rigid_food_in_spoon_ratio,
        )

        sdf_path = ISAACLAB_ROOT / "source/isaaclab_assets/data/props/spoon_ladle/spoon_cavity_sdf_r128.npz"
        self.assertTrue(sdf_path.is_file(), f"Missing SDF file: {sdf_path}")
        interior_sdf = _find_sdf_interior_point(sdf_path)
        offset = (0.019, -0.011, -0.029)
        inside_tool_pt = (
            interior_sdf[0] + offset[0],
            interior_sdf[1] + offset[1],
            interior_sdf[2] + offset[2],
        )
        outside_tool_pt = (0.25, 0.25, 0.25)

        food_pos = torch.tensor([[inside_tool_pt, outside_tool_pt]], dtype=torch.float32)
        env = _DummyEnv(num_envs=1, food_pos_w=food_pos)
        sdf_box = {
            "mode": "cavity_sdf",
            "sdf_path": str(sdf_path),
            "strict": True,
            "threshold_start": 0.0,
            "threshold_end": 0.0,
            "threshold_ramp_steps": 0,
            "threshold_margin": 0.0,
            "fill_value": 1.0,
            "offset": offset,
            "rot_wxyz": (1.0, 0.0, 0.0, 0.0),
        }

        ratio = rigid_food_in_spoon_ratio(env, spoon_box=sdf_box)
        self.assertAlmostEqual(float(ratio[0].item()), 0.5, places=5)

    def test_capture_reward_uses_high_water_mark_no_oscillation_hacking(self):
        from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo.rigid_food import (
            rigid_food_capture_delta_reward,
        )

        # 10 grains; simple AABB centered at origin
        spoon_box = (-0.02, 0.02, 0.02, -0.02, 0.02)
        in_pt = [0.0, 0.0, 0.0]
        out_pt = [0.5, 0.5, 0.5]

        def _make_pts(n_in: int) -> torch.Tensor:
            pts = [in_pt] * n_in + [out_pt] * (10 - n_in)
            return torch.tensor([pts], dtype=torch.float32)

        env = _DummyEnv(num_envs=1, food_pos_w=_make_pts(0))

        # Step 1: 0 -> 2 grains enter (ratio 0.2) => reward +0.2
        env.common_step_counter = 1
        env.scene["food_rigid"].data.object_pos_w = _make_pts(2)
        r1 = rigid_food_capture_delta_reward(
            env,
            command_name="ee_pose",
            bowl_name="bowl",
            rim_height=0.085,
            lift_margin=0.01,
            lift_band=0.03,
            spoon_box=spoon_box,
        )
        self.assertAlmostEqual(float(r1[0].item()), 0.2, places=5)

        # Step 2: grains drop out (2 -> 0) => reward 0.0
        env.common_step_counter = 2
        env.scene["food_rigid"].data.object_pos_w = _make_pts(0)
        r2 = rigid_food_capture_delta_reward(
            env,
            command_name="ee_pose",
            bowl_name="bowl",
            rim_height=0.085,
            lift_margin=0.01,
            lift_band=0.03,
            spoon_box=spoon_box,
        )
        self.assertAlmostEqual(float(r2[0].item()), 0.0, places=5)

        # Step 3: grains re-enter to same count (0 -> 2) => MUST be 0.0 (already rewarded up to peak 0.2!)
        env.common_step_counter = 3
        env.scene["food_rigid"].data.object_pos_w = _make_pts(2)
        r3 = rigid_food_capture_delta_reward(
            env,
            command_name="ee_pose",
            bowl_name="bowl",
            rim_height=0.085,
            lift_margin=0.01,
            lift_band=0.03,
            spoon_box=spoon_box,
        )
        self.assertAlmostEqual(float(r3[0].item()), 0.0, places=5)

        # Step 4: new high-water mark (2 -> 3, ratio 0.3) => reward +0.1
        env.common_step_counter = 4
        env.scene["food_rigid"].data.object_pos_w = _make_pts(3)
        r4 = rigid_food_capture_delta_reward(
            env,
            command_name="ee_pose",
            bowl_name="bowl",
            rim_height=0.085,
            lift_margin=0.01,
            lift_band=0.03,
            spoon_box=spoon_box,
        )
        self.assertAlmostEqual(float(r4[0].item()), 0.1, places=5)

    def test_partial_reset_preserves_other_env_cache_and_peak_delta(self):
        from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo.rigid_food import (
            reset_rigid_food,
            rigid_food_capture_delta_reward,
            rigid_food_in_spoon_ratio,
        )

        spoon_box = (-0.02, 0.02, 0.02, -0.02, 0.02)
        in_pt = [0.0, 0.0, 0.0]
        out_pt = [0.5, 0.5, 0.5]

        def _row(n_in: int):
            return [in_pt] * n_in + [out_pt] * (10 - n_in)

        # Place bowl far away from tool origin so reset env_0 grains are outside spoon_box
        bowl_pos = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]], dtype=torch.float32)
        env = _DummyEnv(
            num_envs=2,
            food_pos_w=torch.tensor([_row(2), _row(4)], dtype=torch.float32),
            bowl_pos_w=bowl_pos,
        )
        env.common_step_counter = 1
        r_step1 = rigid_food_capture_delta_reward(
            env,
            command_name="ee_pose",
            bowl_name="bowl",
            rim_height=0.085,
            lift_margin=0.01,
            lift_band=0.03,
            spoon_box=spoon_box,
        )
        self.assertAlmostEqual(float(r_step1[0].item()), 0.2, places=5)
        self.assertAlmostEqual(float(r_step1[1].item()), 0.4, places=5)

        # Reset ONLY env 0 at same step (like Isaac Lab episode termination reset)
        reset_rigid_food(
            env,
            env_ids=torch.tensor([0]),
            bowl_name="bowl",
            fill_radius=0.02,
            fill_z_min=0.01,
            fill_z_max=0.03,
            spacing_xy=0.01,
            spacing_z=0.01,
        )
        # Post-reset observation reads ratio at same step counter
        ratio_after_reset = rigid_food_in_spoon_ratio(env, spoon_box=spoon_box)
        self.assertAlmostEqual(float(ratio_after_reset[0].item()), 0.0, places=5)
        self.assertAlmostEqual(float(ratio_after_reset[1].item()), 0.4, places=5)
        # Re-evaluating capture reward at the same step must NOT wipe env 1's step-1 delta
        r_same_step = rigid_food_capture_delta_reward(
            env,
            command_name="ee_pose",
            bowl_name="bowl",
            rim_height=0.085,
            lift_margin=0.01,
            lift_band=0.03,
            spoon_box=spoon_box,
        )
        self.assertAlmostEqual(float(r_same_step[0].item()), 0.0, places=5)
        self.assertAlmostEqual(float(r_same_step[1].item()), 0.4, places=5)

        # Next step: env 0 gets 1 grain (0 -> 0.1), env 1 grows 4 -> 5 (0.4 -> 0.5)
        env.common_step_counter = 2
        env.scene["food_rigid"].data.object_pos_w = torch.tensor([_row(1), _row(5)], dtype=torch.float32)
        r_step2 = rigid_food_capture_delta_reward(
            env,
            command_name="ee_pose",
            bowl_name="bowl",
            rim_height=0.085,
            lift_margin=0.01,
            lift_band=0.03,
            spoon_box=spoon_box,
        )
        self.assertAlmostEqual(float(r_step2[0].item()), 0.1, places=5)
        self.assertAlmostEqual(float(r_step2[1].item()), 0.1, places=5)

    def test_reset_preserves_episode_metrics_until_command_manager_logs(self):
        from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo.rigid_food import (
            reset_rigid_food,
            rigid_food_in_spoon_ratio,
        )

        spoon_box = (-0.02, 0.02, 0.02, -0.02, 0.02)
        in_pt = [0.0, 0.0, 0.0]
        out_pt = [0.5, 0.5, 0.5]
        pts = [[in_pt] * 3 + [out_pt] * 7]
        env = _DummyEnv(
            num_envs=1,
            food_pos_w=torch.tensor(pts, dtype=torch.float32),
            bowl_pos_w=torch.tensor([[1.0, 1.0, 0.0]], dtype=torch.float32),
        )
        env.common_step_counter = 1
        rigid_food_in_spoon_ratio(env, spoon_box=spoon_box)
        self.assertAlmostEqual(float(env._cmd_term.metrics["scoop_yield_max"][0].item()), 0.3, places=5)

        # In ManagerBasedRLEnv._reset_idx, reset_rigid_food runs BEFORE command_manager.reset() logs metrics.
        reset_rigid_food(
            env,
            env_ids=torch.tensor([0]),
            bowl_name="bowl",
            fill_radius=0.02,
            fill_z_min=0.01,
            fill_z_max=0.03,
            spacing_xy=0.01,
            spacing_z=0.01,
        )
        # Metric must STILL hold 0.3 right after reset_rigid_food so CommandManager.reset() logs 0.3!
        self.assertAlmostEqual(float(env._cmd_term.metrics["scoop_yield_max"][0].item()), 0.3, places=5)

        # On the first step of the new episode (empty spoon), metric refreshes cleanly back to 0.0.
        env.common_step_counter = 2
        rigid_food_in_spoon_ratio(env, spoon_box=spoon_box)
        self.assertAlmostEqual(float(env._cmd_term.metrics["scoop_yield_max"][0].item()), 0.0, places=5)

    def test_new_rigid_food_observations_shapes_and_semantics(self):
        from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo.rigid_food import (
            rigid_food_centroid_rel_spoon,
            spoon_cavity_up_z,
        )

        # env 0: upright tool at origin, food centroid at (0.1, -0.05, 0.02)
        # env 1: flipped upside-down tool (180 deg about X: quat wxyz = [0, 1, 0, 0])
        tool_pos = torch.zeros((2, 1, 3), dtype=torch.float32)
        tool_quat = torch.tensor(
            [[[1.0, 0.0, 0.0, 0.0]], [[0.0, 1.0, 0.0, 0.0]]],
            dtype=torch.float32,
        )
        food_pos = torch.tensor(
            [
                [[0.10, -0.05, 0.02], [0.10, -0.05, 0.02]],
                [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            ],
            dtype=torch.float32,
        )
        env = _DummyEnv(num_envs=2, food_pos_w=food_pos, tool_pos_w=tool_pos, tool_quat_w=tool_quat)

        rel = rigid_food_centroid_rel_spoon(env, asset_name="food_rigid", tool_body_name="spoon_tip", scale=0.25)
        self.assertEqual(tuple(rel.shape), (2, 3))
        self.assertAlmostEqual(float(rel[0, 0].item()), 0.10 / 0.25, places=4)
        self.assertAlmostEqual(float(rel[0, 1].item()), -0.05 / 0.25, places=4)
        self.assertAlmostEqual(float(rel[0, 2].item()), 0.02 / 0.25, places=4)

        up_z = spoon_cavity_up_z(env, tool_body_name="spoon_tip")
        self.assertEqual(tuple(up_z.shape), (2, 1))
        self.assertAlmostEqual(float(up_z[0, 0].item()), 1.0, places=4)
        self.assertAlmostEqual(float(up_z[1, 0].item()), -1.0, places=4)


class TestRM65RigidFoodConfigAndRegistration(unittest.TestCase):
    """Static/config unit tests verifying P0 & P1 config defaults."""

    def test_ppo_runner_cfg_and_gym_registration(self):
        import gymnasium as gym
        import isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo as ppo_pkg
        from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo.agents.rsl_rl_ppo_cfg import (
            RM65RigidFoodPPORunnerCfg,
        )

        _ = ppo_pkg  # ensure gym registrations ran
        spec = gym.spec("Isaac-Feed-RM65-Waypoint-RigidFood-PPO-IK-Residual-v0")
        self.assertIn("rsl_rl_cfg_entry_point", spec.kwargs)
        self.assertIn("RM65RigidFoodPPORunnerCfg", spec.kwargs["rsl_rl_cfg_entry_point"])

        runner_cfg = RM65RigidFoodPPORunnerCfg()
        self.assertTrue(runner_cfg.policy.actor_obs_normalization)
        self.assertTrue(runner_cfg.policy.critic_obs_normalization)
        self.assertLessEqual(runner_cfg.algorithm.num_mini_batches, 8)
        self.assertGreaterEqual(runner_cfg.policy.init_noise_std, 0.25)
        self.assertEqual(runner_cfg.algorithm.schedule, "adaptive")

    def test_rigid_food_ik_residual_env_cfg_defaults(self):
        from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo.rigid_food_env_cfg import (
            RM65WaypointRigidFoodIKResidualEnvCfg,
        )

        # Clear any RM65_* env overrides so we test true code defaults
        clean_env = {k: v for k, v in os.environ.items() if not k.startswith("RM65_")}
        with mock.patch.dict(os.environ, clean_env, clear=True):
            cfg = RM65WaypointRigidFoodIKResidualEnvCfg()

        # P0-1: calibrated Link6 -> spoon_tip offset (NOT stale 0.31, -0.07, -0.055)
        arm_act = cfg.actions.arm_action
        if arm_act.body_name == "Link6":
            self.assertIsNotNone(arm_act.body_offset)
            self.assertAlmostEqual(float(arm_act.body_offset.pos[0]), 0.0, places=3)
            self.assertAlmostEqual(float(arm_act.body_offset.pos[1]), 0.003, places=3)
            self.assertAlmostEqual(float(arm_act.body_offset.pos[2]), -0.19, places=3)
        else:
            self.assertEqual(arm_act.body_name, "spoon_tip")

        # P1-3: full pose IK by default (no uncontrolled orientation relaxation / z_hold)
        self.assertFalse(bool(arm_act.ori_relax_enable))
        self.assertFalse(bool(arm_act.z_hold_enable))

        # P0-2: mounted ladle USD + kinematic cavity shell proxy enabled by default
        self.assertTrue(str(cfg.scene.robot.spawn.usd_path).endswith("rm65_with_ladle_visual_scoop.usda"))
        self.assertIsNotNone(getattr(cfg.scene, "spoon_particle_proxy", None))
        self.assertFalse(bool(cfg.scene.replicate_physics))

        # P0-3: cavity SDF used directly for rigid food counting with calibrated offset
        self.assertIsInstance(cfg._food_spoon_box, dict)
        self.assertEqual(cfg._food_spoon_box.get("mode"), "cavity_sdf")
        self.assertEqual(tuple(round(x, 4) for x in cfg._food_spoon_box.get("offset")), (0.019, -0.011, -0.029))

        # P1-1 & P1-2: achievable success threshold, clean rewards, enriched observations
        self.assertLessEqual(float(cfg.terminations.rigid_food_transport_success.params["ratio_threshold"]), 0.08)
        self.assertIsNotNone(getattr(cfg.observations.policy, "food_centroid_rel_spoon", None))
        self.assertIsNotNone(getattr(cfg.observations.policy, "spoon_cavity_up_z", None))
        self.assertIsNone(getattr(cfg.rewards, "scoop_posture_penalty", None))
        self.assertIsNone(getattr(cfg.rewards, "scoop_outside_penalty", None))
        self.assertIsNone(getattr(cfg.rewards, "scoop_hover_penalty", None))
        self.assertIsNone(getattr(cfg.rewards, "scoop_enter", None))
        self.assertIsNone(getattr(cfg.rewards, "scoop_depth", None))
        self.assertIsNone(getattr(cfg.rewards, "scoop_depth_dense", None))
        self.assertIsNone(getattr(cfg.rewards, "scoop_insert_progress", None))

        # Bowl-relative scoop trajectory must insert inside food bed (>0 above bowl floor) and clear rim on lift
        insert_z = float(cfg.commands.ee_pose.wp_offset_bottom[2]) - float(cfg.commands.ee_pose.scoop_sem_insert_depth)
        self.assertGreaterEqual(insert_z, 0.015)
        self.assertGreaterEqual(insert_z + float(cfg.commands.ee_pose.scoop_sem_lift_height), 0.12)

        # World-frame upright carry orientation, smooth joint delta cap, and terminal success bonus
        self.assertTrue(bool(cfg.commands.ee_pose.use_world_orientation))
        self.assertIsNotNone(cfg.actions.arm_action.max_joint_delta_rad)
        self.assertGreater(float(cfg.actions.arm_action.max_joint_delta_rad), 0.0)
        self.assertIsNotNone(getattr(cfg.rewards, "rigid_food_transport_success_bonus", None))

    def test_dead_update_rewards_removed(self):
        from isaaclab_tasks.manager_based.manipulation.feed.feed_env_waypoint import (
            MyCobotReachWaypointEnv,
        )

        self.assertNotIn("_update_rewards", MyCobotReachWaypointEnv.__dict__)

    def test_sidemount_rigid_food_env_cfg_and_registration(self):
        import gymnasium as gym
        import math
        import isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo as ppo_pkg
        from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo.sidemount_rigid_food_env_cfg import (
            RM65SideMountRigidFoodIKResidualEnvCfg,
        )

        _ = ppo_pkg
        spec = gym.spec("Isaac-Feed-RM65-SideMount-RigidFood-PPO-IK-Residual-v0")
        self.assertIn("rsl_rl_cfg_entry_point", spec.kwargs)
        self.assertIn("RM65RigidFoodPPORunnerCfg", spec.kwargs["rsl_rl_cfg_entry_point"])

        clean_env = {k: v for k, v in os.environ.items() if not k.startswith("RM65_")}
        with mock.patch.dict(os.environ, clean_env, clear=True):
            cfg = RM65SideMountRigidFoodIKResidualEnvCfg()

        # Verify exact opposite (-X, user's right-hand) 60.0 deg flange pose matching 2.jpeg:
        # base_Z_w = (-sqrt(3)/2, 0, -0.5)
        w, x, y, z = cfg.scene.robot.init_state.rot
        base_z_w = (2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y))
        self.assertAlmostEqual(base_z_w[0], -math.sqrt(3.0) / 2.0, places=4)
        self.assertAlmostEqual(base_z_w[1], 0.0, places=4)
        self.assertAlmostEqual(base_z_w[2], -0.5, places=4)
        self.assertEqual(tuple(cfg.scene.robot.init_state.pos), (-0.1378, 0.0, 0.5707))

        # 1:1 Realman stainless-steel spoon robot overlay & cavity assets (ZERO legacy spoon_ladle reuse!)
        robot_usd = str(cfg.scene.robot.spawn.usd_path)
        self.assertTrue(robot_usd.endswith("rm65_with_realman_spoon.usda"))
        self.assertNotIn("spoon_ladle", robot_usd)
        self.assertIsInstance(cfg._food_spoon_box, dict)
        self.assertEqual(cfg._food_spoon_box.get("mode"), "cavity_sdf")
        self.assertTrue(str(cfg._food_spoon_box.get("sdf_path")).endswith("realman_spoon_cavity_sdf_r64.npz"))
        self.assertNotIn("spoon_ladle", str(cfg._food_spoon_box.get("sdf_path")))
        self.assertEqual(tuple(round(v, 5) for v in cfg._food_spoon_box.get("offset")), (0.0, 0.0, 0.0))
        cavity_vol = str(cfg.events.spoon_particle_proxy_colliders.params.get("cavity_volume_usd_path", ""))
        self.assertTrue(cavity_vol.endswith("realman_spoon_cavity_volume.usd"))
        self.assertNotIn("spoon_ladle", cavity_vol)

        # Exact CAD Link6 -> spoon_tip offset (real stainless-steel spoon bowl center)
        arm_act = cfg.actions.arm_action
        self.assertEqual(arm_act.body_name, "Link6")
        self.assertEqual(tuple(arm_act.body_offset.pos), (0.0, 0.0, 0.1485))
        self.assertEqual(tuple(arm_act.body_offset.rot), (0.5, -0.5, -0.5, -0.5))

        # 1:1 CAD oak tabletop + dual-arm floor stand + 4-cup white ceramic tray + elevated riser pad + PhysX colliders
        self.assertTrue(str(cfg.scene.bowl.spawn.usd_path).endswith("realman_ceramic_tray_4grid.usd"))
        self.assertAlmostEqual(float(cfg.scene.bowl.init_state.pos[2]), 0.0799, places=4)
        self.assertTrue(str(cfg.scene.tray_riser_pad.spawn.usd_path).endswith("realman_tray_riser_pad.usd"))
        self.assertAlmostEqual(float(cfg.scene.tray_riser_pad.init_state.pos[2]), 0.0, places=4)
        self.assertTrue(str(cfg.scene.table.spawn.usd_path).endswith("realman_platform_table.usd"))
        self.assertTrue(str(cfg.scene.platform_stand.spawn.usd_path).endswith("realman_platform_stand.usd"))
        self.assertTrue(bool(cfg.scene.table_collider.spawn.collision_props.collision_enabled))
        self.assertTrue(bool(cfg.scene.stand_column_collider.spawn.collision_props.collision_enabled))
        self.assertTrue(bool(cfg.scene.stand_crossbeam_collider.spawn.collision_props.collision_enabled))
        self.assertIsNotNone(getattr(cfg.events, "spoon_particle_proxy_filter_robot_collisions", None))

        # World-frame orientation, smooth proportional joint rate cap, and smooth Cartesian lookahead cap
        self.assertTrue(bool(cfg.commands.ee_pose.use_world_orientation))
        self.assertGreater(float(arm_act.max_joint_delta_rad), 0.0)
        self.assertIsNotNone(arm_act.max_ee_pos_step_m)
        self.assertGreater(float(arm_act.max_ee_pos_step_m), 0.0)

    def test_realman_4slot_lab_frames_and_d455_camera_cfg(self):
        """Verify rua_table_frame transform, 4-slot food specs, and optional wrist D455 CameraCfg."""
        import numpy as np
        from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo.realman_lab_frames import (
            DECK_Z_M,
            REALMAN_4SLOT_SPECS,
            RIM_Z_M,
            TRAY_HEIGHT_M,
            rua_table_frame_to_sim,
            sim_to_rua_table_frame,
        )
        from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo.sidemount_rigid_food_env_cfg import (
            RM65SideMountRigidFoodIKResidualEnvCfg,
        )

        # Exact lab vertical alignment (deck 7.99 cm + tray 4.54 cm = rim 12.53 cm)
        self.assertAlmostEqual(DECK_Z_M, 0.0799, places=4)
        self.assertAlmostEqual(TRAY_HEIGHT_M, 0.0454, places=4)
        self.assertAlmostEqual(RIM_Z_M, 0.1253, places=4)
        self.assertEqual(sorted(REALMAN_4SLOT_SPECS.keys()), [0, 1, 2, 3])

        # Exact right-handed sim_world <-> rua_table_frame round-trip invertibility
        pt_sim = np.array([-0.18, 0.36, 0.1253], dtype=np.float64)
        pt_rua = sim_to_rua_table_frame(pt_sim)
        self.assertTrue(np.allclose(pt_rua, [0.36, 0.18, 0.1253], atol=1e-6))
        self.assertTrue(np.allclose(rua_table_frame_to_sim(pt_rua), pt_sim, atol=1e-6))

        # 4-slot selection + optional native wrist D455 CameraCfg (640x480 RGB + Depth)
        clean_env = {k: v for k, v in os.environ.items() if not k.startswith("RM65_")}
        clean_env.update({"RM65_TARGET_SLOT": "3", "RM65_ENABLE_D455_CAMERA": "1"})
        with mock.patch.dict(os.environ, clean_env, clear=True):
            cfg = RM65SideMountRigidFoodIKResidualEnvCfg()
        self.assertEqual(cfg._realman_target_slot, 3)
        self.assertIsNotNone(getattr(cfg.scene, "wrist_d455", None))
        self.assertEqual((cfg.scene.wrist_d455.width, cfg.scene.wrist_d455.height), (640, 480))
        self.assertIn("rgb", cfg.scene.wrist_d455.data_types)
        self.assertIn("distance_to_image_plane", cfg.scene.wrist_d455.data_types)


if __name__ == "__main__":
    result = unittest.main(exit=False)
    ok = result.result.wasSuccessful()
    tearDownModule()
    sys.exit(0 if ok else 1)
