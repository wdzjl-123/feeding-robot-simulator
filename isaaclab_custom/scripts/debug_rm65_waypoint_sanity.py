from __future__ import annotations

import sys
import os
from pathlib import Path

# Ensure local source packages are importable when running via kit python.
ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "source"
for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
    path = SOURCE_DIR / pkg_root
    if path.exists():
        sys.path.insert(0, str(path))

from isaaclab.app import AppLauncher

app = AppLauncher(headless=True).app

import gymnasium as gym
import torch
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

task = "Isaac-Feed-RM65-Waypoint-v0"
env_cfg = parse_env_cfg(task, device="cuda:0", num_envs=1)
# 让 waypoint 很容易被判定“已到达”，用于验证 waypoint_idx 递增/终止条件是否工作
if os.getenv("RM65_WAYPOINT_EASY", "0") == "1":
    env_cfg.commands.ee_pose.pos_threshold = 1.0
    env_cfg.commands.ee_pose.ori_threshold = 3.14
    env_cfg.commands.ee_pose.hold_steps = 1

env = gym.make(task, cfg=env_cfg)
obs, info = env.reset()

uenv = env.unwrapped
robot = uenv.scene["robot"]
device = uenv.device
cmd_term = uenv.command_manager.get_term("ee_pose")

def cmd_debug_state():
    metrics = getattr(cmd_term, "metrics", None)

    def _scalar(x, cast_int=False):
        if torch.is_tensor(x):
            x = x.detach().cpu()
            x = x.flatten()[0].item() if x.numel() > 0 else x.item()
        if x is None:
            return None
        if cast_int:
            try:
                return int(x)
            except Exception:
                return x
        try:
            return float(x)
        except Exception:
            return x

    idx = _scalar(getattr(cmd_term, "waypoint_idx", None), cast_int=True)
    last = getattr(cmd_term, "_last_wp", None)
    nw = getattr(cmd_term, "num_waypoints", None)

    hold_reached = _scalar(metrics.get("hold_reached") if isinstance(metrics, dict) else None)
    final_reached = _scalar(metrics.get("final_reached") if isinstance(metrics, dict) else None)
    final_hit_step = _scalar(metrics.get("final_hit_step") if isinstance(metrics, dict) else None)
    pos_thr = _scalar(metrics.get("pos_threshold_now") if isinstance(metrics, dict) else None)
    ori_thr = _scalar(metrics.get("ori_threshold_now") if isinstance(metrics, dict) else None)
    hold_steps = _scalar(metrics.get("hold_steps_now") if isinstance(metrics, dict) else None)

    return idx, last, nw, hold_reached, final_reached, final_hit_step, pos_thr, ori_thr, hold_steps


def fmt(x, nd=4):
    if x is None:
        return "None"
    if isinstance(x, int):
        return str(x)
    try:
        return f"{float(x):.{nd}f}"
    except Exception:
        return str(x)

m = getattr(cmd_term, "metrics", None)
if isinstance(m, dict):
    print("[Sanity] metrics keys:", list(m.keys()), flush=True)

print("\n[Sanity] robot body names (first 30):", robot.body_names[:30], " ... total=", len(robot.body_names))

def try_body(name):
    try:
        ids = robot.find_bodies(name)
        print(f"[Sanity] body '{name}' ids:", ids)
        return ids[0][0]
    except Exception as e:
        print(f"[Sanity] body '{name}' NOT found:", e)
        return None

bid_ee = try_body("spoon_tip") or try_body("spoon") or try_body("Link6")

def body_pos(bid):
    p = robot.data.body_pos_w[0, bid].detach().cpu().numpy()
    return p

def body_quat(bid):
    q = robot.data.body_quat_w[0, bid].detach().cpu()
    return q

def quat_rotate_wxyz(q, v):
    # q: (4,) wxyz, v: (3,)
    w, x, y, z = q
    qvec = torch.tensor([x, y, z], dtype=v.dtype, device=v.device)
    t = 2.0 * torch.cross(qvec, v, dim=0)
    return v + w * t + torch.cross(qvec, t, dim=0)

def policy_tensor(obs, device):
    # obs 可能是 dict 或 tensor/ndarray
    if isinstance(obs, dict):
        x = obs["policy"]
    else:
        x = obs
    if not torch.is_tensor(x):
        x = torch.as_tensor(x, device=device)
    elif x.device != device:
        x = x.to(device)
    return x

def parse_policy_vec(pol_1x26):
    # 顺序对应 ObservationManager 输出:
    # [joint_pos(6), joint_vel(6), pose_command(7), actions(6), waypoint_idx(1)]
    v = pol_1x26[0]
    cmd = v[12:19]          # (7,) = [x,y,z,qw,qx,qy,qz]
    wp  = int(v[25].item()) # waypoint_idx
    return cmd, wp

def quat_conj_wxyz(q):
    return torch.stack([q[0], -q[1], -q[2], -q[3]])

def quat_mul_wxyz(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )

def quat_normalize(q):
    return q / (torch.linalg.norm(q) + 1e-8)

def quat_angle_wxyz(q_curr, q_tgt):
    # 返回两姿态夹角 (rad)
    qc = quat_normalize(q_curr)
    qt = quat_normalize(q_tgt)
    qrel = quat_mul_wxyz(qt, quat_conj_wxyz(qc))
    w = torch.clamp(torch.abs(qrel[0]), 0.0, 1.0)
    return float(2.0 * torch.acos(w))

if bid_ee is not None:
    ee_p = torch.tensor(body_pos(bid_ee))
    ee_q = body_quat(bid_ee)
    offset = torch.tensor([0.0, 0.0, 0.15], dtype=ee_p.dtype)
    tip_p = ee_p + quat_rotate_wxyz(ee_q, offset)
    print("[Sanity] Link6 initial pos:", ee_p.numpy())
    print("[Sanity] spoon_tip(estimated) initial pos:", tip_p.numpy())

pol = policy_tensor(obs, device)
cmd, wp = parse_policy_vec(pol)
print("[Sanity] initial waypoint_idx:", wp, flush=True)
print("[Sanity] initial pose_command pos:", cmd[:3].detach().cpu().numpy(), flush=True)
print("[Sanity] initial pose_command quat(wxyz):", cmd[3:].detach().cpu().numpy(), flush=True)

act_shape = env.action_space.shape
act_dim = int(act_shape[-1])  # (1,6)->6 ; (6,)->6

# 给一个“固定动作”推动关节，看末端点是否真的移动
num_envs = getattr(uenv, "num_envs", 1)
a = torch.zeros((num_envs, act_dim), device=device)
a[:, 1] = 0.8   # 让第2关节动一动（只是探测，不代表正确控制）

prev_wp = None
for i in range(200):
    # --- BEFORE STEP (更接近“终止判定”发生前的状态) ---
    idx_b, last_b, nw_b, hold_b, fin_b, hit_b, pos_thr_b, ori_thr_b, hold_steps_b = cmd_debug_state()

    obs, rew, term, trunc, info = env.step(a)

    # --- AFTER STEP (可能已经 reset 了) ---
    pol = policy_tensor(obs, device)
    cmd, wp = parse_policy_vec(pol)
    idx_a, last_a, nw_a, hold_a, fin_a, hit_a, pos_thr_a, ori_thr_a, hold_steps_a = cmd_debug_state()

    done = bool(term[0]) or bool(trunc[0])
    wp_changed = (prev_wp is None) or (wp != prev_wp)

    if wp_changed or done:
        print(
            f"[Sanity] step={i:03d} wp={wp} term={bool(term[0])} trunc={bool(trunc[0])} "
            f"rew={float(rew[0]):.4f}",
            flush=True,
        )
        print(
            f"[Sanity]   BEFORE idx={idx_b} last={last_b} num_wp={nw_b} "
            f"hold={fmt(hold_b)} final={fmt(fin_b)} final_hit={fmt(hit_b)} "
            f"pos_thr={fmt(pos_thr_b)} ori_thr={fmt(ori_thr_b)} hold_steps={fmt(hold_steps_b, nd=2)}",
            flush=True,
        )
        print(
            f"[Sanity]   AFTER  idx={idx_a} last={last_a} num_wp={nw_a} "
            f"hold={fmt(hold_a)} final={fmt(fin_a)} final_hit={fmt(hit_a)} "
            f"pos_thr={fmt(pos_thr_a)} ori_thr={fmt(ori_thr_a)} hold_steps={fmt(hold_steps_a, nd=2)}",
            flush=True,
        )
        if done:
            print(f"[Sanity]   info.keys()={list(info.keys())}", flush=True)

    prev_wp = wp

    # 如果已经 done，直接 break，避免 reset 后 wp 又回 0 造成“乱跳”错觉
    if done:
        break

env.close()
app.close()
