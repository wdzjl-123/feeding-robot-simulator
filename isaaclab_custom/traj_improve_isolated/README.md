# Trajectory-improvement baseline (Rhodes & Veloso-style)

This folder adds an **isolated** (non-invasive) baseline implementation for RM65 feeding inspired by:

> Rhodes & Veloso, *Robot-driven Trajectory Improvement for Feeding Tasks* (IROS 2018)

Paper name to use:

> **Trajectory-improvement baseline (Rhodes & Veloso-style)**

## What it does

- **Reference trajectory ("demonstration"):**
  - Reuses the task's existing `semantic_v1` scoop path and the built-in mouth waypoint path.
- **Trajectory improvement (no PPO training):**
  - Runs a **black-box search** over trajectory parameters (entry/insert/lift heights, insertion depth, sweep length, etc.).
  - Objective: maximize `in_spoon_ratio` and minimize `spill_ratio` (optional smooth/safety penalties).
- **Low-level control:** Differential IK pose tracking (no RL).

## Run (example)

```bash
./isaaclab.sh -p traj_improve_isolated/scripts/baseline_rm65_feed_traj_improve.py \
  --task Isaac-Feed-RM65-Waypoint-PPO-v0 \
  --headless \
  --num-envs 1 \
  --search-iters 20 \
  --episodes-per-candidate 2 \
  --final-episodes 50 \
  --output /tmp/traj_improve_rhodes_veloso.json
```

### Method-3 (`cavity_sdf`) particle counting

To evaluate/search under the stricter "true in-cavity" semantics, enable the pre-baked cavity SDF in the
environment **before** launching this script:

```bash
export RM65_FOOD_SPOON_COUNT_MODE=cavity_sdf
export RM65_FOOD_CAVITY_SDF_PATH=source/isaaclab_assets/data/props/spoon_ladle/spoon_cavity_sdf_r128.npz
export RM65_FOOD_CAVITY_SDF_STRICT=1
```

If you have a previously saved `--params-json`, you can re-evaluate it under the new counting semantics via:
`--params-json <file> --search-iters 0`. To get the best results under `cavity_sdf`, you will typically need
to rerun the CEM search because the objective changes when particle counting changes.

## Files

- `traj_improve_isolated/source/isaaclab_traj_improve/isaaclab_traj_improve/commands/traj_improve_waypoint_pose_command.py`
  - `TrajImprovWaypointPoseCommand`: progress-gated waypoint logic + runtime parameter setter
- `traj_improve_isolated/scripts/baseline_rm65_feed_traj_improve.py`
  - black-box trajectory parameter tuning + final evaluation
