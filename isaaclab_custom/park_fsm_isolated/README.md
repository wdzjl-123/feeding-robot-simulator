# Park-style rule-based FSM baseline (implementation-aligned)

This folder adds an **isolated** (non-invasive) baseline implementation for RM65 active feeding inspired by:

> Park et al., *Active Robot-Assisted Feeding with a General-Purpose Mobile Manipulator: Design, Evaluation, and Lessons Learned* (Robotics and Autonomous Systems, 2020)

Paper name to use:

> **Park-style rule-based FSM baseline (implementation-aligned)**

## What it does

- **High-level:** 3-stage waypoint FSM (above bowl → scoop → mouth)
  - Stage switch triggers use **only rules**: `(pos/orient thresholds + hold)` and `(particle ratio threshold for scoop→mouth)`.
- **Low-level:** Differential IK pose tracking (no RL).
- **Safety tools (hard constraints):**
  - Near-mouth cartesian speed limit (linear + angular)
  - Out-of-bounds corridor clamp between bowl and mouth

## Run

```bash
./isaaclab.sh -p park_fsm_isolated/scripts/baseline_rm65_feed_park_fsm.py \
  --task Isaac-Feed-RM65-Waypoint-PPO-v0 --num-envs 1 --num-episodes 10 --headless
```

### Method-3 (`cavity_sdf`) particle counting

If you want to evaluate the baseline under the stricter "true in-cavity" semantics (recommended), enable
the pre-baked cavity SDF in the environment **before** launching the script:

```bash
export RM65_FOOD_SPOON_COUNT_MODE=cavity_sdf
export RM65_FOOD_CAVITY_SDF_PATH=source/isaaclab_assets/data/props/spoon_ladle/spoon_cavity_sdf_r128.npz
export RM65_FOOD_CAVITY_SDF_STRICT=1
```

Note: `cavity_sdf` typically produces smaller `particle_ratio` than the legacy spoon box, so you will likely
need to re-tune `--particle-threshold` for the stage1→stage2 gate.

By default, the baseline forces `scoop_path_mode=insert_out` (tunable via `--scoop-path-mode`) to improve particle pickup.

Optional tuning:

```bash
./isaaclab.sh -p park_fsm_isolated/scripts/baseline_rm65_feed_park_fsm.py \
  --particle-threshold 0.02 --mouth-vmax 0.05 --mouth-wmax 1.0 --mouth-near 0.12
```

## Files

- `park_fsm_isolated/source/isaaclab_park_fsm/isaaclab_park_fsm/commands/park_fsm_waypoint_pose_command.py`
  - `ParkFsmWaypointPoseCommand`: rule-based waypoint FSM + safety filters
  - `ParkFsmWaypointPoseCommandCfg`: config fields (particle gate + safety parameters)
- `park_fsm_isolated/scripts/baseline_rm65_feed_park_fsm.py`
  - runnable baseline (no training / no checkpoint)
