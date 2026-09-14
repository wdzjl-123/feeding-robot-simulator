# RM65 Rigid-Food IK Visual Scoop Design

## Goal

Produce a repeatable Isaac Lab simulation in which physically simulated rigid food grains visibly enter the RM65 spoon, remain in it while the spoon clears the bowl rim, and are recorded in a close-up video.

## Scope

- Change only the standalone rigid-food visualizer.
- Do not change PPO training configuration or checkpoints.
- Use the existing `food_rigid` objects, their PhysX collision, and the existing rigid-food-in-spoon measurement.

## Control Design

The visualizer will use absolute differential IK targeting `Link6` with the live-measured `Link6 -> spoon_tip` transform. The tool target follows a deterministic bowl-relative trajectory with five phases: approach, insert, sweep, lift, and hold. The trajectory is driven without PPO.

The measured transform is approximately position `(0.000, 0.003, -0.190)` meters with identity rotation. The prior visualizer transform was incompatible with the live asset and caused the physical spoon to miss the commanded scoop region.

## Evidence and Acceptance

A run is successful only when all criteria hold:

1. The recorded video visibly shows rigid grains entering the spoon during the sweep and remaining with the spoon above the bowl rim.
2. `ratio_max > 0`.
3. Sweep progress reaches at least `0.8`.
4. Lift progress reaches `1.0` and the spoon tip clears the rim.
5. At least one grain remains in the spoon after lifting (`ratio_end > 0` or nonzero retention).

The visualizer will write JSON metrics, save the MP4, and report a failed run when any condition is unmet. Empty-spoon motion is never reported as success.

## Validation

Run a single environment inside the GPU-enabled `isaac-lab-base` container. Inspect both metrics and selected video frames. If the path is physically obstructed, tune only bowl-relative insert depth, sweep length, lift height, and orientation within the standalone visualizer, then rerun validation.
