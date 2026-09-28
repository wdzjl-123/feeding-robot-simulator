# RM65 Ladle Visual Binding Design

## Goal

Make the rendered ladle, the rigid-food collision/counting geometry, and the
RM65 `spoon_tip` frame describe the same mounted tool. The recorded overview
must include the complete arm, bowl, and end-effector instead of cropping the
terminal link.

## Design

The authored ladle source remains available for collision-shell diagnostics,
but is hidden from rendering. A render-only reference to the same `spoon.usd`
asset is created below each environment's `Robot/spoon_tip` prim. The asset's
calibrated local offset is authored exactly once at the `Ladle` reference root.
The bridge root is an identity child of `spoon_tip`; it never receives a world
pose. At runtime, the bridge records the live PhysX `spoon_tip` pose for
diagnostics and computes a render-to-PhysX alignment error from the bridge
world transform. If the renderer does not inherit the physics articulation
transform, a bounded local correction is applied to the bridge root, while the
parent-child relationship remains intact.

The collision shell continues to use the mounted visual mesh source and the
cavity SDF uses the same calibrated local offset. Startup diagnostics report
the source mesh path, bridge parent, bridge world pose, and visual/collision
alignment error so a failed alignment is visible in the run log and metrics.

The default overview camera uses the live robot body positions, bowl pose, and
rendered ladle bounds to calculate a joint scene box. It targets the midpoint
between the bowl and `spoon_tip`, adds a small upward bias, and chooses a
diagonal view with enough distance and margin for the base, arm, and ladle.
Explicit `--camera-eye` and `--camera-target` overrides remain supported.

## Verification

- Python syntax compilation of the modified script.
- A headless Isaac Lab run with a short deterministic trajectory.
- Logs must show a `MountedLadleVisualBridge` below `spoon_tip`, a finite
  visual-to-PhysX alignment error, and a camera target that includes the arm.
- The generated metrics must retain the existing rigid-food acceptance checks.
