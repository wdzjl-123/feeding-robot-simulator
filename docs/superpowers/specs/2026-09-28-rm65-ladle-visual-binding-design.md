# RM65 Ladle Visual Binding Design

## Goal

Make the rendered ladle, the rigid-food collision/counting geometry, and the
RM65 `spoon_tip` frame describe the same mounted tool. The recorded overview
must include the complete arm, bowl, and end-effector instead of cropping the
terminal link.

## Design

The authored ladle source remains available for collision-shell diagnostics,
but is hidden from rendering. A render-only reference to the same `spoon.usd`
asset is created below a render-only `spoon_tip` link copy. The visible RM65
chain is a sibling `RobotVisualBridge` hierarchy: each Link visual prototype
is referenced from the checked-in RM65 base asset, while the original
instanceable visual branches are hidden. Every bridge link is written from the
corresponding live PhysX link pose each physics tick, so the arm and ladle
remain a continuous visible chain even when the experience disables
PhysX-to-USD articulation readback. The ladle bridge is parented to the visible
`spoon_tip` copy and still records the physical `spoon_tip` pose for collision
diagnostics; a bounded local correction keeps the rendered ladle aligned with
the physical pose.

The collision shell uses the watertight cavity asset in the mounted visual
mesh's local frame, and mirrors the source visual hierarchy and calibrated
local offset. The cavity SDF uses that same offset. Startup diagnostics report
the source mesh path, bridge parent, bridge world pose, and visual/collision
alignment error so a failed alignment is visible in the run log and metrics.

The default overview camera uses the live render-bridge link bounds, bowl pose,
planned tool positions, and rendered ladle bounds to calculate a joint scene
box. It targets the midpoint of that complete scene box, adds a small upward
bias, and chooses a diagonal view with enough distance and margin for the base,
arm, wrist, and ladle.
Explicit `--camera-eye` and `--camera-target` overrides remain supported.

## Review Revisions

The implementation uses a single USD matrix op on each render-bridge link and
on the ladle bridge root. Because USD composes row-vector transforms as
`world = local * parent`, every sync computes the local correction as
`T_physx * inverse(T_parent_usd)`. It then verifies the link-to-PhysX error and
the ladle-to-source-mesh relative error. Bridge parent paths are checked against
the actual USD parents. The ladle constructor refuses to fall back to the
stale articulation `spoon_tip`: it must be a child of the render bridge, and
the local correction/source-relative matrices are included in JSON diagnostics.

The verifier reconstructs the collision shell world pose from the live
kinematic proxy root and compares it with the rendered ladle mesh using a
cached proxy-local transform. This avoids treating a one-frame-late USD root
readback as a physical misalignment. It records per-link PhysX/USD motion and
requires the base, at least two intermediate links, and `spoon_tip` to move in
the render bridge. Every authored source visual branch is explicitly hidden
for every environment after reset and before capture; the final metrics record
that hidden state separately from the pre-bridge source existence check. A run
cannot pass the visual-binding checks if the proxy callback is not registered,
has not written a PhysX pose, or drifts more than 1 mm in position/orientation.

The overview camera now targets the full robot/bowl/ladle scene center with a
wider 16 mm lens. It includes the robot visual-tree world bounds, all planned
world-space `spoon_tip` positions, and explicit geometry margin, rather than
aiming only between the bowl and the initial tool tip; this keeps the wrist and
ladle in frame during the entire scripted path even when imported link meshes
extend beyond their body origins.
The camera acceptance record uses this complete `required` point set (not only
the current robot bounds), rejects points behind the optical plane, and retries
the runtime initial checkpoint after physics advances so it cannot be confused
with the setup-only sample.

Video recording accepts both `--video` and `--no-video`; when
`--video-length` is omitted it records the full requested `--steps` span.
The bridge and PhysX-food render copies are also refreshed from a physics
post-step callback, so `RecordVideo` captures the current end-effector pose
instead of the previous loop iteration. On builds that only expose a pre-step
callback, a Gymnasium post-step wrapper is required for video, and the proxy is
refreshed again after each step before visual, camera, or final alignment
diagnostics are sampled.

## Verification

- Python syntax compilation of the modified script.
- A headless Isaac Lab run with a short deterministic trajectory.
- Logs must show a `MountedLadleVisualBridge` below `spoon_tip`, a finite
  visual-to-PhysX alignment error, a registered render-sync callback, and a
  camera target that includes the arm.
- The generated metrics must retain the existing rigid-food acceptance checks.
