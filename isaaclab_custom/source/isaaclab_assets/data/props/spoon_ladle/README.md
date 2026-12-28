This folder contains a ladle-shaped spoon mesh used to replace the default RM65 spoon mesh while keeping
the same tool-frame pose (via bounding-box alignment).

Source model:
- Name: "Laddle"
- Author: MilkAndBanana
- License: CC0
- Page: https://poly.pizza/m/eTyqVSTdvRQ

Generated assets:
- `laddle.glb`: downloaded source mesh.
- `laddle_raw.usd`: direct USD conversion output.
- `spoon.usd`: aligned mesh (used by RM65 overlay USD).

Method-3 (cavity proxy + pre-baked SDF) assets:
- `spoon_cavity_volume.usd`: **watertight** proxy mesh for the spoon bowl cavity volume (purpose=`guide`).
- `spoon_cavity_volume_dcc.usd` (or `.usda`): your DCC-exported tight cavity proxy
  (typically authored in mesh frame).
- `spoon_cavity_sdf_r64.npz`: baked SDF grid (fast iteration).
- `spoon_cavity_sdf_r128.npz`: baked SDF grid (higher fidelity; recommended for evaluation).
  Both are used by runtime particle counting (`RM65_FOOD_SPOON_COUNT_MODE=cavity_sdf`).

Re-bake SDF (headless Kit):
```bash
./isaaclab.sh -p scripts/bake_spoon_cavity_sdf.py \
  --usd source/isaaclab_assets/data/props/spoon_ladle/spoon_cavity_volume.usd \
  --prim /Spoon/geometry/cavity_volume \
  --out source/isaaclab_assets/data/props/spoon_ladle/spoon_cavity_sdf_r128.npz \
  --res 128 --pad 0.002 --max-dist 0.25 --device cuda
```

Note: `spoon_cavity_volume.usd` is a conservative proxy; replace it with a tighter cavity volume exported from DCC
(Blender / Omniverse Create) if you need closer geometric fidelity.

Runtime strictness knobs:
- Fail fast (instead of silently falling back to the spoon box): `RM65_FOOD_CAVITY_SDF_STRICT=1`
- Require particle centers to be deeper inside the cavity (effective threshold = threshold - margin):
  - Explicit: `RM65_FOOD_CAVITY_SDF_MARGIN_M=0.0025`
  - Auto particle-radius (≈0.5*spacing): `RM65_FOOD_CAVITY_SDF_MARGIN_PARTICLE_RAD=1`

If your cavity proxy/SDF is authored in the tool-mesh frame (`Link6/ee_tool/geometry/mesh`) instead of the runtime
counting frame (`spoon_tip`), compute the fixed tool->SDF alignment and set:
- `RM65_FOOD_CAVITY_SDF_ROT_{W,X,Y,Z}`
- `RM65_FOOD_CAVITY_SDF_OFFSET_{X,Y,Z}_M`

Helper (prints `export ...` lines):
```bash
./isaaclab.sh -p scripts/compute_rm65_cavity_sdf_alignment.py --headless --print-export
```

Alternative: if you want to keep runtime alignment at identity (recommended for simplicity), convert a DCC-exported
cavity proxy from the tool-mesh frame into the `spoon_tip` frame, then bake the SDF from the converted USD:
```bash
./isaaclab.sh -p scripts/convert_spoon_cavity_proxy_to_spoon_tip_frame.py --headless --apply-xform
```

If your DCC cannot export USD with the desired prim path, you can export a watertight cavity volume as STL/OBJ,
convert it to USD, then wrap it into `/Spoon/geometry/cavity_volume`:
```bash
# Example: STL -> USD (raw)
./isaaclab.sh -p scripts/convert_glb_to_usd.py --headless --single-mesh \
  --input source/isaaclab_assets/data/props/spoon_ladle/spoon_cavity_volume_dcc.stl \
  --output source/isaaclab_assets/data/props/spoon_ladle/spoon_cavity_volume_dcc_raw.usd

# Raw USD -> expected prim path
./isaaclab.sh -p scripts/wrap_usd_mesh_as_spoon_cavity_proxy.py --headless --apply-xform \
  --in-usd source/isaaclab_assets/data/props/spoon_ladle/spoon_cavity_volume_dcc_raw.usd \
  --out-usd source/isaaclab_assets/data/props/spoon_ladle/spoon_cavity_volume_dcc.usd
```
