# Custom Isaac Lab Files

This directory contains the custom feeding-robot simulation code, RL tasks, isolated experiment packages, scripts, tools, and USD/prop assets originally placed inside a local checkout of [`isaac-sim/IsaacLab`](https://github.com/isaac-sim/IsaacLab).

## Base Version

- Upstream repository: `https://github.com/isaac-sim/IsaacLab.git`
- Base commit: `a697c75dec559953bf3fcec6cffbb0bdd89dce80`

## How to Use

Clone upstream Isaac Lab at the commit above into `IsaacLab/`, install Isaac Sim / Isaac Lab per upstream docs, then overlay the contents of this directory onto `IsaacLab/` (preserving relative paths):

```bash
cp -rn isaaclab_custom/* IsaacLab/
```

(Use `cp -r` if you intentionally want to overwrite files.)

## Contents

- `scripts/`, `tools/`: RM65 and MyCobot feeding-robot training, evaluation, debugging, USD conversion, and plotting scripts
- `source/isaaclab_tasks/.../feed`, `feed_6dof`, `reach/config/mycobot`: custom task definitions and configs
- `source/isaaclab_assets/isaaclab_assets/robots/mycobot.py`: robot config
- `source/isaaclab_assets/data/props`, `data/robots`: bowl, face, spoon, ladle, MyCobot 280 Pi, and RM65 USD/SDF assets
- `source/isaaclab_rl/isaaclab_rl/world_model`: custom world-model code
- `bc_avil_isolated/`, `park_fsm_isolated/`, `traj_improve_isolated/`, `world_model_isolated/`: isolated baseline/experiment code (logs excluded)
- `debug_rm65_vis.py`, `debug_usd.py`, `debug_usd_core.py`, `view_spoon.py`: standalone debug helpers

## Excluded

Training `logs/`, `outputs/`, `backups/`, `dist/`, `__pycache__/`, `.bak` files, raw CAD archives, and unrelated local files were intentionally excluded.
