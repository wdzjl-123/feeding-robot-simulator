# Imitation learning baseline (AVIL-inspired, observation-aligned)

This folder adds an **isolated** (non-invasive) Baseline 3 implementation inspired by:

> Liu et al., *Adaptive Visual Imitation Learning for Robotic Assisted Feeding Across Varied Bowl Configurations and Food Types* (2024, arXiv)

Paper name to use:

> **Imitation learning baseline (AVIL-inspired, observation-aligned)**

## Alignment choices

- **Data (demonstrations):** generated from scripted/analytic control (no RL), by tracking the existing waypoint/semantic scoop command term with a differential-IK teacher and converting to **relative joint-position actions** (same action type as PPO config).
- **Learning:** Behavior Cloning (BC) in PyTorch; inputs use the task’s existing `policy` observations (no camera by default).
- **Evaluation:** uses the same particle-based scoop metrics as `scripts/eval_feed_rm65_scoop_metrics.py`, and supports IID/OOD via scenario env-var overrides (bowl/mouth offsets, food parameters) + optional spoon extrinsic noise.

## Files

- `bc_avil_isolated/scripts/collect_rm65_bc_demos.py`
  - Roll out teacher control and save `(obs, action)` dataset.
- `bc_avil_isolated/scripts/train_rm65_bc.py`
  - Train an MLP BC policy; saves checkpoint with normalization.
- `bc_avil_isolated/scripts/eval_rm65_bc_scoop_metrics.py`
  - Evaluate BC policy and write scoop metrics JSON (aligned keys).
- `bc_avil_isolated/scenarios/*.json`
  - Example IID/OOD scenario definitions (env-var overrides + optional spoon offset noise).

