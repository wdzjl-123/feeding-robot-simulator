# SCONE-style Baseline (RM65 Feed)

This folder contains a SCONE-style baseline for the RM65 feeding task in Isaac Lab.

References:
- SCONE repo (GPL-3.0): https://github.com/HCIS-Lab/SCONE
- SCONE paper (CoRL 2023): https://openreview.net/forum?id=yHlUVHWnBN

Notes:
- The upstream SCONE repository provides the model definition and training skeleton, but
  does not ship the dataset or pretrained weights.
- This baseline mirrors the core idea (active perception + depth cues) by using a
  pseudo-depth height map computed from particle points and a short probe phase to
  adapt scoop parameters.
- No upstream GPL code is copied here; the implementation is a clean-room adaptation.

Usage:
```
./isaaclab.sh -p scripts/baselines/scone/eval_feed_rm65_scone_baseline.py \
  --num-envs 1 --num-episodes 20 \
  --video --video-length 400 --video-episodes 1 \
  --scone-probe-steps 40 --scone-height-min 0.01 --scone-height-max 0.06 \
  --scone-grid-size 16
```

Loop playback (no summary output):
```
./isaaclab.sh -p scripts/baselines/scone/eval_feed_rm65_scone_baseline.py --loop ...
```
