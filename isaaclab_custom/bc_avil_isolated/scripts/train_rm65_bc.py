#!/usr/bin/env python
"""
Train a Behavior Cloning (BC) policy on collected demonstrations.

Input: dataset .npz from `collect_rm65_bc_demos.py`
Output: a `.pt` checkpoint containing model weights + obs normalization.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


def _parse_hidden_sizes(s: str) -> tuple[int, ...]:
    parts = [p.strip() for p in str(s).split(",") if p.strip()]
    if not parts:
        return (256, 256)
    return tuple(int(p) for p in parts)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train BC policy for RM65 feeding/scooping.")
    parser.add_argument("--dataset", type=str, required=True, help="Path to .npz dataset.")
    parser.add_argument("--output-dir", type=str, required=True, help="Output directory.")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--val-frac", type=float, default=0.05)
    parser.add_argument("--hidden-sizes", type=str, default="256,256")
    parser.add_argument("--act-limit", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    random.seed(int(args.seed))
    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(str(args.dataset), allow_pickle=True)
    obs = torch.as_tensor(data["obs"], dtype=torch.float32)
    actions = torch.as_tensor(data["actions"], dtype=torch.float32)
    obs_dim = int(obs.shape[1])
    act_dim = int(actions.shape[1])

    # shuffle indices
    n = int(obs.shape[0])
    idx = np.arange(n)
    np.random.shuffle(idx)
    val_n = int(round(float(args.val_frac) * n))
    val_idx = idx[:val_n]
    train_idx = idx[val_n:]

    obs_train = obs[train_idx]
    act_train = actions[train_idx]
    obs_val = obs[val_idx] if val_n > 0 else obs_train[:0]
    act_val = actions[val_idx] if val_n > 0 else act_train[:0]

    # obs normalization (train only)
    from isaaclab_bc_avil.model import compute_obs_norm, BcMlp
    from isaaclab_bc_avil.policy import save_bc_checkpoint

    obs_norm = compute_obs_norm(obs_train).to(args.device)

    hidden_sizes = _parse_hidden_sizes(args.hidden_sizes)
    model = BcMlp(obs_dim=obs_dim, act_dim=act_dim, hidden_sizes=hidden_sizes, act_limit=float(args.act_limit)).to(
        args.device
    )

    optim = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    loss_fn = torch.nn.MSELoss()

    train_ds = TensorDataset(obs_train, act_train)
    train_loader = DataLoader(train_ds, batch_size=int(args.batch_size), shuffle=True, drop_last=False)

    best_val = float("inf")
    history: list[dict[str, float]] = []

    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        train_losses = []
        for b_obs, b_act in train_loader:
            b_obs = b_obs.to(args.device)
            b_act = b_act.to(args.device)
            b_obs_n = obs_norm.normalize(b_obs)
            pred = model(b_obs_n)
            loss = loss_fn(pred, b_act)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            train_losses.append(float(loss.item()))

        train_loss = float(np.mean(train_losses)) if train_losses else float("nan")

        model.eval()
        with torch.no_grad():
            if val_n > 0:
                v_obs_n = obs_norm.normalize(obs_val.to(args.device))
                v_pred = model(v_obs_n)
                v_loss = float(loss_fn(v_pred, act_val.to(args.device)).item())
            else:
                v_loss = float("nan")

        history.append({"epoch": float(epoch), "train_mse": float(train_loss), "val_mse": float(v_loss)})
        print(f"[BC] epoch {epoch:04d} train_mse={train_loss:.6f} val_mse={v_loss:.6f}", flush=True)

        if val_n > 0 and v_loss < best_val:
            best_val = v_loss
            meta = {
                "baseline_name": "Imitation learning baseline (AVIL-inspired, observation-aligned)",
                "dataset": str(Path(args.dataset).resolve()),
                "obs_dim": obs_dim,
                "act_dim": act_dim,
                "hidden_sizes": list(hidden_sizes),
                "act_limit": float(args.act_limit),
                "seed": int(args.seed),
            }
            save_bc_checkpoint(out_dir / "bc_best.pt", model=model, obs_norm=obs_norm, meta=meta)

        if val_n == 0 and epoch == int(args.epochs):
            meta = {
                "baseline_name": "Imitation learning baseline (AVIL-inspired, observation-aligned)",
                "dataset": str(Path(args.dataset).resolve()),
                "obs_dim": obs_dim,
                "act_dim": act_dim,
                "hidden_sizes": list(hidden_sizes),
                "act_limit": float(args.act_limit),
                "seed": int(args.seed),
            }
            save_bc_checkpoint(out_dir / "bc_last.pt", model=model, obs_norm=obs_norm, meta=meta)

        # lightweight periodic save
        if (epoch % 10) == 0:
            (out_dir / "train_history.json").write_text(json.dumps(history, indent=2))

    (out_dir / "train_history.json").write_text(json.dumps(history, indent=2))
    print(f"[INFO] Wrote training history: {out_dir / 'train_history.json'}", flush=True)
    if val_n > 0:
        print(f"[INFO] Best checkpoint: {out_dir / 'bc_best.pt'}", flush=True)
    else:
        print(f"[INFO] Checkpoint: {out_dir / 'bc_last.pt'}", flush=True)


if __name__ == "__main__":
    # Ensure the isolated package is importable when running as a script.
    ROOT = Path(__file__).resolve().parents[1]
    pkg_path = ROOT / "source" / "isaaclab_bc_avil"
    if pkg_path.exists():
        import sys

        sys.path.insert(0, str(pkg_path))
    main()
