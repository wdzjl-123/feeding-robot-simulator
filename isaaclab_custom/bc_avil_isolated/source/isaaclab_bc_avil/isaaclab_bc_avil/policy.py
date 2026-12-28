from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from .model import BcMlp, ObsNorm


@dataclass
class BcPolicyCheckpoint:
    model: BcMlp
    obs_norm: ObsNorm
    meta: dict


def save_bc_checkpoint(path: str | Path, *, model: BcMlp, obs_norm: ObsNorm, meta: dict) -> None:
    payload = {
        "model_state_dict": model.state_dict(),
        "obs_mean": obs_norm.mean.detach().cpu(),
        "obs_std": obs_norm.std.detach().cpu(),
        "meta": dict(meta),
        "obs_dim": int(meta["obs_dim"]),
        "act_dim": int(meta["act_dim"]),
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(path))


def load_bc_checkpoint(path: str | Path, *, device: str | torch.device = "cpu") -> BcPolicyCheckpoint:
    ckpt = torch.load(str(path), map_location=device)
    meta = dict(ckpt.get("meta", {}))
    obs_dim = int(ckpt.get("obs_dim", meta.get("obs_dim", 0)))
    act_dim = int(ckpt.get("act_dim", meta.get("act_dim", 0)))
    hidden_sizes = tuple(int(x) for x in meta.get("hidden_sizes", (256, 256)))
    act_limit = float(meta.get("act_limit", 1.0))

    model = BcMlp(obs_dim=obs_dim, act_dim=act_dim, hidden_sizes=hidden_sizes, act_limit=act_limit).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    obs_mean = ckpt["obs_mean"].to(device=device, dtype=torch.float32)
    obs_std = ckpt["obs_std"].to(device=device, dtype=torch.float32)
    obs_norm = ObsNorm(mean=obs_mean, std=obs_std)
    return BcPolicyCheckpoint(model=model, obs_norm=obs_norm, meta=meta)


@torch.no_grad()
def infer_actions(ckpt: BcPolicyCheckpoint, obs: torch.Tensor) -> torch.Tensor:
    obs_n = ckpt.obs_norm.normalize(obs.to(dtype=torch.float32))
    return ckpt.model(obs_n)

