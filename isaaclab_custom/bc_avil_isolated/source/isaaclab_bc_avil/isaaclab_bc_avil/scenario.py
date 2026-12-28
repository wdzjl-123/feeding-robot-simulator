from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


@dataclass
class Scenario:
    name: str
    env: dict[str, str]
    spoon_offset_pos: tuple[float, float, float] | None = None
    spoon_offset_yaw_deg: float | None = None


def load_scenario(path: str | Path) -> Scenario:
    raw: dict[str, Any] = json.loads(Path(path).read_text())
    name = str(raw.get("name", Path(path).stem))
    env = {str(k): str(v) for k, v in dict(raw.get("env", {})).items()}
    spoon = raw.get("spoon_offset", None)
    spoon_offset_pos = None
    spoon_offset_yaw_deg = None
    if isinstance(spoon, dict):
        if "pos" in spoon and spoon["pos"] is not None:
            p = spoon["pos"]
            spoon_offset_pos = (float(p[0]), float(p[1]), float(p[2]))
        if "yaw_deg" in spoon and spoon["yaw_deg"] is not None:
            spoon_offset_yaw_deg = float(spoon["yaw_deg"])
    return Scenario(name=name, env=env, spoon_offset_pos=spoon_offset_pos, spoon_offset_yaw_deg=spoon_offset_yaw_deg)


def apply_env_overrides(env_overrides: dict[str, str]) -> None:
    for k, v in env_overrides.items():
        os.environ[str(k)] = str(v)


def _quat_from_yaw_deg(yaw_deg: float, device) -> torch.Tensor:
    yaw = torch.tensor(float(yaw_deg) * 3.141592653589793 / 180.0, device=device, dtype=torch.float32)
    half = 0.5 * yaw
    return torch.stack([torch.cos(half), torch.zeros_like(half), torch.zeros_like(half), torch.sin(half)])


def apply_spoon_offset_noise(cmd_term, *, pos: tuple[float, float, float] | None, yaw_deg: float | None) -> None:
    """Applies a fixed spoon extrinsic offset to the command term (simulating calibration error)."""
    if pos is not None:
        cmd_term._spoon_offset_pos = torch.tensor(list(pos), device=cmd_term.device, dtype=torch.float32)  # noqa: SLF001
    if yaw_deg is not None:
        cmd_term._spoon_offset_quat = _quat_from_yaw_deg(float(yaw_deg), device=cmd_term.device)  # noqa: SLF001

