from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class SequenceBatch:
    obs: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    dones: torch.Tensor
    is_first: torch.Tensor


class PerEnvSequenceBuffer:
    """Per-environment ring buffer that supports sequence sampling."""

    def __init__(
        self,
        num_envs: int,
        capacity: int,
        obs_dim: int,
        action_dim: int,
        device: str = "cpu",
    ) -> None:
        self.num_envs = int(num_envs)
        self.capacity = int(capacity)
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.device = device

        self.obs = torch.zeros((self.num_envs, self.capacity, self.obs_dim), device=self.device)
        self.actions = torch.zeros((self.num_envs, self.capacity, self.action_dim), device=self.device)
        self.rewards = torch.zeros((self.num_envs, self.capacity, 1), device=self.device)
        self.dones = torch.zeros((self.num_envs, self.capacity, 1), dtype=torch.bool, device=self.device)
        self.is_first = torch.zeros((self.num_envs, self.capacity, 1), dtype=torch.bool, device=self.device)

        self._ptr = torch.zeros((self.num_envs,), dtype=torch.long, device=self.device)
        self._size = torch.zeros((self.num_envs,), dtype=torch.long, device=self.device)

    @property
    def size(self) -> torch.Tensor:
        return self._size

    def add_batch(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        is_first: torch.Tensor,
    ) -> None:
        obs = obs.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        dones = dones.to(self.device)
        is_first = is_first.to(self.device)

        idx = self._ptr
        env_ids = torch.arange(self.num_envs, device=self.device)

        self.obs[env_ids, idx] = obs
        self.actions[env_ids, idx] = actions
        self.rewards[env_ids, idx] = rewards.unsqueeze(-1) if rewards.ndim == 1 else rewards
        self.dones[env_ids, idx] = dones.unsqueeze(-1) if dones.ndim == 1 else dones
        self.is_first[env_ids, idx] = is_first.unsqueeze(-1) if is_first.ndim == 1 else is_first

        self._ptr = (self._ptr + 1) % self.capacity
        self._size = torch.minimum(self._size + 1, torch.tensor(self.capacity, device=self.device))

    def sample_sequences(self, batch_size: int, seq_len: int, device: str) -> SequenceBatch:
        batch_size = int(batch_size)
        seq_len = int(seq_len)

        valid_envs = torch.nonzero(self._size >= seq_len, as_tuple=False).squeeze(-1)
        if valid_envs.numel() == 0:
            raise RuntimeError("Replay buffer has no sequences long enough for sampling.")

        env_choice = valid_envs[torch.randint(0, valid_envs.numel(), (batch_size,), device=self.device)]
        max_start = self._size[env_choice] - seq_len
        start = (torch.rand(batch_size, device=self.device) * (max_start + 1).float()).floor().long()
        offsets = torch.arange(seq_len, device=self.device).view(1, -1)
        idx = (start.view(-1, 1) + offsets) % self.capacity

        obs = self.obs[env_choice.unsqueeze(1), idx]
        actions = self.actions[env_choice.unsqueeze(1), idx]
        rewards = self.rewards[env_choice.unsqueeze(1), idx]
        dones = self.dones[env_choice.unsqueeze(1), idx]
        is_first = self.is_first[env_choice.unsqueeze(1), idx]

        return SequenceBatch(
            obs=obs.to(device),
            actions=actions.to(device),
            rewards=rewards.to(device),
            dones=dones.to(device),
            is_first=is_first.to(device),
        )
