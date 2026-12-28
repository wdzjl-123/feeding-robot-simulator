from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * (torch.expm1(x.abs()))


def build_mlp(in_dim: int, hidden_dims: list[int], out_dim: int, act: nn.Module = nn.ELU) -> nn.Sequential:
    layers: list[nn.Module] = []
    last = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(last, h))
        layers.append(act())
        last = h
    layers.append(nn.Linear(last, out_dim))
    return nn.Sequential(*layers)


@dataclass
class RSSMState:
    deter: torch.Tensor
    stoch: torch.Tensor
    mean: torch.Tensor
    std: torch.Tensor


class RSSM(nn.Module):
    def __init__(
        self,
        action_dim: int,
        deter_dim: int,
        stoch_dim: int,
        embed_dim: int,
        hidden_dim: int,
        min_std: float = 0.1,
    ) -> None:
        super().__init__()
        self.deter_dim = deter_dim
        self.stoch_dim = stoch_dim
        self.min_std = min_std

        self.gru = nn.GRUCell(stoch_dim + action_dim, deter_dim)
        self.prior = build_mlp(deter_dim, [hidden_dim], stoch_dim * 2)
        self.post = build_mlp(deter_dim + embed_dim, [hidden_dim], stoch_dim * 2)

    def init_state(self, batch_size: int, device: torch.device | str) -> RSSMState:
        deter = torch.zeros(batch_size, self.deter_dim, device=device)
        stoch = torch.zeros(batch_size, self.stoch_dim, device=device)
        mean = torch.zeros(batch_size, self.stoch_dim, device=device)
        std = torch.ones(batch_size, self.stoch_dim, device=device)
        return RSSMState(deter=deter, stoch=stoch, mean=mean, std=std)

    def _stats(self, params: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, std = params.chunk(2, dim=-1)
        std = F.softplus(std) + self.min_std
        return mean, std

    def _reset(self, state: RSSMState, is_first: torch.Tensor) -> RSSMState:
        if is_first is None:
            return state
        mask = (~is_first.bool()).float().unsqueeze(-1)
        return RSSMState(
            deter=state.deter * mask,
            stoch=state.stoch * mask,
            mean=state.mean * mask,
            std=state.std * mask + (1.0 - mask),
        )

    def observe(
        self,
        prev_state: RSSMState,
        action: torch.Tensor,
        embed: torch.Tensor,
        is_first: torch.Tensor | None,
    ) -> tuple[RSSMState, RSSMState]:
        prev_state = self._reset(prev_state, is_first)
        x = torch.cat([prev_state.stoch, action], dim=-1)
        deter = self.gru(x, prev_state.deter)
        prior_mean, prior_std = self._stats(self.prior(deter))
        post_mean, post_std = self._stats(self.post(torch.cat([deter, embed], dim=-1)))
        stoch = post_mean + post_std * torch.randn_like(post_mean)
        post = RSSMState(deter=deter, stoch=stoch, mean=post_mean, std=post_std)
        prior = RSSMState(deter=deter, stoch=stoch, mean=prior_mean, std=prior_std)
        return post, prior

    def imagine(self, prev_state: RSSMState, action: torch.Tensor) -> RSSMState:
        x = torch.cat([prev_state.stoch, action], dim=-1)
        deter = self.gru(x, prev_state.deter)
        mean, std = self._stats(self.prior(deter))
        stoch = mean + std * torch.randn_like(mean)
        return RSSMState(deter=deter, stoch=stoch, mean=mean, std=std)

    def get_feat(self, state: RSSMState) -> torch.Tensor:
        return torch.cat([state.deter, state.stoch], dim=-1)


class DreamerWorldModel(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        embed_dim: int,
        deter_dim: int,
        stoch_dim: int,
        hidden_dim: int,
        min_std: float,
    ) -> None:
        super().__init__()
        self.encoder = build_mlp(obs_dim, [hidden_dim], embed_dim)
        self.rssm = RSSM(action_dim, deter_dim, stoch_dim, embed_dim, hidden_dim, min_std)
        self.decoder = build_mlp(deter_dim + stoch_dim, [hidden_dim], obs_dim)
        self.reward_head = build_mlp(deter_dim + stoch_dim, [hidden_dim], 1)

    def init_state(self, batch_size: int, device: torch.device | str) -> RSSMState:
        return self.rssm.init_state(batch_size, device)

    def observe(
        self,
        prev_state: RSSMState,
        action: torch.Tensor,
        obs: torch.Tensor,
        is_first: torch.Tensor | None,
    ) -> tuple[RSSMState, RSSMState]:
        embed = self.encoder(obs)
        return self.rssm.observe(prev_state, action, embed, is_first)

    def imagine(self, prev_state: RSSMState, action: torch.Tensor) -> RSSMState:
        return self.rssm.imagine(prev_state, action)

    def decode_obs(self, feat: torch.Tensor) -> torch.Tensor:
        return self.decoder(feat)

    def predict_reward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.reward_head(feat)


@dataclass
class TransformerState:
    tokens: torch.Tensor
    latent: torch.Tensor


class TransformerWorldModel(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        model_dim: int,
        hidden_dim: int,
        num_layers: int,
        num_heads: int,
        context_len: int,
    ) -> None:
        super().__init__()
        self.model_dim = model_dim
        self.context_len = context_len

        self.obs_embed = build_mlp(obs_dim, [hidden_dim], model_dim)
        self.action_embed = build_mlp(action_dim, [hidden_dim], model_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.latent_proj = nn.Linear(model_dim, model_dim)

        self.decoder = build_mlp(model_dim, [hidden_dim], obs_dim)
        self.reward_head = build_mlp(model_dim, [hidden_dim], 1)
        self.cpc_predictor = build_mlp(model_dim, [hidden_dim], model_dim)

        self.register_buffer("_causal_mask", self._build_causal_mask(context_len), persistent=False)

    def _build_causal_mask(self, length: int) -> torch.Tensor:
        mask = torch.triu(torch.ones(length, length), diagonal=1).bool()
        return mask

    def init_state(self, batch_size: int, device: torch.device | str) -> TransformerState:
        tokens = torch.zeros(batch_size, self.context_len, self.model_dim, device=device)
        latent = torch.zeros(batch_size, self.model_dim, device=device)
        return TransformerState(tokens=tokens, latent=latent)

    def _reset_tokens(self, state: TransformerState, is_first: torch.Tensor | None) -> TransformerState:
        if is_first is None:
            return state
        mask = (~is_first.bool()).float().unsqueeze(-1).unsqueeze(-1)
        tokens = state.tokens * mask
        latent = state.latent * mask.squeeze(-1)
        return TransformerState(tokens=tokens, latent=latent)

    def observe(
        self,
        prev_state: TransformerState,
        action: torch.Tensor,
        obs: torch.Tensor,
        is_first: torch.Tensor | None,
    ) -> TransformerState:
        state = self._reset_tokens(prev_state, is_first)
        token = self.obs_embed(obs) + self.action_embed(action)
        tokens = torch.roll(state.tokens, shifts=-1, dims=1)
        tokens[:, -1, :] = token
        mask = self._causal_mask.to(tokens.device)
        out = self.transformer(tokens, mask=mask)
        latent = self.latent_proj(out[:, -1, :])
        return TransformerState(tokens=tokens, latent=latent)

    def decode_obs(self, latent: torch.Tensor) -> torch.Tensor:
        return self.decoder(latent)

    def predict_reward(self, latent: torch.Tensor) -> torch.Tensor:
        return self.reward_head(latent)


class TanhNormal:
    def __init__(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.mean = mean
        self.std = std
        self.base = torch.distributions.Normal(mean, std)

    def rsample(self) -> torch.Tensor:
        x = self.base.rsample()
        return torch.tanh(x)

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        eps = 1e-6
        atanh = 0.5 * (torch.log1p(value + eps) - torch.log1p(-value + eps))
        log_prob = self.base.log_prob(atanh) - torch.log(1 - value.pow(2) + eps)
        return log_prob.sum(dim=-1, keepdim=True)

    def entropy(self) -> torch.Tensor:
        return self.base.entropy().sum(dim=-1, keepdim=True)


class Actor(nn.Module):
    def __init__(
        self,
        feat_dim: int,
        action_dim: int,
        hidden_dim: int,
        log_std_min: float,
        log_std_max: float,
    ) -> None:
        super().__init__()
        self.net = build_mlp(feat_dim, [hidden_dim, hidden_dim], action_dim * 2)
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

    def forward(self, feat: torch.Tensor) -> TanhNormal:
        mean, log_std = self.net(feat).chunk(2, dim=-1)
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        std = torch.exp(log_std)
        return TanhNormal(mean, std)


class Value(nn.Module):
    def __init__(self, feat_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = build_mlp(feat_dim, [hidden_dim, hidden_dim], 1)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.net(feat)


def lambda_return(rewards: torch.Tensor, values: torch.Tensor, discount: float, lambda_: float) -> torch.Tensor:
    returns = torch.zeros_like(rewards)
    next_value = values[-1]
    for t in reversed(range(rewards.shape[0])):
        next_value = rewards[t] + discount * ((1 - lambda_) * values[t + 1] + lambda_ * next_value)
        returns[t] = next_value
    return returns
