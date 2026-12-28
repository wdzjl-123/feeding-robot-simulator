from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .models import (
    Actor,
    DreamerWorldModel,
    RSSMState,
    TransformerWorldModel,
    TransformerState,
    Value,
    lambda_return,
    symexp,
    symlog,
)
from .replay_buffer import PerEnvSequenceBuffer, SequenceBatch


@dataclass
class TrainMetrics:
    model_loss: float
    obs_loss: float
    reward_loss: float
    kl_loss: float
    cpc_loss: float
    actor_loss: float
    value_loss: float
    entropy: float


class WorldModelTrainer:
    def __init__(
        self,
        cfg: object,
        obs_dim: int,
        action_dim: int,
        num_envs: int,
        device: str,
    ) -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.num_envs = num_envs
        self.obs_dim = obs_dim
        self.action_dim = action_dim

        algo = getattr(cfg, "algo", "dreamerv3").lower()
        model_type = getattr(cfg, "model_type", "rssm").lower()
        if algo in {"twister", "transformer"} or model_type == "transformer":
            self.world_model = TransformerWorldModel(
                obs_dim=obs_dim,
                action_dim=action_dim,
                model_dim=cfg.model_dim,
                hidden_dim=cfg.hidden_dim,
                num_layers=cfg.transformer_layers,
                num_heads=cfg.transformer_heads,
                context_len=cfg.context_len,
            ).to(self.device)
            self._use_transformer = True
            feat_dim = cfg.model_dim
        else:
            self.world_model = DreamerWorldModel(
                obs_dim=obs_dim,
                action_dim=action_dim,
                embed_dim=cfg.embed_dim,
                deter_dim=cfg.deter_dim,
                stoch_dim=cfg.stoch_dim,
                hidden_dim=cfg.hidden_dim,
                min_std=cfg.min_std,
            ).to(self.device)
            self._use_transformer = False
            feat_dim = cfg.deter_dim + cfg.stoch_dim

        self.actor = Actor(
            feat_dim=feat_dim,
            action_dim=action_dim,
            hidden_dim=cfg.actor_hidden_dim,
            log_std_min=cfg.log_std_min,
            log_std_max=cfg.log_std_max,
        ).to(self.device)
        self.value = Value(feat_dim=feat_dim, hidden_dim=cfg.critic_hidden_dim).to(self.device)

        self.model_opt = torch.optim.Adam(self.world_model.parameters(), lr=cfg.model_lr)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.value_opt = torch.optim.Adam(self.value.parameters(), lr=cfg.critic_lr)

        self.buffer = PerEnvSequenceBuffer(
            num_envs=num_envs,
            capacity=cfg.buffer_capacity,
            obs_dim=obs_dim,
            action_dim=action_dim,
            device="cpu",
        )

        self.total_env_steps = 0
        self.state = None
        self._episode_start = torch.ones(num_envs, device=self.device, dtype=torch.bool)
        self._zero_action = torch.zeros(num_envs, action_dim, device=self.device)

    def reset(self, obs: torch.Tensor) -> None:
        self.state = self.world_model.init_state(self.num_envs, self.device)
        with torch.no_grad():
            if self._use_transformer:
                self.state = self.world_model.observe(self.state, self._zero_action, obs, self._episode_start)
            else:
                self.state, _ = self.world_model.observe(self.state, self._zero_action, obs, self._episode_start)
            self.state = self._detach_state(self.state)

    def act(self) -> torch.Tensor:
        if self.total_env_steps < self.cfg.prefill_steps:
            return torch.empty(self.num_envs, self.action_dim, device=self.device).uniform_(-1.0, 1.0)
        with torch.no_grad():
            feat = self._feat(self.state)
            dist = self.actor(feat)
            return dist.rsample()

    def observe_transition(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        reward: torch.Tensor,
        done: torch.Tensor,
        next_obs: torch.Tensor,
        episode_start: torch.Tensor,
    ) -> None:
        self.buffer.add_batch(
            obs=obs.detach().cpu(),
            actions=action.detach().cpu(),
            rewards=reward.detach().cpu(),
            dones=done.detach().cpu(),
            is_first=episode_start.detach().cpu(),
        )
        self.total_env_steps += 1
        self._episode_start = done

        with torch.no_grad():
            if self._use_transformer:
                self.state = self.world_model.observe(self.state, action, next_obs, done)
            else:
                self.state, _ = self.world_model.observe(self.state, action, next_obs, done)
            self.state = self._detach_state(self.state)

    def ready(self) -> bool:
        return (self.buffer.size.max().item() >= self.cfg.seq_len) and (self.total_env_steps >= self.cfg.prefill_steps)

    def train_step(self) -> TrainMetrics:
        batch = self.buffer.sample_sequences(self.cfg.batch_size, self.cfg.seq_len, self.device)
        model_loss, obs_loss, reward_loss, kl_loss, cpc_loss, post_state = self._train_world_model(batch)
        post_state = self._detach_state(post_state)
        actor_loss, value_loss, entropy = self._train_actor_critic(post_state)
        return TrainMetrics(
            model_loss=model_loss,
            obs_loss=obs_loss,
            reward_loss=reward_loss,
            kl_loss=kl_loss,
            cpc_loss=cpc_loss,
            actor_loss=actor_loss,
            value_loss=value_loss,
            entropy=entropy,
        )

    def _train_world_model(self, batch: SequenceBatch) -> tuple[float, float, float, float, float, object]:
        self.world_model.train()
        obs = batch.obs
        actions = batch.actions
        rewards = batch.rewards
        is_first = batch.is_first.squeeze(-1)

        if self._use_transformer:
            state = self.world_model.init_state(obs.shape[0], self.device)
            latents = []
            obs_preds = []
            reward_preds = []
            for t in range(obs.shape[1]):
                state = self.world_model.observe(state, actions[:, t], obs[:, t], is_first[:, t])
                latent = state.latent
                latents.append(latent)
                obs_preds.append(self.world_model.decode_obs(latent))
                reward_preds.append(self.world_model.predict_reward(latent))
            latents_t = torch.stack(latents, dim=1)
            obs_preds_t = torch.stack(obs_preds, dim=1)
            reward_preds_t = torch.stack(reward_preds, dim=1)
            reward_target = symlog(rewards) if self.cfg.use_symlog else rewards
            obs_loss = F.mse_loss(obs_preds_t, obs)
            reward_loss = F.mse_loss(reward_preds_t, reward_target)
            kl_loss = torch.tensor(0.0, device=self.device)
            cpc_loss = self._cpc_loss(latents_t) if self.cfg.cpc_weight > 0 else torch.tensor(0.0, device=self.device)
            model_loss = obs_loss + reward_loss + self.cfg.cpc_weight * cpc_loss
            post_state = state
        else:
            state = self.world_model.init_state(obs.shape[0], self.device)
            obs_preds = []
            reward_preds = []
            kl_terms = []
            post_states = []
            for t in range(obs.shape[1]):
                post, prior = self.world_model.observe(state, actions[:, t], obs[:, t], is_first[:, t])
                feat = self._feat(post)
                obs_preds.append(self.world_model.decode_obs(feat))
                reward_preds.append(self.world_model.predict_reward(feat))
                kl_terms.append(self._kl_divergence(post, prior))
                post_states.append(post)
                state = post
            obs_preds_t = torch.stack(obs_preds, dim=1)
            reward_preds_t = torch.stack(reward_preds, dim=1)
            reward_target = symlog(rewards) if self.cfg.use_symlog else rewards
            obs_loss = F.mse_loss(obs_preds_t, obs)
            reward_loss = F.mse_loss(reward_preds_t, reward_target)
            kl_loss = torch.mean(torch.stack(kl_terms))
            kl_loss = torch.clamp(kl_loss, min=self.cfg.free_nats)
            model_loss = obs_loss + reward_loss + self.cfg.kl_scale * kl_loss
            post_state = post_states[-1]
            cpc_loss = torch.tensor(0.0, device=self.device)

        self.model_opt.zero_grad(set_to_none=True)
        model_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.world_model.parameters(), self.cfg.grad_clip)
        self.model_opt.step()

        return (
            float(model_loss.detach().cpu()),
            float(obs_loss.detach().cpu()),
            float(reward_loss.detach().cpu()),
            float(kl_loss.detach().cpu()),
            float(cpc_loss.detach().cpu()),
            post_state,
        )

    def _train_actor_critic(self, start_state: object) -> tuple[float, float, float]:
        self.actor.train()
        self.value.train()
        self.world_model.requires_grad_(False)

        if self._use_transformer:
            state = start_state
            feats = []
            rewards = []
            entropies = []
            for _ in range(self.cfg.imagine_horizon):
                feat = state.latent
                dist = self.actor(feat)
                action = dist.rsample()
                entropies.append(dist.entropy())
                pred_obs = self.world_model.decode_obs(feat)
                state = self.world_model.observe(state, action, pred_obs, None)
                reward_pred = self.world_model.predict_reward(state.latent)
                reward = symexp(reward_pred) if self.cfg.use_symlog else reward_pred
                feats.append(state.latent)
                rewards.append(reward)
            feats_t = torch.stack(feats)
            rewards_t = torch.stack(rewards)
        else:
            state = start_state
            feats = []
            rewards = []
            entropies = []
            for _ in range(self.cfg.imagine_horizon):
                feat = self._feat(state)
                dist = self.actor(feat)
                action = dist.rsample()
                entropies.append(dist.entropy())
                state = self.world_model.imagine(state, action)
                feat_next = self._feat(state)
                reward_pred = self.world_model.predict_reward(feat_next)
                reward = symexp(reward_pred) if self.cfg.use_symlog else reward_pred
                feats.append(feat_next)
                rewards.append(reward)
            feats_t = torch.stack(feats)
            rewards_t = torch.stack(rewards)

        feats_t_detached = feats_t.detach()
        values = self.value(feats_t_detached)
        bootstrap = values[-1].detach()
        returns = lambda_return(rewards_t, torch.cat([values.detach(), bootstrap.unsqueeze(0)], dim=0), self.cfg.discount, self.cfg.lambda_)
        actor_loss = -(returns.mean() + self.cfg.entropy_scale * torch.mean(torch.stack(entropies)))

        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.grad_clip)
        self.actor_opt.step()

        value_loss = F.mse_loss(values, returns.detach())
        self.value_opt.zero_grad(set_to_none=True)
        value_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.value.parameters(), self.cfg.grad_clip)
        self.value_opt.step()
        self.world_model.requires_grad_(True)

        entropy = torch.mean(torch.stack(entropies)).detach().cpu()
        return float(actor_loss.detach().cpu()), float(value_loss.detach().cpu()), float(entropy)

    def _feat(self, state: object) -> torch.Tensor:
        if self._use_transformer:
            return state.latent
        return self.world_model.rssm.get_feat(state)

    def _detach_state(self, state: object) -> object:
        if self._use_transformer:
            return TransformerState(tokens=state.tokens.detach(), latent=state.latent.detach())
        return RSSMState(
            deter=state.deter.detach(),
            stoch=state.stoch.detach(),
            mean=state.mean.detach(),
            std=state.std.detach(),
        )

    def _kl_divergence(self, post: object, prior: object) -> torch.Tensor:
        var_ratio = (post.std.pow(2) + 1e-6) / (prior.std.pow(2) + 1e-6)
        t1 = ((post.mean - prior.mean).pow(2)) / (prior.std.pow(2) + 1e-6)
        return 0.5 * torch.sum(var_ratio + t1 - 1 + 2 * (prior.std.log() - post.std.log()), dim=-1).mean()

    def _cpc_loss(self, latents: torch.Tensor) -> torch.Tensor:
        pred = self.world_model.cpc_predictor(latents[:, :-1])
        target = latents[:, 1:]
        pred = F.normalize(pred, dim=-1)
        target = F.normalize(target, dim=-1)
        pred_f = pred.reshape(-1, pred.shape[-1])
        target_f = target.reshape(-1, target.shape[-1])
        total = pred_f.shape[0]
        samples = min(total, self.cfg.cpc_samples)
        idx = torch.randperm(total, device=pred_f.device)[:samples]
        pred_s = pred_f[idx]
        target_s = target_f[idx]
        logits = pred_s @ target_s.T / self.cfg.cpc_temperature
        labels = torch.arange(samples, device=logits.device)
        return F.cross_entropy(logits, labels)
