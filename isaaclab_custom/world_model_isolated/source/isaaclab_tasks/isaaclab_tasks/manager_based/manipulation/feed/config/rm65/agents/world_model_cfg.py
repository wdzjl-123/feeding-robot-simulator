from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RM65WorldModelRunnerCfg:
    """DreamerV3/TWISTER-style world-model RL config for RM65 feed."""

    algo: str = "dreamerv3"  # "dreamerv3" or "twister"
    model_type: str = "rssm"  # "rssm" or "transformer"

    embed_dim: int = 128
    deter_dim: int = 128
    stoch_dim: int = 32
    model_dim: int = 128
    hidden_dim: int = 256
    min_std: float = 0.03

    transformer_layers: int = 4
    transformer_heads: int = 4
    context_len: int = 16

    actor_hidden_dim: int = 256
    critic_hidden_dim: int = 256
    log_std_min: float = -6.0
    log_std_max: float = -4.0

    model_lr: float = 3e-4
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4

    buffer_capacity: int = 256
    batch_size: int = 32
    seq_len: int = 16
    imagine_horizon: int = 10
    prefill_steps: int = 10

    discount: float = 0.99
    lambda_: float = 0.95
    entropy_scale: float = 1e-6
    kl_scale: float = 1.0
    free_nats: float = 1.0
    grad_clip: float = 100.0

    use_symlog: bool = False

    cpc_weight: float = 0.1
    cpc_temperature: float = 0.1
    cpc_samples: int = 256

    steps_per_iter: int = 64
    updates_per_iter: int = 1
    log_every: int = 1

    save_interval: int = 50

    def to_dict(self) -> dict:
        return self.__dict__.copy()
