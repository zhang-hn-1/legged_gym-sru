"""Frame-stacked SRU actor-critic for common legged_gym/rsl_rl interfaces.

This file is intentionally self-contained except for ``rotunbot_sru``.  It is
compatible with a non-recurrent PPO storage when actor observations contain a
flattened history ``[batch, history_steps * single_observation_size]``.

Copy this file into ``legged_gym/legged_gym/lh/`` and adjust the import path if
needed.  The exact constructor used by custom Rotunbot forks may differ; use
``num_proprio_obs`` and ``in_channels`` to describe the flattened history.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
from torch import Tensor, nn
from torch.distributions import Normal

from rotunbot_sru.memory import SRUMemoryEncoder, build_mlp


class ActorCriticSRULH(nn.Module):
    is_recurrent = False  # fixed-window mode; no recurrent PPO storage required

    def __init__(
        self,
        num_short_obs: int,
        num_proprio_obs: int,
        num_critic_obs: int,
        num_actions: int,
        in_channels: int = 10,
        sru_hidden_size: int = 128,
        sru_memory_size: int = 32,
        sru_num_layers: int = 1,
        spatial_feature_mode: str = "rotunbot_18d",
        spatial_indices: Optional[Sequence[int]] = None,
        actor_hidden_dims: Sequence[int] = (256, 256, 128),
        critic_hidden_dims: Sequence[int] = (256, 256, 128),
        activation: str = "elu",
        init_noise_std: float = 1.0,
        **kwargs,
    ) -> None:
        super().__init__()
        del kwargs
        if in_channels <= 0:
            raise ValueError("in_channels must be positive")
        if num_proprio_obs <= 0:
            raise ValueError("num_proprio_obs must be the single-frame observation size")
        if num_short_obs <= 0:
            raise ValueError("num_short_obs must be positive")

        self.num_short_obs = int(num_short_obs)
        self.num_proprio_obs = int(num_proprio_obs)
        self.num_critic_obs = int(num_critic_obs)
        self.num_actions = int(num_actions)
        self.in_channels = int(in_channels)
        self.expected_actor_obs = self.in_channels * self.num_proprio_obs

        self.spatial_feature_mode = spatial_feature_mode.lower()
        if self.spatial_feature_mode == "rotunbot_18d":
            if self.num_proprio_obs < 14:
                raise ValueError("rotunbot_18d mode requires at least 14 features per frame")
            indices = []
            spatial_size = 9
        elif self.spatial_feature_mode == "indices":
            indices = list(range(self.num_proprio_obs)) if spatial_indices is None else list(spatial_indices)
            if not indices:
                raise ValueError("spatial_indices cannot be empty")
            if min(indices) < 0 or max(indices) >= self.num_proprio_obs:
                raise ValueError("spatial_indices must index a single observation frame")
            spatial_size = len(indices)
        else:
            raise ValueError("spatial_feature_mode must be rotunbot_18d or indices")
        self.register_buffer("spatial_indices", torch.tensor(indices, dtype=torch.long), persistent=True)

        self.memory = SRUMemoryEncoder(
            observation_size=self.num_proprio_obs,
            spatial_size=spatial_size,
            hidden_size=sru_hidden_size,
            memory_size=sru_memory_size,
            num_layers=sru_num_layers,
            activation=activation,
        )
        self.actor = build_mlp(
            self.num_short_obs + sru_memory_size,
            actor_hidden_dims,
            self.num_actions,
            activation,
        )
        self.critic = build_mlp(
            self.num_critic_obs,
            critic_hidden_dims,
            1,
            activation,
        )
        self.std = nn.Parameter(init_noise_std * torch.ones(self.num_actions))
        self.distribution: Optional[Normal] = None
        Normal.set_default_validate_args(False)

    def _history(self, observations: Tensor) -> Tensor:
        if observations.ndim == 3:
            if observations.shape[1:] != (self.in_channels, self.num_proprio_obs):
                raise ValueError(
                    "3-D observations must have shape "
                    f"[batch, {self.in_channels}, {self.num_proprio_obs}]"
                )
            return observations
        if observations.ndim != 2 or observations.shape[-1] != self.expected_actor_obs:
            raise ValueError(
                f"actor observations must have {self.expected_actor_obs} flattened features; "
                f"got {tuple(observations.shape)}"
            )
        return observations.reshape(-1, self.in_channels, self.num_proprio_obs)

    def _extract_spatial(self, history: Tensor) -> Tensor:
        if self.spatial_feature_mode == "indices":
            return history.index_select(-1, self.spatial_indices)

        # Expected single-frame layout:
        # 0:2 command_xy, 2:4 position_xy, 4:8 quaternion,
        # 8:11 linear velocity, 11:14 angular velocity.
        relative_goal = history[..., 0:2] - history[..., 2:4]
        quaternion = history[..., 4:8]
        linear_velocity_xy = history[..., 8:10]
        angular_velocity_z = history[..., 13:14]
        return torch.cat(
            (relative_goal, quaternion, linear_velocity_xy, angular_velocity_z),
            dim=-1,
        )

    def _actor_features(self, observations: Tensor) -> Tensor:
        history = self._history(observations)
        spatial = self._extract_spatial(history)
        memory = self.memory(history, spatial)
        flat = history.reshape(history.shape[0], -1)
        if self.num_short_obs > flat.shape[-1]:
            raise ValueError("num_short_obs exceeds the flattened observation history")
        short_history = flat[:, -self.num_short_obs :]
        return torch.cat((short_history, memory), dim=-1)

    def update_distribution(self, observations: Tensor) -> None:
        mean = self.actor(self._actor_features(observations))
        std = mean * 0.0 + self.std.clamp_min(1e-6)
        self.distribution = Normal(mean, std)

    def act(self, observations: Tensor, **kwargs) -> Tensor:
        del kwargs
        self.update_distribution(observations)
        assert self.distribution is not None
        return self.distribution.sample()

    def act_inference(self, observations: Tensor) -> Tensor:
        return self.actor(self._actor_features(observations))

    def evaluate(self, critic_observations: Tensor, **kwargs) -> Tensor:
        del kwargs
        return self.critic(critic_observations)

    def get_actions_log_prob(self, actions: Tensor) -> Tensor:
        if self.distribution is None:
            raise RuntimeError("act() or update_distribution() must be called first")
        return self.distribution.log_prob(actions).sum(dim=-1)

    def reset(self, dones: Optional[Tensor] = None) -> None:
        del dones  # fixed-window mode has no persistent hidden state

    @property
    def action_mean(self) -> Tensor:
        if self.distribution is None:
            raise RuntimeError("distribution has not been initialized")
        return self.distribution.mean

    @property
    def action_std(self) -> Tensor:
        if self.distribution is None:
            raise RuntimeError("distribution has not been initialized")
        return self.distribution.stddev

    @property
    def entropy(self) -> Tensor:
        if self.distribution is None:
            raise RuntimeError("distribution has not been initialized")
        return self.distribution.entropy().sum(dim=-1)
