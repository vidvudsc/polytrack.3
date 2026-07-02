from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

import torch
from torch import nn
from torch.distributions import Categorical, Normal


def _orthogonal_init(module: nn.Module, gain: float = 1.0) -> None:
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain)
        nn.init.constant_(module.bias, 0.0)


class ActorCritic(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_size: int,
        action_type: str,
        *,
        head_type: str = "mlp",
        recurrent: bool = False,
        sequence_frames: int = 1,
        sequence_feature_dim: int = 0,
        tokens_per_frame: int = 1,
        token_feature_dim: int = 0,
        extra_obs_dim: int = 0,
    ) -> None:
        super().__init__()
        self.action_type = action_type
        if head_type not in {"mlp", "gru", "transformer"}:
            raise ValueError(f"Unsupported head_type: {head_type}")
        self.head_type = "gru" if bool(recurrent) and head_type == "mlp" else head_type
        self.recurrent = self.head_type == "gru"
        self.sequence_frames = max(int(sequence_frames), 1)
        self.sequence_feature_dim = max(int(sequence_feature_dim), 0)
        self.tokens_per_frame = max(int(tokens_per_frame), 1)
        self.token_feature_dim = max(int(token_feature_dim), 0)
        self.extra_obs_dim = max(int(extra_obs_dim), 0)
        self.cls_token = None
        self.frame_embedding = None
        self.token_embedding = None
        self.token_projection = None
        self.transformer = None
        if self.head_type == "gru":
            expected_dim = self.sequence_frames * self.sequence_feature_dim + self.extra_obs_dim
            if self.sequence_feature_dim <= 0 or expected_dim != obs_dim:
                raise ValueError("Invalid recurrent observation shape")
            self.frame_encoder = nn.Sequential(
                nn.Linear(self.sequence_feature_dim, hidden_size),
                nn.Tanh(),
            )
            self.gru = nn.GRU(hidden_size, hidden_size, batch_first=True)
            self.extra_encoder = (
                nn.Sequential(nn.Linear(self.extra_obs_dim, hidden_size), nn.Tanh())
                if self.extra_obs_dim > 0
                else None
            )
            self.post = nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.Tanh(),
            )
            self.trunk = None
        elif self.head_type == "transformer":
            token_count = self.sequence_frames * self.tokens_per_frame
            expected_dim = token_count * self.token_feature_dim + self.extra_obs_dim
            if self.token_feature_dim <= 0 or token_count <= 0 or expected_dim != obs_dim:
                raise ValueError("Invalid transformer observation shape")
            num_heads = 4 if hidden_size % 4 == 0 else 2 if hidden_size % 2 == 0 else 1
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=hidden_size,
                nhead=num_heads,
                dim_feedforward=hidden_size * 2,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=False,
            )
            self.token_projection = nn.Linear(self.token_feature_dim, hidden_size)
            self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_size))
            self.frame_embedding = nn.Parameter(torch.zeros(1, self.sequence_frames, 1, hidden_size))
            self.token_embedding = nn.Parameter(torch.zeros(1, 1, self.tokens_per_frame, hidden_size))
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
            self.extra_encoder = (
                nn.Sequential(nn.Linear(self.extra_obs_dim, hidden_size), nn.Tanh())
                if self.extra_obs_dim > 0
                else None
            )
            self.post = nn.Sequential(
                nn.LayerNorm(hidden_size),
                nn.Linear(hidden_size, hidden_size),
                nn.Tanh(),
            )
            self.trunk = None
            self.frame_encoder = None
            self.gru = None
        else:
            self.trunk = nn.Sequential(
                nn.Linear(obs_dim, hidden_size),
                nn.Tanh(),
                nn.Linear(hidden_size, hidden_size),
                nn.Tanh(),
            )
            self.frame_encoder = None
            self.gru = None
            self.extra_encoder = None
            self.post = None
        self.policy = nn.Linear(hidden_size, act_dim)
        self.value = nn.Linear(hidden_size, 1)
        if action_type == "continuous":
            self.log_std = nn.Parameter(torch.full((act_dim,), -0.5))
        else:
            self.log_std = None

        self.apply(lambda module: _orthogonal_init(module, gain=2**0.5))
        _orthogonal_init(self.policy, gain=0.01)
        _orthogonal_init(self.value, gain=1.0)

    def forward(self, observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.head_type == "gru":
            sequence_end = self.sequence_frames * self.sequence_feature_dim
            sequence = observations[:, :sequence_end].reshape(
                observations.shape[0],
                self.sequence_frames,
                self.sequence_feature_dim,
            )
            assert self.frame_encoder is not None
            assert self.gru is not None
            encoded = self.frame_encoder(sequence)
            _, hidden = self.gru(encoded)
            features = hidden[-1]
            if self.extra_obs_dim > 0 and self.extra_encoder is not None:
                features = features + self.extra_encoder(observations[:, sequence_end:])
            assert self.post is not None
            features = self.post(features)
        elif self.head_type == "transformer":
            sequence_end = self.sequence_frames * self.tokens_per_frame * self.token_feature_dim
            tokens = observations[:, :sequence_end].reshape(
                observations.shape[0],
                self.sequence_frames,
                self.tokens_per_frame,
                self.token_feature_dim,
            )
            assert self.token_projection is not None
            assert self.cls_token is not None
            assert self.frame_embedding is not None
            assert self.token_embedding is not None
            assert self.transformer is not None
            encoded_tokens = self.token_projection(tokens)
            encoded_tokens = encoded_tokens + self.frame_embedding + self.token_embedding
            encoded_tokens = encoded_tokens.reshape(
                observations.shape[0],
                self.sequence_frames * self.tokens_per_frame,
                encoded_tokens.shape[-1],
            )
            cls_tokens = self.cls_token.expand(observations.shape[0], -1, -1)
            encoded = self.transformer(torch.cat((cls_tokens, encoded_tokens), dim=1))
            features = encoded[:, 0, :]
            if self.extra_obs_dim > 0 and self.extra_encoder is not None:
                features = features + self.extra_encoder(observations[:, sequence_end:])
            assert self.post is not None
            features = self.post(features)
        else:
            assert self.trunk is not None
            features = self.trunk(observations)
        return self.policy(features), self.value(features).squeeze(-1)


@dataclass
class RolloutBuffer:
    observations: List[List[float]] = field(default_factory=list)
    actions: List[Any] = field(default_factory=list)
    log_probs: List[float] = field(default_factory=list)
    returns: List[float] = field(default_factory=list)
    advantages: List[float] = field(default_factory=list)
    values: List[float] = field(default_factory=list)

    def clear(self) -> None:
        self.observations.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.returns.clear()
        self.advantages.clear()
        self.values.clear()

    def add(
        self,
        observation: List[float],
        action: Any,
        log_prob: float,
        return_value: float,
        advantage: float,
        value: float,
    ) -> None:
        self.observations.append(list(observation))
        self.actions.append(list(action) if isinstance(action, list) else int(action))
        self.log_probs.append(float(log_prob))
        self.returns.append(float(return_value))
        self.advantages.append(float(advantage))
        self.values.append(float(value))

    def __len__(self) -> int:
        return len(self.actions)


class PPOAgent:
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        action_type: str = "discrete",
        hidden_size: int = 256,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_ratio: float = 0.2,
        train_epochs: int = 8,
        batch_size: int = 256,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        target_kl: float = 0.03,
        head_type: str = "mlp",
        recurrent: bool = False,
        sequence_frames: int = 1,
        sequence_feature_dim: int = 0,
        tokens_per_frame: int = 1,
        token_feature_dim: int = 0,
        extra_obs_dim: int = 0,
        device: str = "cpu",
    ) -> None:
        if action_type not in {"discrete", "continuous"}:
            raise ValueError(f"Unsupported action_type: {action_type}")
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.action_type = action_type
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_ratio = clip_ratio
        self.train_epochs = train_epochs
        self.batch_size = batch_size
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.target_kl = target_kl
        if head_type not in {"mlp", "gru", "transformer"}:
            raise ValueError(f"Unsupported head_type: {head_type}")
        self.head_type = "gru" if bool(recurrent) and head_type == "mlp" else head_type
        self.recurrent = self.head_type == "gru"
        self.sequence_frames = max(int(sequence_frames), 1)
        self.sequence_feature_dim = max(int(sequence_feature_dim), 0)
        self.tokens_per_frame = max(int(tokens_per_frame), 1)
        self.token_feature_dim = max(int(token_feature_dim), 0)
        self.extra_obs_dim = max(int(extra_obs_dim), 0)
        self.device = torch.device(device)
        self.model = ActorCritic(
            obs_dim,
            act_dim,
            hidden_size,
            action_type,
            head_type=self.head_type,
            recurrent=self.recurrent,
            sequence_frames=self.sequence_frames,
            sequence_feature_dim=self.sequence_feature_dim,
            tokens_per_frame=self.tokens_per_frame,
            token_feature_dim=self.token_feature_dim,
            extra_obs_dim=self.extra_obs_dim,
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate, eps=1e-5)
        self.buffer = RolloutBuffer()

    def _distribution(self, policy_output: torch.Tensor) -> Categorical | Normal:
        if self.action_type == "continuous":
            if self.model.log_std is None:
                raise RuntimeError("Continuous policy is missing log_std")
            std = self.model.log_std.exp().expand_as(policy_output).clamp(0.05, 2.0)
            return Normal(policy_output, std)
        return Categorical(logits=policy_output)

    @staticmethod
    def _continuous_log_prob(distribution: Normal, action: torch.Tensor) -> torch.Tensor:
        clipped = action.clamp(-0.999999, 0.999999)
        raw_action = torch.atanh(clipped)
        log_prob = distribution.log_prob(raw_action) - torch.log(1.0 - clipped.pow(2) + 1e-6)
        return log_prob.sum(dim=-1)

    @staticmethod
    def _continuous_entropy(distribution: Normal) -> torch.Tensor:
        return distribution.entropy().sum(dim=-1)

    def select_action(self, observation: List[float]) -> tuple[Any, float, float]:
        obs_tensor = torch.tensor(observation, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            policy_output, value = self.model(obs_tensor)
            distribution = self._distribution(policy_output)
            if self.action_type == "continuous":
                raw_action = distribution.sample()
                action_tensor = torch.tanh(raw_action)
                log_prob = (
                    distribution.log_prob(raw_action)
                    - torch.log(1.0 - action_tensor.pow(2) + 1e-6)
                ).sum(dim=-1)
                action: Any = [float(value) for value in action_tensor.squeeze(0).tolist()]
            else:
                action_tensor = distribution.sample()
                log_prob = distribution.log_prob(action_tensor)
                action = int(action_tensor.item())
        return action, float(log_prob.item()), float(value.item())

    def value_only(self, observation: List[float]) -> float:
        obs_tensor = torch.tensor(observation, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            _, value = self.model(obs_tensor)
        return float(value.item())

    def action_log_prob_and_value(self, observation: List[float], action: Any) -> tuple[float, float]:
        obs_tensor = torch.tensor(observation, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            policy_output, value = self.model(obs_tensor)
            distribution = self._distribution(policy_output)
            if self.action_type == "continuous":
                action_tensor = torch.tensor([action], dtype=torch.float32, device=self.device)
                log_prob = self._continuous_log_prob(distribution, action_tensor)
            else:
                action_tensor = torch.tensor([int(action)], dtype=torch.int64, device=self.device)
                log_prob = distribution.log_prob(action_tensor)
        return float(log_prob.item()), float(value.item())

    def update(self) -> Dict[str, float]:
        if len(self.buffer) == 0:
            return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "kl": 0.0}

        observations = torch.tensor(self.buffer.observations, dtype=torch.float32, device=self.device)
        if self.action_type == "continuous":
            actions = torch.tensor(self.buffer.actions, dtype=torch.float32, device=self.device)
        else:
            actions = torch.tensor(self.buffer.actions, dtype=torch.int64, device=self.device)
        old_log_probs = torch.tensor(self.buffer.log_probs, dtype=torch.float32, device=self.device)
        returns = torch.tensor(self.buffer.returns, dtype=torch.float32, device=self.device)
        advantages = torch.tensor(self.buffer.advantages, dtype=torch.float32, device=self.device)
        old_values = torch.tensor(self.buffer.values, dtype=torch.float32, device=self.device)
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        total_kl = 0.0
        batches = 0
        total_samples = observations.shape[0]

        for _ in range(self.train_epochs):
            permutation = torch.randperm(total_samples, device=self.device)
            stop_early = False
            for start in range(0, total_samples, self.batch_size):
                batch_indices = permutation[start : start + self.batch_size]
                batch_obs = observations[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_returns = returns[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_old_values = old_values[batch_indices]

                policy_output, values_pred = self.model(batch_obs)
                distribution = self._distribution(policy_output)
                if self.action_type == "continuous":
                    log_probs = self._continuous_log_prob(distribution, batch_actions)
                    entropy = self._continuous_entropy(distribution).mean()
                else:
                    log_probs = distribution.log_prob(batch_actions)
                    entropy = distribution.entropy().mean()

                ratio = torch.exp(log_probs - batch_old_log_probs)
                unclipped = ratio * batch_advantages
                clipped = torch.clamp(ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * batch_advantages
                policy_loss = -torch.min(unclipped, clipped).mean()

                values_clipped = batch_old_values + (values_pred - batch_old_values).clamp(-self.clip_ratio, self.clip_ratio)
                value_loss_unclipped = (batch_returns - values_pred).pow(2)
                value_loss_clipped = (batch_returns - values_clipped).pow(2)
                value_loss = 0.5 * torch.max(value_loss_unclipped, value_loss_clipped).mean()

                loss = policy_loss + value_loss * self.value_coef - entropy * self.entropy_coef

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = (batch_old_log_probs - log_probs).mean().clamp_min(0.0)
                    if self.target_kl > 0.0 and approx_kl > self.target_kl * 1.5:
                        stop_early = True

                total_policy_loss += float(policy_loss.item())
                total_value_loss += float(value_loss.item())
                total_entropy += float(entropy.item())
                total_kl += float(approx_kl.item())
                batches += 1

                if stop_early:
                    break
            if stop_early:
                break

        self.buffer.clear()
        divisor = max(batches, 1)
        return {
            "policy_loss": total_policy_loss / divisor,
            "value_loss": total_value_loss / divisor,
            "entropy": total_entropy / divisor,
            "kl": total_kl / divisor,
        }

    def save(self, path: str) -> None:
        torch.save(
            {
                "obs_dim": self.obs_dim,
                "act_dim": self.act_dim,
                "action_type": self.action_type,
                "head_type": self.head_type,
                "recurrent": self.recurrent,
                "sequence_frames": self.sequence_frames,
                "sequence_feature_dim": self.sequence_feature_dim,
                "tokens_per_frame": self.tokens_per_frame,
                "token_feature_dim": self.token_feature_dim,
                "extra_obs_dim": self.extra_obs_dim,
                "state_dict": self.model.state_dict(),
            },
            path,
        )

    def load(self, path: str) -> None:
        payload = torch.load(path, map_location=self.device)
        if (
            payload.get("obs_dim") != self.obs_dim
            or payload.get("act_dim") != self.act_dim
            or payload.get("action_type", "discrete") != self.action_type
            or payload.get("head_type", "gru" if bool(payload.get("recurrent", False)) else "mlp") != self.head_type
            or bool(payload.get("recurrent", False)) != self.recurrent
            or int(payload.get("sequence_frames", 1)) != self.sequence_frames
            or int(payload.get("sequence_feature_dim", 0)) != self.sequence_feature_dim
            or int(payload.get("tokens_per_frame", 1)) != self.tokens_per_frame
            or int(payload.get("token_feature_dim", 0)) != self.token_feature_dim
            or int(payload.get("extra_obs_dim", 0)) != self.extra_obs_dim
        ):
            return
        self.model.load_state_dict(payload["state_dict"])
