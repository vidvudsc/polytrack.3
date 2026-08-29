from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List

import torch
from torch import nn
from torch.distributions import Categorical
from tensordict import TensorDict
from tensordict.nn import TensorDictModule
from torchrl.modules import ProbabilisticActor, ValueOperator
from torchrl.objectives import ClipPPOLoss


def _orthogonal_init(module: nn.Module, gain: float = 2**0.5) -> None:
    if isinstance(module, (nn.Linear, nn.Conv2d)):
        nn.init.orthogonal_(module.weight, gain)
        if module.bias is not None:
            nn.init.constant_(module.bias, 0.0)


def _group_count(channels: int) -> int:
    for groups in (8, 6, 4, 3, 2):
        if channels % groups == 0:
            return groups
    return 1


class ResidualConvBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        groups = _group_count(channels)
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, channels),
        )
        self.activation = nn.SiLU()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.activation(inputs + self.block(inputs))


class VisualObservationEncoder(nn.Module):
    """A compact residual CNN trained end-to-end with PPO."""

    def __init__(
        self,
        *,
        hidden_size: int,
        image_width: int,
        image_height: int,
        frame_stack: int,
        extra_obs_dim: int,
    ) -> None:
        super().__init__()
        self.image_width = int(image_width)
        self.image_height = int(image_height)
        self.frame_stack = int(frame_stack)
        self.extra_obs_dim = int(extra_obs_dim)
        self.pixel_dim = self.image_width * self.image_height * 3 * self.frame_stack
        input_channels = self.frame_stack * 3
        self.visual = nn.Sequential(
            nn.Conv2d(input_channels, 24, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(_group_count(24), 24),
            nn.SiLU(),
            nn.Conv2d(24, 32, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(_group_count(32), 32),
            nn.SiLU(),
            ResidualConvBlock(32),
            nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(_group_count(48), 48),
            nn.SiLU(),
            ResidualConvBlock(48),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(_group_count(64), 64),
            nn.SiLU(),
            ResidualConvBlock(64),
            nn.AdaptiveAvgPool2d((3, 5)),
            nn.Flatten(),
            nn.Linear(64 * 3 * 5, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.SiLU(),
        )
        if self.extra_obs_dim > 0:
            auxiliary_size = max(hidden_size // 2, 32)
            self.auxiliary = nn.Sequential(
                nn.Linear(self.extra_obs_dim, auxiliary_size),
                nn.LayerNorm(auxiliary_size),
                nn.SiLU(),
            )
            self.fusion = nn.Sequential(
                nn.Linear(hidden_size + auxiliary_size, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.SiLU(),
            )
        else:
            self.auxiliary = None
            self.fusion = None

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        pixels = observations[:, : self.pixel_dim].reshape(
            observations.shape[0],
            self.frame_stack,
            self.image_height,
            self.image_width,
            3,
        )
        images = pixels.permute(0, 1, 4, 2, 3).reshape(
            observations.shape[0],
            self.frame_stack * 3,
            self.image_height,
            self.image_width,
        )
        visual_features = self.visual(images.mul(2.0).sub(1.0))
        if self.extra_obs_dim <= 0:
            return visual_features
        assert self.auxiliary is not None and self.fusion is not None
        auxiliary_features = self.auxiliary(observations[:, self.pixel_dim :])
        return self.fusion(torch.cat((visual_features, auxiliary_features), dim=-1))


class EncodedHead(nn.Module):
    def __init__(self, encoder: VisualObservationEncoder, hidden_size: int, output_size: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(hidden_size, output_size)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(observations))


class ActorCritic(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_size: int,
        *,
        encoder_type: str = "mlp",
        image_width: int = 0,
        image_height: int = 0,
        frame_stack: int = 1,
        extra_obs_dim: int = 0,
    ) -> None:
        super().__init__()
        if encoder_type not in {"mlp", "cnn"}:
            raise ValueError(f"Unsupported observation encoder: {encoder_type}")
        self.encoder_type = encoder_type
        if encoder_type == "cnn":
            expected_dim = int(image_width) * int(image_height) * 3 * int(frame_stack) + int(extra_obs_dim)
            if min(int(image_width), int(image_height), int(frame_stack)) <= 0 or expected_dim != obs_dim:
                raise ValueError("Invalid visual observation shape")
            shared_encoder = VisualObservationEncoder(
                hidden_size=hidden_size,
                image_width=image_width,
                image_height=image_height,
                frame_stack=frame_stack,
                extra_obs_dim=extra_obs_dim,
            )
            self.policy = EncodedHead(shared_encoder, hidden_size, act_dim)
            self.value = EncodedHead(shared_encoder, hidden_size, 1)
        else:
            self.policy = nn.Sequential(
                nn.Linear(obs_dim, hidden_size),
                nn.Tanh(),
                nn.Linear(hidden_size, hidden_size),
                nn.Tanh(),
                nn.Linear(hidden_size, act_dim),
            )
            self.value = nn.Sequential(
                nn.Linear(obs_dim, hidden_size),
                nn.Tanh(),
                nn.Linear(hidden_size, hidden_size),
                nn.Tanh(),
                nn.Linear(hidden_size, 1),
            )
        self.apply(_orthogonal_init)
        policy_output = self.policy.head if isinstance(self.policy, EncodedHead) else self.policy[-1]
        value_output = self.value.head if isinstance(self.value, EncodedHead) else self.value[-1]
        _orthogonal_init(policy_output, gain=0.01)
        _orthogonal_init(value_output, gain=1.0)

    def forward(self, observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.encoder_type == "cnn":
            assert isinstance(self.policy, EncodedHead) and isinstance(self.value, EncodedHead)
            # The policy and value heads share this encoder. Running it once is
            # materially cheaper than encoding the same visual batch twice.
            features = self.policy.encoder(observations)
            return self.policy.head(features), self.value.head(features).squeeze(-1)
        return self.policy(observations), self.value(observations).squeeze(-1)


@dataclass
class RolloutBuffer:
    observations: List[torch.Tensor] = field(default_factory=list)
    actions: List[int] = field(default_factory=list)
    log_probs: List[float] = field(default_factory=list)
    returns: List[float] = field(default_factory=list)
    advantages: List[float] = field(default_factory=list)
    old_values: List[float] = field(default_factory=list)

    def clear(self) -> None:
        self.observations.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.returns.clear()
        self.advantages.clear()
        self.old_values.clear()

    def add(
        self,
        observation: Iterable[float] | torch.Tensor,
        action: int,
        log_prob: float,
        return_value: float,
        advantage: float,
        old_value: float,
    ) -> None:
        if isinstance(observation, torch.Tensor):
            packed = observation.detach().to(device="cpu")
        else:
            packed = torch.as_tensor(list(observation), dtype=torch.float32)
        self.observations.append(packed)
        self.actions.append(int(action))
        self.log_probs.append(float(log_prob))
        self.returns.append(float(return_value))
        self.advantages.append(float(advantage))
        self.old_values.append(float(old_value))

    def __len__(self) -> int:
        return len(self.actions)


class PPOAgent:
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_size: int = 128,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_ratio: float = 0.2,
        train_epochs: int = 8,
        batch_size: int = 256,
        device: str = "cpu",
        seed: int = 0,
        encoder_type: str = "mlp",
        image_width: int = 0,
        image_height: int = 0,
        frame_stack: int = 1,
        extra_obs_dim: int = 0,
        target_kl: float = 0.03,
    ) -> None:
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_ratio = clip_ratio
        self.train_epochs = train_epochs
        self.batch_size = batch_size
        self.device = torch.device(device)
        self.seed = int(seed)
        self.encoder_type = encoder_type
        self.image_width = max(int(image_width), 0)
        self.image_height = max(int(image_height), 0)
        self.frame_stack = max(int(frame_stack), 1)
        self.extra_obs_dim = max(int(extra_obs_dim), 0)
        self.target_kl = max(float(target_kl), 0.0)
        self.policy_version = 0
        torch.manual_seed(self.seed)
        self.model = ActorCritic(
            obs_dim,
            act_dim,
            hidden_size,
            encoder_type=self.encoder_type,
            image_width=self.image_width,
            image_height=self.image_height,
            frame_stack=self.frame_stack,
            extra_obs_dim=self.extra_obs_dim,
        ).to(self.device)
        policy_module = TensorDictModule(self.model.policy, in_keys=["observation"], out_keys=["logits"])
        actor = ProbabilisticActor(
            module=policy_module,
            in_keys=["logits"],
            out_keys=["action"],
            distribution_class=Categorical,
            return_log_prob=True,
        )
        critic = ValueOperator(self.model.value, in_keys=["observation"])
        self.loss_module = ClipPPOLoss(
            actor_network=actor,
            critic_network=critic,
            clip_epsilon=self.clip_ratio,
            entropy_bonus=True,
            entropy_coeff=0.01,
            critic_coeff=0.5,
            loss_critic_type="l2",
            normalize_advantage=False,
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.buffer = RolloutBuffer()

    def pack_observation(self, observation: Iterable[float] | torch.Tensor) -> torch.Tensor:
        storage_dtype = torch.float16 if self.encoder_type == "cnn" else torch.float32
        if isinstance(observation, torch.Tensor):
            return observation.detach().to(device="cpu", dtype=storage_dtype)
        return torch.as_tensor(list(observation), dtype=storage_dtype)

    def select_action(self, observation: Iterable[float] | torch.Tensor, deterministic: bool = False) -> tuple[int, float, float]:
        obs_tensor = torch.as_tensor(observation, dtype=torch.float32, device=self.device).reshape(1, -1)
        with torch.no_grad():
            logits, value = self.model(obs_tensor)
            dist = Categorical(logits=logits)
            action = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
            log_prob = dist.log_prob(action)
        return int(action.item()), float(log_prob.item()), float(value.item())

    def value_only(self, observation: Iterable[float] | torch.Tensor) -> float:
        obs_tensor = torch.as_tensor(observation, dtype=torch.float32, device=self.device).reshape(1, -1)
        with torch.no_grad():
            _, value = self.model(obs_tensor)
        return float(value.item())

    def action_log_prob_and_value(self, observation: Iterable[float] | torch.Tensor, action_index: int) -> tuple[float, float]:
        obs_tensor = torch.as_tensor(observation, dtype=torch.float32, device=self.device).reshape(1, -1)
        action_tensor = torch.tensor([action_index], dtype=torch.int64, device=self.device)
        with torch.no_grad():
            logits, value = self.model(obs_tensor)
            distribution = Categorical(logits=logits)
            log_prob = distribution.log_prob(action_tensor)
        return float(log_prob.item()), float(value.item())

    def update(self) -> Dict[str, float]:
        if len(self.buffer) == 0:
            return {
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "entropy": 0.0,
                "approx_kl": 0.0,
                "clip_fraction": 0.0,
                "explained_variance": 0.0,
            }

        observations = torch.stack(self.buffer.observations).to(device=self.device, dtype=torch.float32)
        actions = torch.tensor(self.buffer.actions, dtype=torch.int64, device=self.device)
        old_log_probs = torch.tensor(self.buffer.log_probs, dtype=torch.float32, device=self.device)
        returns = torch.tensor(self.buffer.returns, dtype=torch.float32, device=self.device)
        advantages = torch.tensor(self.buffer.advantages, dtype=torch.float32, device=self.device)
        old_values = torch.tensor(self.buffer.old_values, dtype=torch.float32, device=self.device)
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

        returns_variance = torch.var(returns, unbiased=False)
        explained_variance = (
            1.0 - torch.var(returns - old_values, unbiased=False) / returns_variance
            if float(returns_variance.item()) > 1e-8
            else torch.tensor(0.0, device=self.device)
        )

        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        total_approx_kl = 0.0
        total_clip_fraction = 0.0
        batches = 0
        total_samples = observations.shape[0]

        for _ in range(self.train_epochs):
            epoch_kl = 0.0
            epoch_batches = 0
            permutation = torch.randperm(total_samples, device=self.device)
            for start in range(0, total_samples, self.batch_size):
                batch_indices = permutation[start : start + self.batch_size]
                batch_obs = observations[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_returns = returns[batch_indices]
                batch_advantages = advantages[batch_indices]

                batch_old_values = old_values[batch_indices]
                if self.encoder_type == "cnn":
                    logits, predicted_values = self.model(batch_obs)
                    distribution = Categorical(logits=logits)
                    new_log_probs = distribution.log_prob(batch_actions)
                    log_ratio = new_log_probs - batch_old_log_probs
                    ratio = log_ratio.exp()
                    unclipped = ratio * batch_advantages
                    clipped = ratio.clamp(1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * batch_advantages
                    policy_loss = -torch.minimum(unclipped, clipped).mean()
                    value_loss = 0.5 * torch.square(predicted_values - batch_returns).mean()
                    entropy = distribution.entropy().mean()
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    clip_fraction = ((ratio - 1.0).abs() > self.clip_ratio).to(torch.float32).mean()
                    loss = policy_loss + value_loss - 0.01 * entropy
                else:
                    batch = TensorDict(
                        {
                            "observation": batch_obs,
                            "action": batch_actions,
                            "action_log_prob": batch_old_log_probs,
                            "state_value": batch_old_values.unsqueeze(-1),
                            "advantage": batch_advantages.unsqueeze(-1),
                            "value_target": batch_returns.unsqueeze(-1),
                        },
                        batch_size=[len(batch_indices)],
                        device=self.device,
                    )
                    loss_values = self.loss_module(batch)
                    policy_loss = loss_values["loss_objective"]
                    value_loss = loss_values["loss_critic"]
                    entropy = loss_values["entropy"]
                    approx_kl = loss_values["kl_approx"]
                    clip_fraction = loss_values["clip_fraction"]
                    loss = policy_loss + value_loss + loss_values["loss_entropy"]

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()

                total_policy_loss += float(policy_loss.item())
                total_value_loss += float(value_loss.item())
                total_entropy += float(entropy.item())
                batch_kl = float(approx_kl.item())
                total_approx_kl += batch_kl
                total_clip_fraction += float(clip_fraction.item())
                epoch_kl += batch_kl
                epoch_batches += 1
                batches += 1
            if self.target_kl > 0.0 and epoch_batches > 0 and epoch_kl / epoch_batches >= self.target_kl:
                break

        self.buffer.clear()
        self.policy_version += 1
        divisor = max(batches, 1)
        return {
            "policy_loss": total_policy_loss / divisor,
            "value_loss": total_value_loss / divisor,
            "entropy": total_entropy / divisor,
            "approx_kl": total_approx_kl / divisor,
            "clip_fraction": total_clip_fraction / divisor,
            "explained_variance": float(explained_variance.item()),
        }

    def checkpoint_state(self) -> Dict[str, Any]:
        return {
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
            "state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "policy_version": self.policy_version,
            "seed": self.seed,
            "architecture": {
                "encoder_type": self.encoder_type,
                "image_width": self.image_width,
                "image_height": self.image_height,
                "frame_stack": self.frame_stack,
                "extra_obs_dim": self.extra_obs_dim,
            },
            "hyperparameters": {
                "gamma": self.gamma,
                "gae_lambda": self.gae_lambda,
                "clip_ratio": self.clip_ratio,
                "train_epochs": self.train_epochs,
                "batch_size": self.batch_size,
                "target_kl": self.target_kl,
            },
        }

    def load_checkpoint_state(self, payload: Dict[str, Any], strict: bool = True) -> None:
        if payload.get("obs_dim") != self.obs_dim or payload.get("act_dim") != self.act_dim:
            raise ValueError(
                f"Checkpoint dimensions {payload.get('obs_dim')}x{payload.get('act_dim')} do not match "
                f"agent dimensions {self.obs_dim}x{self.act_dim}"
            )
        checkpoint_architecture = payload.get("architecture")
        expected_architecture = {
            "encoder_type": self.encoder_type,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "frame_stack": self.frame_stack,
            "extra_obs_dim": self.extra_obs_dim,
        }
        if checkpoint_architecture is None:
            if self.encoder_type != "mlp":
                raise ValueError("Visual checkpoint is missing its encoder architecture")
        elif any(checkpoint_architecture.get(key) != value for key, value in expected_architecture.items()):
            raise ValueError("Checkpoint observation encoder does not match the current training configuration")
        self.model.load_state_dict(payload["state_dict"], strict=strict)
        optimizer_state = payload.get("optimizer_state_dict")
        if isinstance(optimizer_state, dict):
            self.optimizer.load_state_dict(optimizer_state)
        self.policy_version = int(payload.get("policy_version", 0))

    def save(self, path: str) -> None:
        torch.save(self.checkpoint_state(), path)

    def load(self, path: str) -> None:
        payload = torch.load(path, map_location=self.device)
        self.load_checkpoint_state(payload)

    def export_onnx(
        self,
        path: str,
        observation_mean: torch.Tensor | None = None,
        observation_variance: torch.Tensor | None = None,
        epsilon: float = 1e-5,
        clip: float = 10.0,
        passthrough_prefix: int = 0,
    ) -> None:
        class ExportedPolicy(nn.Module):
            def __init__(
                self,
                policy: nn.Module,
                mean: torch.Tensor,
                variance: torch.Tensor,
                normalizer_epsilon: float,
                normalizer_clip: float,
                normalizer_passthrough_prefix: int,
            ) -> None:
                super().__init__()
                self.policy = policy
                self.register_buffer("mean", mean.to(torch.float32))
                self.register_buffer("variance", variance.to(torch.float32))
                self.normalizer_epsilon = normalizer_epsilon
                self.normalizer_clip = normalizer_clip
                self.normalizer_passthrough_prefix = normalizer_passthrough_prefix

            def forward(self, observations: torch.Tensor) -> torch.Tensor:
                if self.normalizer_passthrough_prefix >= observations.shape[-1]:
                    normalized = observations
                elif self.normalizer_passthrough_prefix <= 0:
                    normalized = (observations - self.mean) / torch.sqrt(self.variance + self.normalizer_epsilon)
                    normalized = torch.clamp(normalized, -self.normalizer_clip, self.normalizer_clip)
                else:
                    prefix = observations[:, : self.normalizer_passthrough_prefix]
                    tail = observations[:, self.normalizer_passthrough_prefix :]
                    tail_mean = self.mean[self.normalizer_passthrough_prefix :]
                    tail_variance = self.variance[self.normalizer_passthrough_prefix :]
                    normalized_tail = (tail - tail_mean) / torch.sqrt(tail_variance + self.normalizer_epsilon)
                    normalized = torch.cat(
                        (prefix, torch.clamp(normalized_tail, -self.normalizer_clip, self.normalizer_clip)),
                        dim=-1,
                    )
                return self.policy(normalized)

        mean = observation_mean if observation_mean is not None else torch.zeros(self.obs_dim)
        variance = observation_variance if observation_variance is not None else torch.ones(self.obs_dim)
        exported = ExportedPolicy(
            self.model.policy.cpu().eval(),
            mean.cpu(),
            variance.cpu(),
            epsilon,
            clip,
            max(min(int(passthrough_prefix), self.obs_dim), 0),
        ).eval()
        example = torch.zeros(1, self.obs_dim, dtype=torch.float32)
        torch.onnx.export(
            exported,
            (example,),
            path,
            input_names=["observation"],
            output_names=["logits"],
            dynamo=True,
        )
        self.model.to(self.device)
