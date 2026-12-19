from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .networks import HierarchicalActorCritic, numpy_masks_to_torch, torch_action_to_numpy


ACTION_KEYS = ("operations", "destinations", "reductions", "retentions", "replicas")
MASK_KEYS = ("active", "operation", "destination", "reduction", "retention", "replica")


@dataclass
class RolloutBuffer:
    """حافظه on-policy موردنیاز PPO و GAE."""

    observations: list[np.ndarray] = field(default_factory=list)
    actions: dict[str, list[np.ndarray]] = field(
        default_factory=lambda: {key: [] for key in ACTION_KEYS}
    )
    masks: dict[str, list[np.ndarray]] = field(
        default_factory=lambda: {key: [] for key in MASK_KEYS}
    )
    hiddens: list[np.ndarray] = field(default_factory=list)
    log_probs: list[float] = field(default_factory=list)
    values: list[float] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    dones: list[bool] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.rewards)

    def add(
        self,
        observation: np.ndarray,
        action: dict[str, np.ndarray],
        masks: dict[str, np.ndarray],
        hidden: np.ndarray,
        log_prob: float,
        value: float,
        reward: float,
        done: bool,
    ) -> None:
        """یک گذار کامل را به Rollout اضافه می‌کند."""
        self.observations.append(np.asarray(observation, dtype=np.float32).copy())
        for key in ACTION_KEYS:
            self.actions[key].append(np.asarray(action[key], dtype=np.int64).copy())
        for key in MASK_KEYS:
            self.masks[key].append(np.asarray(masks[key], dtype=np.bool_).copy())
        self.hiddens.append(np.asarray(hidden, dtype=np.float32).copy())
        self.log_probs.append(float(log_prob))
        self.values.append(float(value))
        self.rewards.append(float(reward))
        self.dones.append(bool(done))

    def clear(self) -> None:
        """تمام گذارهای ذخیره‌شده را حذف می‌کند."""
        self.observations.clear()
        for values in self.actions.values():
            values.clear()
        for values in self.masks.values():
            values.clear()
        self.hiddens.clear()
        self.log_probs.clear()
        self.values.clear()
        self.rewards.clear()
        self.dones.clear()

    def compute_gae(
        self,
        last_value: float,
        gamma: float,
        gae_lambda: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """مزیت GAE و return هدف Critic را محاسبه می‌کند."""
        size = len(self)
        advantages = np.zeros(size, dtype=np.float32)
        gae = 0.0
        for index in reversed(range(size)):
            if index == size - 1:
                next_value = float(last_value)
                next_non_terminal = 1.0 - float(self.dones[index])
            else:
                next_value = float(self.values[index + 1])
                next_non_terminal = 1.0 - float(self.dones[index])
            delta = self.rewards[index] + gamma * next_value * next_non_terminal - self.values[index]
            gae = delta + gamma * gae_lambda * next_non_terminal * gae
            advantages[index] = gae
        returns = advantages + np.asarray(self.values, dtype=np.float32)
        return advantages, returns


class PPOAgent:
    """پیاده‌سازی PPO برای سیاست سلسله‌مراتبی و recurrent پروژه."""

    def __init__(self, env, config: dict[str, Any], device: str | torch.device | None = None) -> None:
        self.env = env
        self.config = config
        training = config["training"]
        model_cfg = config["model"]

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        self.model = HierarchicalActorCritic(
            observation_dim=env.observation_dim,
            hidden_dim=int(model_cfg["hidden_dim"]),
            top_k=env.top_k,
            num_nodes=env.num_nodes,
            max_replicas=env.max_replicas,
            gru_layers=int(model_cfg.get("gru_layers", 1)),
        ).to(self.device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=float(training["learning_rate"]),
        )
        self.buffer = RolloutBuffer()
        self.gamma = float(training["gamma"])
        self.gae_lambda = float(training["gae_lambda"])
        self.clip_epsilon = float(training["clip_epsilon"])
        self.update_epochs = int(training["update_epochs"])
        self.minibatch_size = int(training["minibatch_size"])
        self.value_coef = float(training["value_coef"])
        self.entropy_coef = float(training["entropy_coef"])
        self.max_grad_norm = float(training["max_grad_norm"])

    def initial_hidden(self) -> torch.Tensor:
        """حالت پنهان اولیه را برای یک محیط واحد ایجاد می‌کند."""
        return self.model.initial_hidden(1, self.device)

    @torch.no_grad()
    def select_action(
        self,
        observation: np.ndarray,
        hidden: torch.Tensor,
        masks: dict[str, np.ndarray],
        deterministic: bool = False,
    ) -> tuple[dict[str, np.ndarray], float, float, torch.Tensor, float]:
        """اقدام، log-prob، value، حالت پنهان بعدی و entropy را تولید می‌کند."""
        obs_tensor = torch.as_tensor(observation, dtype=torch.float32, device=self.device).unsqueeze(0)
        torch_masks = numpy_masks_to_torch(masks, self.device)
        action, log_prob, value, entropy, next_hidden = self.model.act(
            obs_tensor,
            hidden,
            torch_masks,
            deterministic=deterministic,
        )
        return (
            torch_action_to_numpy(action),
            float(log_prob.item()),
            float(value.item()),
            next_hidden,
            float(entropy.item()),
        )

    @torch.no_grad()
    def estimate_value(self, observation: np.ndarray, hidden: torch.Tensor) -> float:
        """ارزش وضعیت را بدون نمونه‌گیری اقدام برآورد می‌کند."""
        obs_tensor = torch.as_tensor(observation, dtype=torch.float32, device=self.device).unsqueeze(0)
        latent, _ = self.model._encode(obs_tensor, hidden)
        value = self.model.value_head(latent).squeeze(-1)
        return float(value.item())

    def update(self, last_value: float = 0.0) -> dict[str, float]:
        """پارامترهای Actor، Critic و GRU را با داده Rollout به‌روزرسانی می‌کند."""
        if len(self.buffer) == 0:
            return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}

        advantages, returns = self.buffer.compute_gae(last_value, self.gamma, self.gae_lambda)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        observations = torch.as_tensor(
            np.stack(self.buffer.observations), dtype=torch.float32, device=self.device
        )
        actions = {
            key: torch.as_tensor(np.stack(values), dtype=torch.long, device=self.device)
            for key, values in self.buffer.actions.items()
        }
        masks = {
            key: torch.as_tensor(np.stack(values), dtype=torch.bool, device=self.device)
            for key, values in self.buffer.masks.items()
        }
        hidden_np = np.stack(self.buffer.hiddens)
        hiddens = torch.as_tensor(hidden_np, dtype=torch.float32, device=self.device)
        old_log_probs = torch.as_tensor(self.buffer.log_probs, dtype=torch.float32, device=self.device)
        returns_t = torch.as_tensor(returns, dtype=torch.float32, device=self.device)
        advantages_t = torch.as_tensor(advantages, dtype=torch.float32, device=self.device)

        total_policy = 0.0
        total_value = 0.0
        total_entropy = 0.0
        updates = 0
        size = len(self.buffer)

        for _ in range(self.update_epochs):
            indices = torch.randperm(size, device=self.device)
            for start in range(0, size, self.minibatch_size):
                batch_idx = indices[start : start + self.minibatch_size]
                batch_hidden = hiddens[batch_idx].permute(1, 0, 2).contiguous()
                batch_actions = {key: value[batch_idx] for key, value in actions.items()}
                batch_masks = {key: value[batch_idx] for key, value in masks.items()}

                new_log_prob, entropy, value = self.model.evaluate_actions(
                    observations[batch_idx],
                    batch_hidden,
                    batch_masks,
                    batch_actions,
                )

                ratio = torch.exp(new_log_prob - old_log_probs[batch_idx])
                unclipped = ratio * advantages_t[batch_idx]
                clipped = torch.clamp(
                    ratio,
                    1.0 - self.clip_epsilon,
                    1.0 + self.clip_epsilon,
                ) * advantages_t[batch_idx]
                policy_loss = -torch.min(unclipped, clipped).mean()
                value_loss = nn.functional.mse_loss(value, returns_t[batch_idx])
                entropy_mean = entropy.mean()
                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy_mean

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()

                total_policy += float(policy_loss.detach().cpu())
                total_value += float(value_loss.detach().cpu())
                total_entropy += float(entropy_mean.detach().cpu())
                updates += 1

        self.buffer.clear()
        divisor = max(1, updates)
        return {
            "policy_loss": total_policy / divisor,
            "value_loss": total_value / divisor,
            "entropy": total_entropy / divisor,
        }

    def save(self, path: str | Path) -> None:
        """وزن‌های مدل و optimizer را در checkpoint ذخیره می‌کند."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state": self.model.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "config": self.config,
            },
            path,
        )

    def load(self, path: str | Path, load_optimizer: bool = False) -> None:
        """checkpoint ذخیره‌شده را روی عامل جاری بارگذاری می‌کند."""
        checkpoint = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state"])
        if load_optimizer and "optimizer_state" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer_state"])
