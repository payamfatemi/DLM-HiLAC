from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from ..core.entities import Operation


@dataclass(slots=True)
class NetworkOutput:
    """خروجی یک گام تصمیم‌گیری شبکه Actor–Critic."""

    action: dict[str, np.ndarray]
    log_prob: float
    value: float
    entropy: float
    hidden: np.ndarray


def _masked_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """لوژیت گزینه‌های نامعتبر را به مقدار بسیار منفی تبدیل می‌کند."""
    safe_mask = mask.bool()
    if safe_mask.ndim == 1:
        if not bool(safe_mask.any()):
            safe_mask = safe_mask.clone()
            safe_mask[0] = True
    else:
        invalid_rows = ~safe_mask.any(dim=-1)
        if bool(invalid_rows.any()):
            safe_mask = safe_mask.clone()
            safe_mask[invalid_rows, 0] = True
    return logits.masked_fill(~safe_mask, -1e9)


class HierarchicalActorCritic(nn.Module):
    """Actor سلسله‌مراتبی چندسر به همراه Critic و رمزگذار زمانی GRU."""

    def __init__(
        self,
        observation_dim: int,
        hidden_dim: int,
        top_k: int,
        num_nodes: int,
        max_replicas: int,
        gru_layers: int = 1,
    ) -> None:
        super().__init__()
        self.observation_dim = int(observation_dim)
        self.hidden_dim = int(hidden_dim)
        self.top_k = int(top_k)
        self.num_nodes = int(num_nodes)
        self.max_replicas = int(max_replicas)
        self.gru_layers = int(gru_layers)

        self.input_norm = nn.LayerNorm(self.observation_dim)
        self.gru = nn.GRU(
            input_size=self.observation_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.gru_layers,
            batch_first=True,
        )
        self.trunk = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.Tanh(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.Tanh(),
        )

        self.operation_head = nn.Linear(self.hidden_dim, self.top_k * 5)
        self.destination_head = nn.Linear(self.hidden_dim, self.top_k * self.num_nodes)
        self.reduction_head = nn.Linear(self.hidden_dim, self.top_k * 3)
        self.retention_head = nn.Linear(self.hidden_dim, self.top_k * 4)
        self.replica_head = nn.Linear(self.hidden_dim, self.top_k * self.max_replicas)
        self.value_head = nn.Linear(self.hidden_dim, 1)

    def initial_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """حالت پنهان صفر برای شروع اپیزود تولید می‌کند."""
        return torch.zeros(self.gru_layers, batch_size, self.hidden_dim, device=device)

    def _encode(self, obs: torch.Tensor, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """مشاهده جاری را با GRU و MLP مشترک رمزگذاری می‌کند."""
        if obs.ndim == 1:
            obs = obs.unsqueeze(0)
        normalized = self.input_norm(obs)
        sequence = normalized.unsqueeze(1)
        output, next_hidden = self.gru(sequence, hidden)
        latent = self.trunk(output[:, -1, :])
        return latent, next_hidden

    def _heads(self, latent: torch.Tensor) -> dict[str, torch.Tensor]:
        """خروجی تمام سرهای تصمیم را با ابعاد خوانا بازشکل می‌دهد."""
        batch = latent.shape[0]
        return {
            "operation": self.operation_head(latent).view(batch, self.top_k, 5),
            "destination": self.destination_head(latent).view(batch, self.top_k, self.num_nodes),
            "reduction": self.reduction_head(latent).view(batch, self.top_k, 3),
            "retention": self.retention_head(latent).view(batch, self.top_k, 4),
            "replica": self.replica_head(latent).view(batch, self.top_k, self.max_replicas),
        }

    @staticmethod
    def _head_activation(operation: torch.Tensor) -> dict[str, torch.Tensor]:
        """مشخص می‌کند برای هر عملیات کدام سرهای وابسته باید در log-prob شرکت کنند."""
        is_retain = operation == int(Operation.RETAIN)
        is_process = operation == int(Operation.PROCESS)
        is_transfer = operation == int(Operation.TRANSFER)
        is_archive = operation == int(Operation.ARCHIVE)
        return {
            "destination": is_process | is_transfer | is_archive,
            "reduction": is_process | is_transfer | is_archive,
            "retention": is_retain | is_process | is_transfer | is_archive,
            "replica": is_retain | is_process | is_transfer | is_archive,
        }

    def act(
        self,
        obs: torch.Tensor,
        hidden: torch.Tensor,
        masks: dict[str, torch.Tensor],
        deterministic: bool = False,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """یک تصمیم معتبر از سیاست سلسله‌مراتبی نمونه‌گیری می‌کند."""
        latent, next_hidden = self._encode(obs, hidden)
        heads = self._heads(latent)
        value = self.value_head(latent).squeeze(-1)

        operation_logits = _masked_logits(heads["operation"], masks["operation"])
        op_dist = Categorical(logits=operation_logits)
        operations = torch.argmax(operation_logits, dim=-1) if deterministic else op_dist.sample()

        actions: dict[str, torch.Tensor] = {"operations": operations}
        log_prob = op_dist.log_prob(operations) * masks["active"].float()
        entropy = op_dist.entropy() * masks["active"].float()
        activation = self._head_activation(operations)

        head_specs = (
            ("destination", "destinations"),
            ("reduction", "reductions"),
            ("retention", "retentions"),
            ("replica", "replicas"),
        )
        for head_name, action_name in head_specs:
            logits = _masked_logits(heads[head_name], masks[head_name])
            dist = Categorical(logits=logits)
            selected = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
            actions[action_name] = selected
            active = activation[head_name].float() * masks["active"].float()
            log_prob = log_prob + dist.log_prob(selected) * active
            entropy = entropy + dist.entropy() * active

        total_log_prob = log_prob.sum(dim=-1)
        total_entropy = entropy.sum(dim=-1)
        return actions, total_log_prob, value, total_entropy, next_hidden

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        hidden: torch.Tensor,
        masks: dict[str, torch.Tensor],
        actions: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """log-prob، entropy و value اقدام‌های ذخیره‌شده را برای PPO محاسبه می‌کند."""
        latent, _ = self._encode(obs, hidden)
        heads = self._heads(latent)
        value = self.value_head(latent).squeeze(-1)

        operations = actions["operations"]
        op_logits = _masked_logits(heads["operation"], masks["operation"])
        op_dist = Categorical(logits=op_logits)
        log_prob = op_dist.log_prob(operations) * masks["active"].float()
        entropy = op_dist.entropy() * masks["active"].float()
        activation = self._head_activation(operations)

        head_specs = (
            ("destination", "destinations"),
            ("reduction", "reductions"),
            ("retention", "retentions"),
            ("replica", "replicas"),
        )
        for head_name, action_name in head_specs:
            logits = _masked_logits(heads[head_name], masks[head_name])
            dist = Categorical(logits=logits)
            selected = actions[action_name]
            active = activation[head_name].float() * masks["active"].float()
            log_prob = log_prob + dist.log_prob(selected) * active
            entropy = entropy + dist.entropy() * active

        return log_prob.sum(dim=-1), entropy.sum(dim=-1), value


def numpy_masks_to_torch(masks: dict[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    """ماسک‌های NumPy محیط را به Tensor مناسب شبکه تبدیل می‌کند."""
    return {
        key: torch.as_tensor(value, device=device).unsqueeze(0)
        for key, value in masks.items()
    }


def torch_action_to_numpy(action: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
    """اقدام batch-size یک را به دیکشنری NumPy قابل فهم برای محیط تبدیل می‌کند."""
    return {
        key: tensor.detach().cpu().numpy()[0].astype(np.int64)
        for key, tensor in action.items()
    }
