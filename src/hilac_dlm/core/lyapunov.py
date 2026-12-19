from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class LyapunovConfig:
    """پارامترهای کنترل صف‌های مجازی."""

    V: float
    beta_energy: float
    beta_traffic: float
    beta_freshness: float
    per_node_energy_budget_j: float
    traffic_budget_mb: float
    freshness_violation_budget: float


class LyapunovController:
    """صف‌های مجازی قیود بلندمدت انرژی، ترافیک و تازگی را نگهداری می‌کند."""

    def __init__(self, num_nodes: int, config: LyapunovConfig) -> None:
        self.num_nodes = int(num_nodes)
        self.config = config
        self.energy_queues = np.zeros(self.num_nodes, dtype=np.float32)
        self.traffic_queue = 0.0
        self.freshness_queue = 0.0

    def reset(self) -> None:
        """تمام بدهی‌های مجازی را صفر می‌کند."""
        self.energy_queues.fill(0.0)
        self.traffic_queue = 0.0
        self.freshness_queue = 0.0

    def update(self, energy_by_node: np.ndarray, traffic_mb: float, freshness_violation: float) -> None:
        """صف‌ها را پس از مشاهده مصرف واقعی گام جاری به‌روزرسانی می‌کند."""
        budget = float(self.config.per_node_energy_budget_j)
        self.energy_queues = np.maximum(0.0, self.energy_queues + energy_by_node - budget).astype(np.float32)
        self.traffic_queue = float(
            max(0.0, self.traffic_queue + traffic_mb - self.config.traffic_budget_mb)
        )
        self.freshness_queue = float(
            max(
                0.0,
                self.freshness_queue
                + freshness_violation
                - self.config.freshness_violation_budget,
            )
        )

    def reward(
        self,
        instant_cost: float,
        energy_by_node: np.ndarray,
        traffic_mb: float,
        freshness_violation: float,
        reward_clip: float,
    ) -> float:
        """پاداش آگاه از قید را از هزینه لحظه‌ای و فشار صف‌ها محاسبه می‌کند."""
        energy_excess = energy_by_node - self.config.per_node_energy_budget_j
        energy_term = float(np.sum(self.energy_queues * energy_excess))
        traffic_term = self.traffic_queue * (traffic_mb - self.config.traffic_budget_mb)
        freshness_term = self.freshness_queue * (
            freshness_violation - self.config.freshness_violation_budget
        )
        value = (
            -self.config.V * instant_cost
            -self.config.beta_energy * energy_term
            -self.config.beta_traffic * traffic_term
            -self.config.beta_freshness * freshness_term
        )
        return float(np.clip(value, -reward_clip, reward_clip))

    def normalized_summary(self) -> tuple[float, float, float]:
        """خلاصه‌ای فشرده و مناسب بردار حالت تولید می‌کند."""
        energy = float(np.tanh(float(np.mean(self.energy_queues)) / 10.0))
        traffic = float(np.tanh(self.traffic_queue / max(self.config.traffic_budget_mb, 1e-6)))
        freshness = float(np.tanh(self.freshness_queue / max(self.config.freshness_violation_budget, 1e-6)))
        return energy, traffic, freshness
