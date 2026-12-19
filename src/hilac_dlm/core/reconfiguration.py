from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class ReconfigurationConfig:
    """پارامترهای کنترل بازپیکربندی برخط."""

    utility_threshold: float
    node_threshold: float
    cost_threshold: float
    hysteresis_threshold: float
    migration_budget_mb: float
    dwell_time_steps: int


class ReconfigurationGate:
    """از جابه‌جایی نوسانی داده بین مقصدها جلوگیری می‌کند."""

    def __init__(self, config: ReconfigurationConfig) -> None:
        self.config = config
        self.remaining_budget_mb = config.migration_budget_mb
        self.previous_utility = 0.0
        self.previous_node_score = 0.0
        self.previous_cost = 0.0

    def reset(self) -> None:
        """بودجه و تاریخچه بازپیکربندی را برای اپیزود جدید پاک می‌کند."""
        self.remaining_budget_mb = self.config.migration_budget_mb
        self.previous_utility = 0.0
        self.previous_node_score = 0.0
        self.previous_cost = 0.0

    def trigger(self, utility: float, node_score: float, cost: float) -> bool:
        """بر اساس تغییر نسبی معنی‌دار در utility، node score یا cost تصمیم به بررسی مهاجرت می‌گیرد."""
        def relative_change(current: float, previous: float) -> float:
            return abs(current - previous) / max(abs(previous), 1e-6)

        result = (
            relative_change(utility, self.previous_utility) > self.config.utility_threshold
            or relative_change(node_score, self.previous_node_score) > self.config.node_threshold
            or relative_change(cost, self.previous_cost) > self.config.cost_threshold
        )
        self.previous_utility = utility
        self.previous_node_score = node_score
        self.previous_cost = cost
        return result

    def allow(
        self,
        current_cost: float,
        candidate_cost: float,
        migration_cost_mb: float,
        step: int,
        last_migration_step: int,
    ) -> bool:
        """شرط Gain، Hysteresis، بودجه مهاجرت و Dwell-time را هم‌زمان بررسی می‌کند."""
        gain = current_cost - candidate_cost - migration_cost_mb / max(self.config.migration_budget_mb, 1e-6)
        enough_gain = gain > self.config.hysteresis_threshold
        enough_budget = self.remaining_budget_mb >= migration_cost_mb
        dwell_ok = step - last_migration_step >= self.config.dwell_time_steps
        if enough_gain and enough_budget and dwell_ok:
            self.remaining_budget_mb -= migration_cost_mb
            return True
        return False
