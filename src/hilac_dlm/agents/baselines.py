from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.entities import NodeType, Operation, ReductionLevel, RetentionClass
from ..core.models import context_utility, freshness


@dataclass(slots=True)
class BaselineAction:
    """ساختار داخلی برای تولید خروجی سازگار با محیط."""

    operations: np.ndarray
    destinations: np.ndarray
    reductions: np.ndarray
    retentions: np.ndarray
    replicas: np.ndarray

    def as_dict(self) -> dict[str, np.ndarray]:
        """خروجی را به قالب استاندارد env.step تبدیل می‌کند."""
        return {
            "operations": self.operations,
            "destinations": self.destinations,
            "reductions": self.reductions,
            "retentions": self.retentions,
            "replicas": self.replicas,
        }


class RandomFeasibleAgent:
    """عامل تصادفی فقط برای sanity-check و مقایسه فنی."""

    def __init__(self, seed: int = 42) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, env) -> dict[str, np.ndarray]:
        """از هر سر فقط میان گزینه‌های معتبر نمونه‌گیری می‌کند."""
        masks = env.get_action_masks()
        top_k = env.top_k
        action = BaselineAction(
            operations=np.zeros(top_k, dtype=np.int64),
            destinations=np.zeros(top_k, dtype=np.int64),
            reductions=np.zeros(top_k, dtype=np.int64),
            retentions=np.zeros(top_k, dtype=np.int64),
            replicas=np.zeros(top_k, dtype=np.int64),
        )
        for slot in range(top_k):
            for key, target in (
                ("operation", action.operations),
                ("destination", action.destinations),
                ("reduction", action.reductions),
                ("retention", action.retentions),
                ("replica", action.replicas),
            ):
                choices = np.flatnonzero(masks[key][slot])
                target[slot] = int(self.rng.choice(choices)) if len(choices) else 0
        return action.as_dict()


class BRPSBaselineAgent:
    """بازپیاده‌سازی پژوهشی ساده‌شده از ایده جایگذاری متوازن و قابل اتکا BRPS."""

    def act(self, env) -> dict[str, np.ndarray]:
        """مقصد را با تمرکز بر قابلیت اطمینان، فضای آزاد و تعادل بار انتخاب می‌کند."""
        masks = env.get_action_masks()
        top_k = env.top_k
        action = BaselineAction(
            operations=np.full(top_k, int(Operation.RETAIN), dtype=np.int64),
            destinations=np.zeros(top_k, dtype=np.int64),
            reductions=np.zeros(top_k, dtype=np.int64),
            retentions=np.full(top_k, int(RetentionClass.MEDIUM), dtype=np.int64),
            replicas=np.zeros(top_k, dtype=np.int64),
        )

        for slot, batch in enumerate(env.selected_batches):
            feasible = np.flatnonzero(masks["destination"][slot])
            if len(feasible) == 0:
                continue
            scored: list[tuple[float, int]] = []
            for node_id in feasible:
                node = env.nodes[int(node_id)]
                current = batch.locations[0]
                latency = env.latency_ms[current, int(node_id)] / max(float(env.env_cfg["default_latency_ms"]), 1e-6)
                score = (
                    0.40 * node.reliability
                    + 0.30 * (1.0 - node.storage_pressure)
                    + 0.20 * (1.0 - node.queue_load)
                    + 0.10 * (1.0 - min(1.0, latency))
                )
                scored.append((float(score), int(node_id)))
            scored.sort(reverse=True)
            destination = scored[0][1]
            action.destinations[slot] = destination
            action.operations[slot] = (
                int(Operation.TRANSFER)
                if destination not in batch.locations
                else int(Operation.RETAIN)
            )
            action.reductions[slot] = int(ReductionLevel.NONE)

            # داده با نیاز قابلیت اطمینان بالا، در صورت امکان دو یا سه نسخه می‌گیرد.
            if batch.min_reliability >= 0.99 and masks["replica"][slot, min(2, env.max_replicas - 1)]:
                action.replicas[slot] = min(2, env.max_replicas - 1)
            elif batch.min_reliability >= 0.975 and env.max_replicas >= 2 and masks["replica"][slot, 1]:
                action.replicas[slot] = 1
            else:
                action.replicas[slot] = 0
        return action.as_dict()


class LYADRLBaselineAgent:
    """بازپیاده‌سازی پژوهشی ساده‌شده از تصمیم Lyapunov-aware برای caching/offloading."""

    def act(self, env) -> dict[str, np.ndarray]:
        """با توجه به تازگی، بدهی انرژی/ترافیک و فشار منبع، اقدام محافظه‌کارانه تولید می‌کند."""
        masks = env.get_action_masks()
        top_k = env.top_k
        action = BaselineAction(
            operations=np.full(top_k, int(Operation.RETAIN), dtype=np.int64),
            destinations=np.zeros(top_k, dtype=np.int64),
            reductions=np.zeros(top_k, dtype=np.int64),
            retentions=np.full(top_k, int(RetentionClass.SHORT), dtype=np.int64),
            replicas=np.zeros(top_k, dtype=np.int64),
        )

        energy_debt = float(np.mean(env.lyapunov.energy_queues))
        traffic_debt = float(env.lyapunov.traffic_queue)
        constrained = energy_debt > 5.0 or traffic_debt > float(env.env_cfg["traffic_budget_mb"])

        for slot, batch in enumerate(env.selected_batches):
            current = batch.locations[0]
            candidates = np.flatnonzero(masks["destination"][slot])
            if len(candidates) == 0:
                action.destinations[slot] = current
                continue

            fresh = freshness(batch, env.current_step)
            utility = context_utility(batch, env.current_step)
            current_node = env.nodes[current]

            if batch.is_expired(env.current_step) and masks["operation"][slot, int(Operation.DISCARD)]:
                action.operations[slot] = int(Operation.DISCARD)
                action.destinations[slot] = current
                continue

            if constrained:
                action.reductions[slot] = int(ReductionLevel.AGGREGATE)
                action.retentions[slot] = int(RetentionClass.VERY_SHORT)
            elif fresh < float(env.env_cfg["freshness_target"]):
                action.reductions[slot] = int(ReductionLevel.COMPRESS)
                action.retentions[slot] = int(RetentionClass.SHORT)

            best = current
            best_cost = float("inf")
            for destination in candidates:
                destination = int(destination)
                node = env.nodes[destination]
                transfer_cost = env.latency_ms[current, destination] / max(float(env.env_cfg["default_latency_ms"]), 1e-6)
                pressure = node.storage_pressure + node.queue_load
                cloud_penalty = 0.15 if node.node_type == NodeType.CLOUD else 0.0
                cost = transfer_cost + pressure + cloud_penalty
                if cost < best_cost:
                    best_cost = float(cost)
                    best = destination

            action.destinations[slot] = best
            if utility > 0.45 and not constrained:
                action.operations[slot] = int(Operation.PROCESS)
            elif best != current and fresh < 0.85:
                action.operations[slot] = int(Operation.TRANSFER)
            else:
                action.operations[slot] = int(Operation.RETAIN)
        return action.as_dict()
