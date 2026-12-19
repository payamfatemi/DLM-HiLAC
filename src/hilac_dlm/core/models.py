from __future__ import annotations

from dataclasses import dataclass
from math import exp
from typing import Mapping

import numpy as np

from .entities import DataBatch, NodeState


EPS = 1e-8


def normalized_age(batch: DataBatch, step: int) -> float:
    """سن نرمال‌شده داده را مطابق ایده فصل سوم محاسبه می‌کند."""
    return float(min(batch.age(step) / max(batch.max_age, 1), 1.0))


def freshness(batch: DataBatch, step: int) -> float:
    """تازگی نمایی داده را در بازه صفر تا یک محاسبه می‌کند."""
    age_ratio = normalized_age(batch, step)
    return float(exp(-batch.time_sensitivity * age_ratio))


def base_utility(batch: DataBatch, step: int) -> float:
    """مطلوبیت پایه را از اولویت و تازگی داده می‌سازد."""
    return float(batch.priority * freshness(batch, step))


def context_utility(batch: DataBatch, step: int, beta_d: float = 0.30, beta_e: float = 0.20) -> float:
    """مطلوبیت زمینه‌آگاه را با تقاضای اخیر و رخداد جاری ترکیب می‌کند."""
    modifier = 1.0 + beta_d * batch.recent_demand + beta_e * batch.event_score
    return float(base_utility(batch, step) * modifier)


def node_score(node: NodeState, bandwidth_ratio: float) -> float:
    """یک امتیاز فشرده از سلامت عملیاتی گره ایجاد می‌کند."""
    return float(
        0.20 * node.energy_ratio
        + 0.20 * np.clip(bandwidth_ratio, 0.0, 1.0)
        + 0.20 * (1.0 - min(1.0, node.queue_load))
        + 0.20 * (1.0 - node.storage_pressure)
        + 0.20 * node.reliability
    )


def data_node_compatibility(
    batch: DataBatch,
    node: NodeState,
    latency_seconds: float,
    link_reliability: float,
    expected_energy_j: float,
    expected_compute_ratio: float,
    latency_ref: float,
    energy_ref: float,
    bandwidth_ratio: float,
) -> float:
    """تناسب اختصاصی یک داده با یک مقصد را در بازه صفر تا یک برآورد می‌کند."""
    q_node = node_score(node, bandwidth_ratio)
    latency_term = 1.0 - min(1.0, latency_seconds / max(latency_ref, EPS))
    energy_term = 1.0 - min(1.0, expected_energy_j / max(energy_ref, EPS))
    compute_term = 1.0 - min(1.0, expected_compute_ratio)
    value = (
        0.30 * q_node
        + 0.20 * latency_term
        + 0.20 * np.clip(link_reliability, 0.0, 1.0)
        + 0.15 * energy_term
        + 0.15 * compute_term
    )
    return float(np.clip(value, 0.0, 1.0))


def transfer_delay_seconds(size_mb: float, bandwidth_mbps: float, propagation_ms: float) -> float:
    """تأخیر انتقال را از حجم، پهنای باند و تأخیر انتشار محاسبه می‌کند."""
    transfer = (size_mb * 8.0) / max(bandwidth_mbps, EPS)
    return float(transfer + propagation_ms / 1000.0)


def transfer_energy_j(power_w: float, size_mb: float, bandwidth_mbps: float) -> float:
    """انرژی انتقال را با مدل توان ضربدر زمان محاسبه می‌کند."""
    duration = (size_mb * 8.0) / max(bandwidth_mbps, EPS)
    return float(power_w * duration)


def processing_delay_seconds(compute_demand: float, compute_available: float, coeff: float) -> float:
    """تأخیر پردازش را با توجه به تقاضا و ظرفیت آزاد برآورد می‌کند."""
    return float(coeff * compute_demand / max(compute_available, EPS))


def processing_energy_j(compute_demand: float, coeff: float) -> float:
    """هزینه انرژی پردازش را با یک مدل خطی کنترل‌شده برآورد می‌کند."""
    return float(coeff * compute_demand)


def storage_energy_j(size_mb: float, coeff: float) -> float:
    """هزینه انرژی نگهداری داده در یک بازه را محاسبه می‌کند."""
    return float(size_mb * coeff)


def aggregate_reliability(
    batch: DataBatch,
    locations: list[int],
    nodes: Mapping[int, NodeState],
    link_reliabilities: list[float] | None = None,
) -> float:
    """قابلیت اطمینان ترکیبی نسخه‌ها را با فرض استقلال تقریبی محاسبه می‌کند."""
    if not locations:
        return 0.0
    if link_reliabilities is None:
        link_reliabilities = [1.0] * len(locations)
    failure_product = 1.0
    for node_id, link_rel in zip(locations, link_reliabilities, strict=False):
        gamma = float(nodes[node_id].reliability * link_rel)
        failure_product *= max(0.0, 1.0 - gamma)
    return float(np.clip(1.0 - failure_product, 0.0, 1.0))


@dataclass(slots=True)
class CostWeights:
    """وزن‌های هزینه لحظه‌ای محیط."""

    delay: float
    freshness_violation: float
    storage_pressure: float
    load_imbalance: float
    migration: float
    data_loss: float
    delivered_utility: float


def instantaneous_cost(
    delay_norm: float,
    freshness_violation: float,
    storage_pressure: float,
    load_imbalance: float,
    migration_norm: float,
    data_loss_norm: float,
    delivered_utility_norm: float,
    weights: CostWeights,
) -> float:
    """هزینه عملیاتی لحظه‌ای را با اجزای نرمال‌شده می‌سازد."""
    value = (
        weights.delay * delay_norm
        + weights.freshness_violation * freshness_violation
        + weights.storage_pressure * storage_pressure
        + weights.load_imbalance * load_imbalance
        + weights.migration * migration_norm
        + weights.data_loss * data_loss_norm
        - weights.delivered_utility * delivered_utility_norm
    )
    return float(value)
