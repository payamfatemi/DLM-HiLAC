from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .entities import DataBatch
from .models import normalized_age


@dataclass(slots=True)
class UrgencyWeights:
    """وزن‌های مورد استفاده برای امتیاز فوریت Top-K."""

    priority: float = 0.30
    age: float = 0.25
    storage: float = 0.15
    demand: float = 0.15
    waiting: float = 0.15


def waiting_debt(batch: DataBatch, step: int) -> float:
    """مدت نادیده‌گرفته‌شدن داده را نسبت به عمر مفید آن نرمال می‌کند."""
    if batch.last_selected_step < 0:
        waited = batch.age(step)
    else:
        waited = max(0, step - batch.last_selected_step)
    return float(min(waited / max(batch.max_age, 1), 1.0))


def urgency_score(
    batch: DataBatch,
    step: int,
    storage_pressure: float,
    weights: UrgencyWeights | None = None,
) -> float:
    """فوریت داده را از اولویت، سن، فشار حافظه، تقاضا و بدهی انتظار می‌سازد."""
    weights = weights or UrgencyWeights()
    return float(
        weights.priority * batch.priority
        + weights.age * normalized_age(batch, step)
        + weights.storage * np.clip(storage_pressure, 0.0, 1.0)
        + weights.demand * np.clip(batch.recent_demand, 0.0, 1.0)
        + weights.waiting * waiting_debt(batch, step)
    )


def select_top_k(
    batches: list[DataBatch],
    step: int,
    storage_pressure: float,
    k: int,
) -> list[DataBatch]:
    """K داده با بیشترین فوریت را به شکل پایدار و قابل تکرار انتخاب می‌کند."""
    valid = [batch for batch in batches if not batch.discarded]
    ranked = sorted(
        valid,
        key=lambda batch: (urgency_score(batch, step, storage_pressure), -batch.batch_id),
        reverse=True,
    )
    selected = ranked[:k]
    for batch in selected:
        batch.last_selected_step = step
    return selected
